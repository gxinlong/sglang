"""Opt-in capture of tensor metadata for one scheduler's Kineto trace."""

import functools
import gzip
import inspect
import logging
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from threading import local

import orjson
import torch

from sglang.srt.observability.kernel_shape_merge import write_events
from sglang.srt.observability.kernel_shape_trace import (
    EXPERT_SNAPSHOT,
    SCOPE_PREFIX,
    annotate_kernel_shapes,
)

logger = logging.getLogger(__name__)


def _metadata(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if type(value) in (int, float, bool):
        return value
    if isinstance(value, (list, tuple)) and len(value) <= 8:
        return [_metadata(v) for v in value]
    if type(value).__name__ == "ForwardBatch":
        return {
            k: _metadata(getattr(value, k, None))
            for k in (
                "batch_size",
                "input_ids",
                "positions",
                "seq_lens",
                "extend_seq_lens",
                "extend_prefix_lens",
                "extend_seq_lens_cpu",
                "extend_prefix_lens_cpu",
            )
        }
    return None


def _inputs(args, kwargs, names):
    values = {names[i] if i < len(names) else f"arg{i}": v for i, v in enumerate(args)}
    values.update(kwargs)
    return {k: m for k, v in values.items() if (m := _metadata(v)) is not None}


def _names(func):
    try:
        return tuple(
            p.name
            for p in inspect.signature(func).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
    except (TypeError, ValueError):
        return ()


class KernelShapeProfiler:
    """Wrap a native CUDA profiler. Hooks and descriptors belong to this capture."""

    def __init__(self, native, model, ranks):
        self.native = native
        self.model = model
        self.ranks = ranks
        self.records = {}
        self.snapshots = []
        self.cleanup = ExitStack()
        self.error = None

    def _scope(self, kind, name, inputs, **extra):
        key = str(len(self.records) + 1)
        self.records[key] = dict(kind=kind, name=name, inputs=inputs, **extra)
        return key, torch.profiler.record_function(SCOPE_PREFIX + key)

    def _hook_module(self, module, name):
        names = _names(module.forward)
        params = {k: _metadata(v) for k, v in module.named_parameters(recurse=False)}
        state = local()

        def before(mod, args, kwargs):
            _, ctx = self._scope(
                "module", name, _inputs(args, kwargs, names), parameters=params
            )
            ctx.__enter__()
            if not hasattr(state, "stack"):
                state.stack = []
            state.stack.append(ctx)

        def after(mod, args, output):
            if getattr(state, "stack", None):
                state.stack.pop().__exit__(None, None, None)

        self.cleanup.callback(
            module.register_forward_pre_hook(before, with_kwargs=True).remove
        )
        self.cleanup.callback(
            module.register_forward_hook(after, always_call=True).remove
        )

    def _patch(self, owner, attr, build):
        if owner is None:
            return
        descriptor = inspect.getattr_static(owner, attr, None)
        binding = (
            type(descriptor)
            if isinstance(descriptor, (staticmethod, classmethod))
            else None
        )
        func = descriptor.__func__ if binding else descriptor
        if not callable(func):
            return
        wrapped = build(func)
        inherited = attr not in vars(owner)
        setattr(owner, attr, binding(wrapped) if binding else wrapped)
        if inherited:
            self.cleanup.callback(delattr, owner, attr)
        else:
            self.cleanup.callback(setattr, owner, attr, descriptor)

    def _triton_wrapper(self, func):
        @functools.wraps(func)
        def run(kernel, *args, **kwargs):
            if kwargs.get("warmup"):
                return func(kernel, *args, **kwargs)
            names = kernel.arg_names
            bound = _inputs(
                args, {k: v for k, v in kwargs.items() if k in names}, names
            )
            _, ctx = self._scope("triton", kernel.fn.__qualname__, bound)
            with ctx:
                return func(kernel, *args, **kwargs)

        return run

    def _hook_wrapper(self, owner, attr, name, *, grouped_gemm=False):
        def build(func):
            names = _names(func)

            @functools.wraps(func)
            def wrapped(*args, **kwargs):
                uid, ctx = self._scope("wrapper", name, _inputs(args, kwargs, names))
                # The transposed, unpadded CUTLASS W4A8 path passes [N,M_e,K].
                # Clone on the producing stream before the workspace can be reused.
                if grouped_gemm and len(args) > 6:
                    out, lhs, sizes = args[0], args[1], args[6]
                    if out.ndim == lhs.ndim == sizes.ndim == 2 and sizes.shape[1] == 3:
                        with torch.profiler.record_function(EXPERT_SNAPSHOT):
                            self.snapshots.append(
                                (
                                    uid,
                                    sizes.detach().clone(),
                                    out.shape[0],
                                    out.shape[1],
                                    lhs.shape[1],
                                )
                            )
                with ctx:
                    return func(*args, **kwargs)

            return wrapped

        self._patch(owner, attr, build)

    def start(self):
        try:
            if self.model is not None:
                for name, mod in self.model.named_modules():
                    # Keep the root as context for arbitrary models and instrument
                    # common attention/MoE boundaries that issue opaque CUDA calls.
                    if not name or type(mod).__name__ in {
                        "Qwen3_5GatedDeltaNet",
                        "Qwen3_5AttentionDecoderLayer",
                        "Qwen3_5LinearDecoderLayer",
                        "RadixAttention",
                        "Qwen2MoeSparseMoeBlock",
                        "FusedMoE",
                        "Qwen3_5MoeForCausalLM",
                    }:
                        self._hook_module(mod, name or type(mod).__name__)
            # Only instrument backends already loaded by this scheduler.
            jit = sys.modules.get("triton.runtime.jit")
            self._patch(getattr(jit, "JITFunction", None), "run", self._triton_wrapper)
            moe = sys.modules.get("sglang.srt.layers.moe.cutlass_w4a8_moe")
            for attr in (
                "cutlass_w4a8_moe_mm",
                "post_reorder_for_cutlass_moe",
                "pre_reorder_for_cutlass_moe",
                "cutlass_prepare_moe_input",
                "silu_mul_static_tensorwise_quant_for_cutlass_moe",
            ):
                self._hook_wrapper(
                    moe,
                    attr,
                    "cutlass_moe." + attr,
                    grouped_gemm=attr == "cutlass_w4a8_moe_mm",
                )
            attn = "sglang.srt.layers.attention."
            gdn = sys.modules.get(attn + "linear.kernels.gdn_flashinfer")
            self._hook_wrapper(
                getattr(gdn, "FlashInferGDNKernel", None),
                "extend",
                "FlashInferGDNKernel.extend",
            )
            self._hook_wrapper(
                gdn,
                "_flashinfer_chunk_gated_delta_rule",
                "flashinfer.chunk_gated_delta_rule",
            )
            backend = sys.modules.get(attn + "linear.gdn_backend")
            for attr in ("_convolve_prefill", "_prefill_gates", "_split_prefill_qkv"):
                self._hook_wrapper(
                    getattr(backend, "GDNAttnBackend", None),
                    attr,
                    "GDNAttnBackend." + attr,
                )
            fa = sys.modules.get(attn + "flashattention_backend")
            for attr in ("flash_attn_varlen_func", "flash_attn_with_kvcache"):
                self._hook_wrapper(
                    getattr(fa, "FlashAttentionBackend", None), attr, "fa3." + attr
                )
            self.native.start()
        except BaseException:
            self.cleanup.close()
            raise

    def stop(self):
        try:
            self.native.stop()
        except IndexError as exc:
            # Kineto's Python stack tracer can fail while finalizing a repeated
            # with_stack capture. No native trace can be recovered in that case.
            self.error = f"Kineto stop failed: {exc}"
            logger.exception("Could not finalize kernel shape profile")
        finally:
            self.cleanup.close()

    def _resolve_experts(self):
        for uid, sizes, rows, n, k in self.snapshots:
            desc = sizes.cpu().tolist()
            splits = [row[1] for row in desc]
            if (
                desc
                and all(row[0] == n and row[2] == k for row in desc)
                and min(splits) >= 0
                and sum(splits) == rows
            ):
                self.records[uid]["expert_gemm"] = dict(M_per_expert=splits, N=n, K=k)
        self.snapshots.clear()

    def export_chrome_trace(self, path):
        # Publish complete files only. A failed enrichment still leaves an
        # inspectable native trace without stranding the other scheduler ranks.
        path = Path(path)
        error_path = Path(str(path) + ".error")
        if self.error:
            error_path.write_text(self.error + "\n")
            return
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            raw = Path(tmp) / "native.json"
            self.native.export_chrome_trace(str(raw))
            ready = Path(tmp) / "trace.gz"
            try:
                self._resolve_experts()
                data = orjson.loads(raw.read_bytes())
                coverage = annotate_kernel_shapes(
                    data["traceEvents"], self.records, self.ranks
                )
                with gzip.open(ready, "wb", compresslevel=1) as out:
                    events = data.pop("traceEvents")
                    out.write(
                        orjson.dumps(data)[:-1]
                        + (b"," if data else b"")
                        + b'"traceEvents":['
                    )
                    write_events(out, events)
                    out.write(b"]}")
                logger.info("Kernel shape sources in %s: %s", path, dict(coverage))
            except Exception:
                logger.exception(
                    "Could not annotate %s; retaining the native trace", path
                )
                with raw.open("rb") as src, gzip.open(
                    ready, "wb", compresslevel=1
                ) as dst:
                    shutil.copyfileobj(src, dst)
            finally:
                self.records.clear()
                self.snapshots.clear()
            os.replace(ready, path)
            error_path.unlink(missing_ok=True)


def with_kernel_shapes(native, get_model):
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    ranks = {
        name: getattr(parallel, name)
        for name in ("tp_rank", "pp_rank", "dp_rank", "moe_ep_rank")
    }
    return KernelShapeProfiler(native, get_model() if get_model else None, ranks)
