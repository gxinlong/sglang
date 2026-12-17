"""Independent, opt-in FA3 specialization beside the original FA3 wrapper.

Drop-in KV-cache calls use the native specialization for contiguous FP8 E4M3FN
Q[4096,32,256], paged K/V[pages,64,2,256], one batch, page table[1,1069],
right-aligned causal attention, scale 1/16, and SM90/132 SMs. Other contracts
forward to the original SGLang attention wrapper. Metadata must remain valid as
for FA3: cu_seqlens_q=[0,4096], valid active page indices, and KV length 1..68416.
Build outside CUDA Graph capture; no compiler or downloader runs in this module.
Every call returns independently owned output unless the caller supplies out.
"""

import ctypes
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import torch

from .build import artifact_path


def _fallback(**kwargs):
    from ..flash_attention import flash_attn_with_kvcache as original

    kwargs.pop("variant", None)
    return original(**kwargs)


def _eligible(x):
    q, k, v = (x[n] for n in ("q", "k_cache", "v_cache"))
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        return False
    if not q.is_cuda or q.shape != (4096, 32, 256) or not q.is_contiguous():
        return False
    if (
        k.ndim != 4
        or k.shape[1:] != (64, 2, 256)
        or k.shape != v.shape
        or k.shape[0] < 1
    ):
        return False
    if any(
        t.device != q.device or t.dtype != torch.float8_e4m3fn or not t.is_contiguous()
        for t in (q, k, v)
    ):
        return False
    if (
        x["ver"] != 3
        or not x["causal"]
        or x["window_size"] != (-1, -1)
        or x["softcap"] != 0
    ):
        return False
    if x["softmax_scale"] not in (None, 0.0625) or x["max_seqlen_q"] != 4096:
        return False
    if (
        x["num_splits"] not in (0, 1)
        or x["pack_gqa"] is not None
        or x["sm_margin"] != 0
        or x["only_qv"]
        or x["return_softmax_lse"]
    ):
        return False
    if x["attention_chunk"] not in (None, 0):
        return False
    absent = (
        "k",
        "v",
        "qv",
        "rotary_cos",
        "rotary_sin",
        "cache_batch_idx",
        "cache_leftpad",
        "rotary_seqlens",
        "q_descale",
        "k_descale",
        "v_descale",
        "scheduler_metadata",
        "sinks",
        "score_mod",
        "aux_tensors",
        "sfq",
        "sfk",
        "sfv",
        "rel_bias",
        "rel_bias_prep_cache",
        "max_seqlen_k",
        "mask_mod",
    )
    if any(x[n] is not None for n in absent):
        return False
    for name, shape in (
        ("page_table", (1, 1069)),
        ("cache_seqlens", (1,)),
        ("cu_seqlens_q", (2,)),
    ):
        t = x[name]
        if (
            not isinstance(t, torch.Tensor)
            or tuple(t.shape) != shape
            or t.dtype != torch.int32
            or t.device != q.device
            or not t.is_contiguous()
        ):
            return False
    t = x["cu_seqlens_k_new"]
    if t is not None and (
        not isinstance(t, torch.Tensor)
        or t.shape != (2,)
        or t.dtype != torch.int32
        or t.device != q.device
        or not t.is_contiguous()
    ):
        return False
    out = x["out"]
    if out is not None and (
        not isinstance(out, torch.Tensor)
        or out.shape != q.shape
        or out.dtype != torch.bfloat16
        or out.device != q.device
        or not out.is_contiguous()
    ):
        return False
    props = torch.cuda.get_device_properties(q.device)
    return props.major == 9 and props.multi_processor_count == 132


@lru_cache(maxsize=None)
def _library(path):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(
            "Build the FA3 specialization before calling it: "
            "python -m sglang.kernels.ops.attention.flash_attention_v3_opt.build"
        )
    lib = ctypes.CDLL(str(path))
    fn = lib.fa3_launch
    fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
    fn.restype = ctypes.c_int
    return lib, fn


def _workspace(q):
    with torch.cuda.device(q.device):
        return (
            torch.empty((32, 4096), device=q.device, dtype=torch.float32),
            torch.empty(17, device=q.device, dtype=torch.int32),
            torch.empty((2, 68416, 256), device=q.device, dtype=torch.uint8),
            torch.empty((2, 68416, 256), device=q.device, dtype=torch.uint8),
        )


def _launch(x, out, workspace, library):
    _, fn = _library(str(library))
    lse, scheduler, packed_k, packed_v = workspace
    tensors = [
        x["q"],
        x["k_cache"],
        x["v_cache"],
        out,
        lse,
        x["page_table"],
        x["cache_seqlens"],
        x["cu_seqlens_q"],
        scheduler,
    ]
    with torch.cuda.device(x["q"].device):
        code = fn(
            *(t.data_ptr() for t in tensors),
            4096,
            1069,
            x["k_cache"].shape[0],
            torch.cuda.current_stream().cuda_stream,
            packed_k.data_ptr(),
            packed_v.data_ptr(),
        )
    if code:
        raise RuntimeError(f"FA3 specialization CUDA launch failed: {code}")
    return out


def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    attention_chunk: Optional[int] = None,
    softcap=0.0,  # 0.0 means deactivated
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,  # Can be tuned for speed
    pack_gqa=None,  # Can be tuned for speed
    only_qv=False,  # ver=3 only: skip K matmul when qk rope dim is 0
    sm_margin=0,  # Can be tuned if some SMs are used for communication
    return_softmax_lse=False,
    sinks=None,
    score_mod=None,
    aux_tensors=None,
    sfq=None,
    sfk=None,
    sfv=None,
    rel_bias=None,
    rel_bias_prep_cache=None,
    ver=3,
    out=None,
    max_seqlen_k: Optional[int] = None,
    mask_mod=None,
    *,
    variant="default",
):
    inputs = locals()
    if not _eligible(inputs):
        return _fallback(**inputs)
    library = artifact_path(variant)
    _library(str(library))
    if out is None:
        out = torch.empty_like(q, dtype=torch.bfloat16)
    return _launch(inputs, out, _workspace(q), library)


class PreparedFA3:
    """Explicit scratch reuse; output is borrowed. One instance per stream.

    The drop-in function above requires no prepared object. This optional form
    preserves the allocation-free experiment API and permits choosing a library.
    Create outside Graph capture; inputs may change in-place within the contract.
    """

    def __init__(self, *, library=None, **inputs):
        import inspect

        bound = inspect.signature(flash_attn_with_kvcache).bind(**inputs)
        bound.apply_defaults()
        self.inputs = dict(bound.arguments)
        if not _eligible(self.inputs):
            raise ValueError(
                "Input is outside the FA3 SM90 FP8 specialization contract"
            )
        x = self.inputs
        length = int(x["cache_seqlens"].item())
        if not 1 <= length <= 68416 or x["cu_seqlens_q"].tolist() != [0, 4096]:
            raise ValueError("Invalid sequence metadata for this specialization")
        pages = x["page_table"][0, : (length + 63) // 64]
        if not bool(((pages >= 0) & (pages < x["k_cache"].shape[0])).all()):
            raise ValueError("Invalid active page index")
        self.library = Path(library) if library else artifact_path(x["variant"])
        _library(str(self.library))
        self.output = (
            x["out"]
            if x["out"] is not None
            else torch.empty_like(x["q"], dtype=torch.bfloat16)
        )
        self.workspace = _workspace(x["q"])

    def __call__(self):
        return _launch(self.inputs, self.output, self.workspace, self.library)
