# SPDX-License-Identifier: Apache-2.0
"""W4AFP8 dense Linear scheme for compressed-tensors:
INT4 group-quantized weights (uint4b8 packed into int32) + dynamic per-token FP8 activations.
Matches vLLM CutlassW4A8LinearKernel numerical semantics.
Supports optional Leave-One-Out counterfactual rescue via SGLANG_RESCUE_SHARED_BF16_FILE.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from sglang.srt.layers.parameter import (
    BasevLLMParameter,
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsLinearScheme,
)

__all__ = ["CompressedTensorsW4AFP8"]

_RESCUE_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def _load_rescue_tensors(path: str) -> dict[str, torch.Tensor]:
    if path not in _RESCUE_CACHE:
        from safetensors import safe_open
        tensors = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        _RESCUE_CACHE[path] = tensors
    return _RESCUE_CACHE[path]


class CompressedTensorsW4AFP8(CompressedTensorsLinearScheme):
    def __init__(
        self,
        strategy: str,
        num_bits: int,
        group_size: Optional[int] = 128,
        symmetric: Optional[bool] = True,
    ):
        self.pack_factor = 32 // num_bits
        self.strategy = strategy
        self.num_bits = num_bits
        self.group_size = -1 if group_size is None else group_size
        self.symmetric = symmetric
        self.use_fp8_wscale = os.environ.get("SGLANG_CT_W4A8_SCALE_FP8", "1") != "0"
        self.skip_act_fp8 = os.environ.get("SGLANG_CT_W4A8_SKIP_ACT_FP8", "0") == "1"
        self.rescue_bf16_file = os.environ.get("SGLANG_RESCUE_SHARED_BF16_FILE", "").strip()

        if self.num_bits != 4 or self.group_size != 128 or not self.symmetric:
            raise ValueError(
                f"CompressedTensorsW4AFP8 requires symmetric 4-bit group_size=128, "
                f"got bits={num_bits}, group_size={group_size}, symmetric={symmetric}"
            )

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_size: int,
        input_size: int,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        assert input_size_per_partition % self.group_size == 0, (
            f"input_size_per_partition={input_size_per_partition} must be divisible by {self.group_size}"
        )
        scales_size = input_size_per_partition // self.group_size
        layer.orig_params_dtype = params_dtype
        layer.output_partition_sizes = list(output_partition_sizes)

        weight = PackedvLLMParameter(
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
            packed_factor=self.pack_factor,
            packed_dim=1,
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.pack_factor,
                dtype=torch.int32,
            ),
        )
        weight_scale = GroupQuantScaleParameter(
            output_dim=0,
            input_dim=1,
            weight_loader=weight_loader,
            data=torch.empty(
                output_size_per_partition,
                scales_size,
                dtype=params_dtype,
            ),
        )
        weight_shape = BasevLLMParameter(
            data=torch.empty(2, dtype=torch.int64),
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight_packed", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_shape", weight_shape)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if hasattr(layer, "weight_dequant"):
            return
        wp = layer.weight_packed.data
        ws = layer.weight_scale.data
        out_dtype = getattr(layer, "orig_params_dtype", torch.bfloat16)

        shifts = torch.arange(0, 32, 4, device=wp.device, dtype=torch.int32)
        q = (((wp.unsqueeze(-1) >> shifts) & 0xF) - 8).reshape(wp.shape[0], wp.shape[1] * 8).float()

        if self.use_fp8_wscale:
            chan_amax = ws.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            chan_scale = chan_amax / 448.0
            fp8_s = (ws.float() / chan_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            fp8_s = (fp8_s.float() / 8.0).to(torch.float8_e4m3fn)
            eff_ws = fp8_s.float() * (chan_scale * 8.0)
        else:
            eff_ws = ws.float()

        w_dq = (q * eff_ws.repeat_interleave(self.group_size, dim=1)).to(out_dtype).contiguous()

        layer._rescued_bf16 = False
        if self.rescue_bf16_file:
            tensors = _load_rescue_tensors(self.rescue_bf16_file)
            part_sizes = getattr(layer, "output_partition_sizes", [w_dq.shape[0]])
            dev_idx = w_dq.device.index or 0
            w_flat = w_dq.flatten().float()
            best_cos = -1.0
            best_cand = None
            best_lid = -1
            proj_kind = "gate_up" if len(part_sizes) == 2 else "down"
            if len(part_sizes) == 2:
                tp_total = tensors["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"].shape[0] // part_sizes[0]
            else:
                tp_total = tensors["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"].shape[1] // w_dq.shape[1]
            tp_order = [dev_idx] + [r for r in range(tp_total) if r != dev_idx]
            for tp_r in tp_order:
                for lid in range(60):
                    pfx = f"model.language_model.layers.{lid}.mlp.shared_expert"
                    if len(part_sizes) == 2:
                        g_sz, u_sz = part_sizes[0], part_sizes[1]
                        gw = tensors[f"{pfx}.gate_proj.weight"][tp_r * g_sz : (tp_r + 1) * g_sz, :]
                        uw = tensors[f"{pfx}.up_proj.weight"][tp_r * u_sz : (tp_r + 1) * u_sz, :]
                        cand = torch.cat([gw, uw], dim=0).to(w_dq.device)
                    else:
                        in_sz = w_dq.shape[1]
                        dw = tensors[f"{pfx}.down_proj.weight"][:, tp_r * in_sz : (tp_r + 1) * in_sz]
                        cand = dw.to(w_dq.device)
                    cos = float(F.cosine_similarity(w_flat, cand.flatten().float(), dim=0).item())
                    if cos > best_cos:
                        best_cos = cos
                        best_cand = cand
                        best_lid = lid
                if best_cos > 0.90:
                    break
            assert best_cos > 0.90 and best_cand is not None, (
                f"[RescueShared] Failed matching dev={dev_idx} {proj_kind} shape={tuple(w_dq.shape)}: best_cos={best_cos:.4f}"
            )
            if dev_idx == 0 and (best_lid < 3 or best_lid >= 58):
                print(f"[RescueShared] Matched L{best_lid:02d} {proj_kind} dev0 cos_sim={best_cos:.5f}", flush=True)
            w_dq = best_cand.to(out_dtype).contiguous()
            layer._rescued_bf16 = True

        del layer._parameters["weight_packed"]
        del layer._parameters["weight_scale"]
        del layer._parameters["weight_shape"]
        layer.register_parameter("weight_dequant", torch.nn.Parameter(w_dq, requires_grad=False))

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w = layer.weight_dequant
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if self.skip_act_fp8 or getattr(layer, "_rescued_bf16", False):
            x_qdq = x_2d.to(w.dtype)
        else:
            act_amax = x_2d.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
            act_scale = act_amax / 448.0
            x_fp8 = (x_2d.float() / act_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            x_qdq = (x_fp8.float() * act_scale).to(w.dtype)
        out = F.linear(x_qdq, w, bias)
        return out.reshape(*orig_shape[:-1], w.shape[0])
