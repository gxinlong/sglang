"""CPU checks for the optional FA3 entrypoint's fallback and public contract."""

import inspect
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.attention import flash_attention as original
from sglang.kernels.ops.attention import flash_attention_v3_opt as opt
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_replacement_accepts_existing_signature():
    ref = inspect.signature(original.flash_attn_with_kvcache).parameters
    actual = inspect.signature(opt.flash_attn_with_kvcache).parameters
    for name, p in ref.items():
        assert name in actual
        assert actual[name].default == p.default
        assert actual[name].kind == p.kind


def test_unsupported_contract_preserves_all_fallback_arguments(monkeypatch):
    fallback = Mock(return_value=object())
    monkeypatch.setattr(original, "flash_attn_with_kvcache", fallback)
    q = torch.empty((1, 2, 3))
    out = torch.empty_like(q)
    metadata = object()
    mask = object()
    actual = opt.flash_attn_with_kvcache(
        q, q, q, causal=True, out=out, ver=4, scheduler_metadata=metadata, mask_mod=mask
    )
    assert actual is fallback.return_value
    args = fallback.call_args.kwargs
    assert args["q"] is q and args["out"] is out
    assert args["scheduler_metadata"] is metadata and args["mask_mod"] is mask
    assert args["ver"] == 4 and args["causal"]
    assert "variant" not in args


def test_prepared_rejects_unsupported_contract_without_loading(monkeypatch):
    load = Mock(side_effect=AssertionError("Must not load or compile"))
    monkeypatch.setattr(opt, "_library", load)
    q = torch.empty((1, 2, 3))
    with pytest.raises(ValueError, match="outside"):
        opt.PreparedFA3(q=q, k_cache=q, v_cache=q)
    load.assert_not_called()


def test_variants_have_distinct_native_caches():
    assert opt.artifact_path("default") != opt.artifact_path("ncu")
    with pytest.raises(ValueError, match="Unknown"):
        opt.artifact_path("invalid")


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
