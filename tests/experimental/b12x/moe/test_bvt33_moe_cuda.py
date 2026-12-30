# SPDX-License-Identifier: Apache-2.0
"""Unit and SM120/SM121 CUDA tests for Pure-CuTeDSL BVT v3.3 PAIR8K MoE runtime."""

from __future__ import annotations

import pathlib

import pytest
import torch

from b12x.moe._shared.p8.bvt33.ops import (
    N32K64_DEFAULT_SBITS_PACKED,
    N32K64_RATE_KSTEP,
    N32K64_RATE_SB_BYTES,
    P8K_RATE_SB_BYTES,
    n32k64_win_bits,
)
from b12x.moe._shared.p8.bvt33.lut import (
    CANONICAL_HYB_INT8_8K_D2_RMS,
    CANONICAL_HYB_INT8_8K_D2_SHA256,
    CODEC_CONTRACT_PAIR_E4M3_V1,
    CODEC_CONTRACT_PAIR_INT8_V1,
    PAIR8K_RESERVED_RATE_IDS,
    build_canonical_hyb_int8_8k_d2_u16,
    build_canonical_pair8k_u16,
    codebook_lut_int8_rms,
    codebook_lut_sha256,
    validate_codebook_lut_u16,
)
from b12x.moe._shared.p8.bvt33.runtime import (
    Bvt33Pair8kNativeTPMoE,
    Bvt33ProgramSpec,
    _bvt33_scratch_layout,
    bvt33_capacity_scratch_nbytes,
    compile_bvt33_programs,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    prepare_trellismx_bvt32_experts,
    trellismx_p8_attachment,
)

BVT33_RATES = (0, 1, 3, 5, 6, 7)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _make_synthetic_bvt33_runtime(
    *,
    experts: int = 10,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 4,
    device: torch.device,
    use_pdl: bool = False,
    activation: str = "silu",
    swiglu_limit: float = 10.0,
    sign_xor_mode: str = "pair_msb",
    lut_tensor: torch.Tensor | None = None,
    rates_list: list[int] | None = None,
    regime1_max_m: int = 1024,
    deterministic_prefill: bool = False,
    dec_w1_pre_expand_x: bool = False,
) -> tuple[Bvt33Pair8kNativeTPMoE, dict[str, str]]:
    """Build a compact mixed-rate BVT v3.3 PAIR8K runtime covering all 5 rates."""
    torch.manual_seed(4321)
    n_k128_w1 = hidden // 128
    n_n16_w1 = (2 * inter) // 16
    n_k128_w2 = inter // 128
    n_n16_w2 = hidden // 16

    rates = (
        list(rates_list)
        if rates_list is not None
        else [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    )
    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for r in rates:
        sb = P8K_RATE_SB_BYTES[r]
        nb1 = n_n16_w1 * n_k128_w1 * sb
        nb2 = n_n16_w2 * n_k128_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1
        c2 += nb2

    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": torch.ones((experts, 2 * inter), dtype=torch.float16) * 0.05,
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16) * 0.05,
    }
    if lut_tensor is not None:
        tensors["codebook_lut_u16"] = lut_tensor
    meta = {
        "schema": "bvt33-pair8k-e4m3-tp2.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": activation,
        "sign_xor_mode": sign_xor_mode,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        activation=activation,
        swiglu_limit=swiglu_limit,
        sign_xor_mode=sign_xor_mode,
        use_pdl=use_pdl,
        dec_w1_pre_expand_x=dec_w1_pre_expand_x,
        regime1_max_m=regime1_max_m,
        deterministic_prefill=deterministic_prefill,
    )
    return rt, meta


def test_bvt33_pure_cutedsl_and_canonical_lut():
    bvt_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/_shared/p8/bvt33"
    )
    assert bvt_dir.is_dir()
    for p in bvt_dir.iterdir():
        assert p.suffix not in (".cu", ".cuh", ".so", ".cpp", ".o")
        if p.suffix == ".py":
            txt = p.read_text()
            assert "import ctypes" not in txt and "from ctypes" not in txt
            assert "load_inline" not in txt

    lut = build_canonical_pair8k_u16()
    assert lut.shape == (4096,)
    assert lut.nbytes == 8192


def test_bvt33_contracts_bounds_alphabet_and_scratch_guards(monkeypatch):
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod

    cpu = torch.device("cpu")

    def _min_tensors(experts: int = 8, hidden: int = 512, inter: int = 256):
        return {
            "w1_codes": torch.zeros((64,), dtype=torch.uint8),
            "w1_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w1_expert_rates": torch.ones((experts,), dtype=torch.uint8),
            "w1_row_scales": torch.ones((experts, 2 * inter), dtype=torch.float16),
            "w2_codes": torch.zeros((64,), dtype=torch.uint8),
            "w2_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w2_expert_rates": torch.ones((experts,), dtype=torch.uint8),
            "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16),
        }

    # Static SMEM / geometry / swiglu_limit validation.
    for kwargs, match in (
        (
            {"experts": 1025, "hidden": 512, "inter": 256, "swiglu_limit": 10.0},
            "experts <= 1024",
        ),
        (
            {"experts": 8, "hidden": 8320, "inter": 256, "swiglu_limit": 10.0},
            "hidden <= 8192",
        ),
        (
            {"experts": 8, "hidden": 576, "inter": 256, "swiglu_limit": 10.0},
            "hidden % 128 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 4224, "swiglu_limit": 10.0},
            "intermediate <= 4096",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 192, "swiglu_limit": 10.0},
            "intermediate % 128 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 256, "swiglu_limit": -1.0},
            r"swiglu_limit >= 0.0",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            Bvt33Pair8kNativeTPMoE(
                _min_tensors(kwargs["experts"], kwargs["hidden"], kwargs["inter"]),
                {"num_experts": str(kwargs["experts"])},
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=4,
                hidden=kwargs["hidden"],
                intermediate=kwargs["inter"],
                swiglu_limit=kwargs["swiglu_limit"],
            )

    # Prepared bundle stamps e4m3 alphabet consistently and passes check_owner.
    rt = Bvt33Pair8kNativeTPMoE(
        _min_tensors(8, 512, 256),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        regime1_max_m=256,
    )
    bundle = prepare_trellismx_bvt32_experts(
        rt, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
    )
    att = trellismx_p8_attachment(bundle)
    assert att is not None and att.runtime is rt
    assert att.contract.alphabet == "e4m3"
    assert bundle._impl.representation.value.trellis_alphabet == "e4m3"

    # _bvt33_scratch_layout respects custom regime1_max_m and rejects OOB scratch_views / force_regime=1.
    offs_small, _ = _bvt33_scratch_layout(8, 512, 256, 4, 512, regime1_max_m=256)
    offs_large, _ = _bvt33_scratch_layout(8, 512, 256, 4, 512, regime1_max_m=512)
    assert offs_small["route_output"][1] == 256 * 4 * 512 * 2
    assert offs_large["route_output"][1] == 512 * 4 * 512 * 2

    dummy_scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, 512), dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="regime1_max_m"):
        rt.scratch_views(512, dummy_scratch)

    with pytest.raises(ValueError, match="regime1_max_m"):
        rt._run_chunk(
            torch.zeros((512, 512), dtype=torch.bfloat16),
            torch.zeros((512, 4), dtype=torch.int32),
            torch.ones((512, 4), dtype=torch.float32),
            None,
            scratch=dummy_scratch,
            prepacked_input=False,
            per_route_out=False,
            force_regime=1,
        )

    with pytest.raises(ValueError, match="does not support per_route_out"):
        rt._run_chunk(
            torch.zeros((512, 512), dtype=torch.bfloat16),
            torch.zeros((512, 4), dtype=torch.int32),
            None,
            None,
            scratch=dummy_scratch,
            prepacked_input=False,
            per_route_out=True,
            force_regime=2,
        )

    # compile_bvt33_programs forwards ordinal and gates need_prefill on spec.regime1_max_m.
    seen: list[tuple[bool, int]] = []
    monkeypatch.setattr(
        bvt33_rt_mod,
        "_compile_bvt33_bundle",
        lambda *args, **kwargs: (
            seen.append((bool(kwargs["need_prefill"]), int(kwargs["ordinal"]))),
            object(),
        )[1],
    )
    spec = Bvt33ProgramSpec(
        experts=10, hidden=512, intermediate=256, topk=4, regime1_max_m=1024
    )
    compile_bvt33_programs(spec, 512, ordinal=2)
    compile_bvt33_programs(spec, 1024, ordinal=2)
    compile_bvt33_programs(spec, 1025, ordinal=3)
    assert seen == [(False, 2), (False, 2), (True, 3)]


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("use_pdl", [False, True])
def test_bvt33_all_regimes_parity_and_scatter_cuda(use_pdl: bool):
    dev = torch.device("cuda:0")
    rt, meta = _make_synthetic_bvt33_runtime(
        device=dev, use_pdl=use_pdl, regime1_max_m=256
    )
    experts = prepare_trellismx_bvt32_experts(rt, meta, top_k=4)
    att = trellismx_p8_attachment(experts)
    assert att is not None and att.contract.alphabet == "e4m3"

    max_m = 384
    progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, max_m),
        dtype=torch.uint8,
        device=dev,
    )

    # Regime 0 (M=4) vs Regime 1 parity + invalid -1 routes + skip_zero_scatter.
    torch.manual_seed(120 + int(use_pdl))
    x4 = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids4 = torch.randint(0, 10, (4, 4), dtype=torch.int32, device=dev)
    ids4[-1, -1] = -1
    w4 = torch.softmax(torch.randn((4, 4), dtype=torch.float32, device=dev), dim=-1)
    w4[-1, -1] = 0.0

    out_r0 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    out_r1 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    rt._run_chunk(
        x4,
        ids4,
        w4,
        out_r0,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=0,
    )
    rt._run_chunk(
        x4,
        ids4,
        w4,
        out_r1,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=1,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_r0).all() and torch.isfinite(out_r1).all()
    cos01 = torch.nn.functional.cosine_similarity(
        out_r0.float().flatten(), out_r1.float().flatten(), dim=0
    ).item()
    assert cos01 > 0.998, f"BVT33 R0 vs R1 mismatch: {cos01}"

    # Regime 1 vs Regime 2 fused FP32 scatter parity at M=256 + skip_zero_scatter on Regime 2 (M=384).
    x256 = torch.randn((256, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids256 = torch.randint(0, 10, (256, 4), dtype=torch.int32, device=dev)
    ids256[-1, -1] = -1
    w256 = torch.softmax(torch.randn((256, 4), dtype=torch.float32, device=dev), dim=-1)
    w256[-1, -1] = 0.0
    out_m256_r1 = torch.empty((256, 512), dtype=torch.bfloat16, device=dev)
    out_m256_r2 = torch.empty((256, 512), dtype=torch.bfloat16, device=dev)
    rt._run_chunk(
        x256,
        ids256,
        w256,
        out_m256_r1,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=1,
    )
    rt._run_chunk(
        x256,
        ids256,
        w256,
        out_m256_r2,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=2,
    )
    torch.cuda.synchronize()
    cos12 = torch.nn.functional.cosine_similarity(
        out_m256_r1.float().flatten(), out_m256_r2.float().flatten(), dim=0
    ).item()
    assert cos12 > 0.999, f"BVT33 R1 vs R2 mismatch: {cos12}"

    # Regime 2 skip_zero_scatter=True at M=384 (> regime1_max_m=256)
    x384 = torch.randn((384, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids384 = torch.randint(0, 10, (384, 4), dtype=torch.int32, device=dev)
    w384 = torch.softmax(torch.randn((384, 4), dtype=torch.float32, device=dev), dim=-1)
    out_r2 = torch.empty((384, 512), dtype=torch.bfloat16, device=dev)
    rt(x384, w384, ids384, out_r2, scratch=scratch)
    base = torch.randn((384, 512), dtype=torch.bfloat16, device=dev) * 0.5
    out_r2_acc = base.clone()
    rt(x384, w384, ids384, out_r2_acc, scratch=scratch, skip_zero_scatter=True)
    torch.cuda.synchronize()
    expected = (base.float() + out_r2.float()).to(torch.bfloat16)
    assert (out_r2_acc.float() - expected.float()).abs().max().item() <= 5e-2


def test_bvt33_lut_validation_reserved_rates_cache_key_and_host_guards():
    import numpy as np
    from torch._subclasses.fake_tensor import FakeTensorMode

    cpu = torch.device("cpu")
    base_lut = build_canonical_pair8k_u16().copy()
    arr_base, n_luts_base, n_ent_base = validate_codebook_lut_u16(base_lut)
    assert arr_base.shape == (1, 4096) and n_luts_base == 1 and n_ent_base == 4096

    # Reject bad shape/dtype and OCP FP8 E4M3 NaN/Inf bytes (0x7F / 0xFF).
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((1000,), dtype=np.uint16))
    bad_lo = base_lut.copy()
    bad_lo[0] = np.uint16(0x007F)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_lo)
    bad_hi = base_lut.copy()
    bad_hi[3] = np.uint16(0xFF00)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_hi)

    def _base_tensors(rate: int = 1, lut_np=None):
        t = {
            "w1_codes": torch.zeros((64,), dtype=torch.uint8),
            "w1_expert_offsets": torch.zeros((8,), dtype=torch.int64),
            "w1_expert_rates": torch.full((8,), rate, dtype=torch.uint8),
            "w1_row_scales": torch.ones((8, 512), dtype=torch.float16),
            "w2_codes": torch.zeros((64,), dtype=torch.uint8),
            "w2_expert_offsets": torch.zeros((8,), dtype=torch.int64),
            "w2_expert_rates": torch.full((8,), rate, dtype=torch.uint8),
            "w2_row_scales": torch.ones((8, 512), dtype=torch.float16),
        }
        if lut_np is not None:
            t["pair8k_lut_u16"] = torch.from_numpy(lut_np.copy())
        return t

    # Fail closed on every reserved and unknown rate_id.
    for bad_rate in (*sorted(PAIR8K_RESERVED_RATE_IDS), 99):
        with pytest.raises(ValueError, match="unsupported PAIR8K rate_id"):
            Bvt33Pair8kNativeTPMoE(
                _base_tensors(rate=bad_rate),
                {"num_experts": "8"},
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=4,
                hidden=512,
                intermediate=256,
            )

    # Distinct LUT or metadata produces distinct TrellisMxP8Contract computation digest.
    alt_lut = base_lut.copy()
    alt_lut[0] = np.uint16(0x0000)
    assert codebook_lut_sha256(alt_lut) != codebook_lut_sha256(base_lut)
    rt_a = Bvt33Pair8kNativeTPMoE(
        _base_tensors(1, base_lut),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        swiglu_limit=0.0,
    )
    rt_b = Bvt33Pair8kNativeTPMoE(
        _base_tensors(1, alt_lut),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        swiglu_limit=0.0,
    )
    att_a = trellismx_p8_attachment(
        prepare_trellismx_bvt32_experts(
            rt_a, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
        )
    )
    att_b = trellismx_p8_attachment(
        prepare_trellismx_bvt32_experts(
            rt_b, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
        )
    )
    assert att_a is not None and att_b is not None
    assert att_a.contract.computation() != att_b.contract.computation()
    assert att_a.contract.swiglu_limit == 0.0
    assert att_a.contract.w2_output_h512_fused is False

    # Host guards: M == 0 early return, invalid reserve_sms, FakeTensorMode M == 0.
    dummy_scratch = torch.empty((1024,), dtype=torch.uint8)
    out0 = rt_a(
        torch.empty((0, 512), dtype=torch.bfloat16),
        torch.empty((0, 4), dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.int32),
        scratch=dummy_scratch,
    )
    assert out0.shape == (0, 512)
    with pytest.raises(ValueError, match="reserve_sms"):
        rt_a(
            torch.empty((0, 512), dtype=torch.bfloat16),
            torch.empty((0, 4), dtype=torch.float32),
            torch.empty((0, 4), dtype=torch.int32),
            scratch=dummy_scratch,
            reserve_sms=-1,
        )
    with FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.empty((0, 512), dtype=torch.bfloat16)
        fw = torch.empty((0, 4), dtype=torch.float32)
        fi = torch.empty((0, 4), dtype=torch.int32)
        fout = rt_a(fx, fw, fi, scratch=dummy_scratch)
        assert fout.shape == (0, 512)
        # M > 0 guard path must not dereference FakeTensor data_ptr() on x/out/scratch/routing.
        fx_nz = torch.empty((4, 512), dtype=torch.bfloat16)
        fw_nz = torch.empty((4, 4), dtype=torch.float32)
        fi_nz = torch.empty((4, 4), dtype=torch.int32)
        fout_nz = torch.empty((4, 512), dtype=torch.bfloat16)
        fscratch_nz = torch.empty((4096,), dtype=torch.uint8)
        rt_a._validate_real_storage_guards(fx_nz, fi_nz, fw_nz, fout_nz, fscratch_nz)

    # Real-storage scratch overlap guards cover x, topk_ids, topk_weights, and output.
    arena = torch.zeros((4096,), dtype=torch.uint8)
    x_ok = torch.zeros((2, 512), dtype=torch.bfloat16)
    ids_ok = torch.zeros((2, 4), dtype=torch.int32)
    wts_ok = torch.zeros((2, 4), dtype=torch.float32)
    out_ok = torch.zeros((2, 512), dtype=torch.bfloat16)
    x_alias = arena[: 2 * 512 * 2].view(torch.bfloat16).view(2, 512)
    with pytest.raises(ValueError, match="input x.*alias scratch"):
        rt_a._validate_real_storage_guards(x_alias, ids_ok, wts_ok, out_ok, arena)
    ids_alias = arena[: 2 * 4 * 4].view(torch.int32).view(2, 4)
    with pytest.raises(ValueError, match="topk_ids.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_alias, wts_ok, out_ok, arena)
    wts_alias = arena[: 2 * 4 * 4].view(torch.float32).view(2, 4)
    with pytest.raises(ValueError, match="topk_weights.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_ok, wts_alias, out_ok, arena)
    out_alias = arena[: 2 * 512 * 2].view(torch.bfloat16).view(2, 512)
    with pytest.raises(ValueError, match="output.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_ok, wts_ok, out_alias, arena)


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_sm_portability_40sms_reserve_sms_and_glm54_unclamped_cuda(monkeypatch):
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt
    from b12x._lib.utils.device import get_active_sm_count, limit_active_sm_count

    dev = torch.device("cuda:0")
    # 1. SM-portability (full SMs vs limit_active_sm_count(40)) + reserve_sms=16 with ONE compiled bundle.
    rt, _meta = _make_synthetic_bvt33_runtime(
        device=dev, use_pdl=True, regime1_max_m=256
    )
    max_m = 384
    progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    compile_calls = 0
    orig_compile = bvt33_rt.b12x_compile

    def _counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(bvt33_rt, "b12x_compile", _counting_compile)
    scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, max_m),
        dtype=torch.uint8,
        device=dev,
    )
    torch.manual_seed(777)
    for m_tok, force_reg in ((4, 0), (64, 1), (320, 2)):
        x = torch.randn((m_tok, 512), dtype=torch.bfloat16, device=dev) * 0.25
        ids = torch.randint(0, 10, (m_tok, 4), dtype=torch.int32, device=dev)
        wts = torch.softmax(
            torch.randn((m_tok, 4), dtype=torch.float32, device=dev), dim=-1
        )
        out_full = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        out_resv = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        out_sm40 = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        rt(x, wts, ids, out_full, scratch=scratch, force_regime=force_reg)
        rt(
            x,
            wts,
            ids,
            out_resv,
            scratch=scratch,
            reserve_sms=16,
            force_regime=force_reg,
        )
        with limit_active_sm_count(40, device=dev):
            rt(x, wts, ids, out_sm40, scratch=scratch, force_regime=force_reg)
        torch.cuda.synchronize()
        assert torch.isfinite(out_resv).all() and torch.isfinite(out_sm40).all()
        cos_resv = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), out_resv.float().flatten(), dim=0
        ).item()
        cos_sm40 = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), out_sm40.float().flatten(), dim=0
        ).item()
        assert cos_resv > 0.9999, f"reserve_sms=16 mismatch reg={force_reg}: {cos_resv}"
        assert cos_sm40 > 0.9999, f"sm=40 mismatch reg={force_reg}: {cos_sm40}"
    # Zero recompilations across reserve_sms and limit_active_sm_count(40).
    assert compile_calls == 0
    assert compile_bvt33_programs(rt.program_spec, max_m, 0) is progs
    # reserve_sms >= active_sms raises ValueError (matches effective_cooperative_sms).
    active_sms = get_active_sm_count(dev)
    x_sm = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids_sm = torch.randint(0, 10, (4, 4), dtype=torch.int32, device=dev)
    wts_sm = torch.softmax(torch.randn((4, 4), dtype=torch.float32, device=dev), dim=-1)
    with pytest.raises(ValueError, match="reserve_sms"):
        rt(x_sm, wts_sm, ids_sm, scratch=scratch, reserve_sms=active_sms)
    # Stage-2 persistent decode entry forwards reserve_sms cleanly.
    route_buf, is_fp16 = rt.run_routed_fc1_fc2(
        wts_sm, ids_sm, scratch=scratch, reserve_sms=16, prepacked_input=True
    )
    torch.cuda.synchronize()
    assert is_fp16 is True and route_buf.shape == (4, 4, 512)

    # 2. GLM-5.4 shape (H=6144, I=640, swiglu_limit=0.0 unclamped) across Regimes 0/1/2.
    rt_glm, meta_glm = _make_synthetic_bvt33_runtime(
        experts=8,
        hidden=6144,
        inter=640,
        topk=4,
        device=dev,
        use_pdl=True,
        swiglu_limit=0.0,
        regime1_max_m=128,
    )
    bundle_glm = prepare_trellismx_bvt32_experts(rt_glm, meta_glm, top_k=4)
    assert bundle_glm.plan.activation.swiglu_limit == 0.0
    progs_glm = compile_bvt33_programs(rt_glm.program_spec, 192, 0)
    rt_glm.install_compiled_programs(progs_glm, 192, None)
    scratch_glm = torch.empty(
        bvt33_capacity_scratch_nbytes(rt_glm.program_spec, 192),
        dtype=torch.uint8,
        device=dev,
    )
    x_glm = torch.randn((16, 6144), dtype=torch.bfloat16, device=dev) * 1.5
    ids_glm = torch.randint(0, 8, (16, 4), dtype=torch.int32, device=dev)
    wts_glm = torch.softmax(
        torch.randn((16, 4), dtype=torch.float32, device=dev), dim=-1
    )
    g0 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    g1 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    g2 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    rt_glm(x_glm, wts_glm, ids_glm, g0, scratch=scratch_glm, force_regime=0)
    rt_glm(x_glm, wts_glm, ids_glm, g1, scratch=scratch_glm, force_regime=1)
    rt_glm(x_glm, wts_glm, ids_glm, g2, scratch=scratch_glm, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(g0).all()
        and torch.isfinite(g1).all()
        and torch.isfinite(g2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            g0.float().flatten(), g1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            g1.float().flatten(), g2.float().flatten(), dim=0
        ).item()
        > 0.998
    )


def test_bvt33_general_codebook_contracts_cpu():
    """Verify bvt_pair_e4m3_v1 CPU contracts: R150, variable & per-rate LUTs, activation, cache keys."""
    import numpy as np

    # 1. Variable power-of-2 lut_entries (16..16384) and per-rate 2D [num_luts, lut_entries] validation.
    base_lut = build_canonical_pair8k_u16()
    arr2d, n_luts, n_ent = validate_codebook_lut_u16(
        base_lut, active_rate_ids=(0, 1, 3, 5, 6, 7)
    )
    assert arr2d.shape == (1, 4096) and n_luts == 1 and n_ent == 4096

    lut_256 = np.ascontiguousarray(base_lut[:256])
    a256, nl, ne = validate_codebook_lut_u16(lut_256, active_rate_ids=(0, 1, 7))
    assert a256.shape == (1, 256) and nl == 1 and ne == 256

    lut_16k = np.ascontiguousarray(np.tile(base_lut, 4))
    a16k, nl, ne = validate_codebook_lut_u16(lut_16k, active_rate_ids=(0, 7))
    assert a16k.shape == (1, 16384) and nl == 1 and ne == 16384

    per_rate = np.zeros((8, 4096), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate[rid] = np.roll(base_lut, rid * 17)
    apr, nl, ne = validate_codebook_lut_u16(
        per_rate, active_rate_ids=(0, 1, 3, 5, 6, 7)
    )
    assert apr.shape == (8, 4096) and nl == 8 and ne == 4096

    # Fail-closed checks: non-power-of-2, out-of-range, short num_luts, NaN byte on active row
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((300,), dtype=np.uint16))
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((32768,), dtype=np.uint16))
    with pytest.raises(ValueError, match="num_luts"):
        validate_codebook_lut_u16(per_rate[:6], active_rate_ids=(0, 7))
    bad_row = per_rate.copy()
    bad_row[7, 42] = np.uint16(0x007F)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_row, active_rate_ids=(0, 7))

    # 2. Cache-key identity distinguishes lut_entries, num_luts, sign_xor_mode, activation, clamp_scale, lut_sha256.
    cpu = torch.device("cpu")
    rt1, meta1 = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=cpu,
        activation="silu",
        swiglu_limit=10.0,
        lut_tensor=torch.from_numpy(lut_256.copy()),
        sign_xor_mode="none",
    )
    rt2, meta2 = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=cpu,
        activation="gated_relu2",
        swiglu_limit=16.0,
        lut_tensor=torch.from_numpy(per_rate.copy()),
        sign_xor_mode="pair_msb",
    )
    b1 = prepare_trellismx_bvt32_experts(rt1, meta1, top_k=2)
    b2 = prepare_trellismx_bvt32_experts(rt2, meta2, top_k=2)
    c1 = trellismx_p8_attachment(b1).contract.computation()
    c2 = trellismx_p8_attachment(b2).contract.computation()
    assert c1["codec_contract"] == CODEC_CONTRACT_PAIR_E4M3_V1
    assert (
        c1["lut_entries"] == 256
        and c1["num_luts"] == 1
        and c1["sign_xor_mode"] == "none"
    )
    assert (
        c2["lut_entries"] == 4096
        and c2["num_luts"] == 8
        and c2["sign_xor_mode"] == "pair_msb"
    )
    assert c2["activation"] == "gated_relu2" and c2["swiglu_limit"] == 16.0
    assert c1["lut_sha256"] != c2["lut_sha256"]

    # Shared b12x activation contract: gated_relu2 is gated (2*I), relu2 stays ungated (1*I) & rejected by Bvt33.
    from b12x.moe._shared.kernels.activations import (
        GATED_RELU2,
        is_gated_moe_activation,
        moe_activation_w1_rows,
    )

    assert is_gated_moe_activation(GATED_RELU2) is True
    assert moe_activation_w1_rows(GATED_RELU2, 128) == 256
    assert is_gated_moe_activation("relu2") is False
    with pytest.raises(ValueError, match="gated_relu2"):
        _make_synthetic_bvt33_runtime(
            experts=6, hidden=512, inter=256, topk=2, device=cpu, activation="relu2"
        )

    # Distinct active rate subsets produce distinct rate_set and contract digests.
    rt_r0, meta_r0 = _make_synthetic_bvt33_runtime(
        experts=4, hidden=512, inter=128, topk=2, device=cpu, rates_list=[0, 0, 1, 1]
    )
    rt_r7, meta_r7 = _make_synthetic_bvt33_runtime(
        experts=4, hidden=512, inter=128, topk=2, device=cpu, rates_list=[5, 5, 7, 7]
    )
    assert rt_r0.rate_set == ("r150", "r200")
    assert rt_r7.rate_set == ("r300", "r400")
    assert (
        trellismx_p8_attachment(
            prepare_trellismx_bvt32_experts(rt_r0, meta_r0, top_k=2)
        ).contract.computation()
        != trellismx_p8_attachment(
            prepare_trellismx_bvt32_experts(rt_r7, meta_r7, top_k=2)
        ).contract.computation()
    )

    # Inactive reserved 2D LUT row (row 2) with 0x7F/0xFF is allowed when inactive; active row is rejected.
    per_rate_unused_nan = per_rate.copy()
    per_rate_unused_nan[2, 0] = np.uint16(0x007F)
    rt_unused, _ = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=128,
        topk=2,
        device=cpu,
        lut_tensor=torch.from_numpy(per_rate_unused_nan),
        rates_list=[0, 1, 3, 5, 6, 7],
    )
    assert len(rt_unused.codebook_lut_sha256) == 64

    # Fail-closed metadata & config guards: w2_output_h512_fused, regime0_max_r > 128, activation conflict, bad metadata['lut'].
    base_t = {
        "w1_codes": rt_r0.w1_codes,
        "w1_expert_offsets": rt_r0.w1_expert_offsets,
        "w1_expert_rates": rt_r0.w1_expert_rates,
        "w1_row_scales": rt_r0.w1_row_scales,
        "w2_codes": rt_r0.w2_codes,
        "w2_expert_offsets": rt_r0.w2_expert_offsets,
        "w2_expert_rates": rt_r0.w2_expert_rates,
        "w2_row_scales": rt_r0.w2_row_scales,
    }
    with pytest.raises(ValueError, match="w2_output_h512_fused"):
        Bvt33Pair8kNativeTPMoE(
            base_t,
            {**meta_r0, "w2_output_h512_fused": "1"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
        )
    with pytest.raises(ValueError, match="regime0_max_r"):
        Bvt33Pair8kNativeTPMoE(
            base_t,
            meta_r0,
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
            regime0_max_r=129,
        )
    with pytest.raises(ValueError, match="activation conflict"):
        Bvt33Pair8kNativeTPMoE(
            base_t,
            {**meta_r0, "activation": "silu"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
            activation="gated_relu2",
        )
    with pytest.raises(ValueError, match=r"metadata\['lut'\]"):
        Bvt33Pair8kNativeTPMoE(
            base_t,
            {**meta_r0, "lut": "[1, 2, 3]"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
        )

    # 3. plan_execution + _TrellisMxP8State.bind() propagate non-10.0 swiglu_limit and activation end-to-end.
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8LaunchConfig,
        _P8Scratch,
        _TrellisMxP8State,
        _scratch_specs,
    )

    for act_name, lim_val in (("silu", 0.0), ("gated_relu2", 16.0)):
        rt_p, meta_p = _make_synthetic_bvt33_runtime(
            experts=6,
            hidden=512,
            inter=256,
            topk=2,
            device=cpu,
            activation=act_name,
            swiglu_limit=lim_val,
        )
        bundle_p = prepare_trellismx_bvt32_experts(rt_p, meta_p, top_k=2)
        plan_p = fused_moe.plan_execution(
            experts=bundle_p,
            capacity=fused_moe.ExecutionCapacity(max_tokens=4, top_k=2),
        )
        assert plan_p.query.activation == act_name
        assert plan_p.query.swiglu_limit == lim_val
        specs_p = _scratch_specs(cpu, rt_p.program_spec, 4, None)
        state_p = _TrellisMxP8State(
            experts=bundle_p,
            max_tokens=4,
            config=P8LaunchConfig.serving(),
            scratch=_P8Scratch(specs_p),
        )
        arena_p = torch.zeros(specs_p[0].nbytes, dtype=torch.uint8)
        binding_p = state_p.bind(
            a=torch.zeros((4, 512), dtype=torch.bfloat16),
            topk_ids=torch.zeros((4, 2), dtype=torch.int32),
            topk_weights=torch.full((4, 2), 0.5, dtype=torch.float32),
            scratch=(arena_p,),
        )
        assert binding_p.swiglu_limit == lim_val


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_coalition_spec_r150_per_rate_lut_variable_size_gated_relu2_cuda():
    """SM120/SM121 cross-regime verification for R150, per-rate LUTs, lut_entries in {256, 16384}, sign_xor=none, gated_relu2+cap16, hidden%512!=0, and 0x7F scratch poisoning."""
    import numpy as np

    dev = torch.device("cuda:0")
    base_lut = build_canonical_pair8k_u16()

    # Case A: Per-rate [8, 4096] LUT + ALL 6 rates {0=R150, 1, 3, 5, 6, 7} + relu2 + clamp_scale=16.0 + 0x7F scratch poisoning.
    per_rate = np.zeros((8, 4096), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate[rid] = np.roll(base_lut, rid * 31)
    rt_pr, _ = _make_synthetic_bvt33_runtime(
        experts=12,
        hidden=512,
        inter=256,
        topk=4,
        device=dev,
        activation="gated_relu2",
        swiglu_limit=16.0,
        sign_xor_mode="pair_msb",
        lut_tensor=torch.from_numpy(per_rate.copy()),
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_pr = compile_bvt33_programs(rt_pr.program_spec, 192, 0)
    rt_pr.install_compiled_programs(progs_pr, 192, None)
    scratch_pr = torch.full(
        (bvt33_capacity_scratch_nbytes(rt_pr.program_spec, 192),),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )
    torch.manual_seed(2026)
    x = torch.randn((16, 512), dtype=torch.bfloat16, device=dev) * 0.5
    ids = torch.randint(0, 12, (16, 4), dtype=torch.int32, device=dev)
    wts = torch.softmax(torch.randn((16, 4), dtype=torch.float32, device=dev), dim=-1)
    y0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    y1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    y2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_pr(x, wts, ids, y0, scratch=scratch_pr, force_regime=0)
    scratch_pr.fill_(0x7F)
    rt_pr(x, wts, ids, y1, scratch=scratch_pr, force_regime=1)
    scratch_pr.fill_(0x7F)
    rt_pr(x, wts, ids, y2, scratch=scratch_pr, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(y0).all()
        and torch.isfinite(y1).all()
        and torch.isfinite(y2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            y0.float().flatten(), y1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            y1.float().flatten(), y2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case B: Pure R150 (rate_id=0, B=12, 384 B/SB) + 256-entry LUT + sign_xor_mode="none"
    lut_256 = np.ascontiguousarray(base_lut[:256])
    rt_r150, _ = _make_synthetic_bvt33_runtime(
        experts=8,
        hidden=512,
        inter=256,
        topk=4,
        device=dev,
        activation="silu",
        swiglu_limit=0.0,
        sign_xor_mode="none",
        lut_tensor=torch.from_numpy(lut_256.copy()),
        rates_list=[0] * 8,
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_r150 = compile_bvt33_programs(rt_r150.program_spec, 192, 0)
    rt_r150.install_compiled_programs(progs_r150, 192, None)
    scratch_r150 = torch.full(
        (bvt33_capacity_scratch_nbytes(rt_r150.program_spec, 192),),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )
    ids8 = torch.randint(0, 8, (16, 4), dtype=torch.int32, device=dev)
    r0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    r1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    r2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_r150(x, wts, ids8, r0, scratch=scratch_r150, force_regime=0)
    rt_r150(x, wts, ids8, r1, scratch=scratch_r150, force_regime=1)
    rt_r150(x, wts, ids8, r2, scratch=scratch_r150, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(r0).all()
        and torch.isfinite(r1).all()
        and torch.isfinite(r2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            r0.float().flatten(), r1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            r1.float().flatten(), r2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case C: 16384-entry (32 KiB) LUT + sign_xor_mode="none" (exact direct 14-bit LUT lookup across R300/R350/R400)
    lut_16k = np.ascontiguousarray(
        np.concatenate([np.roll(base_lut, k * 13) for k in range(4)])
    )
    rt_16k, _ = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=dev,
        activation="silu",
        swiglu_limit=10.0,
        sign_xor_mode="none",
        lut_tensor=torch.from_numpy(lut_16k.copy()),
        rates_list=[0, 1, 3, 5, 6, 7],
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_16k = compile_bvt33_programs(rt_16k.program_spec, 192, 0)
    rt_16k.install_compiled_programs(progs_16k, 192, None)
    scratch_16k = torch.empty(
        bvt33_capacity_scratch_nbytes(rt_16k.program_spec, 192),
        dtype=torch.uint8,
        device=dev,
    )
    ids6 = torch.randint(0, 6, (16, 2), dtype=torch.int32, device=dev)
    wts2 = torch.softmax(torch.randn((16, 2), dtype=torch.float32, device=dev), dim=-1)
    q0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    q1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    q2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_16k(x, wts2, ids6, q0, scratch=scratch_16k, force_regime=0)
    rt_16k(x, wts2, ids6, q1, scratch=scratch_16k, force_regime=1)
    rt_16k(x, wts2, ids6, q2, scratch=scratch_16k, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(q0).all()
        and torch.isfinite(q1).all()
        and torch.isfinite(q2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            q0.float().flatten(), q1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            q1.float().flatten(), q2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case D: hidden % 512 != 0 (hidden=640) across BOTH dec_w1_pre_expand_x=False (DecW1N8 R=8 & DecW1N16 R=24)
    # and dec_w1_pre_expand_x=True (DecW1N16 R=24), verifying 16B LUT SMEM alignment and zero tail truncation.
    for pre_expand in (False, True):
        rt_h640, _ = _make_synthetic_bvt33_runtime(
            experts=6,
            hidden=640,
            inter=256,
            topk=4,
            device=dev,
            activation="silu",
            swiglu_limit=0.0,
            dec_w1_pre_expand_x=pre_expand,
            use_pdl=True,
            regime1_max_m=128,
        )
        progs_h640 = compile_bvt33_programs(rt_h640.program_spec, 64, 0)
        rt_h640.install_compiled_programs(progs_h640, 64, None)
        scratch_h640 = torch.empty(
            bvt33_capacity_scratch_nbytes(rt_h640.program_spec, 64),
            dtype=torch.uint8,
            device=dev,
        )
        # M=2 (R=8 <= 16 -> DecW1N8) and M=6 (R=24 > 16 -> DecW1N16)
        for m_h640 in (2, 6):
            x640 = torch.randn((m_h640, 640), dtype=torch.bfloat16, device=dev) * 0.5
            ids640 = torch.randint(0, 6, (m_h640, 4), dtype=torch.int32, device=dev)
            wts640 = torch.softmax(
                torch.randn((m_h640, 4), dtype=torch.float32, device=dev), dim=-1
            )
            h0 = torch.empty((m_h640, 640), dtype=torch.bfloat16, device=dev)
            h1 = torch.empty((m_h640, 640), dtype=torch.bfloat16, device=dev)
            rt_h640(x640, wts640, ids640, h0, scratch=scratch_h640, force_regime=0)
            rt_h640(x640, wts640, ids640, h1, scratch=scratch_h640, force_regime=1)
            torch.cuda.synchronize()
            assert torch.isfinite(h0).all() and torch.isfinite(h1).all()
            assert (
                torch.nn.functional.cosine_similarity(
                    h0.float().flatten(), h1.float().flatten(), dim=0
                ).item()
                > 0.998
            )


def _e4m3_byte_to_f32_table():
    import numpy as np

    tbl = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0xF and man == 0x7:
            tbl[b] = np.nan
        elif exp == 0:
            tbl[b] = s * (man / 8.0) * (2.0**-6)
        else:
            tbl[b] = s * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return tbl


def _h128_matrix_f32():
    import math
    import numpy as np

    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(128.0)


def _decode_bvt33_expert_matrix_py(
    codes_u8,
    offset: int,
    rate: int,
    row_scales_f16,
    lut_2d_u16,
    *,
    rows: int,
    cols: int,
    sign_xor_mode: str,
):
    """Independent pure-Python/NumPy golden decoder for a BVT33 PAIR8K expert weight matrix."""
    import numpy as np
    from b12x.moe._shared.p8.bvt33.ops import (
        P8K_RATE_KSTEP,
        P8K_RATE_LBITS,
        P8K_RATE_SB_BYTES,
    )

    e4m3_tbl = _e4m3_byte_to_f32_table()
    sb_bytes = P8K_RATE_SB_BYTES[rate]
    k_step = P8K_RATE_KSTEP[rate]
    l_bits = P8K_RATE_LBITS[rate]
    num_luts, lut_entries = lut_2d_u16.shape
    lut_row = lut_2d_u16[0 if num_luts == 1 else rate]
    lut_bits = int(lut_entries).bit_length() - 1
    eff_bits = min(l_bits, lut_bits)
    idx_mask = (1 << eff_bits) - 1
    do_sign = sign_xor_mode == "pair_msb" and l_bits > lut_bits
    n_sign = 2 if (l_bits - lut_bits) >= 2 else 1

    def _u32(buf, pos):
        return int(np.frombuffer(buf[pos : pos + 4], dtype=np.uint32)[0])

    def _u16(buf, pos):
        return int(np.frombuffer(buf[pos : pos + 2], dtype=np.uint16)[0])

    def _shf_r(lo, hi, s):
        return ((lo >> s) | ((hi << (32 - s)) & 0xFFFFFFFF)) & 0xFFFFFFFF

    def _xor_sign(p, w):
        if not do_sign:
            return p
        b0 = lut_bits
        s0 = ((w >> (b0 - 7)) if b0 >= 7 else (w << (7 - b0))) & 0x80
        if n_sign == 1:
            return p ^ (s0 | (s0 << 8))
        b1 = b0 + 1
        s1 = ((w << (15 - b1)) if b1 <= 15 else (w >> (b1 - 15))) & 0x8000
        return p ^ s0 ^ s1

    n_n16 = rows // 16
    n_k128 = cols // 128
    out = np.zeros((rows, cols), dtype=np.float32)
    raw_bytes = codes_u8.detach().cpu().numpy().tobytes()
    scales = row_scales_f16.detach().cpu().numpy().astype(np.float32)

    for n16 in range(n_n16):
        for k128 in range(n_k128):
            sbp = offset + (n16 * n_k128 + k128) * sb_bytes
            for half in (0, 1):
                for lane in range(32):
                    r_in_8 = lane >> 2
                    t_in_4 = lane & 3
                    row_idx = n16 * 16 + half * 8 + r_in_8
                    # Load raw half words matching bvt33_load_raw_half_const
                    if rate == 0:
                        a0 = _u32(raw_bytes, sbp + lane * 8 + half * 4)
                        a1 = _u16(raw_bytes, sbp + 256 + lane * 4 + half * 2)
                        a2 = a3 = 0
                    elif rate == 1:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = a3 = 0
                    elif rate == 3:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u16(raw_bytes, sbp + 512 + lane * 4 + half * 2)
                        a3 = 0
                    elif rate == 5:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 8 + half * 4)
                        a3 = 0
                    elif rate == 6:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 8 + half * 4)
                        a3 = _u16(raw_bytes, sbp + 768 + lane * 4 + half * 2)
                    else:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 16 + half * 8)
                        a3 = _u32(raw_bytes, sbp + 512 + lane * 16 + half * 8 + 4)

                    for ks in range(4):
                        if rate == 0:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 12)
                            elif ks == 2:
                                w_lo = _shf_r(a0, a1, 24)
                            else:
                                w_lo = ((a1 >> 4) & 0xFFF) | ((a0 << 12) & 0xFFFFFFFF)
                            w_s3 = w_lo >> 9
                        elif rate == 1:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 16)
                            elif ks == 2:
                                w_lo = a1
                            else:
                                w_lo = _shf_r(a1, a0, 16)
                            w_s3 = w_lo >> 12
                        elif rate == 3:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 20)
                            elif ks == 2:
                                w_lo = _shf_r(a1, a2, 8)
                            else:
                                w_lo = (
                                    (a1 >> 28)
                                    | ((a2 << 4) & 0xFFFFFFFF)
                                    | ((a0 << 20) & 0xFFFFFFFF)
                                )
                            w_s3 = w_lo >> 15
                        elif rate == 5:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 24)
                            elif ks == 2:
                                w_lo = _shf_r(a1, a2, 16)
                            else:
                                w_lo = _shf_r(a2, a0, 8)
                            w_s3 = w_lo >> 18
                        elif rate == 6:
                            if ks == 0:
                                w_lo, w_s3 = a0, _shf_r(a0, a1, 21)
                            elif ks == 1:
                                w_lo, w_s3 = _shf_r(a0, a1, 28), _shf_r(a1, a2, 17)
                            elif ks == 2:
                                w_lo, w_s3 = _shf_r(a1, a2, 24), a2 >> 13
                            else:
                                w_lo = (a2 >> 20) | ((a3 << 12) & 0xFFFFFFFF)
                                w_s3 = ((a3 >> 9) & 0x7F) | ((a0 & 0x7F) << 7)
                        else:
                            if ks == 0:
                                w_lo, w_s3 = a0, _shf_r(a0, a1, 24)
                            elif ks == 1:
                                w_lo, w_s3 = a1, _shf_r(a1, a2, 24)
                            elif ks == 2:
                                w_lo, w_s3 = a2, _shf_r(a2, a3, 24)
                            else:
                                w_lo, w_s3 = a3, _shf_r(a3, a0, 24)

                        ws = (w_lo, w_lo >> k_step, w_lo >> (2 * k_step), w_s3)
                        pairs = [_xor_sign(int(lut_row[w & idx_mask]), w) for w in ws]
                        k32 = k128 * 4 + ks
                        xb_lo = k32 * 32 + t_in_4 * 4
                        xb_hi = xb_lo + 16
                        out[row_idx, xb_lo + 0] = e4m3_tbl[pairs[0] & 0xFF]
                        out[row_idx, xb_lo + 1] = e4m3_tbl[(pairs[0] >> 8) & 0xFF]
                        out[row_idx, xb_lo + 2] = e4m3_tbl[pairs[1] & 0xFF]
                        out[row_idx, xb_lo + 3] = e4m3_tbl[(pairs[1] >> 8) & 0xFF]
                        out[row_idx, xb_hi + 0] = e4m3_tbl[pairs[2] & 0xFF]
                        out[row_idx, xb_hi + 1] = e4m3_tbl[(pairs[2] >> 8) & 0xFF]
                        out[row_idx, xb_hi + 2] = e4m3_tbl[pairs[3] & 0xFF]
                        out[row_idx, xb_hi + 3] = e4m3_tbl[(pairs[3] >> 8) & 0xFF]

    return out * scales[:, None]


def _k32_perm_128(arr):
    import numpy as np

    v = arr.reshape(*arr.shape[:-1], 32, 4)
    out = np.empty_like(v)
    for lane in range(32):
        block = lane >> 3
        word = lane & 7
        src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1))
        src_hi = src_lo | 2
        if (word & 2) == 0:
            out[..., lane, 0] = v[..., src_lo, 0]
            out[..., lane, 1] = v[..., src_lo, 1]
            out[..., lane, 2] = v[..., src_hi, 0]
            out[..., lane, 3] = v[..., src_hi, 1]
        else:
            out[..., lane, 0] = v[..., src_lo, 2]
            out[..., lane, 1] = v[..., src_lo, 3]
            out[..., lane, 2] = v[..., src_hi, 2]
            out[..., lane, 3] = v[..., src_hi, 3]
    return out.reshape(arr.shape)


def _golden_bvt33_forward_py(
    rt: Bvt33Pair8kNativeTPMoE, x_bf16, topk_weights, topk_ids
):
    """Independent Python/NumPy golden forward reference for Bvt33Pair8kNativeTPMoE."""
    import numpy as np

    h128 = _h128_matrix_f32()
    x = x_bf16.detach().cpu().float().numpy()
    if rt.apply_h128_in:
        x = (x.reshape(x.shape[0], -1, 128) @ h128).reshape(x.shape)
    x = _k32_perm_128(x.reshape(x.shape[0], -1, 128)).reshape(x.shape)

    lut_2d = (
        rt.pair8k_lut_u8.detach()
        .cpu()
        .numpy()
        .view(np.uint16)
        .reshape(rt.num_luts, rt.lut_entries)
    )
    w1_rates = rt.w1_expert_rates.detach().cpu().numpy()
    w2_rates = rt.w2_expert_rates.detach().cpu().numpy()
    w1_offs = rt.w1_expert_offsets.detach().cpu().numpy()
    w2_offs = rt.w2_expert_offsets.detach().cpu().numpy()

    ids = topk_ids.detach().cpu().numpy()
    wts = topk_weights.detach().cpu().float().numpy()
    active_e = sorted({int(e) for e in ids.ravel() if 0 <= int(e) < rt.experts})
    w1_mats = {
        e: _decode_bvt33_expert_matrix_py(
            rt.w1_codes,
            int(w1_offs[e]),
            int(w1_rates[e]),
            rt.w1_row_scales[e],
            lut_2d,
            rows=2 * rt.intermediate,
            cols=rt.hidden,
            sign_xor_mode=rt.sign_xor_mode,
        )
        for e in active_e
    }
    w2_mats = {
        e: _decode_bvt33_expert_matrix_py(
            rt.w2_codes,
            int(w2_offs[e]),
            int(w2_rates[e]),
            rt.w2_row_scales[e],
            lut_2d,
            rows=rt.hidden,
            cols=rt.intermediate,
            sign_xor_mode=rt.sign_xor_mode,
        )
        for e in active_e
    }

    M = x.shape[0]
    out = np.zeros((M, rt.hidden), dtype=np.float32)
    lim = float(rt.clamp_scale)
    for m in range(M):
        for k in range(rt.topk):
            e = int(ids[m, k])
            if e < 0 or e >= rt.experts:
                continue
            gu = w1_mats[e] @ x[m]
            g = gu[: rt.intermediate]
            u = gu[rt.intermediate :]
            if lim > 0.0:
                gc = np.minimum(g, lim)
                uc = np.clip(u, -lim, lim)
            else:
                gc = g
                uc = u
            if rt.activation == "silu":
                act = (gc / (1.0 + np.exp(-gc))) * uc
            else:
                r = np.maximum(gc, 0.0)
                act = (r * r) * uc
            if rt.apply_h128_mid:
                act = (act.reshape(-1, 128) @ h128).reshape(-1)
            act = _k32_perm_128(act.reshape(-1, 128)).reshape(-1)
            y = w2_mats[e] @ act
            out[m] += float(wts[m, k]) * y
    return torch.from_numpy(out)


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_golden_python_reference_cuda():
    """Verify all 3 GPU regimes against an independent Python/NumPy golden decoder across rates, LUT sizes, sign_xor modes, and activations."""
    import numpy as np

    dev = torch.device("cuda:0")
    base_lut = build_canonical_pair8k_u16()

    # Covers 1-bit pair_msb sign-XOR across lut_entries in {1024 (R150), 2048 (R200), 4096 (R250), 8192 (R300/350/400)},
    # 2-bit pair_msb sign-XOR, sign_xor_mode="none" (lut_entries=256), per-rate 2D LUT, silu (cap0 & cap10), and gated_relu2 (cap16).
    per_rate_1k = np.zeros((8, 1024), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate_1k[rid] = np.roll(base_lut, rid * 53)[:1024]

    cases = [
        (
            "all6_lut4096_silu0",
            base_lut.copy(),
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            0.0,
        ),
        (
            "r150_lut1024_1bit_xor",
            base_lut[:1024].copy(),
            [0, 0, 1, 3, 5, 7],
            "pair_msb",
            "silu",
            10.0,
        ),
        (
            "r200_lut2048_1bit_xor",
            base_lut[:2048].copy(),
            [1, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            0.0,
        ),
        (
            "r300_lut8192_1bit_xor",
            np.tile(base_lut, 2).copy(),
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            10.0,
        ),
        (
            "per_rate_1k_gated_relu2",
            per_rate_1k,
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "gated_relu2",
            16.0,
        ),
        (
            "lut256_none_silu0",
            base_lut[:256].copy(),
            [0, 1, 3, 5, 6, 7],
            "none",
            "silu",
            0.0,
        ),
    ]

    for name, lut_np, rates, xor_mode, act_name, lim in cases:
        rt, _ = _make_synthetic_bvt33_runtime(
            experts=6,
            hidden=512,
            inter=128,
            topk=2,
            device=dev,
            activation=act_name,
            swiglu_limit=lim,
            sign_xor_mode=xor_mode,
            lut_tensor=torch.from_numpy(lut_np.copy()),
            rates_list=rates,
            use_pdl=True,
            regime1_max_m=128,
        )
        progs = compile_bvt33_programs(rt.program_spec, 16, 0)
        rt.install_compiled_programs(progs, 16, None)
        scratch = torch.empty(
            bvt33_capacity_scratch_nbytes(rt.program_spec, 16),
            dtype=torch.uint8,
            device=dev,
        )
        torch.manual_seed(9001)
        x = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.5
        ids = torch.tensor(
            [[0, 1], [2, 3], [4, 5], [0, 5]], dtype=torch.int32, device=dev
        )
        wts = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.8, 0.2]],
            dtype=torch.float32,
            device=dev,
        )
        ref = _golden_bvt33_forward_py(rt, x, wts, ids)
        assert torch.isfinite(ref).all(), f"{name}: non-finite golden ref"
        for reg in (0, 1, 2):
            out = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
            rt(x, wts, ids, out, scratch=scratch, force_regime=reg)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), f"{name} reg={reg}: non-finite output"
            cos = torch.nn.functional.cosine_similarity(
                out.cpu().float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.995, f"{name} reg={reg} golden mismatch: cos={cos:.6f}"


def _make_synthetic_bvt33_hyb_int8_runtime(
    *,
    experts: int = 12,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 4,
    device: torch.device,
    gated: bool = True,
    activation: str = "silu",
    swiglu_limit: float = 10.0,
    lut_tensor: torch.Tensor | None = None,
    rates_list: list[int] | None = None,
    regime1_max_m: int = 128,
    use_pdl: bool = False,
    inhomogeneous_scales: bool = True,
    seed: int = 5150,
) -> tuple[Bvt33Pair8kNativeTPMoE, dict[str, str]]:
    """Build a compact mixed-rate HYB-INT8 (hyb_n32k64, hash_msb_d2) runtime covering all 6 rates."""
    torch.manual_seed(seed)
    w1_rows = (2 * inter) if gated else inter
    n_k64_w1 = (hidden + 63) // 64
    n_n32_w1 = (w1_rows + 31) // 32
    n_k64_w2 = (inter + 63) // 64
    n_n32_w2 = (hidden + 31) // 32

    rates = (
        list(rates_list)
        if rates_list is not None
        else [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    )
    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for r in rates:
        sb = N32K64_RATE_SB_BYTES[r]
        nb1 = n_n32_w1 * n_k64_w1 * sb
        nb2 = n_n32_w2 * n_k64_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1
        c2 += nb2

    if inhomogeneous_scales:
        # Realistic unit-RMS FP16 row scales spanning 0.2x..4.0x across rows and experts.
        w1_scales = (
            torch.exp(torch.linspace(-1.6, 1.4, w1_rows)).unsqueeze(0)
            * torch.linspace(0.5, 1.5, experts).unsqueeze(1)
            * 0.08
        ).to(torch.float16)
        w2_scales = (
            torch.exp(torch.linspace(-1.2, 1.2, hidden)).unsqueeze(0)
            * torch.linspace(0.6, 1.4, experts).unsqueeze(1)
            * 0.08
        ).to(torch.float16)
    else:
        w1_scales = torch.full((experts, w1_rows), 0.08, dtype=torch.float16)
        w2_scales = torch.full((experts, hidden), 0.08, dtype=torch.float16)

    tensors: dict[str, torch.Tensor] = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": w1_scales,
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": w2_scales,
    }
    if lut_tensor is not None:
        tensors["codebook_lut_u16"] = lut_tensor
    meta = {
        "codec_contract": CODEC_CONTRACT_PAIR_INT8_V1,
        "alphabet": "int8",
        "codec_token": "HYB-INT8",
        "row_scale_domain": "unit_rms_fp16",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "0,1,3,5,6,7",
        "rate_k_step": "3,4,5,6,7,8",
        "rate_s_bits": "11,11,11,10,9,8",
        "gated": "1" if gated else "0",
        "activation": activation,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=gated,
        activation=activation,
        swiglu_limit=swiglu_limit,
        use_pdl=use_pdl,
        regime1_max_m=regime1_max_m,
    )
    return rt, meta


def _swar_s8_unpack_2pairs_py(
    w0: int, w1: int, lut_row_u16, win_mask: int, lut_entries: int
) -> tuple[int, int, int, int]:
    """Bit-exact Python mirror of b33_hyb_d2_unpack_2pairs_s8 (carry-free 0-safe 2-op SWAR)."""
    lb = int(lut_entries).bit_length() - 1
    srb = 29 - lb
    bm = (int(lut_entries) - 1) << 1

    h0 = (((w0 & win_mask) * 0x61C86A4D) + 0x85EBCA6B) & 0xFFFFFFFF
    h1 = (((w1 & win_mask) * 0x61C86A4D) + 0x85EBCA6B) & 0xFFFFFFFF
    q0 = int(lut_row_u16[((h0 >> srb) & bm) >> 1])
    q1 = int(lut_row_u16[((h1 >> srb) & bm) >> 1])

    t0 = (((h0 >> 30) * 0x0081) + ((h1 >> 30) * 0x00810000)) & 0x01010101
    t0 = (0x80808080 - t0) & 0xFFFFFFFF
    p0 = (q0 | (q1 << 16)) & 0xFFFFFFFF
    out = (((p0 + t0) & 0xFFFFFFFF) ^ t0) & 0xFFFFFFFF
    vals = []
    for sh in (0, 8, 16, 24):
        b = (out >> sh) & 0xFF
        vals.append(b - 256 if b >= 128 else b)
    return vals[0], vals[1], vals[2], vals[3]


def _decode_bvt33_hyb_int8_n32k64_matrix_py(
    codes_u8,
    offset: int,
    rate: int,
    row_scales_f16,
    lut_2d_u16,
    *,
    rows: int,
    cols: int,
    lut_rms: float,
    rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
):
    """Independent pure-Python/NumPy golden decoder for HYB-INT8 hyb_n32k64 expert weights.

    Returns both raw int8 matrix [rows, cols] and dequantized unit-RMS-scaled float32 matrix
    `(w_s8 / lut_rms) * row_scales[:, None]` in K32_PERM column order.
    """
    import numpy as np

    sb_bytes = N32K64_RATE_SB_BYTES[rate]
    k_step = N32K64_RATE_KSTEP[rate]
    win_bits = n32k64_win_bits(rate, rate_s_bits_packed)
    win_mask = (1 << win_bits) - 1
    bb_hi = 16 if (k_step & 1) != 0 else 0
    num_luts, lut_entries = lut_2d_u16.shape
    lut_row = lut_2d_u16[0 if num_luts == 1 else rate]

    raw_bytes = codes_u8.detach().cpu().numpy().tobytes()
    scales = row_scales_f16.detach().cpu().numpy().astype(np.float32)

    def _u32(pos: int) -> int:
        return int(np.frombuffer(raw_bytes[pos : pos + 4], dtype=np.uint32)[0])

    def _prmt(a: int, b: int, sel: int) -> int:
        src = [
            (a >> 0) & 0xFF,
            (a >> 8) & 0xFF,
            (a >> 16) & 0xFF,
            (a >> 24) & 0xFF,
            (b >> 0) & 0xFF,
            (b >> 8) & 0xFF,
            (b >> 16) & 0xFF,
            (b >> 24) & 0xFF,
        ]
        res = 0
        for i in range(4):
            res |= src[(sel >> (4 * i)) & 0x7] << (8 * i)
        return res

    def _extract_win(sl: tuple[int, ...], p_idx: int, base_bit: int) -> int:
        bpos = base_bit + p_idx * k_step
        wi = bpos >> 5
        sh = bpos & 31
        if sh == 0:
            return sl[wi]
        if sh + win_bits <= 32:
            return sl[wi] >> sh
        return ((sl[wi] >> sh) | ((sl[wi + 1] << (32 - sh)) & 0xFFFFFFFF)) & 0xFFFFFFFF

    n_n32 = (rows + 31) // 32
    n_k64 = (cols + 63) // 64
    n_k32 = cols // 32
    w_s8 = np.zeros((rows, cols), dtype=np.int32)

    for n32 in range(n_n32):
        for k64 in range(n_k64):
            sbp = offset + (n32 * n_k64 + k64) * sb_bytes
            # First pass over all 32 lanes to gather ab0 for shfl.sync.idx.b32 halo grab
            lane_words = []
            ab0_arr = [0] * 32
            for lane in range(32):
                if rate == 0:
                    w = (
                        _u32(sbp + lane * 8),
                        _u32(sbp + lane * 8 + 4),
                        _u32(sbp + 256 + lane * 4),
                    )
                    ab0_arr[lane] = _prmt(w[0], w[1], 0x7610)
                elif rate == 1:
                    w = tuple(_u32(sbp + lane * 16 + j * 4) for j in range(4))
                    ab0_arr[lane] = _prmt(w[0], w[2], 0x5410)
                elif rate == 3:
                    w = tuple(_u32(sbp + lane * 16 + j * 4) for j in range(4)) + (
                        _u32(sbp + 512 + lane * 4),
                    )
                    ab0_arr[lane] = _prmt(w[0], w[2], 0x7610)
                elif rate == 5:
                    w = tuple(_u32(sbp + lane * 16 + j * 4) for j in range(4)) + (
                        _u32(sbp + 512 + lane * 8),
                        _u32(sbp + 512 + lane * 8 + 4),
                    )
                    ab0_arr[lane] = _prmt(w[0], w[3], 0x5410)
                elif rate == 6:
                    w = tuple(_u32(sbp + lane * 16 + j * 4) for j in range(4)) + (
                        _u32(sbp + 512 + lane * 8),
                        _u32(sbp + 512 + lane * 8 + 4),
                        _u32(sbp + 768 + lane * 4),
                    )
                    ab0_arr[lane] = _prmt(w[0], w[3], 0x7610)
                else:
                    w = tuple(_u32(sbp + lane * 16 + j * 4) for j in range(4)) + tuple(
                        _u32(sbp + 512 + lane * 16 + j * 4) for j in range(4)
                    )
                    ab0_arr[lane] = _prmt(w[0], w[4], 0x5410)
                lane_words.append(w)

            for lane in range(32):
                r_in_8 = lane >> 2
                t_in_4 = lane & 3
                src_lane = (lane & 0x1C) | ((lane + 1) & 3)
                halo_ab = ab0_arr[src_lane]
                w = lane_words[lane]
                if rate == 0:
                    sl_a = (w[0], _prmt(w[1], halo_ab, 0x5410))
                    sl_b = (w[1], w[2], halo_ab >> 16)
                elif rate == 1:
                    sl_a = (w[0], w[1], halo_ab & 0xFFFF)
                    sl_b = (w[2], w[3], halo_ab >> 16)
                elif rate == 3:
                    sl_a = (w[0], w[1], _prmt(w[2], halo_ab, 0x5410))
                    sl_b = (w[2], w[3], w[4], halo_ab >> 16)
                elif rate == 5:
                    sl_a = (w[0], w[1], w[2], halo_ab & 0xFFFF)
                    sl_b = (w[3], w[4], w[5], halo_ab >> 16)
                elif rate == 6:
                    sl_a = (w[0], w[1], w[2], _prmt(w[3], halo_ab, 0x5410))
                    sl_b = (w[3], w[4], w[5], w[6], halo_ab >> 16)
                else:
                    sl_a = (w[0], w[1], w[2], w[3], halo_ab & 0xFFFF)
                    sl_b = (w[4], w[5], w[6], w[7], halo_ab >> 16)

                for half_k, (sl, bbit) in enumerate(((sl_a, 0), (sl_b, bb_hi))):
                    k32 = k64 * 2 + half_k
                    if k32 >= n_k32:
                        continue
                    xb_lo = k32 * 32 + t_in_4 * 4
                    xb_hi = xb_lo + 16
                    for ni in range(4):
                        row_idx = n32 * 32 + ni * 8 + r_in_8
                        if row_idx >= rows:
                            continue
                        p0_idx = ni * 4
                        v0, v1, v2, v3 = _swar_s8_unpack_2pairs_py(
                            _extract_win(sl, p0_idx + 0, bbit),
                            _extract_win(sl, p0_idx + 1, bbit),
                            lut_row,
                            win_mask,
                            lut_entries,
                        )
                        v4, v5, v6, v7 = _swar_s8_unpack_2pairs_py(
                            _extract_win(sl, p0_idx + 2, bbit),
                            _extract_win(sl, p0_idx + 3, bbit),
                            lut_row,
                            win_mask,
                            lut_entries,
                        )
                        w_s8[row_idx, xb_lo : xb_lo + 4] = (v0, v1, v2, v3)
                        w_s8[row_idx, xb_hi : xb_hi + 4] = (v4, v5, v6, v7)

    w_f32 = (w_s8.astype(np.float32) / float(lut_rms)) * scales[:, None]
    return w_s8, w_f32


def _golden_bvt33_hyb_int8_forward_py(
    rt: Bvt33Pair8kNativeTPMoE, x_bf16, topk_weights, topk_ids
):
    """Independent Python/NumPy golden forward reference for HYB-INT8 Bvt33Pair8kNativeTPMoE."""
    import numpy as np

    h128 = _h128_matrix_f32()
    x = x_bf16.detach().cpu().float().numpy()
    if rt.apply_h128_in:
        x = (x.reshape(x.shape[0], -1, 128) @ h128).reshape(x.shape)
    x = _k32_perm_128(x.reshape(x.shape[0], -1, 128)).reshape(x.shape)

    # Dynamic symmetric per-token int8 quantization matching Bvt33PrepAInt8Kernel
    amax_x = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-8)
    xq_s8 = np.clip(np.rint(x * (127.0 / amax_x)), -127, 127).astype(np.int32)
    act_scale_a = (amax_x[:, 0] / (127.0 * float(rt.lut_rms))).astype(np.float32)

    lut_2d = (
        rt.pair8k_lut_u8.detach()
        .cpu()
        .numpy()
        .view(np.uint16)
        .reshape(rt.num_luts, rt.lut_entries)
    )
    w1_rates = rt.w1_expert_rates.detach().cpu().numpy()
    w2_rates = rt.w2_expert_rates.detach().cpu().numpy()
    w1_offs = rt.w1_expert_offsets.detach().cpu().numpy()
    w2_offs = rt.w2_expert_offsets.detach().cpu().numpy()
    w1_scales = rt.w1_row_scales.detach().cpu().numpy().astype(np.float32)
    w2_scales = rt.w2_row_scales.detach().cpu().numpy().astype(np.float32)

    ids = topk_ids.detach().cpu().numpy()
    wts = topk_weights.detach().cpu().float().numpy()
    active_e = sorted({int(e) for e in ids.ravel() if 0 <= int(e) < rt.experts})
    w1_rows = (2 * rt.intermediate) if rt.gated else rt.intermediate
    w1_s8 = {
        e: _decode_bvt33_hyb_int8_n32k64_matrix_py(
            rt.w1_codes,
            int(w1_offs[e]),
            int(w1_rates[e]),
            rt.w1_row_scales[e],
            lut_2d,
            rows=w1_rows,
            cols=rt.hidden,
            lut_rms=rt.lut_rms,
            rate_s_bits_packed=rt.rate_s_bits_packed,
        )[0]
        for e in active_e
    }
    w2_s8 = {
        e: _decode_bvt33_hyb_int8_n32k64_matrix_py(
            rt.w2_codes,
            int(w2_offs[e]),
            int(w2_rates[e]),
            rt.w2_row_scales[e],
            lut_2d,
            rows=rt.hidden,
            cols=rt.intermediate,
            lut_rms=rt.lut_rms,
            rate_s_bits_packed=rt.rate_s_bits_packed,
        )[0]
        for e in active_e
    }

    M = x.shape[0]
    out = np.zeros((M, rt.hidden), dtype=np.float32)
    lim = float(rt.clamp_scale)
    for m in range(M):
        for k in range(rt.topk):
            e = int(ids[m, k])
            if e < 0 or e >= rt.experts:
                continue
            acc_w1 = (w1_s8[e] @ xq_s8[m]).astype(np.float32)
            gu = acc_w1 * act_scale_a[m] * w1_scales[e]
            if rt.gated:
                g = gu[: rt.intermediate]
                u = gu[rt.intermediate :]
                if lim > 0.0:
                    gc = np.minimum(g, lim)
                    uc = np.clip(u, -lim, lim)
                else:
                    gc = g
                    uc = u
                if rt.activation == "situ":
                    act = (4.0 * np.tanh(g * 0.25) * (1.0 / (1.0 + np.exp(-np.clip(g, -60.0, 60.0))))) * (25.0 * np.tanh(u * 0.04))
                elif rt.activation == "silu":
                    act = (gc / (1.0 + np.exp(-gc))) * uc
                else:
                    r = np.maximum(gc, 0.0)
                    act = (r * r) * uc
            else:
                if rt.activation == "clamped_relu2" and lim > 0.0:
                    v = lim * np.tanh(gu / lim)
                    r = np.maximum(v, 0.0)
                    act = r * r
                elif rt.activation == "silu":
                    act = gu / (1.0 + np.exp(-gu))
                else:
                    r = np.maximum(gu, 0.0)
                    act = r * r
            if rt.apply_h128_mid:
                act = (act.reshape(-1, 128) @ h128).reshape(-1)
            act = _k32_perm_128(act.reshape(-1, 128)).reshape(-1)
            amax_a = max(float(np.max(np.abs(act))), 1e-8)
            aq_s8 = np.clip(np.rint(act * (127.0 / amax_a)), -127, 127).astype(np.int32)
            act_sc_i = np.float32(amax_a / (127.0 * float(rt.lut_rms)))
            acc_w2 = (w2_s8[e] @ aq_s8).astype(np.float32)
            y = acc_w2 * act_sc_i * w2_scales[e]
            out[m] += float(wts[m, k]) * y
    return torch.from_numpy(out)


def test_bvt33_hyb_int8_lut_contracts_scratch_and_swar_cpu(monkeypatch):
    """Pure-CPU verification of HYB-INT8 canonical LUT, SWAR s8 decode, contracts, scratch non-aliasing, and decode geometry."""
    import json
    import numpy as np
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod
    from b12x.decode._tile_ar import validate_decode_geometry

    # 1. Canonical HYB-INT8 LUT SHA-256 and RMS match bvt5_codec.py bit-for-bit.
    lut_i8 = build_canonical_hyb_int8_8k_d2_u16()
    assert lut_i8.shape == (4096,) and lut_i8.dtype == np.uint16 and lut_i8.nbytes == 8192
    sha_i8 = codebook_lut_sha256(lut_i8, alphabet="int8")
    assert sha_i8 == CANONICAL_HYB_INT8_8K_D2_SHA256
    rms_i8 = codebook_lut_int8_rms(lut_i8)
    assert abs(rms_i8 - CANONICAL_HYB_INT8_8K_D2_RMS) < 1e-6

    # 2. Fail-closed int8 LUT validation: allows 0x7F (+127) and 0x00 (0), rejects bit 7 set (0x80..0xFF).
    ok_lut = lut_i8.copy()
    ok_lut[0] = np.uint16(0x7F00)
    ok_lut[1] = np.uint16(0x007F)
    ok_lut[2] = np.uint16(0x7F7F)
    validate_codebook_lut_u16(ok_lut, alphabet="int8")
    # Same 0x7F byte MUST still be rejected under alphabet="e4m3"!
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(ok_lut, alphabet="e4m3")
    for bad_word in (0x0080, 0x8000, 0x00FF, 0xFF00, 0x807F):
        bad = lut_i8.copy()
        bad[5] = np.uint16(bad_word)
        with pytest.raises(ValueError, match="bit 7"):
            validate_codebook_lut_u16(bad, alphabet="int8")

    # 3. Exhaustive bit-exact verification of 2-op carry-free 0-safe SWAR s8 negation:
    #    t0 = 0x80808080 - sign_bits; out = (p0 + t0) ^ t0 across all 128 magnitudes x 2 signs & 4 lanes.
    rng = np.random.default_rng(12345)
    for mag in range(128):
        for s_lo in (0, 1):
            for s_hi in (0, 1):
                q0 = mag | (((127 - mag) & 0x7F) << 8)
                q1 = ((mag * 3) & 0x7F) | (0 << 8)  # includes explicit 0-magnitude test
                s_bits = (s_lo << 0) | (s_hi << 8) | (s_lo << 16) | (s_hi << 24)
                t0 = (0x80808080 - s_bits) & 0xFFFFFFFF
                p0 = q0 | (q1 << 16)
                out = (((p0 + t0) & 0xFFFFFFFF) ^ t0) & 0xFFFFFFFF
                mags = (mag, (127 - mag) & 0x7F, (mag * 3) & 0x7F, 0)
                signs = (s_lo, s_hi, s_lo, s_hi)
                for lane_b in range(4):
                    raw_b = (out >> (8 * lane_b)) & 0xFF
                    signed_b = raw_b - 256 if raw_b >= 128 else raw_b
                    expected_b = -mags[lane_b] if signs[lane_b] else mags[lane_b]
                    assert signed_b == expected_b
    # Also verify random packed 4-byte tuples with arbitrary sign combinations
    for _ in range(500):
        mags = [int(x) for x in rng.integers(0, 128, size=4)]
        signs = [int(x) for x in rng.integers(0, 2, size=4)]
        p0 = mags[0] | (mags[1] << 8) | (mags[2] << 16) | (mags[3] << 24)
        s_bits = signs[0] | (signs[1] << 8) | (signs[2] << 16) | (signs[3] << 24)
        t0 = (0x80808080 - s_bits) & 0xFFFFFFFF
        out = (((p0 + t0) & 0xFFFFFFFF) ^ t0) & 0xFFFFFFFF
        for lane_b in range(4):
            raw_b = (out >> (8 * lane_b)) & 0xFF
            signed_b = raw_b - 256 if raw_b >= 128 else raw_b
            assert signed_b == (-mags[lane_b] if signs[lane_b] else mags[lane_b])

    # 4. Stage-0 sidecar metadata & explicit bvt_pair_int8_v1 contracts + fail-closed guards.
    cpu = torch.device("cpu")
    rt_i8, meta_i8 = _make_synthetic_bvt33_hyb_int8_runtime(
        experts=6, hidden=512, inter=256, topk=2, device=cpu, regime1_max_m=256
    )
    assert rt_i8.alphabet == "int8"
    assert rt_i8.codec_contract == CODEC_CONTRACT_PAIR_INT8_V1
    assert rt_i8.tile_layout == "hyb_n32k64"
    assert rt_i8.sign_xor_mode == "hash_msb_d2"
    assert rt_i8.codebook == "bvt33-hyb-int8"
    assert rt_i8.codebook_lut_sha256 == CANONICAL_HYB_INT8_8K_D2_SHA256
    assert abs(rt_i8.lut_rms - CANONICAL_HYB_INT8_8K_D2_RMS) < 1e-6

    # Stage-0 sidecar style (no codec_contract key, CSV rate strings, lut JSON with n_entries + raw_u16_sha256 + rms)
    stage0_meta = {
        "alphabet": "int8",
        "codec_token": "HYB-INT8",
        "row_scale_domain": "unit_rms_fp16",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "0,1,3,5,6,7",
        "rate_k_step": "3,4,5,6,7,8",
        "rate_s_bits": "11,11,11,10,9,8",
        "lut_plane1_rms": f"{CANONICAL_HYB_INT8_8K_D2_RMS:.8f}",
        "lut_plane1_sha256": CANONICAL_HYB_INT8_8K_D2_SHA256,
        "lut": json.dumps(
            {
                "name": "P1_INT8_8K_D2",
                "alphabet": "int8",
                "n_entries": 4096,
                "rms": CANONICAL_HYB_INT8_8K_D2_RMS,
                "raw_u16_sha256": CANONICAL_HYB_INT8_8K_D2_SHA256,
            }
        ),
        "num_experts": "6",
    }
    base_t = {
        "w1_codes": rt_i8.w1_codes,
        "w1_expert_offsets": rt_i8.w1_expert_offsets,
        "w1_expert_rates": rt_i8.w1_expert_rates,
        "w1_row_scales": rt_i8.w1_row_scales,
        "w2_codes": rt_i8.w2_codes,
        "w2_expert_offsets": rt_i8.w2_expert_offsets,
        "w2_expert_rates": rt_i8.w2_expert_rates,
        "w2_row_scales": rt_i8.w2_row_scales,
    }
    rt_s0 = Bvt33Pair8kNativeTPMoE(
        base_t,
        stage0_meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=2,
        hidden=512,
        intermediate=256,
    )
    assert rt_s0.codec_contract == CODEC_CONTRACT_PAIR_INT8_V1
    assert rt_s0.alphabet == "int8"

    # Fail-closed validation checks
    for bad_meta, match in (
        ({**meta_i8, "alphabet": "e4m3"}, "requires alphabet='int8'"),
        ({**meta_i8, "tile_layout": "n16k128"}, "requires tile_layout='hyb_n32k64'"),
        ({**meta_i8, "sign_xor_mode": "pair_msb"}, "requires sign_xor_mode='hash_msb_d2'"),
        ({**meta_i8, "row_scale_domain": "predivided_lut_rms"}, "unit_rms_fp16"),
        ({**meta_i8, "lut_plane1_sha256": "0" * 64}, "SHA-256 mismatch"),
    ):
        with pytest.raises(ValueError, match=match):
            Bvt33Pair8kNativeTPMoE(
                base_t,
                bad_meta,
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=2,
                hidden=512,
                intermediate=256,
            )

    # Prepared bundle stamps trellis_alphabet="int8" and distinct contract computation digest.
    bundle_i8 = prepare_trellismx_bvt32_experts(
        rt_i8, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=2
    )
    att_i8 = trellismx_p8_attachment(bundle_i8)
    assert att_i8 is not None and att_i8.runtime is rt_i8
    assert att_i8.contract.alphabet == "int8"
    assert att_i8.contract.codec_contract == CODEC_CONTRACT_PAIR_INT8_V1
    assert bundle_i8._impl.representation.value.trellis_alphabet == "int8"
    comp_i8 = att_i8.contract.computation()
    assert comp_i8["alphabet"] == "int8"
    assert comp_i8["codec_contract"] == CODEC_CONTRACT_PAIR_INT8_V1
    assert abs(float(comp_i8["lut_rms"]) - CANONICAL_HYB_INT8_8K_D2_RMS) < 1e-6

    rt_i8_rms2 = Bvt33Pair8kNativeTPMoE(
        base_t,
        {**meta_i8, "lut_plane1_rms": "32.0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=2,
        hidden=512,
        intermediate=256,
    )
    comp_i8_rms2 = trellismx_p8_attachment(
        prepare_trellismx_bvt32_experts(
            rt_i8_rms2, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=2
        )
    ).contract.computation()
    assert comp_i8 != comp_i8_rms2

    # 5. Scratch layout non-aliasing for alphabet="int8" across small/mid/prefill token counts.
    for tok_m in (1, 16, 256, 2048):
        offs_i8, total_i8 = _bvt33_scratch_layout(
            16, 5120, 1152, 8, tok_m, regime1_max_m=1024, alphabet="int8"
        )
        assert total_i8 > 0
        # Pairwise non-aliasing check for all simultaneously live buffers + d_inter_fp16
        disjoint_keys = [
            "packed_a",
            "scale_flat",
            "act_scale_a",
            "d_pre_a_fp16",
            "d_chunk_amax",
            "d_inter_fp16",
            "d_inter_a",
            "d_inter_sf",
            "act_scale_inter",
            "route_output",
            "d_sorted_tok",
            "d_sorted_route",
            "d_tile_eid",
            "d_tile_off",
            "d_tile_cnt",
            "d_meta",
            "d_w1_splitk",
        ]
        for i, ka in enumerate(disjoint_keys):
            oa, na = offs_i8[ka]
            assert oa >= 0 and oa + na <= total_i8
            for kb in disjoint_keys[i + 1 :]:
                ob, nb = offs_i8[kb]
                assert (oa + na <= ob) or (ob + nb <= oa), (
                    f"HYB-INT8 scratch overlap at M={tok_m}: {ka}=[{oa},{oa+na}) vs {kb}=[{ob},{ob+nb})"
                )
        # Also verify d_inter_fp16 never aliases d_accum_f32!
        o_if, n_if = offs_i8["d_inter_fp16"]
        o_acc, n_acc = offs_i8["d_accum_f32"]
        assert (o_if + n_if <= o_acc) or (o_acc + n_acc <= o_if)

    # Verify e4m3 layout remains unchanged (no d_inter_fp16, d_act_raw aliases d_inter_a)
    offs_e4, _ = _bvt33_scratch_layout(
        16, 512, 256, 4, 32, regime1_max_m=1024, alphabet="e4m3"
    )
    assert "d_inter_fp16" not in offs_e4
    assert offs_e4["d_act_raw"][0] == offs_e4["d_inter_a"][0]

    # 6. scratch_views() returns bvt5_int8_h128 + validate_decode_geometry accepts bvt5_int8_h128.
    scratch_i8 = torch.empty(
        bvt33_capacity_scratch_nbytes(rt_i8.program_spec, 16), dtype=torch.uint8
    )
    views_i8 = rt_i8.scratch_views(8, scratch_i8)
    assert views_i8["p8_input_mode"] == "bvt5_int8_h128"
    assert views_i8["supports_prepacked_input"] is True
    assert views_i8["fp16_route_output"] is True
    assert views_i8["packed_a"].dtype == torch.float16
    assert views_i8["packed_a"].shape == (8, 512)
    assert views_i8["scale_flat"].dtype == torch.float32
    assert views_i8["scale_flat"].shape == (8, 1)
    assert views_i8["route_output"].dtype == torch.float16
    assert views_i8["route_output"].shape == (8, 2, 512)

    validate_decode_geometry(
        backend="trellismx_p8",
        world_size=2,
        hidden_size=5120,
        inter_local=1152,
        experts=384,
        top_k=8,
        group_width=4096,
        local_groups=2,
        rank_dim=1024,
        shared_inter=1152,
        max_tokens=16,
        p8_input_mode="bvt5_int8_h128",
        rp2_stride=0,
    )

    # 7. compile_bvt33_programs forwards alphabet="int8" and lut_rms cleanly.
    seen_i8: list[tuple[str, float, bool, int]] = []
    monkeypatch.setattr(
        bvt33_rt_mod,
        "_compile_bvt33_bundle",
        lambda *args, **kwargs: (
            seen_i8.append(
                (
                    str(kwargs["alphabet"]),
                    float(kwargs["lut_rms"]),
                    bool(kwargs["need_prefill"]),
                    int(kwargs["ordinal"]),
                )
            ),
            object(),
        )[1],
    )
    compile_bvt33_programs(rt_i8.program_spec, 16, ordinal=1)
    compile_bvt33_programs(rt_i8.program_spec, 300, ordinal=2)
    assert seen_i8 == [
        ("int8", rt_i8.lut_rms, False, 1),
        ("int8", rt_i8.lut_rms, True, 2),
    ]

    # 8. Pure-CPU golden HYB-INT8 hyb_n32k64 forward smoke across all 6 rates {0,1,3,5,6,7}
    x_cpu = torch.randn((3, 512), dtype=torch.bfloat16) * 0.5
    ids_cpu = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32)
    wts_cpu = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], dtype=torch.float32)
    ref_cpu = _golden_bvt33_hyb_int8_forward_py(rt_i8, x_cpu, wts_cpu, ids_cpu)
    assert ref_cpu.shape == (3, 512) and torch.isfinite(ref_cpu).all()
    assert ref_cpu.abs().max().item() > 0.0


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("use_pdl", [False, True])
def test_bvt33_hyb_int8_all_rates_regimes_splitk_and_prepacked_cuda(use_pdl: bool):
    """SM120/SM121 end-to-end parity for HYB-INT8 across all 6 rates, Regimes 0/1(4W+8W)/2, exact SplitK, inhomogeneous row_scales, ungated relu2, and persistent-decode bvt5_int8_h128."""
    import numpy as np

    dev = torch.device("cuda:0")
    rt, meta = _make_synthetic_bvt33_hyb_int8_runtime(
        experts=12,
        hidden=512,
        inter=256,
        topk=4,
        device=dev,
        gated=True,
        activation="silu",
        swiglu_limit=10.0,
        regime1_max_m=128,
        use_pdl=use_pdl,
        inhomogeneous_scales=True,
    )
    bundle = prepare_trellismx_bvt32_experts(rt, meta, top_k=4)
    att = trellismx_p8_attachment(bundle)
    assert att is not None and att.contract.alphabet == "int8"

    max_m = 192
    progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    scratch = torch.full(
        (bvt33_capacity_scratch_nbytes(rt.program_spec, max_m),),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )

    # 1. M=4 (R=16 <= 16 -> Split-K eligible, covers all 6 rates + invalid -1 route + inhomogeneous row_scales)
    torch.manual_seed(7000 + int(use_pdl))
    x4 = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.5
    ids4 = torch.tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [0, 5, 11, -1]],
        dtype=torch.int32,
        device=dev,
    )
    w4 = torch.softmax(torch.randn((4, 4), dtype=torch.float32, device=dev), dim=-1)
    w4[-1, -1] = 0.0

    ref4 = _golden_bvt33_hyb_int8_forward_py(rt, x4, w4, ids4)
    assert torch.isfinite(ref4).all()

    out_r0_sk1 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    out_r0_sk2 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    out_r0_sk4 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    out_r1_4w = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    out_r1_8w = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    out_r2 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)

    rt(x4, w4, ids4, out_r0_sk1, scratch=scratch, force_regime=0, force_dec_split_k=1)
    scratch.fill_(0x7F)
    rt(x4, w4, ids4, out_r0_sk2, scratch=scratch, force_regime=0, force_dec_split_k=2)
    scratch.fill_(0x7F)
    rt(x4, w4, ids4, out_r0_sk4, scratch=scratch, force_regime=0, force_dec_split_k=4)
    scratch.fill_(0x7F)
    rt(x4, w4, ids4, out_r1_4w, scratch=scratch, force_regime=1, force_m16_w1="4w")
    scratch.fill_(0x7F)
    rt(x4, w4, ids4, out_r1_8w, scratch=scratch, force_regime=1, force_m16_w1="8w")
    scratch.fill_(0x7F)
    rt(x4, w4, ids4, out_r2, scratch=scratch, force_regime=2)
    torch.cuda.synchronize()

    for label, out_t in (
        ("R0_sk1", out_r0_sk1),
        ("R0_sk2", out_r0_sk2),
        ("R0_sk4", out_r0_sk4),
        ("R1_4W", out_r1_4w),
        ("R1_8W", out_r1_8w),
        ("R2", out_r2),
    ):
        assert torch.isfinite(out_t).all(), f"HYB-INT8 {label}: non-finite output"
        cos = torch.nn.functional.cosine_similarity(
            out_t.cpu().float().flatten(), ref4.flatten(), dim=0
        ).item()
        assert cos > 0.998, f"HYB-INT8 {label} vs golden mismatch: cos={cos:.6f}"

    # Int32 Split-K MUST be 0-ULP bit-exact vs non-Split-K!
    assert torch.equal(out_r0_sk1, out_r0_sk2), "HYB-INT8 SplitK=2 not 0-ULP identical to SplitK=1"
    assert torch.equal(out_r0_sk1, out_r0_sk4), "HYB-INT8 SplitK=4 not 0-ULP identical to SplitK=1"

    # Cross-regime parity across R0 / R1(4W & 8W) / R2
    assert (
        torch.nn.functional.cosine_similarity(
            out_r0_sk1.float().flatten(), out_r1_4w.float().flatten(), dim=0
        ).item()
        > 0.999
    )
    assert (
        torch.nn.functional.cosine_similarity(
            out_r1_4w.float().flatten(), out_r1_8w.float().flatten(), dim=0
        ).item()
        > 0.9995
    )
    assert (
        torch.nn.functional.cosine_similarity(
            out_r1_4w.float().flatten(), out_r2.float().flatten(), dim=0
        ).item()
        > 0.999
    )

    # 2. Persistent-decode Stage-2 path (p8_input_mode="bvt5_int8_h128"):
    #    Simulate Stage-1 H128+K32_PERM FP16 + per-H512-chunk amax -> FinalizePrepAInt8 -> run_routed_fc1_fc2
    scratch.fill_(0x7F)
    views = rt.scratch_views(4, scratch)
    h128 = _h128_matrix_f32()
    x4_h = (x4.cpu().float().numpy().reshape(4, -1, 128) @ h128).reshape(4, 512)
    x4_perm = _k32_perm_128(x4_h.reshape(4, -1, 128)).reshape(4, 512)
    chunk_amax = np.max(np.abs(x4_perm.reshape(4, 512 // 512, 512)), axis=-1).astype(np.float32)
    views["packed_a"].copy_(torch.from_numpy(x4_perm).to(device=dev, dtype=torch.float16))
    views["scale_flat"].copy_(torch.from_numpy(chunk_amax).to(device=dev, dtype=torch.float32))
    route_buf, is_fp16 = rt.run_routed_fc1_fc2(
        w4, ids4, scratch=scratch, prepacked_input=True
    )
    torch.cuda.synchronize()
    assert is_fp16 is True and route_buf.shape == (4, 4, 512)
    prepacked_out = (route_buf.float() * w4.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    cos_pre = torch.nn.functional.cosine_similarity(
        prepacked_out.float().flatten(), out_r0_sk1.float().flatten(), dim=0
    ).item()
    assert cos_pre > 0.9995, f"HYB-INT8 bvt5_int8_h128 prepacked mismatch: cos={cos_pre:.6f}"

    # 3. Prefill M=192 (> regime1_max_m=128) + skip_zero_scatter=True
    x192 = torch.randn((192, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids192 = torch.randint(0, 12, (192, 4), dtype=torch.int32, device=dev)
    w192 = torch.softmax(torch.randn((192, 4), dtype=torch.float32, device=dev), dim=-1)
    out192 = torch.empty((192, 512), dtype=torch.bfloat16, device=dev)
    rt(x192, w192, ids192, out192, scratch=scratch)
    base192 = torch.randn((192, 512), dtype=torch.bfloat16, device=dev) * 0.5
    out192_acc = base192.clone()
    rt(x192, w192, ids192, out192_acc, scratch=scratch, skip_zero_scatter=True)
    torch.cuda.synchronize()
    assert torch.isfinite(out192).all() and torch.isfinite(out192_acc).all()
    exp192 = (base192.float() + out192.float()).to(torch.bfloat16)
    assert (out192_acc.float() - exp192.float()).abs().max().item() <= 5e-2

    # 4. Ungated clamped_relu2 HYB-INT8 (gated=False) across Regimes 0/1/2
    if not use_pdl:
        rt_ug, _ = _make_synthetic_bvt33_hyb_int8_runtime(
            experts=6,
            hidden=512,
            inter=256,
            topk=2,
            device=dev,
            gated=False,
            activation="clamped_relu2",
            swiglu_limit=16.0,
            regime1_max_m=128,
            use_pdl=True,
        )
        progs_ug = compile_bvt33_programs(rt_ug.program_spec, 192, 0)
        rt_ug.install_compiled_programs(progs_ug, 192, None)
        scratch_ug = torch.empty(
            bvt33_capacity_scratch_nbytes(rt_ug.program_spec, 192),
            dtype=torch.uint8,
            device=dev,
        )
        ids_ug = torch.tensor(
            [[0, 1], [2, 3], [4, 5], [0, 5]], dtype=torch.int32, device=dev
        )
        w_ug = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.8, 0.2]],
            dtype=torch.float32,
            device=dev,
        )
        ref_ug = _golden_bvt33_hyb_int8_forward_py(rt_ug, x4, w_ug, ids_ug)
        for reg in (0, 1, 2):
            out_ug = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
            rt_ug(x4, w_ug, ids_ug, out_ug, scratch=scratch_ug, force_regime=reg)
            torch.cuda.synchronize()
            assert torch.isfinite(out_ug).all()
            cos_ug = torch.nn.functional.cosine_similarity(
                out_ug.cpu().float().flatten(), ref_ug.flatten(), dim=0
            ).item()
            assert cos_ug > 0.998, f"HYB-INT8 ungated reg={reg} mismatch: cos={cos_ug:.6f}"


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_hyb_int8_kimi_situ_e896_topk16_cuda():
    """Exact Kimi-K3.1-Pro TP=8 Latent-MoE shape (E=896, H=3584, I=384, topk=16, SiTU, HYB-INT8) across Regimes 0/1/2."""
    dev = torch.device("cuda:0")
    rt, _ = _make_synthetic_bvt33_hyb_int8_runtime(
        experts=896,
        hidden=3584,
        inter=384,
        topk=16,
        device=dev,
        gated=True,
        activation="situ",
        swiglu_limit=0.0,
        regime1_max_m=128,
        use_pdl=True,
    )
    assert rt.experts == 896 and rt.activation == "situ" and rt.alphabet == "int8"

    max_m = 160
    progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    scratch = torch.full(
        (bvt33_capacity_scratch_nbytes(rt.program_spec, max_m),),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )

    # M=1 (R=16 -> Regime 0 SplitK), exercising high expert indices > 512 (512..895)!
    torch.manual_seed(89601)
    x1 = torch.randn((1, 3584), dtype=torch.bfloat16, device=dev) * 0.5
    ids1 = torch.tensor(
        [[0, 17, 63, 128, 255, 384, 511, 512, 513, 640, 700, 767, 800, 850, 894, 895]],
        dtype=torch.int32,
        device=dev,
    )
    w1 = torch.softmax(torch.randn((1, 16), dtype=torch.float32, device=dev), dim=-1)
    ref1 = _golden_bvt33_hyb_int8_forward_py(rt, x1, w1, ids1)
    assert torch.isfinite(ref1).all()

    out_r0_sk1 = torch.empty((1, 3584), dtype=torch.bfloat16, device=dev)
    out_r0_sk2 = torch.empty((1, 3584), dtype=torch.bfloat16, device=dev)
    out_r1_4w = torch.empty((1, 3584), dtype=torch.bfloat16, device=dev)
    out_r1_8w = torch.empty((1, 3584), dtype=torch.bfloat16, device=dev)
    out_r2 = torch.empty((1, 3584), dtype=torch.bfloat16, device=dev)

    rt(x1, w1, ids1, out_r0_sk1, scratch=scratch, force_regime=0, force_dec_split_k=1)
    scratch.fill_(0x7F)
    rt(x1, w1, ids1, out_r0_sk2, scratch=scratch, force_regime=0, force_dec_split_k=2)
    scratch.fill_(0x7F)
    rt(x1, w1, ids1, out_r1_4w, scratch=scratch, force_regime=1, force_m16_w1="4w")
    scratch.fill_(0x7F)
    rt(x1, w1, ids1, out_r1_8w, scratch=scratch, force_regime=1, force_m16_w1="8w")
    scratch.fill_(0x7F)
    rt(x1, w1, ids1, out_r2, scratch=scratch, force_regime=2)
    torch.cuda.synchronize()

    assert torch.equal(out_r0_sk1, out_r0_sk2), "Kimi HYB-INT8 SplitK=2 not 0-ULP identical to SplitK=1"
    for label, out_t in (
        ("R0_sk1", out_r0_sk1),
        ("R1_4W", out_r1_4w),
        ("R1_8W", out_r1_8w),
        ("R2", out_r2),
    ):
        assert torch.isfinite(out_t).all(), f"Kimi SiTU {label}: non-finite output"
        cos = torch.nn.functional.cosine_similarity(
            out_t.cpu().float().flatten(), ref1.flatten(), dim=0
        ).item()
        assert cos > 0.998, f"Kimi SiTU {label} vs golden mismatch: cos={cos:.6f}"

    # Prefill M=160 (> regime1_max_m=128) hitting all 896 experts (including >512)
    x160 = torch.randn((160, 3584), dtype=torch.bfloat16, device=dev) * 0.25
    ids160 = torch.randint(0, 896, (160, 16), dtype=torch.int32, device=dev)
    w160 = torch.softmax(torch.randn((160, 16), dtype=torch.float32, device=dev), dim=-1)
    out160 = torch.empty((160, 3584), dtype=torch.bfloat16, device=dev)
    rt(x160, w160, ids160, out160, scratch=scratch)
    torch.cuda.synchronize()
    assert torch.isfinite(out160).all() and out160.abs().max().item() > 0.0


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_hyb_e4m3_regime0_fp16_overflow_guard_cuda():
    """Regression test: HYB-E4M3 (|w|<=64) Regime 0 DecW1/DecW2 must never FP16-overflow to NaN/Inf.

    Before pre-scaling E4M3 activations by 2^-5 in b33_e4m3x8_to_h2x4_unscaled and power-of-two
    normalizing s_x_h2 in Bvt33DecW2FusedH128Kernel, single-channel outliers after FWHT128 quantized
    to E4M3=+-448 across all 32 lanes, causing 4*448*64=114,688 > 65,504 (FP16 Inf -> Inf-Inf=NaN)
    in Regime 0 while Regime 1 (FP32 QMMA) remained finite.
    """
    from b12x.moe._shared.p8.bvt33.lut import build_canonical_hyb8k_d2_u16

    dev = torch.device("cuda:0")
    lut_hyb = torch.from_numpy(build_canonical_hyb8k_d2_u16().copy())
    hidden, inter, experts, topk = 512, 256, 8, 4
    w1_rows = 2 * inter
    n_k64_w1, n_n32_w1 = hidden // 64, w1_rows // 32
    n_k64_w2, n_n32_w2 = inter // 64, hidden // 32
    rates = [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    torch.manual_seed(44800)
    w1_chunks, w2_chunks, w1_offs, w2_offs = [], [], [], []
    c1 = c2 = 0
    for r in rates:
        sb = N32K64_RATE_SB_BYTES[r]
        nb1, nb2 = n_n32_w1 * n_k64_w1 * sb, n_n32_w2 * n_k64_w2 * sb
        w1_offs.append(c1); w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1; c2 += nb2
    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": torch.full((experts, w1_rows), 0.01, dtype=torch.float16),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": torch.full((experts, hidden), 0.01, dtype=torch.float16),
        "codebook_lut_u16": lut_hyb,
    }
    meta = {
        "codebook": "bvt33-pair8k-e4m3",
        "alphabet": "e4m3",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "0,1,3,5,6,7",
        "rate_k_step": "3,4,5,6,7,8",
        "rate_s_bits": "11,11,11,10,9,8",
        "gated": "1",
        "activation": "silu",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=True,
        activation="silu",
        swiglu_limit=0.0,
        regime1_max_m=128,
        use_pdl=True,
    )
    progs = compile_bvt33_programs(rt.program_spec, 16, 0)
    rt.install_compiled_programs(progs, 16, None)
    scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, 16),
        dtype=torch.uint8,
        device=dev,
    )
    # 1) Single-channel outlier per 128-block -> all 32 lanes quantize to E4M3=+-448
    amp = 1.74 * (128.0**0.5)
    for m_tok in (1, 2, 5, 6):
        x = torch.zeros((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        x[:, 0::128] = amp
        ids = torch.randint(0, experts, (m_tok, topk), dtype=torch.int32, device=dev)
        wts = torch.full((m_tok, topk), 1.0 / topk, dtype=torch.float32, device=dev)
        y0 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        y1 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        rt(x, wts, ids, y0, scratch=scratch, force_regime=0)
        rt(x, wts, ids, y1, scratch=scratch, force_regime=1)
        torch.cuda.synchronize()
        assert torch.isfinite(y0).all(), f"Regime 0 non-finite on E4M3=448 outlier at M={m_tok}"
        assert torch.isfinite(y1).all(), f"Regime 1 non-finite on E4M3=448 outlier at M={m_tok}"
        cos = torch.nn.functional.cosine_similarity(
            y0.float().flatten(), y1.float().flatten(), dim=0
        ).item()
        assert cos > 0.99, f"Regime 0 vs 1 drift on E4M3=448 outlier at M={m_tok}: cos={cos:.6f}"
    # 2) Large uncapped SwiGLU activation stressing DecW2 s_x_h2 power-of-two normalization
    x_big = torch.randn((2, hidden), dtype=torch.bfloat16, device=dev) * 25.0
    ids2 = torch.randint(0, experts, (2, topk), dtype=torch.int32, device=dev)
    wts2 = torch.full((2, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    y0_b = torch.empty((2, hidden), dtype=torch.bfloat16, device=dev)
    y1_b = torch.empty((2, hidden), dtype=torch.bfloat16, device=dev)
    rt(x_big, wts2, ids2, y0_b, scratch=scratch, force_regime=0)
    rt(x_big, wts2, ids2, y1_b, scratch=scratch, force_regime=1)
    torch.cuda.synchronize()
    assert torch.isfinite(y0_b).all() and torch.isfinite(y1_b).all()
    assert (
        torch.nn.functional.cosine_similarity(
            y0_b.float().flatten(), y1_b.float().flatten(), dim=0
        ).item()
        > 0.99
    )
