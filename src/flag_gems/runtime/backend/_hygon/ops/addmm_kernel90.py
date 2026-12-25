# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped GEMM, FP32/BF16 MMAC, Split-K, and vector reductions for Hygon addmm."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

from ..arch import get_hygon_arch, is_hygon_mmac_arch
from .addmm import addmm as _upstream_addmm
from .addmm import addmm_out as _upstream_addmm_out
from .addmm.addmm import _validate_addmm_shapes
from .addmm.fp32_specialized import try_launch_aligned_tf32_addmm, use_fp32_row_vector
from .addmm.precision import use_precise_vector


@triton.jit
def _bf16_mmac_addmm(
    A,
    B,
    Bias,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK_S,
    BN_S,
    IM,
    IN,
    OM,
    ON,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    EVEN_K: tl.constexpr,
    BIAS_1D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    UNROLL: tl.constexpr,
):
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    num_pid_in_group = GROUP * nn
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP
    group_size_m = min(nm - first_pid_m, GROUP)
    pm = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pn = (pid % num_pid_in_group) // group_size_m

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BN), BN)
    a_ptrs = A + rm[:, None].to(tl.int64) * AM + offs_k[None, :].to(tl.int64) * AK
    b_ptrs = B + offs_k[:, None].to(tl.int64) * BK_S + rn[None, :].to(tl.int64) * BN_S

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if EVEN_K:
        for _ in tl.range(0, K // BK, loop_unroll_factor=UNROLL):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BK * AK
            b_ptrs += BK * BK_S
    else:
        for k_step in tl.range(0, tl.cdiv(K, BK), loop_unroll_factor=UNROLL):
            k_rem = K - k_step * BK
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BK * AK
            b_ptrs += BK * BK_S

    val = acc * ALPHA
    if BETA != 0:
        if BIAS_1D:
            bias = tl.load(
                Bias + offs_n.to(tl.int64) * IN,
                mask=offs_n < N,
                other=0.0,
            ).to(tl.float32)
            val += bias[None, :] * BETA
        else:
            bias_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            bias = tl.load(
                Bias
                + offs_m[:, None].to(tl.int64) * IM
                + offs_n[None, :].to(tl.int64) * IN,
                mask=bias_mask,
                other=0.0,
            ).to(tl.float32)
            val += bias * BETA
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(
        Out + offs_m[:, None].to(tl.int64) * OM + offs_n[None, :].to(tl.int64) * ON,
        val.to(Out.dtype.element_ty),
        mask=out_mask,
    )


_bf16_mmac_addmm_tuned = libentry()(
    libtuner(
        configs=[
            triton.Config(
                {"BM": 128, "BN": 256, "BK": 32, "GROUP": 8, "UNROLL": 1},
                num_warps=8,
                num_stages=2,
            ),
            triton.Config(
                {"BM": 256, "BN": 128, "BK": 32, "GROUP": 8, "UNROLL": 1},
                num_warps=8,
                num_stages=2,
            ),
            triton.Config(
                {"BM": 128, "BN": 128, "BK": 32, "GROUP": 8, "UNROLL": 1},
                num_warps=4,
                num_stages=2,
            ),
            triton.Config(
                {"BM": 128, "BN": 128, "BK": 64, "GROUP": 8, "UNROLL": 1},
                num_warps=4,
                num_stages=2,
            ),
            triton.Config(
                {"BM": 128, "BN": 256, "BK": 64, "GROUP": 8, "UNROLL": 1},
                num_warps=8,
                num_stages=2,
            ),
        ],
        key=["M", "N", "K", "AK", "BK_S"],
        strategy=["align32", "align32", "align32", "align32", "align32"],
        warmup=5,
        rep=10,
    )(_bf16_mmac_addmm)
)


# These row-major A, column-major B workloads use one-stage K=64 tiles.
_BW1100_BF16_SHAPES = {
    (16392, 2048, 2048),
    (16392, 2048, 4096),
    (16392, 2048, 5120),
    (16392, 4096, 2048),
    (16392, 6144, 2048),
}


def _try_bw1100_bf16(bias, a, b, out, alpha, beta):
    m, k = a.shape
    n = b.shape[1]
    if (
        (m, n, k) not in _BW1100_BF16_SHAPES
        or a.dtype != torch.bfloat16
        or bias.dtype != a.dtype
        or a.device != b.device
        or a.device != bias.device
        or a.stride() != (k, 1)
        or b.stride() != (1, k)
        or bias.shape != (n,)
        or bias.stride() != (1,)
        or alpha != 1
        or beta != 1
        or any(
            x.storage_offset() or x.is_neg() or x._is_zerotensor() for x in (a, b, bias)
        )
    ):
        return False
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return False
        _bf16_mmac_addmm[(triton.cdiv(m, 128) * triton.cdiv(n, 128),)](
            a,
            b,
            bias,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            0,
            1,
            *out.stride(),
            ALPHA=alpha,
            BETA=beta,
            EVEN_K=True,
            BIAS_1D=True,
            BM=128,
            BN=128,
            BK=64,
            GROUP=8,
            UNROLL=1,
            num_warps=4,
            num_stages=1,
            matrix_instr_nonkdim=16,
            kpack=2,
            num_ldmatrixes=1,
        )
    return True


@libentry()
@libtuner(
    configs=[
        triton.Config(
            {"BM": 64, "BN": 64, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 64, "BN": 128, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 128, "BN": 64, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 128, "BN": 128, "BK": 32, "GROUP": 8}, num_warps=8, num_stages=2
        ),
        triton.Config(
            {"BM": 64, "BN": 128, "BK": 32, "GROUP": 4}, num_warps=8, num_stages=2
        ),
        triton.Config(
            {"BM": 32, "BN": 64, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 64, "BN": 32, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 32, "BN": 32, "BK": 32, "GROUP": 4}, num_warps=4, num_stages=2
        ),
    ],
    key=["M", "N", "K", "AK", "BK_S"],
    strategy=["align32", "align32", "align32", "align32", "align32"],
    warmup=5,
    rep=10,
)
@triton.jit
def _fp32_mmac_addmm(
    A,
    B,
    Bias,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK_S,
    BN_S,
    IM,
    IN,
    OM,
    ON,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    EVEN_K: tl.constexpr,
    BIAS_1D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    num_pid_in_group = GROUP * nn
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP
    group_size_m = min(nm - first_pid_m, GROUP)
    pm = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pn = (pid % num_pid_in_group) // group_size_m

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BN), BN)
    a_ptrs = A + rm[:, None].to(tl.int64) * AM + offs_k[None, :].to(tl.int64) * AK
    b_ptrs = B + offs_k[:, None].to(tl.int64) * BK_S + rn[None, :].to(tl.int64) * BN_S

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if EVEN_K:
        for _ in range(0, K // BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BK * AK
            b_ptrs += BK * BK_S
    else:
        full_k = K // BK
        for _ in range(0, full_k):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BK * AK
            b_ptrs += BK * BK_S
        k_rem = K - full_k * BK
        if k_rem > 0:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
            acc = tl.dot(a, b, acc, allow_tf32=False)

    val = acc * ALPHA
    if BETA != 0:
        if BIAS_1D:
            bias = tl.load(
                Bias + offs_n.to(tl.int64) * IN,
                mask=offs_n < N,
                other=0.0,
            )
            val += bias[None, :] * BETA
        else:
            bias_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            bias = tl.load(
                Bias
                + offs_m[:, None].to(tl.int64) * IM
                + offs_n[None, :].to(tl.int64) * IN,
                mask=bias_mask,
                other=0.0,
            )
            val += bias * BETA
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(
        Out + offs_m[:, None].to(tl.int64) * OM + offs_n[None, :].to(tl.int64) * ON,
        val,
        mask=out_mask,
    )


@libentry()
@libtuner(
    configs=[
        triton.Config(
            {"BM": 64, "BN": 64, "BK": 16, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 32, "BN": 64, "BK": 16, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 64, "BN": 32, "BK": 16, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 64, "BN": 128, "BK": 16, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 128, "BN": 64, "BK": 16, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 32, "BN": 32, "BK": 16, "GROUP": 4}, num_warps=2, num_stages=2
        ),
        triton.Config(
            {"BM": 64, "BN": 64, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 32, "BN": 64, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 64, "BN": 32, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 32, "BN": 32, "BK": 32, "GROUP": 4}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BM": 64, "BN": 128, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2
        ),
    ],
    key=["M", "N", "K", "AK", "BK_S"],
    strategy=["align32", "align32", "align32", "align32", "align32"],
    warmup=5,
    rep=10,
)
@triton.jit
def _fp32_mmac_addmm_shortk(
    A,
    B,
    Bias,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK_S,
    BN_S,
    IM,
    IN,
    OM,
    ON,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    EVEN_K: tl.constexpr,
    BIAS_1D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Peeled FP32 MMAC with 1D bias fast path for short-K (32 < K < 256) GEMMs."""
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    num_pid_in_group = GROUP * nn
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP
    group_size_m = min(nm - first_pid_m, GROUP)
    pm = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pn = (pid % num_pid_in_group) // group_size_m

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BN), BN)
    a_ptrs = A + rm[:, None].to(tl.int64) * AM + offs_k[None, :].to(tl.int64) * AK
    b_ptrs = B + offs_k[:, None].to(tl.int64) * BK_S + rn[None, :].to(tl.int64) * BN_S

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if EVEN_K:
        for _ in range(0, K // BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BK * AK
            b_ptrs += BK * BK_S
    else:
        full_k = K // BK
        for _ in range(0, full_k):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BK * AK
            b_ptrs += BK * BK_S
        k_rem = K - full_k * BK
        if k_rem > 0:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
            acc = tl.dot(a, b, acc, allow_tf32=False)

    val = acc * ALPHA
    if BETA != 0:
        if BIAS_1D:
            bias = tl.load(
                Bias + offs_n.to(tl.int64) * IN,
                mask=offs_n < N,
                other=0.0,
            )
            val += bias[None, :] * BETA
        else:
            bias_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            bias = tl.load(
                Bias
                + offs_m[:, None].to(tl.int64) * IM
                + offs_n[None, :].to(tl.int64) * IN,
                mask=bias_mask,
                other=0.0,
            )
            val += bias * BETA
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(
        Out + offs_m[:, None].to(tl.int64) * OM + offs_n[None, :].to(tl.int64) * ON,
        val,
        mask=out_mask,
    )


@triton.jit
def _fp32_mmac_k32(
    A,
    B,
    Bias,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK_S,
    BN_S,
    IM,
    IN,
    OM,
    ON,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BIAS_1D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Single-shot zero-loop FP32 MMAC for K <= 32 (no pipeline prolog overhead)."""
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    pm = pid // nn
    pn = pid % nn
    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, 32)
    mm = offs_m < M
    nm = offs_n < N
    km = offs_k < K
    a = tl.load(
        A + offs_m[:, None].to(tl.int64) * AM + offs_k[None, :].to(tl.int64) * AK,
        mask=mm[:, None] & km[None, :],
        other=0.0,
    )
    b = tl.load(
        B + offs_k[:, None].to(tl.int64) * BK_S + offs_n[None, :].to(tl.int64) * BN_S,
        mask=km[:, None] & nm[None, :],
        other=0.0,
    )
    val = tl.dot(a, b, allow_tf32=False) * ALPHA
    out_mask = mm[:, None] & nm[None, :]
    if BETA != 0:
        if BIAS_1D:
            bias = tl.load(Bias + offs_n.to(tl.int64) * IN, mask=nm, other=0.0)
            val += bias[None, :] * BETA
        else:
            bias = tl.load(
                Bias
                + offs_m[:, None].to(tl.int64) * IM
                + offs_n[None, :].to(tl.int64) * IN,
                mask=out_mask,
                other=0.0,
            )
            val += bias * BETA
    tl.store(
        Out + offs_m[:, None].to(tl.int64) * OM + offs_n[None, :].to(tl.int64) * ON,
        val,
        mask=out_mask,
    )


@triton.jit
def _fp32_mmac_splitk(
    A,
    B,
    Partial,
    M,
    N,
    K,
    AM,
    AK,
    BK_S,
    BN_S,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Split-K FP32 MMAC kernel for small-output high-K GEMMs."""
    pid_mn = tl.program_id(0)
    sk = tl.program_id(1)
    nn = tl.cdiv(N, BN)
    pm = pid_mn // nn
    pn = pid_mn % nn

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BN), BN)

    k_tiles = tl.cdiv(K, BK)
    tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
    k_start = sk * tiles_per_split * BK
    k_end = tl.minimum(K, (sk + 1) * tiles_per_split * BK)

    a_ptrs = (
        A
        + rm[:, None].to(tl.int64) * AM
        + (k_start + offs_k[None, :]).to(tl.int64) * AK
    )
    b_ptrs = (
        B
        + (k_start + offs_k[:, None]).to(tl.int64) * BK_S
        + rn[None, :].to(tl.int64) * BN_S
    )

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_start, k_end, BK):
        k_rem = k_end - k0
        if k_rem >= BK:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
        acc = tl.dot(a, b, acc, allow_tf32=False)
        a_ptrs += BK * AK
        b_ptrs += BK * BK_S

    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    p_base = Partial + sk.to(tl.int64) * M * N
    tl.store(
        p_base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
        acc,
        mask=out_mask,
    )


@triton.jit
def _splitk_bias_reduce(
    Partial,
    Bias,
    Out,
    M,
    N,
    IM,
    IN,
    OM,
    ON,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = M * N
    mask = offs < total
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(Partial + s * total + offs, mask=mask, other=0.0)
    val = acc * ALPHA
    m = (offs // N).to(tl.int64)
    n = (offs % N).to(tl.int64)
    if BETA != 0:
        bias = tl.load(Bias + m * IM + n * IN, mask=mask, other=0.0).to(tl.float32)
        val += bias * BETA
    tl.store(Out + m * OM + n * ON, val.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _dot_splitk_fp32(
    A,
    B,
    Partial,
    K,
    AK,
    BK,
    N_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """High-bandwidth parallel Split-K dot product for M=1, N=1, large K."""
    pid = tl.program_id(0)
    chunk = tl.cdiv(K, N_SPLITS)
    k_start = pid * chunk
    k_end = tl.minimum(K, k_start + chunk)
    offs = tl.arange(0, BLOCK_K)
    tl.multiple_of(offs, 4)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float64)
    for k0 in range(k_start, k_end, BLOCK_K):
        kk = k0 + offs
        km = kk < k_end
        a = tl.load(A + kk.to(tl.int64) * AK, mask=km, other=0.0).to(tl.float64)
        b = tl.load(B + kk.to(tl.int64) * BK, mask=km, other=0.0).to(tl.float64)
        acc += a * b
    tl.store(Partial + pid, tl.sum(acc, axis=0))


@triton.jit
def _dot_splitk_finish(
    Partial,
    Bias,
    Out,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    N_SPLITS: tl.constexpr,
):
    offs = tl.arange(0, N_SPLITS)
    v = tl.load(Partial + offs)
    res = tl.sum(v, axis=0) * ALPHA
    if BETA != 0:
        res += tl.load(Bias).to(tl.float64) * BETA
    tl.store(Out, res.to(Out.dtype.element_ty))


@triton.jit
def _tall_gemv_n1(
    A,
    B,
    Bias,
    Out,
    M,
    K,
    AM,
    BK_S,
    IM,
    OM,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Coalesced tall-skinny GEMV for N=1, AK=1 (FP32/BF16/FP16)."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = m < M
    m64 = m.to(tl.int64)
    offs_k = tl.arange(0, BK)
    tl.multiple_of(offs_k, 4)
    acc = tl.zeros((BM,), dtype=tl.float32)
    a_base = A + m64[:, None] * AM
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        km = kk < K
        bv = tl.load(B + kk.to(tl.int64) * BK_S, mask=km, other=0.0).to(tl.float32)
        av = tl.load(
            a_base + kk[None, :], mask=mm[:, None] & km[None, :], other=0.0
        ).to(tl.float32)
        acc += tl.sum(av * bv[None, :], axis=1)
    val = acc * ALPHA
    if BETA != 0:
        bias = tl.load(Bias + m64 * IM, mask=mm, other=0.0).to(tl.float32)
        val += bias * BETA
    tl.store(Out + m64 * OM, val.to(Out.dtype.element_ty), mask=mm)


@triton.jit
def _tall_gemm_narrow_n(
    A,
    B,
    Bias,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK_S,
    BN_S,
    IM,
    IN,
    OM,
    ON,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """MMAC narrow-N (2 <= N <= 16) fused addmm avoiding BN=64/128 tile waste."""
    pm = tl.program_id(0)
    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, 16)
    offs_k = tl.arange(0, BK)
    mm = offs_m < M
    nm = offs_n < N
    a_base = A + offs_m[:, None].to(tl.int64) * AM
    b_base = B + offs_n[None, :].to(tl.int64) * BN_S
    acc = tl.zeros((BM, 16), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        km = kk < K
        a = tl.load(
            a_base + kk[None, :].to(tl.int64) * AK,
            mask=mm[:, None] & km[None, :],
            other=0.0,
        )
        b = tl.load(
            b_base + kk[:, None].to(tl.int64) * BK_S,
            mask=km[:, None] & nm[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc, allow_tf32=False)
    val = acc * ALPHA
    out_mask = mm[:, None] & nm[None, :]
    if BETA != 0:
        bias = tl.load(
            Bias
            + offs_m[:, None].to(tl.int64) * IM
            + offs_n[None, :].to(tl.int64) * IN,
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
        val += bias * BETA
    tl.store(
        Out + offs_m[:, None].to(tl.int64) * OM + offs_n[None, :].to(tl.int64) * ON,
        val.to(Out.dtype.element_ty),
        mask=out_mask,
    )


@triton.jit
def _gemv(
    A,
    B,
    I,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BO: tl.constexpr,
    RK: tl.constexpr,
):
    o = tl.program_id(0) * BO + tl.arange(0, BO)
    m, n = o // N, o % N
    k = tl.arange(0, RK)
    a = tl.load(
        A + m[:, None] * AM + k[None, :] * AK,
        (m[:, None] < M) & (k[None, :] < K),
        other=0,
    ).to(tl.float32)
    b = tl.load(
        B + n[:, None] * BN + k[None, :] * BK,
        (o[:, None] < M * N) & (k[None, :] < K),
        other=0,
    ).to(tl.float32)
    value = tl.sum(a * b, 1) * ALPHA
    if BETA != 0:
        bias = tl.load(I + m * IM + n * IN, o < M * N, other=0).to(tl.float32)
        value += bias * BETA
    tl.store(O + m * OM + n * ON, value, o < M * N)


@triton.jit
def _precise_vector(
    A,
    B,
    I,
    O,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BO: tl.constexpr,
    RK: tl.constexpr,
    SPLIT: tl.constexpr,
    PRECISE: tl.constexpr,
):
    o = tl.program_id(0) * BO + tl.arange(0, BO)
    m = o // N
    n = o % N
    k = tl.program_id(1) * RK + tl.arange(0, RK)
    dtype: tl.constexpr = tl.float64 if PRECISE else tl.float32
    a = tl.load(
        A + m[:, None] * AM + k[None, :] * AK,
        (m[:, None] < M) & (k[None, :] < K),
        other=0,
    ).to(dtype)
    b = tl.load(
        B + n[:, None] * BN + k[None, :] * BK,
        (o[:, None] < M * N) & (k[None, :] < K),
        other=0,
    ).to(dtype)
    v = tl.sum(a * b, 1)
    if SPLIT:
        tl.store(P + tl.program_id(1) * M * N + o, v, o < M * N)
    else:
        if BETA != 0:
            bias = tl.load(I + m * IM + n * IN, o < M * N, other=0).to(dtype)
            v = v * ALPHA + bias * BETA
        else:
            v = v * ALPHA
        tl.store(O + m * OM + n * ON, v, o < M * N)


@triton.jit
def _precise_vector_finish(
    P,
    I,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    S: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    o = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    v = tl.load(P + s * M * N + o, s < S, other=0)
    value = tl.sum(v, 0) * ALPHA
    if BETA != 0:
        value += tl.load(I + (o // N) * IM + (o % N) * IN).to(tl.float64) * BETA
    tl.store(O + (o // N) * OM + (o % N) * ON, value)


def _eligible(a, b, alpha=1, beta=1):
    m, k = a.shape
    n = b.shape[1]
    if a.dtype != b.dtype:
        return False
    if a.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if a.dtype == torch.float32:
        if m == 1 and n == 1 and k >= 4096:
            return True
        if n == 1 and m >= 16 and k >= 32 and a.stride(1) == 1:
            return True
        if (m == 1 and k >= 256) or (n == 1 and k >= 4096):
            return True
        if m <= 8 and n <= 256 and k <= 4096:
            return True
        if is_hygon_mmac_arch() and m >= 16 and n >= 16 and k >= 16:
            return True
        if 8 < m <= 64 and 0 < n <= 64 and 0 < k <= 128:
            return True
        return False
    # float16 / bfloat16
    if n == 1 and m >= 16 and k >= 32 and a.stride(1) == 1:
        return True
    if is_hygon_mmac_arch() and 2 <= n <= 16 and m >= 64 and k >= 32:
        return True
    if m <= 8 and n <= 256 and k <= 4096:
        return True
    if (
        a.dtype == torch.bfloat16
        and m >= 1024
        and n >= 256
        and k >= 256
        and is_hygon_mmac_arch()
    ):
        return True
    return False


def _launch(bias, a, b, out, alpha, beta):
    m, k = a.shape
    n = b.shape[1]
    if not m or not n:
        return out
    if k == 0 or alpha == 0:
        if beta == 0:
            out.zero_()
        else:
            out.copy_(bias.broadcast_to((m, n)) * beta)
        return out
    bias_view = bias.broadcast_to((m, n))
    with torch_device_fn.device(a.device):
        # 1. Parallel Split-K dot product for M=1, N=1, large K (FP32)
        if a.dtype == torch.float32 and m == 1 and n == 1 and k >= 4096:
            n_splits = 256 if k >= 262144 else (64 if k >= 32768 else 16)
            partial = torch.empty((n_splits,), dtype=torch.float64, device=a.device)
            _dot_splitk_fp32[(n_splits,)](
                a,
                b,
                partial,
                k,
                a.stride(1),
                b.stride(0),
                N_SPLITS=n_splits,
                BLOCK_K=1024,
                num_warps=4,
            )
            _dot_splitk_finish[(1,)](
                partial,
                bias_view,
                out,
                ALPHA=alpha,
                BETA=beta,
                N_SPLITS=n_splits,
                num_warps=2 if n_splits >= 64 else 1,
            )
            return out

        # 2. Coalesced tall-skinny GEMV for N=1, AK=1, moderate K (FP32/BF16/FP16)
        if n == 1 and m >= 16 and 32 <= k <= 1024 and a.stride(1) == 1:
            if m <= 128:
                bm, warps = 1, 1
            elif m <= 4096:
                bm, warps = 4, 2
            else:
                bm, warps = 16, 4
            bk = min(256, max(32, triton.next_power_of_2(k)))
            _tall_gemv_n1[(triton.cdiv(m, bm),)](
                a,
                b,
                bias_view,
                out,
                m,
                k,
                a.stride(0),
                b.stride(0),
                bias_view.stride(0),
                out.stride(0),
                ALPHA=alpha,
                BETA=beta,
                BM=bm,
                BK=bk,
                num_warps=warps,
                num_stages=1,
            )
            return out

        # 3. Narrow-N (2 <= N <= 16) tall MMAC for BF16/FP16/FP32
        if is_hygon_mmac_arch() and 2 <= n <= 16 and m >= 64 and k >= 32:
            bm = 64 if m >= 4096 else 32
            bk = 64 if a.dtype != torch.float32 else 32
            _tall_gemm_narrow_n[(triton.cdiv(m, bm),)](
                a,
                b,
                bias_view,
                out,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                *bias_view.stride(),
                *out.stride(),
                ALPHA=alpha,
                BETA=beta,
                BM=bm,
                BK=bk,
                num_warps=4,
                num_stages=2,
                matrix_instr_nonkdim=16,
                kpack=2 if a.dtype != torch.float32 else 1,
            )
            return out

        # 4. Wide-K row-vector (M=1, K>=256) or N=1 large-K fallback
        if a.dtype == torch.float32 and (
            (m == 1 and k >= 256) or (n == 1 and k >= 4096)
        ):
            if use_fp32_row_vector(bias, a, b, out, alpha, beta):
                _gemv[(triton.cdiv(n, 4),)](
                    a,
                    b,
                    bias,
                    out,
                    m,
                    n,
                    k,
                    *a.stride(),
                    *b.stride(),
                    *bias_view.stride(),
                    *out.stride(),
                    ALPHA=alpha,
                    BETA=beta,
                    BO=4,
                    RK=1024,
                    num_warps=4,
                )
                return out

            bo = 1 if m == 1 else 4
            rk = min(triton.next_power_of_2(k), 4096)
            parts = triton.cdiv(k, rk)
            partial = (
                torch.empty((parts, m * n), dtype=torch.float64, device=a.device)
                if parts > 1
                else out
            )
            _precise_vector[(triton.cdiv(m * n, bo), parts)](
                a,
                b,
                bias,
                out,
                partial,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                *bias_view.stride(),
                *out.stride(),
                alpha,
                beta,
                bo,
                rk,
                parts > 1,
                True,
                num_warps=8 if m == 1 and k >= 4096 else 4,
                enable_fp_fusion=False,
            )
            if parts > 1:
                _precise_vector_finish[(m * n,)](
                    partial,
                    bias,
                    out,
                    m,
                    n,
                    parts,
                    *bias_view.stride(),
                    *out.stride(),
                    alpha,
                    beta,
                    triton.next_power_of_2(parts),
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            return out

        # 5. BF16 MMAC large GEMM
        if (
            a.dtype == b.dtype == out.dtype == torch.bfloat16
            and m >= 1024
            and n >= 256
            and k >= 256
            and is_hygon_mmac_arch()
        ):

            def _bf16_grid(META):
                return (triton.cdiv(m, META["BM"]) * triton.cdiv(n, META["BN"]),)

            _bf16_mmac_addmm_tuned[_bf16_grid](
                a,
                b,
                bias_view,
                out,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                *bias_view.stride(),
                *out.stride(),
                ALPHA=alpha,
                BETA=beta,
                EVEN_K=(k % 64 == 0),
                BIAS_1D=(bias_view.stride(0) == 0),
                matrix_instr_nonkdim=16,
                kpack=2,
                num_ldmatrixes=0,
            )
            return out

        # 6. FP32 MMAC (Split-K when output tiles are scarce relative to 64 CUs)
        if (
            a.dtype == b.dtype == out.dtype == torch.float32
            and m >= 16
            and n >= 16
            and k >= 16
            and is_hygon_mmac_arch()
        ):
            if try_launch_aligned_tf32_addmm(bias, a, b, out, alpha, beta):
                return out

            bm_sk = 32
            bn_sk = 32 if n <= 64 else 64
            tiles_sk = triton.cdiv(m, bm_sk) * triton.cdiv(n, bn_sk)
            use_sk = (
                (tiles_sk < 32 and k >= 256) or (tiles_sk <= 52 and k >= 1024)
            ) and m * n <= 262144
            if use_sk:
                split_k = min(8, max(2, triton.cdiv(128, max(1, tiles_sk))))
                # Round split_k to power of 2 in {2, 4, 8}
                split_k = 8 if split_k >= 6 else (4 if split_k >= 3 else 2)
                while split_k > 1 and triton.cdiv(k, 32) < split_k * 2:
                    split_k //= 2
                if split_k >= 2:
                    partial = torch.empty(
                        (split_k, m, n), dtype=torch.float32, device=a.device
                    )
                    _fp32_mmac_splitk[(tiles_sk, split_k)](
                        a,
                        b,
                        partial,
                        m,
                        n,
                        k,
                        *a.stride(),
                        *b.stride(),
                        BM=bm_sk,
                        BN=bn_sk,
                        BK=32,
                        SPLIT_K=split_k,
                        num_warps=4,
                        num_stages=2,
                        matrix_instr_nonkdim=16,
                        kpack=1,
                    )
                    _splitk_bias_reduce[(triton.cdiv(m * n, 256),)](
                        partial,
                        bias_view,
                        out,
                        m,
                        n,
                        *bias_view.stride(),
                        *out.stride(),
                        ALPHA=alpha,
                        BETA=beta,
                        SPLIT_K=split_k,
                        BLOCK=256,
                        num_warps=4,
                    )
                    return out

            bias_1d = bias_view.stride(0) == 0
            if k <= 32:
                bm_k32 = 32 if m <= 256 else 64
                bn_k32 = 32
                _fp32_mmac_k32[(triton.cdiv(m, bm_k32) * triton.cdiv(n, bn_k32),)](
                    a,
                    b,
                    bias_view,
                    out,
                    m,
                    n,
                    k,
                    *a.stride(),
                    *b.stride(),
                    *bias_view.stride(),
                    *out.stride(),
                    ALPHA=alpha,
                    BETA=beta,
                    BIAS_1D=bias_1d,
                    BM=bm_k32,
                    BN=bn_k32,
                    num_warps=2,
                    num_stages=1,
                    matrix_instr_nonkdim=16,
                    kpack=1,
                )
                return out

            def _fp32_grid(META):
                return (triton.cdiv(m, META["BM"]) * triton.cdiv(n, META["BN"]),)

            is_shortk = k < 256
            kern = _fp32_mmac_addmm_shortk if is_shortk else _fp32_mmac_addmm
            even_k = k % 32 == 0
            kern[_fp32_grid](
                a,
                b,
                bias_view,
                out,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                *bias_view.stride(),
                *out.stride(),
                ALPHA=alpha,
                BETA=beta,
                EVEN_K=even_k,
                BIAS_1D=bias_1d,
                matrix_instr_nonkdim=16,
                kpack=1,
                num_ldmatrixes=1,
            )
            return out

        # 7. Tiny GEMV fallback
        bo = 8 if m > 8 else 4
        _gemv[(triton.cdiv(m * n, bo),)](
            a,
            b,
            bias,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            *bias_view.stride(),
            *out.stride(),
            alpha,
            beta,
            bo,
            triton.next_power_of_2(max(1, k)),
            num_warps=4,
        )
    return out


def _inputs_contract_ok(bias, a, b, alpha, beta):
    return (
        a.ndim == 2
        and b.ndim == 2
        and bias.dtype == a.dtype == b.dtype
        and bias.device == a.device == b.device
        and type(alpha) in (int, float, bool)
        and type(beta) in (int, float, bool)
    )


def addmm(bias, a, b, *, beta=1, alpha=1):
    if not _inputs_contract_ok(bias, a, b, alpha, beta):
        return _upstream_addmm(bias, a, b, beta=beta, alpha=alpha)
    m, n, _ = _validate_addmm_shapes(bias, a, b)
    if bias.dtype == torch.float32 and use_precise_vector(a, b):
        return _upstream_addmm(bias, a, b, beta=beta, alpha=alpha)
    if not _eligible(a, b, alpha, beta):
        return _upstream_addmm(bias, a, b, beta=beta, alpha=alpha)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    if a.dtype == torch.bfloat16 and _try_bw1100_bf16(bias, a, b, out, alpha, beta):
        return out
    return _launch(bias, a, b, out, alpha, beta)


def addmm_out(bias, a, b, *, beta=1, alpha=1, out=None):
    if (
        out is None
        or not _inputs_contract_ok(bias, a, b, alpha, beta)
        or out.dtype != a.dtype
        or out.device != a.device
        or tuple(out.shape) != (a.shape[0], b.shape[1])
        or any(torch._C._overlaps(out, t) for t in (bias, a, b))
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (bias, a, b, out)))
    ):
        return _upstream_addmm_out(bias, a, b, beta=beta, alpha=alpha, out=out)
    _validate_addmm_shapes(bias, a, b)
    if bias.dtype == torch.float32 and use_precise_vector(a, b):
        return _upstream_addmm_out(bias, a, b, beta=beta, alpha=alpha, out=out)
    if not _eligible(a, b, alpha, beta):
        return _upstream_addmm_out(bias, a, b, beta=beta, alpha=alpha, out=out)
    return _launch(bias, a, b, out, alpha, beta)
