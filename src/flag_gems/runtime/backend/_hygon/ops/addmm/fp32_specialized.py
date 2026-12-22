# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense FP32 addmm paths for aligned Hygon projection shapes."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ...arch import get_hygon_arch

_TF32_PROJECTION_ROWS = (40960, 49152)
_TF32_PROJECTION_WIDTHS = (
    (1024, 768),
    (1024, 1024),
    (1024, 3072),
    (1024, 4096),
    (4096, 1024),
)


def _matches_fp32_layout(bias, a, b, out, alpha, beta):
    """Check the layout shared by the three projection paths.

    The right operand is a view of contiguous [N, K] weights, exposed to
    ATen as [K, N]. A vector bias is broadcast over rows of the output.
    """
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.dtype != torch.float32
        or not (a.dtype == b.dtype == bias.dtype == out.dtype)
        or a.device.type not in ("cuda", "flagos")
        or not (a.device == b.device == bias.device == out.device)
        or type(alpha) not in (bool, int, float)
        or type(beta) not in (bool, int, float)
        or alpha != 1
        or beta != 1
    ):
        return False

    m, k = a.shape
    n = b.shape[1]
    return (
        b.shape[0] == k
        and bias.shape == (n,)
        and bias.stride() == (1,)
        and a.stride() == (k, 1)
        and b.stride() == (1, k)
        and out.shape == (m, n)
        and out.stride() == (n, 1)
    )


def use_fp32_row_vector(bias, a, b, out, alpha, beta):
    """Select the four-channel FP32 GEMV for a single dense query row."""
    return (
        a.shape == (1, 1024)
        and b.shape == (1024, 1024)
        and _matches_fp32_layout(bias, a, b, out, alpha, beta)
        and get_hygon_arch(device=a.device) == "gfx938"
    )


@triton.jit
def _fp32_k1_addmm(A, W, Bias, Out, N: tl.constexpr, BLOCK_N: tl.constexpr):
    m = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    value = tl.fma(tl.load(A + m), tl.load(W + n), tl.load(Bias + n))
    tl.store(Out + m * N + n, value)


def try_launch_k1_addmm(bias, a, b, out, alpha, beta):
    """Use one FP32 fused multiply-add per output element when K is one."""
    if (
        a.shape not in ((20, 1), (24, 1))
        or b.shape != (1, 1024)
        or not _matches_fp32_layout(bias, a, b, out, alpha, beta)
    ):
        return False

    m, n = out.shape
    block_n = 128
    with torch_device_fn.device(a.device):
        if get_hygon_arch(device=a.device) != "gfx938":
            return False
        _fp32_k1_addmm[(m, n // block_n)](a, b, bias, out, n, block_n)
    return True


@lru_cache(maxsize=8)
def _compiler_accepts_tf32(target):
    backend = triton.compiler.make_backend(target)
    options = backend.parse_options({})
    return "tf32" in options.allowed_dot_input_precisions


def _native_tf32_enabled():
    """Require a gfx938 Triton target and its advertised dot precision.

    The framework policy is read on each call. Compiler capability is
    cached by target and may be absent in older Hygon compiler builds.
    """
    try:
        matmul = torch.backends.cuda.matmul
        if not matmul.allow_tf32:
            return False
        target = triton.runtime.driver.active.get_current_target()
        return target.arch == "gfx938" and _compiler_accepts_tf32(target)
    except (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError):
        return False


@triton.jit
def _aligned_tf32_addmm(
    A,
    W,
    Bias,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Visit the row tiles of one weight tile together to favor cache reuse.
    pid = tl.program_id(0)
    num_m, num_n = M // BM, N // BN
    pids_per_group = GROUP * num_n
    first_m = (pid // pids_per_group) * GROUP
    group_m = tl.minimum(num_m - first_m, GROUP)
    local_pid = pid % pids_per_group
    m = (first_m + local_pid % group_m) * BM + tl.arange(0, BM)
    n = (local_pid // group_m) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)

    # Both operands are contiguous in K in memory. Transpose only the
    # loaded tile of the logical right operand for the dot operation.
    a_ptr = A + m[:, None] * K + k[None, :]
    w_ptr = W + n[:, None] * K + k[None, :]
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(K // BK):
        a = tl.load(a_ptr)
        w = tl.load(w_ptr)
        acc = tl.dot(a, tl.trans(w), acc=acc, input_precision="tf32")
        a_ptr += BK
        w_ptr += BK

    bias = tl.load(Bias + n)
    tl.store(Out + m[:, None] * N + n[None, :], acc + bias[None, :])


def try_launch_aligned_tf32_addmm(bias, a, b, out, alpha, beta):
    """Launch the aligned TF32 projection under the current device guard."""
    m, k = a.shape
    n = b.shape[1]
    if (
        m not in _TF32_PROJECTION_ROWS
        or (k, n) not in _TF32_PROJECTION_WIDTHS
        or not _matches_fp32_layout(bias, a, b, out, alpha, beta)
        or not _native_tf32_enabled()
    ):
        return False

    # The selected shapes have no partial tiles along M, N, or K.
    bm, bn, bk, group = 128, 256, 32, 8
    _aligned_tf32_addmm[(m // bm * (n // bn),)](
        a,
        b,
        bias,
        out,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        group,
        num_warps=4,
        num_stages=1,
        matrix_instr_nonkdim=16,
        kpack=2,
    )
    return True
