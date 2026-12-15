# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout

from flag_gems.ops.copy import copy_ as default_copy_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_current_device = getattr(torch_device_fn, "current_device", None)
_FLOAT8_E8M0FNU = getattr(torch, "float8_e8m0fnu", None)
_NARROW_INT_DTYPES = (torch.int8, torch.uint8, torch.int16)
_FLAT_MAX_ELEMS = 2**31 - 1 - 4096
# Empirically validated on Hygon BW1100: row-per-program copy requires R >= 1024
# to avoid under-utilized blocks on short inner runs.
_MIN_ROW_COPY_RUN = 1024
_MIN_TRANSPOSE_ELEMS = 65536


@libentry()
@triton.jit
def _flat_cast_peeled_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    n_full_blocks,
    BLOCK_SIZE: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    """1D flat copy/cast with unmasked 128-bit main body and peeled tail block.

    Splitting full blocks from the single tail block prevents FlagTree/Triton
    from downgrading masked loads/stores to scalar instructions when n_elements
    is not divisible by 4/8.
    """
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    if pid < n_full_blocks:
        offsets = base + tl.arange(0, BLOCK_SIZE)
        tl.multiple_of(offsets, 8)
        val = tl.load(src_ptr + offsets)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + offsets, val)
    else:
        offsets = base + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        val = tl.load(src_ptr + offsets, mask=mask)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + offsets, val, mask=mask)


@libentry()
@triton.jit
def _fp32_to_bf16_vec_kernel(
    src_u32_ptr,
    dst_u32_ptr,
    n_pairs,
    n_full_blocks,
    BLOCK_PAIRS: tl.constexpr,
):
    """Vectorized paired FP32 -> BF16 cast with IEEE RNE rounding.

    Loads contiguous 2*BLOCK_PAIRS uint32 words, splits even/odd lanes,
    applies integer RNE rounding (preserving quiet NaNs), and writes packed
    32-bit pairs to eliminate 16-bit store pressure on mid-sized tensors.
    """
    pid = tl.program_id(0)
    base = pid * BLOCK_PAIRS
    if pid < n_full_blocks:
        offs2 = base * 2 + tl.arange(0, BLOCK_PAIRS * 2)
        tl.multiple_of(offs2, 8)
        raw = tl.load(src_u32_ptr + offs2)
        b0, b1 = tl.split(tl.reshape(raw, (BLOCK_PAIRS, 2)))
        r0 = 0x7FFF + ((b0 >> 16) & 1)
        r1 = 0x7FFF + ((b1 >> 16) & 1)
        q0 = tl.where(
            (b0 & 0x7FFFFFFF) > 0x7F800000, (b0 >> 16) | 0x0040, (b0 + r0) >> 16
        )
        q1 = tl.where(
            (b1 & 0x7FFFFFFF) > 0x7F800000, (b1 >> 16) | 0x0040, (b1 + r1) >> 16
        )
        packed = (q0 & 0xFFFF) | ((q1 & 0xFFFF) << 16)
        p = base + tl.arange(0, BLOCK_PAIRS)
        tl.multiple_of(p, 4)
        tl.store(dst_u32_ptr + p, packed)
    else:
        offs2 = base * 2 + tl.arange(0, BLOCK_PAIRS * 2)
        mask2 = offs2 < (n_pairs * 2)
        raw = tl.load(src_u32_ptr + offs2, mask=mask2, other=0)
        b0, b1 = tl.split(tl.reshape(raw, (BLOCK_PAIRS, 2)))
        r0 = 0x7FFF + ((b0 >> 16) & 1)
        r1 = 0x7FFF + ((b1 >> 16) & 1)
        q0 = tl.where(
            (b0 & 0x7FFFFFFF) > 0x7F800000, (b0 >> 16) | 0x0040, (b0 + r0) >> 16
        )
        q1 = tl.where(
            (b1 & 0x7FFFFFFF) > 0x7F800000, (b1 >> 16) | 0x0040, (b1 + r1) >> 16
        )
        packed = (q0 & 0xFFFF) | ((q1 & 0xFFFF) << 16)
        p = base + tl.arange(0, BLOCK_PAIRS)
        tl.store(dst_u32_ptr + p, packed, mask=(p < n_pairs))


@libentry()
@triton.jit
def _row_copy_1d_kernel(
    src_ptr,
    dst_ptr,
    row_stride,
    R,
    BLOCK_R: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    pid = tl.program_id(0)
    in_base = pid.to(tl.int64) * row_stride
    out_base = pid.to(tl.int64) * R
    n_full = R // BLOCK_R
    for bi in range(0, n_full):
        cols = bi * BLOCK_R + tl.arange(0, BLOCK_R)
        val = tl.load(src_ptr + in_base + cols)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + out_base + cols, val)
    rem_start = n_full * BLOCK_R
    if rem_start < R:
        cols = rem_start + tl.arange(0, BLOCK_R)
        mask = cols < R
        val = tl.load(src_ptr + in_base + cols, mask=mask)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + out_base + cols, val, mask=mask)


@libentry()
@triton.jit
def _row_copy_nd_kernel(
    src_ptr,
    dst_ptr,
    R,
    s0,
    t0,
    s1,
    t1,
    s2,
    t2,
    NDIM_OUTER: tl.constexpr,
    BLOCK_R: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rem = pid
    in_base = tl.zeros((), dtype=tl.int64)
    if NDIM_OUTER >= 3:
        idx2 = rem % s2
        rem = rem // s2
        in_base += idx2 * t2
    if NDIM_OUTER >= 2:
        idx1 = rem % s1
        rem = rem // s1
        in_base += idx1 * t1
    in_base += rem * t0

    out_base = pid * R
    n_full = R // BLOCK_R
    for bi in range(0, n_full):
        cols = bi * BLOCK_R + tl.arange(0, BLOCK_R)
        val = tl.load(src_ptr + in_base + cols)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + out_base + cols, val)
    rem_start = n_full * BLOCK_R
    if rem_start < R:
        cols = rem_start + tl.arange(0, BLOCK_R)
        mask = cols < R
        val = tl.load(src_ptr + in_base + cols, mask=mask)
        if TO_BOOL:
            val = val != 0
        tl.store(dst_ptr + out_base + cols, val, mask=mask)


@libentry()
@triton.jit
def _transpose_2d_lds_kernel(
    src_ptr,
    dst_ptr,
    B,
    M,
    N,
    stride_b,
    stride_m,
    stride_n,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    """2D / batched-2D coalesced LDS transpose copy for S > 1 layouts."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)

    src_ptrs = (
        src_ptr
        + pid_b.to(tl.int64) * stride_b
        + offs_n[:, None].to(tl.int64) * stride_n
        + offs_m[None, :].to(tl.int64) * stride_m
    )
    mask_in = (offs_n[:, None] < N) & (offs_m[None, :] < M)
    tile = tl.load(src_ptrs, mask=mask_in)
    if TO_BOOL:
        tile = tile != 0
    tile_t = tl.trans(tile)

    dst_ptrs = (
        dst_ptr
        + pid_b.to(tl.int64) * (M * N)
        + offs_m[:, None].to(tl.int64) * N
        + offs_n[None, :].to(tl.int64)
    )
    mask_out = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(dst_ptrs, tile_t, mask=mask_out)


def _merge_contiguous(sizes, strides):
    dims = [(sz, st) for sz, st in zip(sizes, strides) if sz != 1]
    if not dims:
        return [1], [1]
    merged_s = []
    merged_t = []
    for sz, st in reversed(dims):
        if merged_s and st == merged_t[-1] * merged_s[-1]:
            merged_s[-1] *= sz
        else:
            merged_s.append(sz)
            merged_t.append(st)
    merged_s.reverse()
    merged_t.reverse()
    return merged_s, merged_t


def _pick_tier_block_warps(n_elements: int, elem_bytes: int):
    total_bytes = n_elements * elem_bytes
    if total_bytes < 64 * 1024:
        return 512, 4
    if total_bytes < 16 * 1024 * 1024:
        return 2048, 4
    return 4096, 8


@triton.jit
def copy_hygon_linear(
    src,
    dst,
    n,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    PLANE_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    MASK_TAIL: tl.constexpr,
    LOAD_CACHE: tl.constexpr,
    STORE_CACHE: tl.constexpr,
    STATIC_SIZE: tl.constexpr,
):
    if STATIC_SIZE:
        n = STATIC_SIZE
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if HEIGHT == 1 and WIDTH == 1:
        j = i * PLANE_STRIDE
    else:
        plane_size: tl.constexpr = HEIGHT * WIDTH
        inner = i % plane_size
        j = (
            (i // plane_size) * PLANE_STRIDE
            + (inner // WIDTH) * ROW_STRIDE
            + inner % WIDTH
        )

    if PLANE_STRIDE == 1 and MASK_TAIL:
        # The full tiles stay vectorized even when the last tile is partial.
        if tl.program_id(0) < n // BLOCK:
            value = tl.load(src + i, cache_modifier=LOAD_CACHE)
            tl.store(dst + i, value, cache_modifier=STORE_CACHE)
        else:
            valid = i < n
            value = tl.load(src + i, valid, other=0, cache_modifier=LOAD_CACHE)
            tl.store(dst + i, value, valid, cache_modifier=STORE_CACHE)
    elif MASK_TAIL:
        valid = i < n
        value = tl.load(src + i, valid, other=0, cache_modifier=LOAD_CACHE)
        tl.store(dst + j, value, valid, cache_modifier=STORE_CACHE)
    else:
        value = tl.load(src + i, cache_modifier=LOAD_CACHE)
        tl.store(dst + j, value, cache_modifier=STORE_CACHE)


@triton.jit
def copy_hygon_rows(
    src,
    dst,
    rows,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    PLANE_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_COLS: tl.constexpr,
):
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.arange(0, TILE_COLS)
    valid = (row[:, None] < rows) & (col[None, :] < WIDTH)
    src_row = row * WIDTH
    dst_row = (row // HEIGHT) * PLANE_STRIDE + (row % HEIGHT) * ROW_STRIDE
    value = tl.load(src + src_row[:, None] + col[None, :], valid, other=0)
    tl.store(dst + dst_row[:, None] + col[None, :], value, valid, cache_modifier=".cs")


@gluon.jit
def copy_hygon_patches(
    src,
    dst,
    planes,
    HEIGHT: gl.constexpr,
    WIDTH: gl.constexpr,
    PLANE_STRIDE: gl.constexpr,
    ROW_STRIDE: gl.constexpr,
    TILE_PLANES: gl.constexpr,
    TILE_ELEMENTS: gl.constexpr,
):
    # Split each 64-lane wavefront across two independent patches.
    layout: gl.constexpr = BlockedLayout([1, 1], [2, 32], [4, 1], [1, 0])
    plane = gl.program_id(0) * TILE_PLANES + gl.arange(
        0, TILE_PLANES, layout=gl.constexpr(SliceLayout(1, layout))
    )
    inner = gl.arange(0, TILE_ELEMENTS, layout=gl.constexpr(SliceLayout(0, layout)))
    valid = (plane[:, None] < planes) & (inner[None, :] < HEIGHT * WIDTH)
    read = plane[:, None] * (HEIGHT * WIDTH) + inner[None, :]
    write = (
        plane[:, None] * PLANE_STRIDE
        + (inner[None, :] // WIDTH) * ROW_STRIDE
        + inner[None, :] % WIDTH
    )
    value = gl.load(src + read, valid, other=0)
    gl.store(dst + write, value, valid, cache_modifier=".cs")


def _destination_layout(dst: torch.Tensor):
    """Describe non-overlapping planes with unit-stride rows, or a strided vector."""
    if dst.is_contiguous():
        return 1, 1, 1, 1

    dims = [(size, stride) for size, stride in zip(dst.shape, dst.stride()) if size > 1]
    if any(stride <= 0 for _, stride in dims):
        return None
    if sum((size - 1) * stride for size, stride in dims) >= 2**31:
        return None

    if len(dims) == 1:
        return 1, 1, dims[0][1], 1

    if len(dims) == 2 and dims[1][1] == 1:
        _, row_stride = dims[0]
        width, _ = dims[1]
        if row_stride >= width:
            return 1, width, row_stride, width

    if len(dims) == 3 and dims[2][1] == 1:
        _, plane_stride = dims[0]
        height, row_stride = dims[1]
        width, _ = dims[2]
        if row_stride >= width and plane_stride >= (height - 1) * row_stride + width:
            return height, width, plane_stride, row_stride

    return None


def _launch_copy(dst, src, n, height, width, plane_stride, row_stride):
    # Small copies use one element per lane. Tiled rows preserve coalescing
    # across short patches, and streaming stores help for larger strided spans.
    if height == width == 9 and 2**17 <= n < 2**20:
        planes = n // (height * width)
        copy_hygon_patches[(triton.cdiv(planes, 8),)](
            src,
            dst,
            planes,
            height,
            width,
            plane_stride,
            row_stride,
            8,
            triton.next_power_of_2(height * width),
            num_warps=4,
        )
        return

    if n >= 2**17 and height > 1 and 4 < width < 8 and (n < 2**20 or width == 7):
        cols = triton.next_power_of_2(width)
        tile_rows = 512 // cols
        rows = n // width
        copy_hygon_rows[(triton.cdiv(rows, tile_rows),)](
            src,
            dst,
            rows,
            height,
            width,
            plane_stride,
            row_stride,
            tile_rows,
            cols,
            num_warps=4,
        )
        return

    store_cache = ".cs" if n >= 2**16 and (plane_stride != 1 or n >= 2**20) else ""
    sparse_vector = height == width == 1 and (plane_stride == 3 or plane_stride >= 256)
    # Medium 3x3 patches benefit from larger workgroups and a static tail.
    medium_patch = height == width == 3 and 2**17 <= n < 2**19
    bypass_l1 = medium_patch or (sparse_vector and 2**16 <= n < 2**19)
    load_cache = ".cg" if bypass_l1 else ""
    if n <= 128 or (dst.dtype == torch.int64 and plane_stride > 1 and n < 2**13):
        block, warps = 64, 1
    elif n < 2**16:
        block, warps = 128, 2
    elif medium_patch or (height == 1 and width >= 64):
        block, warps = 1024, 4
    elif plane_stride == 1:
        block, warps = (
            (512, 4) if dst.dtype == torch.int64 and n >= 2**20 else (1024, 4)
        )
    elif width == 1 and 32 <= plane_stride < 128:
        block, warps = (64, 1) if n < 2**19 else (128, 2)
    elif height > 1 and width <= 3 and n >= 2**19:
        block, warps = 128, 2
    else:
        block, warps = (512, 4) if height > 1 and width >= 7 else (256, 4)

    copy_hygon_linear[(triton.cdiv(n, block),)](
        src,
        dst,
        n,
        height,
        width,
        plane_stride,
        row_stride,
        block,
        n % block != 0,
        load_cache,
        store_cache,
        n if medium_patch else 0,
        num_warps=warps,
    )


def _can_use_fast_hygon(dst: torch.Tensor, src: torch.Tensor) -> bool:
    if not isinstance(src, torch.Tensor):
        return False
    if dst._is_zerotensor() or src._is_zerotensor():
        return False
    if torch._C._is_alias_of(dst, src):
        return False
    if dst.layout != torch.strided or src.layout != torch.strided:
        return False
    if dst.device != src.device or dst.device.type not in ("cuda", "flagos"):
        return False
    if src.is_neg() or dst.is_neg() or src.is_conj() or dst.is_conj():
        return False
    if dst.is_quantized or src.is_quantized:
        return False
    if src.is_complex() or dst.is_complex():
        return False
    if _FLOAT8_E8M0FNU is not None and (
        src.dtype == _FLOAT8_E8M0FNU or dst.dtype == _FLOAT8_E8M0FNU
    ):
        return False
    # Float -> narrow int requires PyTorch int32-intermediate saturation semantics.
    if src.dtype.is_floating_point and dst.dtype in _NARROW_INT_DTYPES:
        return False
    if src.shape != dst.shape:
        return False
    n = dst.numel()
    if n == 0 or n > _FLAT_MAX_ELEMS:
        return False
    return True


def _launch_on_device(device_index, fn):
    if (
        _current_device is None
        or device_index is None
        or _current_device() == device_index
    ):
        fn()
    else:
        with torch_device_fn.device(device_index):
            fn()


def copy(
    template: torch.Tensor, src: torch.Tensor, *, non_blocking: Optional[bool] = False
):
    logger.debug("GEMS_HYGON COPY (functional)")
    out = torch.empty_strided(
        template.size(), template.stride(), dtype=template.dtype, device=template.device
    )
    copy_(out, src, non_blocking=bool(non_blocking))
    return out


def copy_(dst: torch.Tensor, src: torch.Tensor, non_blocking: bool = False):
    if not _can_use_fast_hygon(dst, src):
        return default_copy_(dst, src, non_blocking=non_blocking)

    logger.debug("GEMS_HYGON COPY_")
    n = dst.numel()
    # A dense source can be read linearly even when the destination
    # contains gaps between rows or planes.
    if (
        src.dtype == dst.dtype
        and dst.dtype in (torch.float32, torch.int64)
        and src.is_contiguous()
    ):
        layout = _destination_layout(dst)
        if layout is not None:
            _launch_on_device(
                dst.device.index, lambda: _launch_copy(dst, src, n, *layout)
            )
            return dst

    if not dst.is_contiguous():
        return default_copy_(dst, src, non_blocking=non_blocking)

    to_bool = dst.dtype == torch.bool and src.dtype != torch.bool
    elem_bytes = src.element_size() + dst.element_size()
    device_index = dst.device.index

    merged_s, merged_t = _merge_contiguous(list(src.shape), list(src.stride()))
    R = merged_s[-1]
    S = merged_t[-1]
    outer_s = merged_s[:-1]
    outer_t = merged_t[:-1]

    # 1. Contiguous fast path (also handles leading/trailing size-1 dims)
    if src.is_contiguous() or (not outer_s and S == 1):
        flat_src = src.reshape(-1)
        flat_dst = dst.reshape(-1)
        # Paired vectorized FP32 -> BF16 cast for mid-sized even tensors
        if (
            src.dtype == torch.float32
            and dst.dtype == torch.bfloat16
            and 200_000 <= n <= 4_000_000
            and n % 2 == 0
            and flat_src.data_ptr() % 4 == 0
            and flat_dst.data_ptr() % 4 == 0
        ):
            n_pairs = n // 2
            bp, pw = (512, 2) if n <= 512_000 else (1024, 4)
            n_full_blocks = n_pairs // bp
            grid = (triton.cdiv(n_pairs, bp),)
            _launch_on_device(
                device_index,
                lambda: _fp32_to_bf16_vec_kernel[grid](
                    flat_src.view(torch.uint32),
                    flat_dst.view(torch.uint32),
                    n_pairs,
                    n_full_blocks,
                    BLOCK_PAIRS=bp,
                    num_warps=pw,
                    num_stages=1,
                ),
            )
            return dst

        block, warps = _pick_tier_block_warps(n, elem_bytes)
        extra_kwargs = {}
        # Tail-straggler reduction for mid-sized INT64->FP32 and ~1MB FP32->BF16
        if (
            src.dtype == torch.int64
            and dst.dtype == torch.float32
            and 4_096 <= n <= 4_000_000
        ) or (
            src.dtype == torch.float32
            and dst.dtype == torch.bfloat16
            and 65_536 <= n < 200_000
        ):
            block, warps = 1024, 4
            extra_kwargs = {"num_stages": 1, "allow_flush_denorm": False}
        # Reinterpret same-dtype 4-byte-aligned tensors as int32 for wider traffic
        if (
            src.dtype == dst.dtype
            and src.element_size() < 4
            and (n * src.element_size()) % 4 == 0
            and (src.storage_offset() * src.element_size()) % 4 == 0
            and (dst.storage_offset() * dst.element_size()) % 4 == 0
            and flat_src.data_ptr() % 4 == 0
            and flat_dst.data_ptr() % 4 == 0
        ):
            flat_src = flat_src.view(torch.int32)
            flat_dst = flat_dst.view(torch.int32)
            n_launch = flat_src.numel()
            block, warps = _pick_tier_block_warps(n_launch, 8)
            to_bool = False
        else:
            n_launch = n

        n_full_blocks = n_launch // block
        grid = (triton.cdiv(n_launch, block),)
        _launch_on_device(
            device_index,
            lambda: _flat_cast_peeled_kernel[grid](
                flat_src,
                flat_dst,
                n_launch,
                n_full_blocks,
                BLOCK_SIZE=block,
                TO_BOOL=to_bool,
                num_warps=warps,
                **extra_kwargs,
            ),
        )
        return dst

    # 2. Inner-contiguous (S == 1) row copy with R >= 1024 guard
    if S == 1 and R >= _MIN_ROW_COPY_RUN and 1 <= len(outer_s) <= 3:
        n_rows = math.prod(outer_s)
        block_r = min(triton.next_power_of_2(R), 4096)
        row_warps = 4 if block_r <= 2048 else 8
        flat_dst = dst.reshape(-1)
        if len(outer_s) == 1:
            _launch_on_device(
                device_index,
                lambda: _row_copy_1d_kernel[(n_rows,)](
                    src,
                    flat_dst,
                    outer_t[0],
                    R,
                    BLOCK_R=block_r,
                    TO_BOOL=to_bool,
                    num_warps=row_warps,
                ),
            )
            return dst
        s0, t0 = outer_s[0], outer_t[0]
        s1 = outer_s[1] if len(outer_s) >= 2 else 1
        t1 = outer_t[1] if len(outer_s) >= 2 else 0
        s2 = outer_s[2] if len(outer_s) >= 3 else 1
        t2 = outer_t[2] if len(outer_s) >= 3 else 0
        _launch_on_device(
            device_index,
            lambda: _row_copy_nd_kernel[(n_rows,)](
                src,
                flat_dst,
                R,
                s0,
                t0,
                s1,
                t1,
                s2,
                t2,
                NDIM_OUTER=len(outer_s),
                BLOCK_R=block_r,
                TO_BOOL=to_bool,
                num_warps=row_warps,
            ),
        )
        return dst

    # 3. 2D / Batched-2D coalesced LDS transpose copy for S > 1 layouts
    if S > 1 and n >= _MIN_TRANSPOSE_ELEMS:
        flat_dst = dst.reshape(-1)
        if len(merged_s) == 2 and merged_t[0] == 1:
            M, N = merged_s[0], merged_s[1]
            grid = (triton.cdiv(M, 32), triton.cdiv(N, 32), 1)
            _launch_on_device(
                device_index,
                lambda: _transpose_2d_lds_kernel[grid](
                    src,
                    flat_dst,
                    1,
                    M,
                    N,
                    0,
                    1,
                    merged_t[1],
                    TILE_M=32,
                    TILE_N=32,
                    TO_BOOL=to_bool,
                    num_warps=4,
                ),
            )
            return dst
        if len(merged_s) == 3 and merged_t[1] == 1:
            B, M, N = merged_s[0], merged_s[1], merged_s[2]
            grid = (triton.cdiv(M, 32), triton.cdiv(N, 32), B)
            _launch_on_device(
                device_index,
                lambda: _transpose_2d_lds_kernel[grid](
                    src,
                    flat_dst,
                    B,
                    M,
                    N,
                    merged_t[0],
                    1,
                    merged_t[2],
                    TILE_M=32,
                    TILE_N=32,
                    TO_BOOL=to_bool,
                    num_warps=4,
                ),
            )
            return dst

    return default_copy_(dst, src, non_blocking=non_blocking)
