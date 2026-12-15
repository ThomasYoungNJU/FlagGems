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


from collections.abc import Sequence

import torch
import triton
import triton.language as tl

from flag_gems.ops.cat import cat as generic_cat
from flag_gems.runtime import torch_device_fn


@triton.jit
def _copy_segment(
    source,
    output,
    tile,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    START: tl.constexpr,
    BLOCK: tl.constexpr,
    LOAD: tl.constexpr,
    STORE: tl.constexpr,
    EVICT: tl.constexpr,
):
    i = tile * BLOCK + tl.arange(0, BLOCK)
    if ROWS == 1:
        j = i + START
    else:
        j = i + (i // WIDTH) * (STRIDE - WIDTH) + START
    size: tl.constexpr = ROWS * WIDTH
    # Keep vector accesses on complete tiles of an uneven segment.
    if size % BLOCK == 0 or tile < size // BLOCK:
        values = tl.load(source + i, cache_modifier=LOAD, eviction_policy=EVICT)
        tl.store(output + j, values, cache_modifier=STORE)
    else:
        valid = i < size
        values = tl.load(
            source + i, valid, other=0, cache_modifier=LOAD, eviction_policy=EVICT
        )
        tl.store(output + j, values, valid, cache_modifier=STORE)


@triton.jit
def cat_hygon_segments(
    a,
    b,
    c,
    out,
    ROWS: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    LOAD: tl.constexpr,
    STORE: tl.constexpr,
    PACKED: tl.constexpr,
    BYTE_TAIL: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    CACHE_TAIL_TILES: tl.constexpr,
):
    first: tl.constexpr = (ROWS * A + BLOCK - 1) // BLOCK
    second: tl.constexpr = (ROWS * B + BLOCK - 1) // BLOCK
    stride: tl.constexpr = A + B + C
    pid = tl.program_id(0)
    if INTERLEAVE:
        pid = (pid % 2) * first + pid // 2
    if PACKED:
        src_a = a.to(tl.pointer_type(tl.int32))
        src_b = b.to(tl.pointer_type(tl.int32))
        dst = out.to(tl.pointer_type(tl.int32))
    else:
        src_a, src_b, dst = a, b, out

    split_cache: tl.constexpr = INTERLEAVE or CACHE_TAIL_TILES > 0
    if pid < first - CACHE_TAIL_TILES:
        _copy_segment(
            src_a,
            dst,
            pid,
            ROWS,
            A,
            stride,
            0,
            BLOCK,
            LOAD,
            STORE,
            "evict_first" if split_cache else "",
        )
    elif CACHE_TAIL_TILES > 0 and pid < first:
        _copy_segment(
            src_a, dst, pid, ROWS, A, stride, 0, BLOCK, ".ca", STORE, "evict_last"
        )
    elif (C == 0 and BYTE_TAIL == 0) or pid < first + second:
        _copy_segment(
            src_b,
            dst,
            pid - first,
            ROWS,
            B,
            stride,
            A,
            BLOCK,
            ".ca" if split_cache else LOAD,
            STORE,
            "evict_last" if split_cache else "",
        )
    elif C:
        _copy_segment(
            c, dst, pid - first - second, ROWS, C, stride, A + B, BLOCK, LOAD, STORE, ""
        )
    elif BYTE_TAIL:
        i = tl.arange(0, 4)
        valid = i < BYTE_TAIL
        v = tl.load(b + B * 4 + i, valid, other=0)
        tl.store(out + (A + B) * 4 + i, v, valid)


@triton.jit
def _copy_odd_pair_segment(
    source,
    output,
    tile,
    SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    START: tl.constexpr,
    BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    RECIPROCAL: tl.constexpr,
    LOAD: tl.constexpr,
    EVICT: tl.constexpr,
):
    i = tile * BLOCK + tl.arange(0, BLOCK)
    row = tl.umulhi(i.to(tl.uint32), RECIPROCAL).to(tl.int32)
    j = i + row * WIDTH + START
    values = tl.load(source + i, cache_modifier=LOAD, eviction_policy=EVICT)
    tl.store(output + j, values, cache_modifier=".cs")

    # Give the partial tile to the first workgroup for this input.
    if tile == 0:
        tail = tl.arange(0, TAIL_BLOCK)
        tail_i = SIZE - SIZE % BLOCK + tail
        tail_j = tail_i + (tail_i // WIDTH) * WIDTH + START
        valid = tail_i < SIZE
        tail_values = tl.load(
            source + tail_i, valid, other=0, cache_modifier=LOAD, eviction_policy=EVICT
        )
        tl.store(output + tail_j, tail_values, valid, cache_modifier=".cs")


@triton.jit
def cat_hygon_odd_pair(
    a,
    b,
    out,
    SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    RECIPROCAL: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // 2
    if pid % 2 == 0:
        _copy_odd_pair_segment(
            a,
            out,
            tile,
            SIZE,
            WIDTH,
            0,
            BLOCK,
            TAIL_BLOCK,
            RECIPROCAL,
            ".cg",
            "evict_first",
        )
    else:
        _copy_odd_pair_segment(
            b,
            out,
            tile,
            SIZE,
            WIDTH,
            WIDTH,
            BLOCK,
            TAIL_BLOCK,
            RECIPROCAL,
            ".ca",
            "evict_last",
        )


@triton.jit
def cat_hygon_output(
    a,
    b,
    c,
    out,
    ROWS: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    width: tl.constexpr = A + B + C
    if TILE_ROWS:
        row = (tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS))[:, None]
        col = tl.arange(0, BLOCK)[None, :]
        i = row * width + col
        valid = (row < ROWS) & (col < width)
    else:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = i // width
        col = i % width
        valid = i < ROWS * width

    pointer = tl.where(col < A, a + row * A + col, b + row * B + col - A)
    if C:
        pointer = tl.where(col < A + B, pointer, c + row * C + col - A - B)
    values = tl.load(pointer, valid, other=0)
    tl.store(out + i, values, valid, cache_modifier=".cs")


@triton.jit
def cat_hygon_transposed_pair(
    a,
    b,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    W: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TW: tl.constexpr,
    STORE: tl.constexpr,
):
    i = (tl.program_id(0) * TM + tl.arange(0, TM))[None, :, None]
    j = (tl.program_id(1) * TN + tl.arange(0, TN))[:, None, None]
    k = tl.arange(0, TW)[None, None, :]
    valid = (i < M) & (j < N) & (k < W)
    src = (j * M + i) * W
    dst = (i * N + j) * (2 * W)
    x = tl.load(a + src + k, valid, other=0)
    y = tl.load(b + 2 * src + k, valid, other=0)
    tl.store(out + dst + k, x, valid, cache_modifier=STORE)
    tl.store(out + dst + W + k, y, valid, cache_modifier=STORE)


def _launch_contiguous(tensors, dim, output):
    first = tensors[0]
    rows = 1 if dim == 0 else first.numel() // first.shape[-1]
    widths = [t.numel() if dim == 0 else t.shape[-1] for t in tensors]
    a, b = tensors[:2]
    c = tensors[2] if len(tensors) == 3 else a
    wa, wb, wc = (*widths, 0)[:3]
    count = rows * (wa + wb + wc)

    if rows > 1 and wc and count >= 2**16:
        if count >= 2**20 and wa + wb + wc < 512:
            tile_rows, block, warps = 4, triton.next_power_of_2(wa + wb + wc), 1
            grid = triton.cdiv(rows, tile_rows)
        else:
            tile_rows, block, warps = 0, 1024 if count >= 2**20 else 512, 4
            grid = triton.cdiv(count, block)
        cat_hygon_output[(grid,)](
            a, b, c, output, rows, wa, wb, wc, block, tile_rows, num_warps=warps
        )
        return

    # Alternate workgroups across the two equal, odd-width inputs.
    interleave = rows > 1 and wc == 0 and wa == wb and wa % 2 != 0 and count >= 2**20

    if interleave and first.dtype == torch.float32:
        block = 1024
        size = rows * wa
        tiles, tail = divmod(size, block)
        scale = 1 << 32
        reciprocal = triton.cdiv(scale, wa)
        # The rounded-up reciprocal gives the exact quotient when its
        # numerator error is strictly less than scale across the input.
        if (
            tiles >= 1024
            and 0 < tail <= block // 2
            and (size - 1) * (reciprocal * wa - scale) < scale
        ):
            cat_hygon_odd_pair[(2 * tiles,)](
                a,
                b,
                output,
                size,
                wa,
                block,
                triton.next_power_of_2(tail),
                reciprocal,
                num_warps=2,
            )
            return
    item_size = first.element_size()
    pack = (
        rows == 1
        and wc == 0
        and (
            (first.dtype == torch.bool and count >= 2**17)
            or (first.dtype == torch.int64 and count >= 2**20)
        )
        and (wa * item_size) % 4 == 0
        and a.data_ptr() % 4 == 0
        and b.data_ptr() % 4 == 0
    )
    tail = 0
    cache_tail_tiles = 0
    load, store = "", ".cs" if count >= 2**17 else ""
    # Copy aligned contiguous segments as raw 32-bit words.
    if pack:
        wa = wa * item_size // 4
        wb, tail = divmod(wb * item_size, 4)
        load = ".cg"
        block = 256 if count < 2**19 else 1024
        warps = 2 if first.dtype == torch.int64 else 4
        # Prioritize a bounded suffix and the smaller input in the device cache.
        if (
            first.dtype == torch.int64
            and wa >= 2**21
            and wb <= 2**19
            and wa % block == 0
        ):
            cache_tail_tiles = (5 * 2**19) // (4 * block)
    elif interleave:
        block, warps, load = 2048, 4, ".cg"
    elif count < 2**12:
        block, warps = 64, 1
    elif count < 2**17:
        block, warps = 256, 1
    elif rows > 1 and count < 2**20:
        block, warps = 2048, 4
    elif first.dtype == torch.int64:
        block, warps = 512, 4
    else:
        block, warps = 1024, 4

    grid = sum(triton.cdiv(rows * width, block) for width in (wa, wb, wc)) + bool(tail)
    cat_hygon_segments[(grid,)](
        a,
        b,
        c,
        output,
        rows,
        wa,
        wb,
        wc,
        block,
        load,
        store,
        pack,
        tail,
        interleave,
        cache_tail_tiles,
        num_warps=warps,
    )


def _is_transposed_pair(tensors, dim):
    if len(tensors) != 2 or dim != 2 or tensors[0].ndim != 3:
        return False
    a, b = tensors
    if a.dtype != torch.float32 or a.shape != b.shape:
        return False
    # Both inputs are physically ordered by N, M, W with different row pitches.
    m, _, w = a.shape
    return (
        w <= 128 and a.stride() == (w, m * w, 1) and b.stride() == (2 * w, 2 * m * w, 1)
    )


def cat(tensors: Sequence[torch.Tensor], dim: int = 0) -> torch.Tensor:
    if len(tensors) not in (2, 3):
        return generic_cat(tensors, dim)

    first = tensors[0]
    rank = first.ndim
    if (
        not -rank <= dim < rank
        or first.device.type not in ("cuda", "flagos")
        or first.dtype not in (torch.float32, torch.bool, torch.int64)
    ):
        return generic_cat(tensors, dim)

    axis = dim % rank
    shape = first.shape
    for t in tensors:
        if (
            t.device != first.device
            or t.dtype != first.dtype
            or t.layout != torch.strided
            or t.ndim != rank
            or t.shape[:axis] != shape[:axis]
            or t.shape[axis + 1 :] != shape[axis + 1 :]
            or t.is_neg()
            or t._is_zerotensor()
            or t.numel() == 0
        ):
            return generic_cat(tensors, dim)

    count = sum(t.numel() for t in tensors)
    if count * max(1, first.element_size() // 4) >= 2**31 - 8192:
        return generic_cat(tensors, dim)

    contiguous = axis in (0, rank - 1) and all(t.is_contiguous() for t in tensors)
    if not contiguous and not _is_transposed_pair(tensors, axis):
        return generic_cat(tensors, dim)

    out_shape = list(shape)
    out_shape[axis] = sum(t.shape[axis] for t in tensors)
    with torch_device_fn.device(first.device):
        output = torch.empty(out_shape, dtype=first.dtype, device=first.device)
        if contiguous:
            _launch_contiguous(tensors, axis, output)
        else:
            m, n, width = shape
            channel_tile = triton.next_power_of_2(width)
            m_tile, n_tile, warps = (4, 4, 1) if channel_tile <= 4 else (4, 8, 4)
            store = ".cs" if count >= 2**17 else ""
            if channel_tile == 16:
                warps = 8
            elif channel_tile >= 32:
                m_tile, n_tile = 4, 4
            cat_hygon_transposed_pair[(triton.cdiv(m, m_tile), triton.cdiv(n, n_tile))](
                tensors[0],
                tensors[1],
                output,
                m,
                n,
                width,
                m_tile,
                n_tile,
                channel_tile,
                store,
                num_warps=warps,
            )
    return output
