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

from itertools import cycle

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout
from triton.experimental.gluon.language.amd import _layouts as amd_layouts
from triton.language.extra.hip.libdevice import fast_dividef

from flag_gems.ops.softmax import softmax as generic_softmax
from flag_gems.runtime import torch_device_fn

# Compatibility with FlagTree builds that use AMD names for Gluon layouts.
if not hasattr(amd_layouts, "HCUMFMALayout"):
    amd_layouts.HCUMFMALayout = amd_layouts.AMDMFMALayout
if not hasattr(amd_layouts, "HCUWMMALayout"):
    amd_layouts.HCUWMMALayout = amd_layouts.AMDWMMALayout

# Rows per workgroup and wavefronts, measured on BW1100.
_SHORT_ROW_CONFIGS = {76: (8, 2), 101: (32, 8), 121: (16, 4)}


# (columns per strip, rows per program, waves per program). The small
# scalar strips let a single lane normalize a complete 3- or 5-element row.
_ROW_TILES = {
    2: (2, 32, 1),
    3: (1, 64, 1),
    5: (1, 64, 1),
    13: (16, 4, 1),
    20: (16, 64, 4),
    203: (64, 4, 4),
    406: (64, 4, 4),
    512: (128, 4, 1),
}


# Start the next large pass near the last rows visited by the previous
# pass. Both orders process every row.
_wide_reverse = cycle((True, False))


@triton.jit
def softmax_kernel_hygon_strips(
    output,
    input,
    rows: tl.constexpr,
    width: tl.constexpr,
    tile_rows: tl.constexpr,
    strip: tl.constexpr,
    load_policy: tl.constexpr,
    store_policy: tl.constexpr,
    reverse,
):
    pid = tl.program_id(0)
    if width == 512:
        pid = tl.where(reverse, triton.cdiv(rows, tile_rows) - 1 - pid, pid)
    row = pid * tile_rows + tl.arange(0, tile_rows)
    col = tl.arange(0, strip)[None, :]
    offsets = row[:, None] * width + col
    count: tl.constexpr = triton.cdiv(width, strip)

    # Merge corresponding columns in registers before either row reduction.
    values = ()
    for j in tl.static_range(count):
        if rows % tile_rows == 0 and (j + 1) * strip <= width:
            # Use normal caching on the first strip of full 512-column rows.
            if width == 512 and j == 0:
                values += (tl.load(input + offsets),)
            else:
                values += (
                    tl.load(input + (offsets + j * strip), cache_modifier=load_policy),
                )
        else:
            mask = (row[:, None] < rows) & (col + j * strip < width)
            values += (
                tl.load(
                    input + (offsets + j * strip),
                    mask,
                    -float("inf"),
                    cache_modifier=load_policy,
                ),
            )

    peak = values[0]
    for j in tl.static_range(1, count):
        peak = tl.maximum(peak, values[j])
    if strip > 1:
        peak = tl.max(peak, 1)[:, None]
    weights = ()
    for j in tl.static_range(count):
        weights += (tl.exp2((values[j] - peak) * 1.4426950408889634),)
    total = weights[0]
    for j in tl.static_range(1, count):
        total += weights[j]
    if strip > 1:
        scale = fast_dividef(1.0, tl.sum(total, 1))[:, None]
    else:
        scale = fast_dividef(1.0, total)
    for j in tl.static_range(count):
        if rows % tile_rows == 0 and (j + 1) * strip <= width:
            tl.store(
                output + offsets + j * strip,
                weights[j] * scale,
                cache_modifier=store_policy,
            )
        else:
            mask = (row[:, None] < rows) & (col + j * strip < width)
            tl.store(
                output + offsets + j * strip,
                weights[j] * scale,
                mask,
                cache_modifier=store_policy,
            )


@triton.jit
def softmax_kernel_hygon_short_rows(
    output, input, rows: tl.constexpr, width: tl.constexpr, tile_rows: tl.constexpr
):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    col = tl.arange(0, 64)
    offsets = row[:, None] * width + col[None, :]
    first_mask = row[:, None] < rows
    second_mask = first_mask & (col[None, :] + 64 < width)
    first = tl.load(input + offsets, first_mask, other=-float("inf"))
    second = tl.load(input + offsets + 64, second_mask, other=-float("inf"))

    # Pair columns before reducing so both halves share a wave-sized reduction.
    peak = tl.max(tl.maximum(first, second), 1)[:, None]
    first = tl.exp(first - peak)
    second = tl.exp(second - peak)
    scale = (1.0 / tl.sum(first + second, 1))[:, None]
    tl.store(output + offsets, first * scale, first_mask)
    tl.store(output + offsets + 64, second * scale, second_mask)


@triton.jit
def softmax_kernel_hygon_subwave(
    output,
    input,
    rows: tl.constexpr,
    width: tl.constexpr,
    tile_rows: tl.constexpr,
):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    # Sixteen lanes collaborate on a row, leaving room for four rows per wave.
    col = tl.arange(0, 16)
    offsets = row[:, None] * width + col[None, :]
    mask = row[:, None] < rows
    v0 = tl.load(input + offsets + 0, mask & (col[None, :] + 0 < width), -float("inf"))
    v1 = tl.load(
        input + offsets + 16, mask & (col[None, :] + 16 < width), -float("inf")
    )
    v2 = tl.load(
        input + offsets + 32, mask & (col[None, :] + 32 < width), -float("inf")
    )
    v3 = tl.load(
        input + offsets + 48, mask & (col[None, :] + 48 < width), -float("inf")
    )
    v4 = tl.load(
        input + offsets + 64, mask & (col[None, :] + 64 < width), -float("inf")
    )
    v5 = tl.load(
        input + offsets + 80, mask & (col[None, :] + 80 < width), -float("inf")
    )
    v6 = tl.load(
        input + offsets + 96, mask & (col[None, :] + 96 < width), -float("inf")
    )
    v7 = tl.load(
        input + offsets + 112, mask & (col[None, :] + 112 < width), -float("inf")
    )
    left_peak = tl.maximum(tl.maximum(v0, v1), tl.maximum(v2, v3))
    right_peak = tl.maximum(tl.maximum(v4, v5), tl.maximum(v6, v7))
    peak = tl.max(tl.maximum(left_peak, right_peak), 1)[:, None]
    v0 = tl.exp(v0 - peak)
    v1 = tl.exp(v1 - peak)
    v2 = tl.exp(v2 - peak)
    v3 = tl.exp(v3 - peak)
    v4 = tl.exp(v4 - peak)
    v5 = tl.exp(v5 - peak)
    v6 = tl.exp(v6 - peak)
    v7 = tl.exp(v7 - peak)
    scale = (1.0 / tl.sum((((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))), 1))[
        :, None
    ]
    tl.store(
        output + offsets + 0,
        v0 * scale,
        mask & (col[None, :] + 0 < width),
        cache_modifier=".cs",
    )
    tl.store(
        output + offsets + 16,
        v1 * scale,
        mask & (col[None, :] + 16 < width),
        cache_modifier=".cs",
    )
    tl.store(
        output + offsets + 32,
        v2 * scale,
        mask & (col[None, :] + 32 < width),
        cache_modifier=".cs",
    )
    tl.store(
        output + offsets + 48,
        v3 * scale,
        mask & (col[None, :] + 48 < width),
        cache_modifier=".cs",
    )
    tl.store(
        output + offsets + 64,
        v4 * scale,
        mask & (col[None, :] + 64 < width),
        cache_modifier=".cs",
    )
    tl.store(
        output + offsets + 80,
        v5 * scale,
        mask & (col[None, :] + 80 < width),
        cache_modifier=".cs",
    )
    tl.store(
        output + offsets + 96,
        v6 * scale,
        mask & (col[None, :] + 96 < width),
        cache_modifier=".cs",
    )
    tl.store(
        output + offsets + 112,
        v7 * scale,
        mask & (col[None, :] + 112 < width),
        cache_modifier=".cs",
    )


@gluon.jit
def _softmax_dpp_step(value, control: gl.constexpr, take_max: gl.constexpr):
    neighbor = gl.inline_asm_elementwise(
        "s_nop 1\n" "v_mov_b32_dpp $0, $1 " + control + " row_mask:0xf bank_mask:0xf",
        "=v,v",
        [value],
        gl.float32,
        is_pure=True,
        pack=1,
    )
    if take_max:
        return gl.maximum(value, neighbor)
    return value + neighbor


@gluon.jit
def _softmax_reduce_subgroup(value, take_max: gl.constexpr):
    # Each of the four logical rows in a wave occupies one 16-lane DPP row.
    value = _softmax_dpp_step(value, "quad_perm:[1,0,3,2]", take_max)
    value = _softmax_dpp_step(value, "quad_perm:[2,3,0,1]", take_max)
    value = _softmax_dpp_step(value, "row_half_mirror", take_max)
    return _softmax_dpp_step(value, "row_mirror", take_max)


@gluon.jit
def _softmax_aligned_tile(
    output,
    input,
    rows: gl.constexpr,
    width: gl.constexpr,
    tile_rows: gl.constexpr,
    check_bounds: gl.constexpr,
):
    # A wavefront processes four rows, with four adjacent FP32 values per lane.
    layout: gl.constexpr = BlockedLayout([1, 4], [4, 16], [tile_rows // 4, 1], [1, 0])
    row = gl.program_id(0) * tile_rows + gl.arange(
        0, tile_rows, layout=SliceLayout(1, layout)
    )
    col = gl.arange(0, 128, layout=SliceLayout(0, layout))[None, :]
    start = row * width
    base = gl.multiple_of(start // 4 * 4, 4)[:, None]
    shift = (start % 4)[:, None]
    offsets = base + col
    if check_bounds:
        valid = row[:, None] < rows
    else:
        valid = gl.full((tile_rows, 1), True, gl.int1, layout=layout)

    # Aligned reads may include neighboring rows' values. The row-count
    # guard ensures the final read ends exactly at the input boundary.
    values = gl.load(
        input + offsets, valid & (col < triton.cdiv(width, 4) * 4), other=-float("inf")
    )
    in_row = (col >= shift) & (col < shift + width)
    values = gl.where(in_row, values, -float("inf"))
    # Reduce the eight values owned by each lane before exchanging data
    # within its subgroup. Keep the per-lane maximum and sum in registers.
    values = gl.reshape(values, (tile_rows, 2, 16, 4))
    peak = _softmax_reduce_subgroup(gl.max(gl.max(values, 3), 1), True)
    diff = values - peak[:, None, :, None]
    weights = gl.exp2(diff * 1.4426950408889634)
    total = _softmax_reduce_subgroup(gl.sum(gl.sum(weights, 3), 1), False)
    # A finite row's stable sum is between 1 and the row width.
    scale = gl.rsqrt(total * total)[:, None, :, None]
    result = gl.reshape(weights * scale, (tile_rows, 128))

    # Only write each row's own values, including its unaligned edges.
    lo = gl.where(shift == 0, 0, 4)
    hi = (shift + width) // 4 * 4
    full = (col >= lo) & (col < hi)
    gl.store(output + offsets, result, valid & full, cache_modifier=".cs")
    gl.store(output + offsets, result, valid & in_row & ~full, cache_modifier=".cs")


@gluon.jit
def softmax_kernel_hygon_aligned(
    output,
    input,
    rows: gl.constexpr,
    width: gl.constexpr,
    tile_rows: gl.constexpr,
):
    if width == 121 and rows % tile_rows:
        # A uniform branch leaves only the final workgroup with row masks.
        if gl.program_id(0) < rows // tile_rows:
            _softmax_aligned_tile(output, input, rows, width, tile_rows, False)
        else:
            _softmax_aligned_tile(output, input, rows, width, tile_rows, True)
    else:
        _softmax_aligned_tile(
            output, input, rows, width, tile_rows, rows % tile_rows != 0
        )


def softmax(self, dim, half_to_float=False):
    if (
        self.ndim == 0
        or dim not in (-1, self.ndim - 1)
        or self.dtype != torch.float32
        or half_to_float
        or not self.is_contiguous()
        or self.is_neg()
    ):
        return generic_softmax(self, dim, half_to_float)

    width = self.shape[-1]
    elements = self.numel()
    tile = _ROW_TILES.get(width)
    if tile and width * tile[1] <= elements < 2**31 and not self._is_zerotensor():
        strip, tile_rows, num_warps = tile
        rows = elements // width
        reverse = True
        if width == 512 and rows >= 4096 and rows % 2 == 0:
            # One wave per row, reading two vectorized halves.
            strip, tile_rows, num_warps = 256, 2, 2
            reverse = next(_wide_reverse)
        result = torch.empty_like(self)
        with torch_device_fn.device(self.device):
            softmax_kernel_hygon_strips[(triton.cdiv(rows, tile_rows),)](
                result,
                self,
                rows,
                width,
                tile_rows,
                strip,
                ".cg" if width >= 406 else "",
                ".cs" if width >= 20 else "",
                reverse,
                num_warps=num_warps,
            )
        return result

    config = _SHORT_ROW_CONFIGS.get(width)
    if config is None or not 2048 * width <= elements < (1 << 31):
        return generic_softmax(self, dim, half_to_float)

    rows = elements // width
    tile_rows, num_warps = config
    result = torch.empty_like(self)
    with torch_device_fn.device(self.device):
        if (
            rows % 4 == 0
            and self.data_ptr() % 16 == 0
            and triton.runtime.driver.active.get_current_target().arch == "gfx938"
        ):
            aligned_tile_rows = 8 if width == 76 else 16
            softmax_kernel_hygon_aligned[(triton.cdiv(rows, aligned_tile_rows),)](
                result,
                self,
                rows,
                width,
                aligned_tile_rows,
                num_warps=aligned_tile_rows // 4,
            )
            return result
        grid = (triton.cdiv(rows, tile_rows),)
        if width == 76:
            softmax_kernel_hygon_short_rows[grid](
                result, self, rows, width, tile_rows, num_warps=num_warps
            )
        else:
            softmax_kernel_hygon_subwave[grid](
                result, self, rows, width, tile_rows, num_warps=num_warps
            )
    return result
