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
from itertools import cycle

import torch
import triton
import triton.language as tl
from triton.language.extra.hip.libdevice import fast_dividef

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_forward(x):
    x_fp32 = x.to(tl.float32)
    y = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    return y


# Alternate traversal so recently accessed cache lines are visited first.
# This only affects scheduling. Both directions cover the entire tensor.
_stripe_reverse = cycle((True, False))


@triton.jit
def silu_hygon_striped_fp32(
    inp,
    out,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
    STRIPES: tl.constexpr,
    GRID: tl.constexpr,
    reverse,
):
    # Each group covers STRIPES adjacent spans of GROUP * BLOCK elements.
    pid = tl.program_id(0)
    pid = tl.where(reverse, GRID - 1 - pid, pid)
    first = (pid // GROUP) * GROUP * STRIPES + pid % GROUP
    index = first * BLOCK + tl.arange(0, BLOCK)
    stride: tl.constexpr = GROUP * BLOCK

    # Issue all reads first, using the normal cache policy on one span.
    values = ()
    for k in tl.static_range(STRIPES):
        offset = index + k * stride
        if k == 0:
            values += (tl.load(inp + offset, cache_modifier=".ca"),)
        else:
            values += (tl.load(inp + offset, cache_modifier=".cg"),)

    log2_e: tl.constexpr = 1.4426950408889634
    for k in tl.static_range(STRIPES):
        x = values[k]
        denominator = 1.0 + tl.exp2(-log2_e * x)
        result = x * fast_dividef(1.0, denominator)
        tl.store(out + index + k * stride, result, cache_modifier=".cs")


@triton.jit
def silu_hygon_contiguous_fp32(
    inp,
    out,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    LOAD: tl.constexpr,
    STORE: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if SIZE % BLOCK == 0:
        x = tl.load(inp + index, cache_modifier=LOAD)
    else:
        x = tl.load(inp + index, index < SIZE, other=0, cache_modifier=LOAD)
    # The sigmoid denominator is at least one for every real input.
    y = x * fast_dividef(1.0, 1.0 + tl.exp(-x))
    if SIZE % BLOCK == 0:
        tl.store(out + index, y, cache_modifier=STORE)
    else:
        tl.store(out + index, y, index < SIZE, cache_modifier=STORE)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_backward_kernel(x, dy):
    dy_fp32 = dy.to(tl.float32)
    x_fp32 = x.to(tl.float32)
    sigma = 1.0 / (1.0 + tl.math.exp(-(x_fp32)))
    dx = dy_fp32 * sigma * (1.0 + x_fp32 * (1.0 - sigma))
    return dx


def silu(self):
    logger.debug("GEMS_HYGON SILU")
    size = self.numel()
    if (
        self.dtype != torch.float32
        or self.device.type not in ("cuda", "flagos")
        or not self.is_contiguous()
        or self.is_neg()
        or self._is_zerotensor()
        or not 0 < size < 2**31 - 8192
    ):
        return silu_forward(self)

    with torch_device_fn.device(self.device):
        output = torch.empty_like(self)
        block_size, group, stripes = 2048, 8, 4
        if size >= 2**20 and size % (block_size * group * stripes) == 0:
            grid = size // (block_size * stripes)
            silu_hygon_striped_fp32[(grid,)](
                self,
                output,
                block_size,
                group,
                stripes,
                grid,
                next(_stripe_reverse),
                num_warps=4,
            )
            return output

        if size <= 2**15:
            block, warps, load, store = 128, 1, "", ""
        elif size >= 2**20 and size % 8192 == 0:
            block, warps, load, store = 8192, 8, ".cg", ".cs"
        else:
            block, warps, load, store = 1024, 4, ".cg", ".cs"
        silu_hygon_contiguous_fp32[(triton.cdiv(size, block),)](
            self, output, size, block, load, store, num_warps=warps
        )
    return output


def silu_backward(grad_output, self):
    logger.debug("GEMS_HYGON SILU_BACKWARD")
    grad_input = silu_backward_kernel(self, grad_output)
    return grad_input


def silu_(A):
    logger.debug("GEMS_HYGON SILU_")
    out = silu_forward(A, out0=A)
    return out
