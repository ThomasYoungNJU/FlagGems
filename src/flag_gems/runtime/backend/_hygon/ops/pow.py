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
import threading
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)
_pow = tl_extra_shim.pow


@pointwise_dynamic(promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func(x, exponent):
    if x.type.element_ty == tl.bfloat16:
        return _pow(x.to(tl.float32), exponent.to(tl.float32))
    elif x.type.element_ty == tl.float16:
        return _pow(x.to(tl.float32), exponent.to(tl.float32))
    else:
        return _pow(x.to(tl.float64), exponent.to(tl.float64))


def pow_tensor_tensor(A, exponent):
    logger.debug("GEMS_HYGON POW_TENSOR_TENSOR")
    return pow_func(A, exponent)


def pow_tensor_tensor_(A, exponent):
    logger.debug("GEMS_HYGON POW_TENSOR_TENSOR_")
    return pow_func(A, exponent, out0=A)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_tensor_scalar(x, exponent):
    if x.type.element_ty == tl.bfloat16:
        return _pow(x.to(tl.float32), exponent.to(tl.float32))
    elif x.type.element_ty == tl.float16:
        return _pow(x.to(tl.float32), exponent.to(tl.float32))
    else:
        return _pow(x.to(tl.float64), exponent.to(tl.float64))


# Cache policy only. Address reuse is a locality hint, never a reason to
# skip loads or computation. Do not keep references to tensors or storage.
_pow_access = threading.local()


def _reverse_if_reused(x, size):
    region = (x.data_ptr(), size)
    previous, reverse = getattr(_pow_access, "last", (None, False))
    if previous != region:
        _pow_access.last = (region, False)
        return None
    _pow_access.last = (region, not reverse)
    return not reverse


@triton.jit
def _pow_small_integer_kernel(
    X,
    Y,
    CUBE: tl.constexpr,
    size,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
    LOAD: tl.constexpr,
    STORE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if MASKED:
        x = tl.load(X + offsets, offsets < size, other=0.0, cache_modifier=LOAD)
    else:
        x = tl.load(X + offsets, cache_modifier=LOAD)
    y = x * x
    if CUBE:
        y = y * x
    if MASKED:
        tl.store(Y + offsets, y, offsets < size, cache_modifier=STORE)
    else:
        tl.store(Y + offsets, y, cache_modifier=STORE)


@triton.jit
def _pow_paired_kernel(X, Y, reverse, CUBE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    pid = tl.where(reverse, tl.num_programs(0) - 1 - pid, pid)
    offsets = pid * (2 * BLOCK) + tl.arange(0, BLOCK)
    # Issue both loads together, using normal caching on one half.
    a = tl.load(X + offsets)
    b = tl.load(X + (offsets + BLOCK), cache_modifier=".cg")
    left = a * a
    right = b * b
    if CUBE:
        left = left * a
        right = right * b
    tl.store(Y + offsets, left, cache_modifier=".cs")
    tl.store(Y + offsets + BLOCK, right, cache_modifier=".cs")


def _pow_small_integer(x, cube):
    size = x.numel()
    device = x.device
    guard = (
        nullcontext()
        if device.index == torch_device_fn.current_device()
        else torch_device_fn.device(device)
    )
    with guard:
        result = torch.empty_like(x)
        # Stream new inputs. On reuse, start at the most recently visited end.
        reverse = None
        if size >= 2**20 and size % 1024 == 0:
            reverse = _reverse_if_reused(x, size)
        if reverse is not None:
            grid = size // 1024
            _pow_paired_kernel[(grid,)](x, result, reverse, cube, 512, num_warps=2)
        else:
            if size <= 4096:
                block, warps, load, store = 64, 1, "", ""
            else:
                block, warps, load, store = 1024, 2, ".cg", ".cs"
            _pow_small_integer_kernel[(triton.cdiv(size, block),)](
                x,
                result,
                cube,
                size,
                size % block != 0,
                block,
                load,
                store,
                num_warps=warps,
            )
    return result


def pow_tensor_scalar(A, exponent):
    logger.debug("GEMS_HYGON POW_TENSOR_SCALAR")
    if (
        type(exponent) in (int, float)
        and exponent in (2, 3)
        and A.dtype == torch.float32
        and A.device.type in ("cuda", "flagos")
        and A.is_contiguous()
        and not A.is_neg()
        and not A._is_zerotensor()
        and 0 < A.numel() < 2**31
    ):
        return _pow_small_integer(A, exponent == 3)
    return pow_func_tensor_scalar(A, exponent)


def pow_tensor_scalar_(A, exponent):
    logger.debug("GEMS_HYGON POW_TENSOR_SCALAR_")
    return pow_func_tensor_scalar(A, exponent, out0=A)


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_scalar_tensor(x, exponent):
    if exponent.type.element_ty == tl.bfloat16:
        return _pow(x.to(tl.float32), exponent.to(tl.float32))
    elif exponent.type.element_ty == tl.float16:
        return _pow(x.to(tl.float32), exponent.to(tl.float32))
    else:
        return _pow(x.to(tl.float64), exponent.to(tl.float64))


def pow_scalar(A, exponent):
    logger.debug("GEMS_HYGON POW_SCALAR")
    return pow_func_scalar_tensor(A, exponent)
