# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util

if importlib.util.find_spec("mslk.fb") is not None:
    from mslk.fb.mslk.attention.flash_attn import flash_attn_func as _flash_attn_func
    from mslk.fb.mslk.attention.flash_attn.interface import (
        flash_attn_combine,
        FlashAttnFunc,
        mslk_flash_attn_bwd as _flash_attn_bwd,
        mslk_flash_attn_decode as _flash_attn_decode,
        mslk_flash_attn_fwd as _flash_attn_fwd,
    )
else:
    from flash_attn.cute.interface import (
        _flash_attn_bwd,
        _flash_attn_fwd,
        flash_attn_combine,
        flash_attn_func as _flash_attn_func,
        FlashAttnFunc,
    )

    _flash_attn_decode = None

flash_attn_func = _flash_attn_func
