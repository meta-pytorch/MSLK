# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""When MSLK's backend of an HSTU op runs its FlyDSL kernels."""

import torch


def runs_flydsl(q: torch.Tensor) -> bool:
    """True on ROCm gfx950 with FlyDSL installed (the kernels target gfx950);
    elsewhere MSLK's backend serves the PyTorch reference. Importing this
    module imports no backend."""
    if torch.version.hip is None or not q.is_cuda:
        return False
    if not torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx950"):
        return False
    from mslk.flydsl.common import is_flydsl_available

    return is_flydsl_available()
