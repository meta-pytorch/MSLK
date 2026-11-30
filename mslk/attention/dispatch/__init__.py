# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Which backend serves each attention op that has more than one, per call.

One module per op: it lists the op's backends, decides which of them can take
a call's arguments, and picks among those from the op's tuning table in
``tables/`` (see :mod:`mslk.aiter.routing`). The op's registered implementation
calls the module; the backends themselves live with their kind.
Importing these modules imports no backend.

Conventions shared by the HSTU ops:

- Calling convention. A routing is called as ``ROUTING(q, **arguments)``:
  ``q`` first, because :class:`~mslk.aiter.routing.OpRouting` reads the device
  from the first argument (the ops' schemas start with integers), and every
  other argument by its schema name. Backends, ``key`` and ``accepts``
  predicates take the same form.
- Forward and backward routings. Each op has a forward and a backward routing
  with the same op name (so :func:`~mslk.aiter.routing.force_backend` and
  ``MSLK_DISABLE_AITER_OPS`` cover both) and the same ``key`` function. By
  default they also share the table, and a backend's ``accepts`` predicate is
  shared by both directions, so the backward may rely on the forward's saved
  outputs (``M``) coming from the same backend, as long as the routing state
  (``force_backend``, environment switches) does not change between them. An
  op may give each direction its own table and default only if every
  backend's backward takes every backend's forward outputs (``hstu_cross``
  does: ``M`` is the base-2 LSE for all of them).
- Saved forward outputs. ``M`` has the shape and dtype the fake
  implementation declares, ``[T, H]`` float32, for every backend. Backwards
  may also get the forward output ``Out``.
- Shapes a table does not cover go to the op's default backend: MSLK's
  backend unless the routing sets ``default``. Empty calls and calls a
  backend's ``accepts`` predicate declines go to MSLK's backend.
- Architecture. Backends decline architectures they do not support through
  their ``accepts`` predicate or by raising, never by computing a wrong result.
"""
