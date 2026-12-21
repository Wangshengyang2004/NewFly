# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native quadrotor models and differentiable flight rollouts.

.. experimental::

    Free flight only. Refer to the quadrotor guide for flight conventions.
"""

from ._src.quadrotor import Quadrotor

__all__ = ["Quadrotor"]
