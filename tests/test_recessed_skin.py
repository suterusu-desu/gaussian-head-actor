# SPDX-License-Identifier: MIT
"""Synthetic tissue sheets with an inward-facing fold and contact boundaries."""

import numpy as np

from gaussian_head_actor.raw.surface_field import recessed_skin


def test_partial_or_full_recess_gets_its_own_carriers():
    faces = np.arange(3 * 9).reshape(9, 3)
    skin = np.ones(faces.size, bool)
    skin[9] = False
    outside = np.zeros_like(skin)
    outside[:4] = True
    groups = {"skin": skin, "skin_exterior": outside}
    for i, key in enumerate(
        ("eyes", "eye_sockets", "mouth_sock", "upper_lip", "lower_lip")
    ):
        groups[key] = np.arange(faces.size) == 3 * (i + 4)
    m = recessed_skin(faces, groups)
    np.testing.assert_array_equal(
        m, [False, True, True, False, False, False, False, False, False]
    )
    assert groups["skin"].sum() == faces.size - 1
    assert groups["skin_exterior"].sum() == 4
