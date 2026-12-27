# SPDX-License-Identifier: MIT
from types import SimpleNamespace


def test_ear_retirement_depends_on_tissue_and_head_scale():
    import numpy as np

    from gaussian_head_actor.raw.from_bundle import ear_overhang

    eye = np.array([[0.0, 0, 0], [0, 0, 0], [-30, 0, 0], [30, 0, 0]])
    xyz = np.array([[78.0, 2, 1], [71.0, 0, 0], [0, 0, 0], [118, 3, 0]])
    for scale in [0.8, 1.0, 2.0]:
        rig = SimpleNamespace(
            J_rest_np=eye * scale,
            V_rest_np=np.array([[72.0, 1.0, 0.0]]) * scale,
            G={"ears": np.ones(1, dtype=bool)},
        )
        tissue = np.array([0.97, 0.07, 0.95, 0.86])
        actual = ear_overhang(rig, xyz * scale, tissue)
        np.testing.assert_array_equal(actual, [True, False, False, False])
