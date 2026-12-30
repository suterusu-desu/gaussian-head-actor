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


def _sample(ear_density=None, *, envelope=True):
    import numpy as np

    from gaussian_head_actor.legacy import surface_field as sf

    # One independent triangle of each type. Two teeth faces distinguish
    # crown from gum. The last three triangles span ear, neck and scalp.
    parts = np.array(
        [
            sf.PART_SKIN,
            sf.PART_LID_UPPER,
            sf.PART_LIP_LOWER,
            sf.PART_EYE_INNER,
            sf.PART_MOUTH_SOCK,
            sf.PART_TEETH_UPPER,
            sf.PART_TEETH_LOWER,
            sf.PART_TONGUE,
            sf.PART_CORNEA,
            sf.PART_SKIN,
            sf.PART_SKIN,
            sf.PART_SKIN,
        ]
    )
    triangles = np.arange(3 * len(parts)).reshape(-1, 3)
    groups = {
        key: np.zeros(triangles.size, bool)
        for key in (
            "teeth",
            "skin",
            "skin_exterior",
            "ears",
            "eye_sockets",
            "eyes",
            "mouth_sock",
            "upper_lip",
            "lower_lip",
        )
    }
    groups["teeth"][triangles[5]] = True
    groups["ears"][triangles[-3]] = True
    groups["skin_exterior"][triangles[-3:]] = True
    groups["skin"] = groups["skin_exterior"].copy()
    weight = np.zeros((1, triangles.size))
    weight[0, triangles[-2]] = 1
    rig = SimpleNamespace(
        F_np=triangles,
        closure=None,
        W_lbs_np=weight,
        G=groups,
        V_rest_np=np.tile([[0.0, 0, 0], [5.0, 0, 0], [0.0, 4, 0]], (len(parts), 1)),
    )
    draw = sf._sample_regions(
        rig,
        parts,
        np.arange(len(parts)) < 9,
        4.0,
        np.random.default_rng(27),
        envelope,
        ear_density=ear_density,
    )
    return parts[draw[0]] == sf.PART_EAR, draw


def test_pinna_density_preserves_support_and_other_samples():
    import numpy as np

    mask, coarse = _sample()
    _, explicit = _sample(4.8)
    other, fine = _sample(19.2)
    assert mask.sum() == 48 and other.sum() == 192
    for ref, before, after in zip(explicit, coarse, fine, strict=True):
        np.testing.assert_array_equal(ref, before)
        np.testing.assert_array_equal(before[~mask], after[~other])
    # Same integrated footprint and optical weight on the refined fold.
    np.testing.assert_allclose(
        np.sum(coarse[3][mask] ** 2 * coarse[4][mask]),
        np.sum(fine[3][other] ** 2 * fine[4][other]),
        rtol=1e-6,
    )


def test_independent_density_requires_a_valid_envelope():
    import pytest

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="density"):
            _sample(bad)
    with pytest.raises(ValueError, match="envelope"):
        _sample(10.0, envelope=False)
