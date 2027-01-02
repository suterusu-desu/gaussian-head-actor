# SPDX-License-Identifier: MIT
"""CPU material tests with disjoint synthetic upper and lower surfaces."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from gaussian_head_actor.legacy import archive, dry_lid
from gaussian_head_actor.legacy import intrinsics
from gaussian_head_actor.legacy.lid_fold import LidFold
from gaussian_head_actor.legacy.optical import OpticalMaterial
from gaussian_head_actor.volumetric.relight.radiometry import SoftboxStudio


def witnesses(n=81):
    x = torch.linspace(-0.25, 0.25, n)
    dye = torch.tensor([[0.17, 0.12, 0.08], [0.42, 0.24, 0.16]])
    rays = []
    for eye, color in enumerate(dye):
        label = torch.full_like(x, eye)
        values = color + 0.16 * x[:, None]
        rays.append(torch.cat([label[:, None], x[:, None], values], 1))
    return torch.cat(rays), dye


def test_dry_estimate_invariant_to_dense_view_sampling():
    clear, _ = witnesses(125)
    dirty = clear.clone()
    dirty[::3, 2:] = 0.98
    views = [clear, clear.flip(0), clear]
    reference = dry_lid.estimate([*views, dirty])
    assert reference.dtype == torch.float32
    for dense in (dirty.repeat_interleave(32, 0), dirty.repeat(32, 1)):
        actual = dry_lid.estimate([*views, dense])
        torch.testing.assert_close(reference, actual, atol=1e-7, rtol=0)


def test_dry_estimate_local_robust_and_repeatable():
    clear, dye = witnesses()
    dirty = clear.clone()
    dirty[::3, 2:] = 0.98
    mixed = [clear, clear.flip(0), dirty, clear]
    fitted = dry_lid.estimate(mixed)
    assert fitted.shape == dry_lid.SHAPE
    assert (fitted[:, 8] < fitted[:, -9]).all()
    torch.testing.assert_close(fitted[:, 32], dye, atol=0.002, rtol=0)
    # Increasing one camera's raster area must not increase its influence.
    mixed[2] = dirty.repeat_interleave(7, 0)
    torch.testing.assert_close(fitted, dry_lid.estimate(mixed), atol=1e-6, rtol=0)
    xy = torch.tensor([0.0, -0.32, 0.5, -0.005])
    y = dry_lid.interpolate(fitted, torch.tensor([1, 0, 1, 0]), xy)
    torch.testing.assert_close(y[0], fitted[1, 32])
    torch.testing.assert_close(y[1], fitted[0, 0])
    torch.testing.assert_close(y[2], fitted[1, -1])
    torch.testing.assert_close(y[3], fitted[0, 31:33].mean(0))


def test_reject_unobserved_side_unstable_or_colocated_inputs():
    rays, _ = witnesses()
    with pytest.raises(ValueError, match="views"):
        dry_lid.estimate([rays, rays])
    with pytest.raises(ValueError, match="each eye"):
        dry_lid.estimate([rays, rays, rays[:81]])
    rays[:, 1] *= 0.07
    with pytest.raises(ValueError, match="extent"):
        dry_lid.estimate([rays] * 3)
    rays[0, 4] = float("nan")
    with pytest.raises(ValueError, match="observation"):
        dry_lid.estimate([rays] * 3)
    direction = torch.tensor([0.0, 0.0, 1.0])
    dirs = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.6, 0.0, -0.8],
            [-0.6, 0.0, -0.8],
            [0.6, 0.0, -0.8],
        ]
    )
    assert list(dry_lid.cameras(dirs, direction, 8)) == [1, 2, 3]
    with pytest.raises(ValueError, match="frontal"):
        list(dry_lid.cameras(dirs[:1], direction, 5))


def fixture():
    centers = torch.tensor([[-30.0, 0, 0], [30.0, 0, 0]])
    corners = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    rest = (centers.repeat(2, 1)[:, None] + corners).reshape(-1, 3)
    rest[6:, 1] += 4
    n = 48
    tri = torch.arange(12).reshape(4, 3).repeat_interleave(12, 0)
    wet = torch.full((n,), 4.75)
    wet[::12] = 0.12
    s = NS(
        tri=tri,
        rest=rest,
        bary=torch.full((n, 3), 1 / 3),
        rig=NS(
            J_rest=torch.cat((centers, centers)), eye_rims=[([5], [11]), ([2], [8])]
        ),
        wet=wet,
        crest=torch.full((n,), 3.0),
    )
    color = torch.full((n, 3), 0.09)
    coat = NS(
        charts=torch.tensor([6, 6, 7, 7]).repeat_interleave(12),
        channels=lambda ids: NS(albedo=color[ids]),
    )
    strip = torch.full(dry_lid.SHAPE, 0.2)
    strip[1] = 0.6
    return s, coat, strip


def test_release_only_local_no_wet_dye_or_energy_leak():
    s, c, strip = fixture()
    initial = LidFold(s, c)
    fold = LidFold(s, c, strip=strip)
    strip.zero_()
    assert fold.strip[0, 0, 0] == 0.2
    torch.testing.assert_close(fold.pigment[::12], initial.pigment[::12])
    assert fold.pigment[1].mean() < fold.pigment[13].mean()
    neutral = fold.pose(s.rest)
    assert not neutral.dilution.any() and not neutral.diffusion.any()
    v = s.rest.clone()
    v[2, 1] *= 4
    f = fold.pose(v)
    assert f.dilution[:12].max() > 0.5
    assert not f.dilution[12:].any()
    assert not f.diffusion[12:24].any()
    assert not f.diffusion[36:].any()
    assert ((f.diffusion >= 0) & (f.diffusion <= 1)).all()
    light = torch.arange(len(s.tri) * 3).view(-1, 3).float() / 50
    terms = {"body": light, "dark": light * 0, "highlight": light * 2}
    original = terms.copy()
    initial.pose(v).distribute(original)
    f.distribute(terms)
    assert not terms["dark"].any()
    # The original fold also exchanges energy within the same-side lower
    # lid. The new estimate may only change the exposed upper surface.
    for name, value in terms.items():
        torch.testing.assert_close(value[12:], original[name][12:], rtol=0, atol=0)
    torch.testing.assert_close(terms["body"][12:24], light[12:24], rtol=0, atol=0)
    torch.testing.assert_close(terms["body"][36:], light[36:], rtol=0, atol=0)
    for key, before in [("body", light), ("highlight", light * 2)]:
        weight = f.sheet.area[:, None]
        torch.testing.assert_close(
            (terms[key] * weight).sum(0), (before * weight).sum(0)
        )


def test_screen_uses_resolved_radiance_for_color_and_registration(monkeypatch):
    support = torch.tensor([[0.9, 0.0, -0.09], [0.0, 0.2, 0.1], [0, 0.8, 0.08]])
    pigment = torch.tensor([[0.18, 0.09, 0.09], [0.1, 0.1, 0.1], [0.4, 0.32, 0.24]])
    calls = []

    def draw(p, columns):
        calls.append(columns.shape[1])
        return columns[None], None

    monkeypatch.setattr(dry_lid.Integration, "camera", lambda *a, **kw: NS(draw=draw))
    out = dry_lid._screen(NS(charts=None), None, (support, pigment), None, None, 3)
    assert calls == [3, 3]
    torch.testing.assert_close(
        out, torch.tensor([[0, -0.1, 0.2, 0.1, 0.1], [1, 0.1, 0.5, 0.4, 0.3]])
    )


def test_fold_archive_versions_and_bounds(tmp_path, monkeypatch):
    class Coat(torch.nn.Module):
        def __init__(self, *args, conserve=True):
            super().__init__()
            self.conserve = conserve
            self.log_scale = self.opacity = torch.zeros(4)

    class Actor:
        def __init__(self, *args):
            self.lid_fold = None

        def enable_lid_fold(self, *, strip=None):
            self.lid_fold = NS(strip=strip)

    surface = NS(binding_id="a" * 64, device="cpu", pose=lambda: None)
    actor = NS(
        surface=surface,
        material=Coat(),
        studio=SoftboxStudio(1),
        eyes=OpticalMaterial(
            torch.full((2, 3, 4, 4), 0.4),
            torch.full((2, 3), 0.5),
            torch.zeros(2, 2),
            torch.zeros(1),
            torch.tensor([0.15]),
            torch.eye(3),
        ),
    )
    monkeypatch.setattr(archive, "Coating", Coat)
    monkeypatch.setattr(archive, "LitActor", Actor)
    old, new = tmp_path / "old.npz", tmp_path / "new.npz"
    actor.lid_fold = NS(strip=None)
    assert archive.save_fit(old, actor)["fold"] == "lid-area/1"
    assert archive.load_fit(old, surface).lid_fold.strip is None
    strip = torch.full(dry_lid.SHAPE, 0.31)
    actor.lid_fold.strip = strip
    assert archive.save_fit(new, actor)["fold"] == "lid-dorsal/1"
    torch.testing.assert_close(archive.load_fit(new, surface).lid_fold.strip, strip)
    for index, value in enumerate(
        [None, np.ones((2, 64, 3)), strip.numpy() * 4, strip.numpy() * np.nan]
    ):
        with np.load(new, allow_pickle=False) as f:
            data = {k: f[k] for k in f if k != "lid_strip"}
        if value is not None:
            data["lid_strip"] = value
        invalid = tmp_path / f"wrong-{index}.npz"
        np.savez(invalid, **data)
        with pytest.raises(ValueError, match="dry lid"):
            archive.load_fit(invalid, surface)


def test_public_finish_and_invalidated_estimate(monkeypatch):
    count = []

    def measure(actor, photos):
        count.append(photos.names)
        return torch.full(dry_lid.SHAPE, 0.22), {"views": 7}

    def enable(*, strip):
        actor.lid_fold = NS(strip=strip)

    monkeypatch.setattr(dry_lid, "calibrate", measure)
    actor = NS(studio=NS(takes=1), lid_fold=None, enable_lid_fold=enable)
    photos = NS(names=["level"])
    monkeypatch.setattr(intrinsics, "_resume", lambda *a: (actor, photos, {}))
    monkeypatch.setattr(intrinsics, "save_fit", lambda path, model, metadata: metadata)
    args = {
        "targets": "matte",
        "originals": "native",
        "out": "result.npz",
        "measure_fold": True,
    }
    with pytest.raises(ValueError, match="one upper lid"):
        intrinsics.finish_neutral("bundle", "actor", "mat", lid_fold=True, **args)
    out = intrinsics.finish_neutral("bundle", "actor", "mat", **args)
    assert out == {"dry_lid": {"views": 7}}
    intrinsics._refresh_fold(actor, photos, out)
    assert count == [["level"], ["level"]]


def test_band_two_rings_dry_disjoint_and_conservative():
    s, c, strip = fixture()
    # The first two faces are connected to the left crease. The other
    # dry patch belongs to the resting side. The final cells are a wet
    # edge, a non-skin chart, and other dry skin beyond both rings.
    s.wet[::12] = 5.5
    add = torch.tensor(
        [
            [1.0, 1, 0],
            [1.0, 2, 0],
            [0.0, 3, 0],
            [0.0, 4, 0],
            [1.0, 5, 0],
            [1.0, 6, 0],
            [61.0, 1, 0],
        ]
    )
    s.rest = torch.cat([s.rest, add + s.rest[0]])
    faces = torch.tensor(
        [
            [1, 2, 12],
            [12, 13, 14],
            [4, 5, 18],
            [1, 2, 12],
            [1, 2, 12],
            [14, 15, 16],
        ]
    )
    s.tri = torch.cat([s.tri, faces.repeat_interleave(8, 0)])
    bc = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.45, 0.45]])
    s.bary = torch.cat([s.bary, bc.repeat(24, 1)])
    s.wet = torch.cat([s.wet, torch.full((48,), 7.5)])
    s.wet[72:80] = 0.6
    c.charts = torch.cat(
        [c.charts, torch.tensor([1, 1, 1, 1, 4, 1]).repeat_interleave(8)]
    )
    f = LidFold(s, c, strip=strip)
    start = f.pose(s.rest)
    assert not start.skin.fraction.any()
    vertices = s.rest.clone()
    vertices[2, 1] = 4
    action = f.pose(vertices)
    ring = action.skin
    assert torch.equal(ring.sites, torch.arange(48, 72))
    assert ring.fraction[:12].min() > 0.6
    assert not ring.fraction[16:].any()
    light = torch.arange(len(s.tri) * 3).float().view(-1, 3) % 7
    terms = {"body": light, "dark": light * 0, "through": light * 0.125}
    action.distribute(terms)
    after = terms["body"]
    assert not terms["dark"].any()
    torch.testing.assert_close(terms["through"][48:], after[48:] * 0.125)
    torch.testing.assert_close(after[64:], light[64:], rtol=0, atol=0)
    assert not torch.equal(after[48:64], light[48:64])

    def energy(x):
        return (x[ring.sites] * ring.sheet.area[:, None]).sum(0)

    torch.testing.assert_close(energy(after), energy(light))


def test_calibration_only_in_support_and_only_training_rows(monkeypatch):
    s, c, _ = fixture()
    s.wet[1:24] = 6.0
    s.crest[1:24] = 5.1
    s.crest[12] = 0.0
    fold = LidFold(s, c)
    rays, dye = witnesses()
    gaze = torch.tensor([[0.0, 0.0, 1.0]]).expand(2, 3)
    snapshot = NS(pose=NS(x=torch.zeros(48, 3)), globe=NS(axis=gaze))
    actor = NS(
        surface=s,
        material=c,
        pose=lambda: NS(snapshot=snapshot),
        boundary=None,
        lid_fold=fold,
    )
    w = torch.eye(4).repeat(5, 1, 1)
    w[1:, 2, :3] = torch.tensor(
        [[0, 0, -1], [0.6, 0.0, -0.8], [-0.6, 0, -0.8], [-0.6, 0, -0.8]]
    )
    photos = NS(w=w, k=torch.arange(5), size=640)
    observed = []

    def project(model, pose, features, world, intr, size):
        assert actor is model and snapshot.pose is pose and size == 640
        observed.append(int(intr))
        assert torch.equal(world, w[intr])
        support, pigment = features
        assert support[1:12, 0].sum() == 11
        assert support[13:24, 1].sum() == 11
        assert not support[[0, 12]].any() and not pigment[24:].any()
        return rays

    monkeypatch.setattr(dry_lid, "_screen", project)
    fit, record = dry_lid.calibrate(actor, photos)
    assert observed == [1, 2, 3]
    assert record == {"views": 3, "rays": 3 * len(rays)}
    torch.testing.assert_close(fit[:, 32], dye, atol=0.001, rtol=0)
    actor.fiber_profiles = object()
    with pytest.raises(ValueError, match="before"):
        dry_lid.calibrate(actor, photos)


def test_brow_stretch_requires_closure_and_early_release_is_bounded():
    s, c, strip = fixture()
    f = LidFold(s, c, strip=strip)
    # Substantial increase in area, but the same distance between rims.
    stretched = s.rest.clone()
    stretched[1, 0] += 4
    assert LidFold(s, c).pose(stretched).diffusion.any()
    for dy in (0.0, -0.1, 0.01):
        v = stretched.clone()
        v[2, 1] += dy
        changed = f.pose(v)
        assert not changed.dilution.any() and not changed.diffusion.any()
    previous = 0.0
    for dy in (0.04, 0.12, 0.24, 1.5, 2.6, 3.0):
        v = stretched.clone()
        v[2, 1] += dy
        gain = f.opening.release(v)
        assert previous < gain[0] <= 1.0 and gain[1] == 0
        previous = gain[0]
        if dy <= 0.24:
            assert f.pose(v).dilution.max() < 0.18
        rot = torch.tensor([[0.0, -1, 0], [1.0, 0, 0], [0.0, 0, 1]])
        torch.testing.assert_close(f.opening.release(v @ rot + 3.5), gain)
    assert gain[0] == 1


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [([2], [8]), ([2], [8])],
        [([2], [8]), ([5], [8])],
        [([2], [8]), ([5], [5])],
        [([2], [8]), ([], [11])],
        [([2], [8]), ([-1], [11])],
        [([2], [8]), ([5], [12])],
    ],
)
def test_invalid_aperture(pairs):
    s, c, strip = fixture()
    s.rig.eye_rims = pairs
    with pytest.raises(ValueError, match="rim"):
        LidFold(s, c, strip=strip)
    assert LidFold(s, c).strip is None
