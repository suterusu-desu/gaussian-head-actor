# SPDX-License-Identifier: MIT
"""Photographic constraints on a single, camera-independent bust cut."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from gaussian_head_actor.raw import contour


def _cameras(azimuth, elevation):
    azimuth, elevation = np.broadcast_arrays(azimuth, elevation)
    views = np.tile(np.eye(4), (len(azimuth), 1, 1))
    for i, (a, h) in enumerate(zip(azimuth, elevation, strict=True)):
        co, si = np.cos(a), np.sin(a)
        ca, sa = np.cos(h), np.sin(h)
        yaw = np.array([[co, 0, si], [0, 1, 0], [-si, 0, co]])
        pitch = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        views[i, :3, :3] = pitch @ yaw
        views[i, :3, 3] = [0, 14, 220]
    return views


def _capture():
    # Two full turns on a flared, asymmetric shoulder. The inside is visibly
    # darker than the outside, and the two surfaces overlap under projection.
    a = np.arange(10) * (2 * np.pi / 10)
    w = _cameras(np.tile(a, 2), np.repeat([0.08, -0.45], len(a)))
    k = np.tile(np.array([[520.0, 0, 100], [0, 520.0, 82], [0, 0, 1]]), (len(w), 1, 1))
    t = np.arange(96) * (2 * np.pi / 96)
    axis = np.c_[np.sin(t), np.zeros(len(t)), -np.cos(t)]

    def band(y):
        return axis * (24 + 0.21 * y)[:, None] + np.c_[0 * t, y, 0 * t]

    mesh = np.concatenate([band(t * 0 + y) for y in np.arange(-42, 18)])
    top = band(t * 0 - 36)
    terminal = band(1.6 * np.cos(2 * t))
    photos = []
    for view, lens in zip(w, k, strict=True):
        centers = 0.25 * (top + terminal + np.roll(top + terminal, -1, axis=0))
        eye = -view[:3, 3] @ view[:3, :3]
        visible = ((eye - centers) * (axis - [0, 0.21, 0])).sum(1) > 0
        p = np.concatenate([top, terminal]) @ view[:3, :3].T + view[:3, 3]
        xy = p @ lens[:2].T / p[:, 2:]
        image = Image.new("RGB", (200, 164), (208, 208, 208))
        draw = ImageDraw.Draw(image)
        for i in np.argsort(centers @ view[2, :3])[::-1]:
            j = (i + 1) % len(t)
            color = (219, 166, 124) if visible[i] else (72, 54, 41)
            polygon = xy[[i, j, j + len(t), i + len(t)]]
            draw.polygon([tuple(u) for u in polygon], fill=color)
        photos.append(np.asarray(image))
    return mesh, contour.TrainingViews(np.stack(photos), w, k, np.arange(len(w) - 1))


def test_lip_and_background_use_training_views_and_a_single_surface():
    mesh, views = _capture()
    saved = mesh.copy()

    def fit(**kwargs):
        def seed(x):
            return np.full(len(x), 7.0)

        return contour.measure(mesh, np.zeros(3), 40.0, seed, views, **kwargs)

    measured = fit(support_budget=0.01)
    views.frames[-1] = 0
    views.W[-1] = np.nan
    views.K[-1] = np.nan
    np.testing.assert_array_equal(fit(support_budget=0.01), measured)
    np.testing.assert_array_equal(mesh, saved)
    nominal = fit()
    np.testing.assert_array_equal(fit(support_budget=0.0), nominal)
    # No camera-specific output and no outward extrapolation, even on a
    # non-cylindrical surface. The measured correction stays by the rim.
    assert measured.shape == (len(mesh),)
    assert np.all(measured >= nominal - 1e-10)
    assert np.any(measured > nominal + 0.1)
    assert np.max(measured - nominal) <= 0.045 * 40.0
    np.testing.assert_array_equal(measured[:96], nominal[:96])
    actual = np.tile(1.6 * np.cos(np.arange(96) * 4 * np.pi / 96), len(mesh) // 96)
    near = abs(mesh[:, 1] - actual) < 0.501
    assert np.mean(abs(measured[near])) < np.mean(abs(nominal[near]))


@pytest.mark.parametrize("value", [-0.1, np.nan, np.inf, 1.01])
def test_invalid_support_budget(value):
    mesh, views = _capture()
    with pytest.raises(ValueError, match="support budget"):
        contour.measure(mesh, np.zeros(3), 40.0, None, views, support_budget=value)


def _probe(azimuth, radii, *, visible=True):
    """Analytic distances separate the loss budget from edge detection."""
    views = _cameras(azimuth, 0)
    n = len(views)
    t = np.linspace(-np.pi, np.pi, 120, endpoint=False)
    direction = np.c_[np.sin(t), np.cos(t)]
    rim = np.broadcast_to(80 + 50 * direction, (n, len(t), 2))
    inside = np.broadcast_to(80 + 48 * direction, rim.shape)
    yy, xx = np.indices((160, 160))
    distance = np.hypot(xx - 80, yy - 80)
    observations = []
    for radius in radii:
        nowhere = np.array([300, 300]) if not visible else np.zeros(2)
        observations.append(
            contour._Observation(
                np.empty((0, 2)), np.empty(0), np.empty(0), distance - radius, nowhere
            )
        )
    scale = np.full((n, len(t)), 0.5)
    return contour._support(
        t, 50.0, rim, inside, observations, views, np.zeros(3), scale, 0.01
    )


def test_a_hold_is_one_witness_and_a_missing_patch_gives_no_vote():
    # A motionless burst must not trim a fully supported turn by itself.
    angles = np.r_[np.zeros(100), 0.8, 1.7]
    burst = _probe(angles, np.r_[np.full(100, 40.0), 60.0, 60.0])
    assert not burst.any()
    assert not _probe([0, 1, 2], [38, 38, 38], visible=False).any()
    assert not _probe([0, 1, 2], [60, 60, 60]).any()
    assert not _probe([0, 1, 2], [48, 48, 48]).any()
    corroborated = _probe([0, 1, 2], [38, 38, 60])
    assert np.min(corroborated) > 0
    # The fully supported view sees the whole strip. Here each millimetre
    # projects to two pixels and the near/far traces coincide in length.
    sampled = contour._spline(np.linspace(-np.pi, np.pi, 120, endpoint=False))
    assert np.mean(sampled @ corroborated) == pytest.approx(0.25, abs=1e-7)
    np.testing.assert_allclose(
        corroborated, _probe(angles, np.r_[np.full(101, 38.0), 60.0]), atol=1e-6
    )


def test_nonnegative_periodic_controls_and_unseen_queries():
    t = np.linspace(-np.pi, np.pi, 1025)
    y = contour._spline(t)
    assert np.min(y) >= 0
    np.testing.assert_allclose(y.sum(1), 1.0, atol=1e-12)
    np.testing.assert_allclose(y[0], y[-1], atol=1e-12)
    assert np.max((y > 1e-12).sum(1)) == 4
    samples = np.array([0.0, 1.0, 3.0, 4.0])
    loss = np.array([[5, 4, 1, 0], [4, 1, 3, 0]])
    cut = contour._preserve(samples, loss)
    assert np.all(loss @ cut <= 1 + 1e-12)
    assert np.all((cut >= 0) & (cut <= samples))
    assert cut[3] == pytest.approx(samples[3])
    assert cut[0] == 0


def _tube(*, drop=8):
    # Upright open cylinder. The multi-angle low sweep sees a posterior
    # plane above the original level turn's uninterrupted terminal edge.
    n = 48
    t = 2 * np.pi * np.arange(n) / n
    x, z = 24 * np.sin(t), -24 * np.cos(t)

    def circle(y):
        return np.column_stack([x, np.broadcast_to(y, t.shape), z])

    grid = np.arange(-62, 9, 2)
    vertices = np.vstack([circle(y) for y in grid])
    a = np.arange(n * (len(grid) - 1))
    b = a + 1 - n * (a % n == n - 1)
    faces = np.vstack([np.c_[a, b, b + n], np.c_[a, b + n, a + n]])
    cameras = _cameras(0, [-0.5, -0.67, -0.86, -1.15, -1.25, 0.15])
    k = np.tile(
        np.array([[420.0, 0, 100], [0, 420.0, 72], [0, 0, 1.0]]), (len(cameras), 1, 1)
    )
    points = np.vstack([circle(-60), circle(-drop * np.maximum(0, z / 24))])
    frames = []
    for w, lens in zip(cameras, k, strict=True):
        q = points @ w[:3, :3].T + w[:3, 3]
        p = q @ lens[:2].T / q[:, 2:]
        image = Image.new("RGB", (200, 184), (210, 210, 210))
        draw = ImageDraw.Draw(image)
        for i in range(n):
            j = (i + 1) % n
            draw.polygon(
                [tuple(u) for u in p[[i, j, j + n, i + n]]], fill=(185, 141, 105)
            )
        frames.append(np.asarray(image))
    views = contour.TrainingViews(
        np.stack(frames), cameras, k, np.arange(len(cameras) - 1)
    )
    return vertices, faces, vertices[:, 1].copy(), views


def test_short_presentation_preserves_front_and_binds_tangent_rows():
    from gaussian_head_actor.raw.neckline import clip, rows

    v, f, prior, views = _tube()
    saved = v.copy()
    fit = contour._short_back(v, f, prior, np.zeros(3), 40.0, views)
    assert np.min(fit - prior) >= 0
    np.testing.assert_array_equal(v, saved)
    vertices = clip(f, fit).positions(v)
    assert np.max(vertices[vertices[:, 2] > 22, 1]) < -3.0
    np.testing.assert_allclose(vertices[vertices[:, 2] < -20, 1], 0, atol=1e-6)
    # Each tangent sample has the prescribed inward coordinate on the same
    # triangles clipped by the opacity and light-ray caster.
    face, bary, _, _, depth = rows(v, f, fit)
    np.testing.assert_allclose((fit[f[face]] * bary).sum(1), -depth, atol=1.0e-5)
    assert np.all(depth > 0)
    views.frames[-1] = 0
    views.W[-1] = np.nan
    views.K[-1] = np.nan
    np.testing.assert_array_equal(
        fit, contour._short_back(v, f, prior, np.zeros(3), 40.0, views)
    )


def test_short_presentation_preserves_supported_and_rejects_missing_data():
    v, f, prior, views = _tube(drop=-4)
    result = contour._short_back(v, f, prior, np.zeros(3), 40.0, views)
    np.testing.assert_array_equal(result, prior)
    views.frames[:] = 210
    with pytest.raises(ValueError, match="lower silhouette"):
        contour._short_back(v, f, prior, np.zeros(3), 40.0, views)
    views.W[:] = views.W[0]
    with pytest.raises(ValueError, match="low frontal"):
        contour._short_back(v, f, prior, np.zeros(3), 40.0, views)


def test_short_back_is_explicit_and_requires_measured_contour(monkeypatch):
    from gaussian_head_actor import cli
    from gaussian_head_actor.legacy import from_bundle

    parser = cli.build_parser()
    args = ["legacy-surface", "from-bundle", "capture", "head"]
    for key in ("model", "groups", "atlas", "observed", "out"):
        args.extend(["--" + key, "asset"])
    for flags in ([], ["--envelope"], ["--contour-frames", "raw.npy"]):
        with pytest.raises(ValueError, match="--short-back requires"):
            cli.execute(parser.parse_args([*args, *flags, "--short-back"]))
    monkeypatch.setattr(from_bundle, "from_bundle", lambda **kwargs: kwargs)
    args.extend(["--envelope", "--contour-frames", "raw.npy"])
    assert cli.execute(parser.parse_args(args))["short_back"] is False
    assert cli.execute(parser.parse_args([*args, "--short-back"]))["short_back"] is True


def test_rigid_carriers_follow_the_same_cut_as_the_measured_surface():
    from gaussian_head_actor.raw.from_bundle import _anchored_above_cut

    # The triangle spans the edge. Where a measured fibre ends does not
    # decide whether its point of attachment still exists.
    triangles = np.tile([0, 1, 2], (4, 1))
    bary = np.array([[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0], [0, 0.25, 0.75]])
    level = np.array([-1.0, 1.0, -1.0])
    np.testing.assert_array_equal(
        _anchored_above_cut(level, triangles, bary), [True, False, False, True]
    )


def _angled_tube():
    # Append level training views of the same short-backed tube, with
    # photographic support terminating early on the two shoulders.
    v, f, prior, views = _tube()
    w = _cameras(np.arange(12) * (np.pi / 6), 0.0)
    ring = v[-48:].copy()
    ring[:, 1] = -8 * np.maximum(0, ring[:, 2] / 24) - 6 * (ring[:, 0] / 24) ** 2
    top = ring.copy()
    top[:, 1] = -60
    pts = np.vstack((ring, top))
    photos = []
    for camera in w:
        p = pts @ camera[:3, :3].T + camera[:3, 3]
        xy = p @ views.K[0, :2].T / p[:, 2:]
        im = Image.new("RGB", (200, 184), (210, 210, 210))
        for i in range(48):
            j = (i + 1) % 48
            polygon = [tuple(z) for z in xy[[i, j, j + 48, i + 48]]]
            ImageDraw.Draw(im).polygon(polygon, fill=(185, 141, 105))
        photos.append(np.asarray(im))
    vw = np.concatenate([w, views.W])
    return (
        v,
        f,
        prior,
        contour.TrainingViews(
            np.concatenate([np.array(photos), views.frames]),
            vw,
            np.repeat(views.K[:1], len(vw), axis=0),
            np.arange(len(vw) - 1),
        ),
    )


def test_balanced_cut_corrects_only_supported_arcs_and_respects_splits():
    v, f, prior, views = _angled_tube()
    args = v, f, prior, np.zeros(3), 40.0, views
    original = v.copy()
    short = contour._short_back(*args)
    fitted = contour._short_back(*args, balance=True)
    side = (np.abs(v[:, 0]) > 20) & (v[:, 1] > -4)
    assert (fitted - short)[side].max() > 0.5
    np.testing.assert_allclose(
        fitted[v[:, 2] < -23.9], short[v[:, 2] < -23.9], atol=1e-9
    )
    assert np.min(fitted - prior) >= 0
    np.testing.assert_array_equal(v, original)
    views.frames[-1] = 165
    views.W[-1] = views.K[-1] = np.nan
    np.testing.assert_allclose(contour._short_back(*args, balance=True), fitted)
    # Repeated photographs from one azimuth on their own cannot define the sides.
    v, f, prior, views = _tube()
    with pytest.raises(ValueError, match="distinct views"):
        contour._short_back(v, f, prior, np.zeros(3), 40.0, views, balance=True)


def test_balancing_requires_short_back():
    from gaussian_head_actor.legacy.from_bundle import from_bundle

    with pytest.raises(ValueError, match="--balance-cut requires --short-back"):
        from_bundle(
            None,
            None,
            out=None,
            model=None,
            groups=None,
            atlas=None,
            observed=None,
            balance_cut=True,
        )
