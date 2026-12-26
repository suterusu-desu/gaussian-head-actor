# SPDX-License-Identifier: MIT
"""Optical calibration and transport without a GPU, model files or photographs."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from gaussian_capture.relight.light import Lamp, Rays

from gaussian_head_actor.volumetric.relight.cap_visibility import (
    CapGrid,
    cap_lamp,
    directional,
)
from gaussian_head_actor.volumetric.relight.ocular import Globe
from gaussian_head_actor.volumetric.relight.optical import OpticalLayer, OpticalMaterial
from gaussian_head_actor.volumetric.relight.optical_fit import fit_optics
from gaussian_head_actor.volumetric.relight.render import Pose, encode
from gaussian_head_actor.volumetric.relight.surface import Snapshot


def fixture():
    origin = torch.tensor([[-5.0, 0.0, 35.0], [5.0, 0.0, 35.0]])
    # Authored ordering is identical in material coordinates and projection.
    marks = torch.tensor(
        [[-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, -4.5], [2.0, 0.0, -3.5]]
    )
    anchors = origin[:, None] + marks[None]
    depth = torch.full((2, 1), 3.0)
    g = Globe.fit(anchors, depth)
    local = torch.tensor(
        [
            [0.0, 0.0, 3.0],
            [-1.0, 0.0, 3.0],
            [1.0, 0.0, 3.0],
            [0.0, 1.0, 3.0],
            [2.8, 0.0, 2.6],
            [-2.8, 0.0, 2.6],
        ]
    )
    side = torch.arange(2).repeat_interleave(len(local))
    coords = local.repeat(2, 1)
    inner = torch.arange(1, len(coords) + 1)
    x = (
        g.center[side]
        + g.right[side] * coords[:, 0:1]
        + g.down[side] * coords[:, 1:2]
        + g.axis[side] * coords[:, 2:]
    )
    points = torch.cat([x.new_tensor([[0.0, 0.0, 22.0]]), x], 0)
    n = len(points)
    iris = torch.tensor([[0.11, 0.04, 0.02], [0.04, 0.09, 0.03]])
    seed = torch.full((n, 3), 0.25)
    seed[inner] = iris[side]
    white = coords[:, 0].abs() > 2
    seed[inner[white]] = points.new_tensor([0.55, 0.49, 0.44])
    binding = SimpleNamespace(
        inner=inner,
        side=side,
        iris_xy=coords,
        rest=anchors.flatten(0, 1),
        markers=torch.arange(8).reshape(2, 4),
        iris_depth=depth,
        seed=seed,
    )
    layer = OpticalLayer.bind(binding, resolution=12, patches=48)
    vertices = torch.tensor(
        [[-10.0, -5.0, 21.0], [0.0, -5.0, 21.0], [0.0, 5.0, 21.0], [-10.0, 5.0, 21.0]]
    )
    triangle = torch.tensor([[0, 1, 2], [0, 2, 3]])
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, -1)
    frame = torch.eye(3).expand(n, -1, -1)
    pose = Pose(
        points,
        q,
        points.new_full((n, 3), 0.2),
        torch.ones(n),
        frame,
        frame[:, :, 0],
        torch.zeros(n, dtype=torch.bool),
        frame[:, :, 2],
        origin.mean(0),
        25.0,
    )
    snapshot = Snapshot(pose, vertices, triangle, g, torch.ones(n))
    w = torch.eye(4)
    k = torch.tensor([[61.0, 0.0, 12.5], [0.0, 61.0, 12.5], [0.0, 0.0, 1.0]])
    return layer, snapshot, w, k


def rays(gain=1.0):
    light = torch.tensor([[[0.0, 0.0, -1.0]]])
    seen = torch.ones(1, 1)
    return Rays(
        light,
        light.new_full((1, 1, 3), gain),
        light.new_tensor([0.22]),
        seen,
        seen,
        seen * 0,
    )


def draw(x, q, s, o, z, w, k, size):
    """Known premultiplied camera integral with an intentionally mixed pixel."""
    picture = z.new_zeros(size, size, z.shape[1])
    alpha = z.new_zeros(size, size)
    value = z * o[:, None]
    picture[12, 2] = value[1]
    picture[12, 22] = value[7]
    picture[12, 12] = 0.3 * value[1] + 0.2 * value[7] + 0.5 * value[0]
    alpha[12, 2] = o[1]
    alpha[12, 22] = o[7]
    alpha[12, 12] = 0.3 * o[1] + 0.2 * o[7] + 0.5 * o[0]
    return picture, alpha


def test_registered_pixels_and_source_pigment():
    layer, s, w, k = fixture()
    features = torch.ones_like(s.pose.x)
    features[0] = 0.25
    saved = features.clone()
    out = layer.project(
        s, w, k, 25, rays(), features=features, draw=draw, shadow_size=96
    )
    assert torch.equal(features, saved)
    assert len(out.samples.side) == 4
    image = out.compose(layer.seed)
    torch.testing.assert_close(
        image[12, 12],
        out.samples.radiance(layer.seed)[1:3].sum(0) + 0.5 * features[0],
    )
    assert image[12, 2, 0] > image[12, 2, 1] and image[12, 22, 0] < image[12, 22, 1]
    assert out.alpha[12, 12] == 1.0
    assert len(out.observe(encode(image).clamp(0, 1)).samples.side) == 2
    assert out.samples.reflection[0].abs().max() == 0
    assert out.samples.reflection[-1].min() > 0


def test_pose_recomputed_visibility_and_cache():
    _, s, _, _ = fixture()
    p, n = s.globe.pole, s.globe.axis
    source = rays()
    first = directional(s, p, n, source, size=90, samples=5)
    assert first.shade[0, 0] == 0 and first.shade[1, 0] == 1
    moved = replace(s, vertices=s.vertices + s.vertices.new_tensor([10.0, 0.0, 0.0]))
    second = directional(moved, p, n, source, size=90, samples=5)
    assert second.shade[0, 0] == 1 and second.shade[1, 0] == 0
    cache = CapGrid.build(s, source.toward[0], resolution=12, size=96)
    low = cache.lookup(p)
    torch.testing.assert_close(low.shade, first.shade)
    get = cache.lights(
        lambda v: replace(source, shade=v.shade * 0, depth=v.depth, veil=v.veil),
        exact=(-1,),
    )
    torch.testing.assert_close(get(p, n).shade, first.shade)
    with pytest.raises(ValueError):
        cache.lights(lambda v: source, exact=(1,))(p, n)


def test_black_and_superposition():
    layer, s, w, k = fixture()
    m = replace(layer.seed, mix=torch.tensor([[0.25], [0.25], [0.5]]).expand(-1, 3))

    def render(gain):
        return layer.project(
            s, w, k, 25, rays(gain), draw=draw, shadow_size=96
        ).compose(m)

    assert not render(0.0).any()
    torch.testing.assert_close(
        render(0.45) + render(0.92), render(1.37), rtol=1.0e-5, atol=1.0e-6
    )
    black = layer.project(s, w, k, 25, rays(0.0), draw=draw, shadow_size=64)
    assert fit_optics(m, [black.observe(black.base)]) is m


def test_per_site_lamp_and_directional_limit():
    layer, s, w, k = fixture()

    def project(distance):
        lamp = Lamp((0.0, 0.0, -1.0), (1.0, 0.9, 0.8), distance=distance)
        source = s.rays(lamp, size=96)
        cap = cap_lamp(s, lamp, size=96, samples=3)
        arguments = (s, w, k, 25)
        all_sites = layer.project(*arguments, source, cap=cap, draw=draw)
        selected = layer.project(*arguments, source[layer.inner], cap=cap, draw=draw)
        torch.testing.assert_close(
            selected.compose(layer.seed), all_sites.compose(layer.seed)
        )
        if distance is not None:
            with pytest.raises(ValueError, match="cap callback"):
                layer.project(*arguments, source, draw=draw)
        return all_sites.compose(layer.seed)

    assert torch.isfinite(project(100.0)).all()
    torch.testing.assert_close(project(None), project(1.0e8), atol=1.0e-5, rtol=1.0e-5)


def test_closed_eyes_are_empty_and_do_not_query_highlights():
    layer, s, w, k = fixture()
    pose = replace(s.pose, o=s.pose.o.clone())
    pose.o[layer.inner] = 0.0
    closed = replace(s, pose=pose)
    feat = torch.ones_like(pose.x)

    def fail(*args):
        pytest.fail("a closed eye queried the lamp")

    out = layer.project(closed, w, k, 25, rays(), draw=draw, features=feat, cap=fail)
    assert len(out.pixel) == 0
    actual = out.compose(layer.seed)
    torch.testing.assert_close(actual, out.base)
    assert actual[12, 12, 0] == 0.5
    obs = out.observe(torch.zeros_like(actual))
    assert fit_optics(layer.seed, [obs]) is layer.seed


def test_fit_and_serialization_do_not_mutate_data():
    layer, s, w, k = fixture()
    old = layer.seed
    x = replace(old, iris=(old.iris * 0.55).requires_grad_())
    projection = layer.project(s, w, k, 25, rays(), draw=draw, shadow_size=64)
    target = encode(projection.compose(old)).clamp(0.0, 1.0)
    keep = target.clone()
    fitted = fit_optics(x, [projection.observe(target)], warmup=40, steps=5)

    def error(m):
        return (encode(projection.compose(m)) - target).square().mean()

    assert error(fitted) < error(x) and x.iris.grad is None
    arrays = fitted.arrays()
    restored = OpticalMaterial.from_arrays(arrays)
    torch.testing.assert_close(projection.compose(restored), projection.compose(fitted))
    assert torch.equal(target, keep)
    arrays["optical_mix"][0, 0] = 0.999
    with pytest.raises(ValueError):
        OpticalMaterial.from_arrays(arrays)
    with pytest.raises(ValueError):
        fit_optics(old, [], steps=-1)
    with pytest.raises(ValueError):
        projection.observe(target[:2])


def test_negative_and_incompatible_inputs():
    layer, s, w, k = fixture()
    with pytest.raises(ValueError):
        layer.project(s, w, k, 25, rays(), draw=draw, samples=0)
    with pytest.raises(ValueError):
        layer.irradiance(s, replace(rays(), power=torch.ones(7, 1, 3)))
    with pytest.raises(ValueError):
        layer.project(s, w, k, 25, rays(), draw=draw, features=torch.ones(10, 3))
    with pytest.raises(ValueError):
        CapGrid.build(s, torch.zeros(1, 3))


def test_zero_spatial_flux_and_empty_bank():
    layer, s, w, k = fixture()
    light = rays(0.0)
    n = len(s.pose.x)
    mixed = replace(
        light,
        power=light.power.expand(n, -1, -1),
        shade=light.shade.expand(len(layer.inner), -1),
    )
    empty = Rays(
        light.toward[:, :0],
        light.power[:, :0],
        light.spread[:0],
        light.shade[:, :0],
        light.veil[:, :0],
        light.depth[:, :0],
    )
    for source in (mixed, empty):
        out = layer.project(s, w, k, 25, source, draw=draw)
        assert not out.compose(layer.seed).any()
        assert not out.samples.reflection.any()


def test_object_space_irradiance_preserves_power_with_common_areas():
    layer, s, _, _ = fixture()
    u = rays()
    shade = torch.linspace(0.0, 1.0, len(layer.inner))[:, None]
    bank = layer.irradiance(s, replace(u, shade=shade))
    first, second = layer.filters
    torch.testing.assert_close(first.areas(), second.areas())
    for side in (0, 1):
        weight = first.areas() * (layer.side == side)
        total = (bank * weight[:, None, None]).sum(0)
        torch.testing.assert_close(total, total[:1].expand_as(total))


def test_stale_cap_casters_are_rejected():
    layer, s, w, k = fixture()
    cache = CapGrid.build(s, rays().toward[0], size=64, resolution=8)
    fresh = replace(s, vertices=s.vertices + 1)
    for callback in (
        cache.lights(lambda vis: rays()),
        cap_lamp(s, Lamp((0.0, 0.0, -1.0), (1.0, 1.0, 1.0))),
    ):
        with pytest.raises(ValueError, match="stale"):
            layer.project(fresh, w, k, 25, rays(), cap=callback, draw=draw)
