# SPDX-License-Identifier: MIT
"""Optical tangency must integrate narrow reflected arcs across pixel phases."""

import pytest
import torch

from gaussian_head_actor.volumetric.relight.grazing import grazing_rays
from gaussian_head_actor.volumetric.relight.ocular import (
    Globe,
    camera_samples,
    finite_disk,
    transport,
)


def _oblique():
    # The profile cornea faces +X and its tangent lies at x ~= 12.81.
    marks = torch.tensor(
        [
            [0.0, 0.0, 96.0],
            [0.0, 0.0, 104.0],
            [4.0, 0.0, 100.0],
            [3.0, 7.0**0.5, 100.0],
        ],
        dtype=torch.float64,
    )
    xy = marks.new_tensor(
        [
            [x, y]
            for x, y in [
                (12.5, 0.0),
                (12.68, 1.0),
                (12.87, 0.0),
                (13.1, 1.6),
                (13.28, 0.0),
            ]
        ]
    )
    w = torch.eye(4, dtype=xy.dtype)
    k = torch.diag(xy.new_tensor([320.0, 320.0, 1.0]))
    globe = Globe.fit(marks.expand(len(xy), -1, -1), xy.new_full((len(xy), 1), 3.0))
    return globe, xy, w, k


def _reflected(hit):
    disk = finite_disk(hit.specular[:, 2:3], hit.normal.new_tensor([0.23]), 0.006)
    return hit.corneal_weight * hit.fresnel * disk


def _cartesian(g, xy, w, k, n, m):
    def axis(length):
        return (torch.arange(length, dtype=xy.dtype) + 0.5) / length - 0.5

    grid = torch.cartesian_prod(axis(n), axis(m))
    origin, view = camera_samples(xy[:, None] + grid, w, k)
    group = torch.arange(len(xy)).repeat_interleave(n * m)
    hit = transport(g[group], origin, view.reshape(-1, 3))
    return _reflected(hit).reshape(len(xy), -1).mean(1)


def test_narrow_disk_against_dense_cartesian_integration():
    g, xy, w, k = _oblique()
    ids, blend, hit, weight = grazing_rays(g, xy, w, k)
    assert torch.equal(ids, torch.arange(len(xy)))
    assert torch.all(blend == 1.0)
    assert (weight >= 0).all() and (weight.sum(1) <= 1.0 + 1.0e-12).all()
    estimate = (_reflected(hit).reshape_as(weight) * weight).sum(1)
    reference = _cartesian(g, xy, w, k, 768, 36)
    original = _cartesian(g, xy, w, k, 3, 3)
    error = (estimate - reference).abs()
    assert error.max() < 0.006
    assert error.mean() * 15 < (original - reference).abs().mean()


def test_empty_and_invalid_intervals():
    g, xy, w, k = _oblique()
    ids, blend, hit, weight = grazing_rays(g, xy + 200, w, k)
    assert (
        not len(ids) and not len(blend) and not weight.numel() and not len(hit.normal)
    )
    with pytest.raises(ValueError):
        grazing_rays(g, xy, w, k, rows=0)
    with pytest.raises(ValueError):
        grazing_rays(g, xy[1:], w, k)


def test_grazing_cap_uses_one_query_and_conserves_arbitrary_source_power():
    from types import SimpleNamespace

    from gaussian_capture.relight.light import Rays

    from gaussian_head_actor.volumetric.relight.optical import OpticalLayer

    g, xy, w, k = _oblique()
    k[1, 2] = 0.5
    marker = torch.tensor([0])
    pose = SimpleNamespace(
        x=g.pole[:1],
        q=None,
        s=None,
        o=xy.new_ones(1),
    )
    scene = SimpleNamespace(globe=g, pose=pose)
    same = SimpleNamespace(spread=lambda direct: direct)
    layer = OpticalLayer(marker, marker, (same, same), None, 1)

    def draw(x, q, s, o, features, w, k, size):
        pix = x.new_zeros(1, size, features.shape[1])
        pix[0, 12] = features[0]
        return pix, x.new_ones(1, size)

    def project(value, *, blocked=False, per_site=True):
        light = xy.new_tensor([[[0.0, 0.0, 1.0]]])
        gain = value.reshape(1, 1, 3)
        ones = xy.new_ones(1, 1)

        def rays(count):
            show = ones.expand(count, -1) * float(not blocked)
            points = count if per_site else 1
            return Rays(
                light.expand(points, -1, -1),
                gain.expand(points, -1, -1),
                xy.new_tensor([0.23]),
                show,
                ones,
                ones * 0.0,
            )

        queries = []

        def cap(p, n):
            assert torch.allclose(n.norm(dim=1), p.new_ones(len(n)))
            queries.append(len(p))
            return rays(len(p))

        out = layer.project(scene, w, k, 20, rays(1), draw=draw, cap=cap, grazing=True)
        assert len(queries) == 1 and queries[0] > 9
        return out.samples.reflection[0]

    a = xy.new_tensor([0.5, 0.1, 0.0])
    b = xy.new_tensor([0.0, 0.8, 0.9])
    first, second = project(a), project(b)
    assert first[0] > 0 and second[2] > 0
    torch.testing.assert_close(first + second, project(a + b, per_site=False))
    assert not project(a + b, blocked=True).any()
    assert not project(a * 0.0).any()
