# SPDX-License-Identifier: MIT
"""Synthetic optical and rigid-body invariants independent of render backends."""

import math

import pytest
import torch
from gaussian_capture.relight.light import Rays

from gaussian_head_actor.volumetric.relight.ocular import (
    Globe,
    bend,
    camera_grid,
    camera_samples,
    finite_disk,
    glint,
    refracted_pigment,
    transport,
    unit,
)


def markers():
    return torch.tensor(
        [[-12.0, 0.0, 0.0], [12.0, 0.0, 0.0], [0.0, 0.0, -14.0], [6.0, 0.0, -11.0]],
        dtype=torch.float64,
    )


def globe():
    return Globe.fit(markers(), torch.tensor([10.0], dtype=torch.float64))


def test_cornea_and_refraction():
    g = globe()
    for a, b in ((g.radius, 12.0), (g.limbus, 6.0), (g.bulge, 7.5), (g.plane, 11.0)):
        assert a.item() == pytest.approx(b)
    origin = g.center.new_tensor([[0, 0, -600], [3, 0, -600], [14, 0, -600]])
    view = unit(g.axis).expand_as(origin)
    q = transport(g, origin, view)
    torch.testing.assert_close(q.contact[0], g.pole)
    assert q.coordinate[0].abs().max() == 0
    assert q.fresnel[0].item() == pytest.approx(((1.0 - 1.336) / (1.0 + 1.336)) ** 2)
    assert 0 < q.coordinate[1, 0] < 0.5
    assert q.corneal_weight[2] == 0 and torch.isfinite(q.coordinate).all()
    assert torch.equal(q.corneal[:, 0], torch.tensor([True, True, False]))
    assert transport(g, -origin, view).corneal_weight.max() == 0
    assert not transport(g, origin, -view).corneal.any()
    finite = torch.linalg.vector_norm(q.incident, dim=1)
    torch.testing.assert_close(finite, torch.ones_like(finite))
    s = lambda v: torch.linalg.vector_norm(torch.linalg.cross(v, q.normal), dim=1)
    torch.testing.assert_close(s(view)[:2], 1.336 * s(q.incident)[:2])
    with pytest.raises(ValueError):
        bend(view, q.normal, ior=0.5)


def test_calibrated_tissue_and_visibility():
    g = globe()
    camera = g.center.new_tensor([[0, 0, -600], [2, 0, -600], [11, 0, -600]])
    q = transport(g, camera, g.axis.expand_as(camera))
    pigment = torch.rand((2, 3, 1, 1), dtype=camera.dtype, requires_grad=True)
    white = torch.rand((2, 3), dtype=camera.dtype)
    side = torch.tensor([0, 1, 1])
    color = refracted_pigment(q, side, pigment, white)
    torch.testing.assert_close(color[:2], pigment[:, :, 0, 0])
    torch.testing.assert_close(color[2], white[1])
    color.sum().backward()
    torch.testing.assert_close(pigment.grad, torch.ones_like(pigment))
    t = q.specular[:, None, :].expand(-1, 2, -1)

    def radiance(a, b):
        power = camera.new_tensor([[[a, 0, 0], [0, b, b]]])
        visible = camera.new_tensor([[1, 1], [0, 0], [1, 1]])
        return glint(
            q, Rays(t, power, camera.new_tensor([0.1, 0.3]), visible, visible, visible)
        )

    together = radiance(1, 2)
    assert together[0].min() > 0 and together[1:].abs().max() == 0
    torch.testing.assert_close(together, radiance(1, 0) + radiance(0, 2))
    assert not torch.count_nonzero(radiance(0, 0))


@pytest.mark.parametrize("spread", [0.0, 0.021, 0.34, 1.4])
def test_disk_unit_flux(spread):
    c = torch.linspace(-1.0, 1.0, 40001, dtype=torch.float64)
    a = finite_disk(c, c.new_tensor(spread), 0.002)
    assert (2 * math.pi * torch.trapezoid(a, c)).item() == pytest.approx(
        1.0, abs=3.0e-5
    )


def test_pose_equivariance_and_pixel_footprint():
    pose = markers().new_tensor([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]])
    camera = torch.eye(4, dtype=pose.dtype)
    camera[2, 3] = 810
    k = pose.new_tensor([[400, 0, 40.0], [0, 400, 40.0], [0, 0, 1.0]])
    xy = pose.new_tensor([[40, 40], [41, 40], [39, 40]])
    origin, view = camera_samples(xy, camera, k)
    c, grid = camera_grid(xy, camera, k, 3)
    torch.testing.assert_close(c, origin)
    torch.testing.assert_close(grid[:, 4], view)
    assert grid.shape == (3, 9, 3)
    expected = transport(globe(), origin, view)
    delta = pose.new_tensor([32.0, 19.0, 72.0])

    def move(x):
        return x @ pose + delta

    actual = transport(
        Globe.fit(move(markers()), globe().depth), move(origin), view @ pose
    )
    torch.testing.assert_close(actual.coordinate, expected.coordinate)
    torch.testing.assert_close(actual.contact, move(expected.contact))
    torch.testing.assert_close(actual.specular, expected.specular @ pose)
    close = transport(globe(), c, grid)
    torch.testing.assert_close(close.coordinate[:, 4], actual.coordinate)
    with pytest.raises(ValueError):
        camera_grid(xy, camera, k, 0)
    with pytest.raises(ValueError):
        Globe.fit(markers()[:2], globe().depth)
