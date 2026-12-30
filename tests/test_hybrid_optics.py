"""Synthetic optical geometry, masks and radiometry."""

import numpy as np
import pytest
import torch

from gaussian_head_actor.hybrid.eye import EyeShape, KeyLight, OpticalEye
from gaussian_head_actor.hybrid.manifold import Camera
from gaussian_head_actor.hybrid.optometry import (
    Exposure,
    Landmarks,
    fit_shapes,
    measure_pigment,
)
from gaussian_head_actor.hybrid.wetting import attenuation, distances
from gaussian_head_actor.rig import rodrigues


def fixture():
    cam = Camera(
        torch.eye(4),
        torch.tensor([[400.0, 0.0, 66.5], [0.0, 400.0, 64.5], [0.0, 0.0, 1.0]]),
        133,
        129,
    )
    shape = EyeShape(
        torch.tensor([0.0, 0.0, 100.0]),
        torch.tensor([0.0, 0.0, -1.0]),
        torch.tensor([0.0, 1.0, 0.0]),
        torch.tensor([12.0, 6.5, 7.25, 10.2, 4.8]),
    )
    lamp = KeyLight(
        torch.tensor([-0.30, -0.23, -1.0]),
        torch.tensor([22.0, 19.0, 21.0]),
        torch.tensor(0.19),
    )
    iris = torch.full((3, 21, 21), 0.25)
    sclera = torch.full((3, 25, 50), 0.75)
    eye = OpticalEye(shape, iris, sclera, lamp, side=0)
    rim = torch.tensor(
        [
            [[-11.0, 0.0, 95.0], [0.0, -6.0, 87.0], [11.0, 0.0, 95.0]],
            [[-11.0, 0.0, 95.0], [0.0, 6.0, 87.0], [11.0, 0.0, 95.0]],
        ]
    )
    return cam, eye, rim, shape, lamp


def test_metric_globe_refraction_and_live_reflection():
    cam, eye, rim, _, _ = fixture()
    ids = torch.arange(cam.width * cam.height)
    rays = cam.rays(ids)
    center = 64 * cam.width + 66
    points = []
    for angle in [0.0, 0.24]:
        rot = rodrigues(torch.tensor([0.0, -angle, 0.0]))
        path = eye.path(cam.origin, rays, rot)
        if not angle:
            torch.testing.assert_close(path.z[center], torch.tensor(86.25))
            assert path.iris_weight[center] == 1
            u = path.iris_uv[center + 14, 0]
            assert 0.45 < u < 0.69
        iris = path.iris_uv.norm(dim=1).masked_fill(~path.valid, torch.inf).argmin()
        key = (
            (path.reflection @ eye.direction)
            .masked_fill(~path.valid | (path.film[:, 0] < 0.75), -1)
            .argmax()
        )
        points.append(cam.pixel(torch.stack((iris, key)))[:, 0])
        hit = eye(cam, rot, rim)
        assert torch.isfinite(hit.rgb).all() and torch.isfinite(hit.z).all()
        assert hit.rgb.max() > 0.65
        hit.rgb.mean().backward()
        assert eye.illumination.grad.norm() > 0 and eye.exposure.grad.norm() > 0
    travel = points[1] - points[0]
    assert travel[0] > 8 and 0.4 < travel[1] / travel[0] < 0.82


def test_lid_distance_and_shaft_visibility():
    _, eye, rim, _, _ = fixture()
    n = torch.tensor([[0.0, 0.0, -1.0]])
    before = distances(n, rim, eye.center, eye.dimensions[0])
    rim[0, 1, 1] = 0
    after = distances(n, rim, eye.center, eye.dimensions[0])
    assert before[0, 0] > 3 and after[0, 0] < 1.0e-6
    assert before[0, 1] == after[0, 1]
    shafts = (
        torch.tensor([[0.0, 0.0, -1.0]]),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torch.tensor([[0.02, 0.2, 0.03]]),
        torch.tensor([0.75]),
    )
    t = attenuation(torch.zeros(1, 3), n, shafts)
    assert t.item() == pytest.approx(0.25, abs=2.0e-4)
    assert attenuation(torch.zeros(1, 3), -n, shafts).item() == 1


def test_inverse_photographic_charts_separate_coverage_and_pigment():
    cam, eye, _, shape, _ = fixture()
    ids = torch.arange(cam.width * cam.height)
    path = eye.path(cam.origin, cam.rays(ids), torch.eye(3))
    valid = path.valid & (cam.pixel(ids)[:, 1] >= 64)
    a = (valid & (path.iris_weight.flatten() > 0.75)).view(cam.height, cam.width)
    b = (valid & (path.iris_weight.flatten() < 0.1)).view(cam.height, cam.width)
    color = torch.zeros(cam.height, cam.width, 3)
    color[a] = torch.tensor([0.3, 0.1, 0.25])
    color[b] = torch.tensor([0.7, 0.6, 0.65])
    color[~(a | b)] = 1.0
    photos = [Exposure(cam, torch.eye(3), color, a, b)]
    i, s, im, sm = measure_pigment(shape, photos, resolution=33)
    assert 0.1 < im.mean() < 0.55 and 0 < sm.mean() < 0.45
    torch.testing.assert_close(i.mean((1, 2)), torch.tensor([0.3, 0.1, 0.25]))
    torch.testing.assert_close(s.mean((1, 2)), torch.tensor([0.7, 0.6, 0.65]))
    with pytest.raises(ValueError, match="disjoint"):
        measure_pigment(shape, [Exposure(cam, torch.eye(3), color, a, a)])


def test_calibration_respects_closed_lid_sample():
    cam, eye, rim, shape, lamp = fixture()
    theta = torch.arange(24) * torch.pi / 12
    ring = torch.stack((theta.cos(), theta.sin()), 1)
    pupil = torch.tensor([66.5, 64.5])
    highlight = torch.tensor([61.5, 61.0])
    lid = torch.cat((rim.reshape(-1, 3), torch.tensor([[0.0, 0.0, 86.0]])), 0)
    shot = Landmarks(
        cam,
        pupil,
        pupil + 23.0 * ring,
        highlight,
        highlight + 3.0 * ring,
        torch.eye(3),
        lid,
    )
    eyes, key, gaps = fit_shapes([shape], [[shot]], lamp, max_evaluations=12)
    assert len(eyes) == 1 and len(gaps[0]) == 7
    assert np.isfinite(gaps[0]).all() and key.direction.norm().item() == pytest.approx(
        1.0
    )
    assert (eyes[0].center - eye.center).norm() < 1.0
