"""No external renderer or capture required."""

import warnings

import numpy as np
import pytest
import torch

from gaussian_head_actor.hybrid.fusion import integrate
from gaussian_head_actor.hybrid.manifold import (
    Camera,
    Hit,
    NormalField,
    barycentric,
    nearest,
    scan,
)


def camera(w=19, h=17):
    k = torch.tensor([[70.0, 0.0, w / 2], [0.0, 55.0, h / 2], [0.0, 0.0, 1.0]])
    return Camera(torch.eye(4), k, w, h)


def test_shared_ray_z_and_perspective():
    cam = camera()
    W = cam.W.clone()
    W[:3, :3] = torch.tensor([[0.0, 1, 0], [-1.0, 0, 0], [0, 0, 1.0]])
    W[:3, 3] = torch.tensor([8.0, -2.0, 15.0])
    cam = Camera(W, cam.K, cam.width, cam.height)
    uv = torch.tensor([[4.0, 4.0], [6.0, 14.0], [16.0, 8.0]])
    tri = torch.cat((uv, torch.tensor([[27.0], [13.0], [16.0]])), 1)
    ray = torch.cat(((uv - cam.K[:2, 2]) / cam.K.diagonal()[:2], torch.ones(3, 1)), 1)
    points = cam.origin + (ray * tri[:, 2:]) @ W[:3, :3]
    faces = torch.tensor([[0, 1, 2], [0, 2, 1], [3, 4, 5]])
    pts = cam.project(torch.cat((points, points + torch.tensor([0, 0, 25.0])), 0))
    ids, z = scan(pts, faces, cam.width, cam.height)
    assert ids[8, 9] == 0 and ids[0, 0] == -1 and z[0, 0].isinf()
    use = torch.where(ids.flatten() == 0)[0]
    assert len(use) > 30
    wt = barycentric(pts[faces[ids.flatten()[use].long()]], cam.pixel(use))
    p = wt @ points
    torch.testing.assert_close(
        p, cam.origin + cam.rays(use) * z.flatten()[use, None], atol=6e-6, rtol=1e-5
    )
    win = cam.window(4, 2, 9, 11, 2)
    torch.testing.assert_close(
        win.project(p)[:, :2], (cam.pixel(use) - torch.tensor([4.0, 2.0])) * 2
    )
    np.testing.assert_allclose(
        NormalField(faces[:1], 3)(points)[0].norm(), 1, atol=1e-6
    )


def test_empty_degenerate_and_near_plane():
    cam = camera()
    for faces in (
        torch.empty(0, 3, dtype=torch.long),
        torch.tensor([[0, 1, 2], [2, 2, 2]]),
    ):
        i, z = scan(
            torch.tensor([[0.0, 2.0, 0.5], [4.0, 4.0, 1.0], [8.0, 1.0, 8.0]]),
            faces,
            cam.width,
            cam.height,
        )
        assert (i == -1).all() and torch.isinf(z).all()
    with pytest.raises(IndexError):
        scan(torch.zeros(1, 3), torch.tensor([[0, 1, 2]]), 3, 3)
    with pytest.raises(ValueError):
        Camera(cam.W, cam.K * 0, 4, 4)


def test_one_opaque_depth_per_pixel_and_two_sided_gradients():
    cam = camera()
    idx = torch.tensor([8 * cam.width + 9, 8 * cam.width + 10])
    far = torch.tensor([[0.2, 0.2, 0.1], [0.1, 0.8, 0.3]], requires_grad=True)
    near = torch.tensor([[0.3, 0.5, 0.4]], requires_grad=True)
    surface = nearest(
        cam,
        [
            Hit(idx, torch.tensor([24.0, 24.0]), far, 3),
            Hit(idx[:1], torch.tensor([13.0]), near, 1),
        ],
        0.0,
    )
    x = torch.tensor(
        [[0.0, 0.0, 10.0], [0.0, 0.0, 18.0], [0.0, 0.0, 26.0]], requires_grad=True
    )
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1)
    scale = torch.tensor([[0.12, 0.08, 0.1]]).repeat(3, 1).requires_grad_()
    opacity = torch.tensor([0.5, 0.6, 0.8], requires_grad=True)
    rgb = torch.eye(3, requires_grad=True)
    frame = integrate(x, q, scale, opacity, rgb, cam, surface, antialiased=False)
    torch.testing.assert_close(frame.rgb[8, 9], 0.5 * rgb[0] + 0.5 * near[0])
    assert frame.alpha[8, 9] == 0.5 and frame.visible(1)[8, 9] == 0.5
    assert frame.visible(3)[8, 10] > 0
    assert frame.rgb[8, 10, 1] > 0 and frame.rgb[8, 10, 2] < far[1, 2]
    frame.rgb[8, 9:11].square().sum().backward()
    assert far.grad[0].abs().sum() == 0 and near.grad.norm() > 0
    assert (rgb.grad[2] == 0).all() and rgb.grad[1].sum() > 0 and opacity.grad[2] == 0
    assert x.grad[0].norm() > 0 and torch.isfinite(x.grad).all()
    assert scale.grad.norm() > 0 and frame.means2d.absgrad[0, 0].sum() > 0


def test_legacy_package_alias():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from gaussian_head.hybrid.manifold import Camera as Alias

        assert Alias is Camera
