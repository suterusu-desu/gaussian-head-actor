"""Synthetic paired crowns, occluder and oral photometry."""

import pytest
import torch

from gaussian_head_actor.hybrid.dentition import OralSurface
from gaussian_head_actor.hybrid.manifold import Camera


def fixture():
    # Two physically separate pieces. The lip is an occluder in front.
    v = torch.tensor(
        [
            [-2.0, -2.0, 30.0],
            [-2.0, 2.0, 30.0],
            [0.0, -2.0, 30.0],
            [0.0, 2.0, 30.0],
            [0.25, -2.0, 30.0],
            [0.25, 2.0, 30.0],
            [2.0, -2.0, 30.0],
            [2.0, 2.0, 30.0],
            [-10.0, -10.0, 26.0],
            [-10.0, 10.0, 26.0],
            [10.0, -10.0, 26.0],
            [10.0, 10.0, 26.0],
        ]
    )
    faces = torch.tensor([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]])
    lip = torch.tensor([[8, 9, 10], [9, 11, 10]])
    tag = torch.tensor([4, 4, 5, 5])
    tooth = torch.tensor([0] * 4 + [1] * 4)
    tissue = torch.nn.functional.one_hot(tooth, 5).float()
    albedo = torch.tensor([[0.74, 0.56, 0.42]]).repeat(8, 1)
    mouth = OralSurface(
        v,
        faces,
        tag,
        lip,
        tissue,
        tooth,
        albedo,
        torch.tensor([[0.2, 0.0, -1.0, 0.4, 35.0]]),
        torch.tensor([0.0, 0.0, -1.0]),
        torch.tensor([0.0, 1.0, 0.0]),
        samples=16,
        resolution=48,
    )
    cam = Camera(
        torch.eye(4),
        torch.tensor([[150.0, 0.0, 15.0], [0.0, 150.0, 16.0], [0.0, 0.0, 1.0]]),
        30,
        32,
    )
    return v, mouth, cam


def test_real_lip_occlusion_darkens_enamel_without_alpha_changes():
    v, m, cam = fixture()
    closed = m(v, cam)
    v[8:, 1] += 18
    open_hit = m(v, cam)
    assert torch.equal(open_hit.pixel, closed.pixel)
    assert open_hit.rgb.mean() > 0.5 and open_hit.rgb.mean() > 2 * closed.rgb.mean()
    assert set(open_hit.tag.tolist()) == {4, 5}
    torch.testing.assert_close(open_hit.z, torch.full_like(open_hit.z, 30.0))
    open_hit.rgb.sum().backward()
    assert m.tint.grad.norm() > 0 and m.response.grad.norm() > 0
    assert torch.isfinite(m.response.grad).all()
    assert m.scatter.to_dense()[:4, 4:].sum() == 0


def test_per_vertex_recovery_respects_visibility_and_rejects_bad_labels():
    v, m, cam = fixture()
    v[8:, 1] += 18
    samples = m.shade(v, cam)
    photo = torch.zeros(32, 30, 3)
    reference = m.albedo.clone()
    photo.view(-1, 3)[samples.pixel] = m.color(samples)
    m.albedo.mul_(0.65)
    mask = torch.zeros(32, 30, dtype=torch.bool)
    with pytest.raises(ValueError, match="qualified"):
        m.measure([(samples, photo, mask)])
    mask[:, :15] = True
    weight = m.measure([(samples, photo, mask)], prior_weight=0.0)
    assert (weight[:4] > 0).all() and (weight[4:] == 0).all()
    torch.testing.assert_close(m.albedo[:4], reference[:4])
    torch.testing.assert_close(m.albedo[4:], reference[4:] * 0.65)
