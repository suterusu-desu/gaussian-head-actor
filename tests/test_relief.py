# SPDX-License-Identifier: MIT
"""No captures, trained weights, GPU or rig assets needed."""

import math

import pytest
import torch

from gaussian_head_actor.volumetric.relight.relief import Relief, Stencil, limited


def fixture():
    x = torch.linspace(0, 1, 9, dtype=torch.float64)
    xy = torch.cartesian_prod(x, x)
    points = torch.cat([xy, 0 * xy[:, :1]], 1)
    frame = torch.eye(3, dtype=xy.dtype).repeat(len(points), 1, 1)
    layer = torch.ones(len(xy), dtype=torch.long)
    stencil = Stencil.build(xy, layer, width=0.24)
    return stencil, points, frame


def rotation():
    s, c = math.sin(0.763), math.cos(0.763)
    return torch.tensor(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float64
    )


def test_reference_gradient_and_stretch():
    field, p, f = fixture()
    h = 0.2 * p[:, 0] - 0.6 * p[:, 1]
    for factor in [1.0, 2.0, 3.5]:
        q = p * p.new_tensor([1.0, factor, 1.0])
        op = field.differential(q, f, regularization=0)
        correct = p.new_tensor([0.2, -0.6 / factor]).expand(len(p), 2)
        torch.testing.assert_close(op.gradient(h), correct)
        assert not op.gradient(h * 0 + 2).count_nonzero()


def test_equivariance_and_height_origin():
    s, p, f = fixture()
    h = 0.08 * torch.sin(6 * p[:, 0] + p[:, 1])
    surf = Relief.bind(s, p, f, h)
    r = rotation()
    q = p.clone()
    q[:, 0] *= 1.0 + p[:, 0]
    a = surf.slopes(q, f)
    torch.testing.assert_close(surf.slopes(q @ r.T + 4, r @ f), a)
    torch.testing.assert_close(Relief.bind(s, p, f, h + 20.0).slopes(q, f), a)
    assert not Relief.bind(s, p, f, h * 0 + 1).slopes(q, f).count_nonzero()


def test_contact_and_isolated_sample():
    _, p, f = fixture()
    xyz = torch.cat((p, p, p[:1]), 0)
    frames = torch.cat((f, f, f[:1]), 0)
    layer = torch.cat(
        [torch.zeros(len(p)), torch.ones(len(p)), torch.tensor([2.0])]
    ).long()
    chart = Stencil.build(xyz, layer, width=0.36)
    h = torch.cat([p[:, 0], -p[:, 0], p.new_tensor([7.0])])
    slopes = Relief.bind(chart, xyz, frames, h).slopes(xyz, frames)
    assert slopes[: len(p), 0].min() > 0.7
    assert slopes[len(p) : -1, 0].max() < -0.7
    assert not slopes[-1].count_nonzero()
    torch.testing.assert_close(chart.smooth(torch.ones_like(h)), torch.ones_like(h))


def test_strain_release_is_differentiable_at_rest():
    s, p, f = fixture()
    h = 0.05 * torch.cos(6 * p[:, 1])
    surf = Relief.bind(s, p, f, h)
    expected = limited(s.differential(p, f).gradient(h))
    torch.testing.assert_close(expected, surf.slopes(p, f))
    assert (1.0 - surf.strength(p * (1.0 + 1.0e-5))).abs().max() < 1.0e-6
    q = p * p.new_tensor([1.0, 2.5, 1.0])
    assert surf.strength(q).mean() < 0.03 and surf.strength(q).min() > 0
    assert surf.slopes(q, f).norm() < 0.03 * expected.norm()


def test_fit_derivatives():
    s, p, f = fixture()
    h = (0.03 * torch.sin(5 * p[:, 1])).requires_grad_()
    angle = Relief.bind(s, p, f, h).slopes(1.1 * p, f)
    gradient = torch.autograd.grad(angle.square().sum(), h)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_degenerate_and_invalid_inputs():
    z = torch.zeros(3, 3)
    f = torch.eye(3)[None].expand(3, 3, 3)
    h = torch.arange(3.0).float()
    tags = torch.zeros(3, dtype=torch.long)
    g = Stencil.build(z, tags, width=0.5)
    assert not g.differential(z, f).gradient(h).count_nonzero()
    for width in [0.0, -1.0, float("nan")]:
        with pytest.raises(ValueError):
            Stencil.build(z, tags, width=width)
    for bad in [z[:2], z * float("inf"), z.long()]:
        with pytest.raises(ValueError):
            Stencil.build(bad, tags, width=0.2)
    with pytest.raises(ValueError):
        Stencil.build(z, h, width=0.2)
    with pytest.raises(ValueError):
        g.differential(z, z)
    with pytest.raises(ValueError):
        Relief.bind(g, z, f, h * float("nan"))
    with pytest.raises(ValueError):
        limited(z, limit=0)


def test_lid_stencil_keeps_opposing_surfaces_separate():
    from types import SimpleNamespace

    import numpy as np

    from gaussian_head_actor.volumetric.relight.relief import lid_stencil

    rest = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    probe = rest.clone()
    probe[2, 1] *= 1.9
    rig = SimpleNamespace(
        F_np=np.array([[0, 1, 2]]),
        J_rest=torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-30.0, 0.0, 0.0], [30.0, 0.0, 0.0]]
        ),
        G={"eyelid_thickness": np.array([1, 0, 0]), "eye_sockets": np.array([0, 1, 0])},
        closure=SimpleNamespace(pose=lambda *args: probe),
    )
    surface = SimpleNamespace(
        rig=rig,
        margin=torch.arange(6),
        rest=rest,
        tri=torch.tensor([[0, 1, 2]]).expand(6, 3),
        bary=torch.eye(3).repeat(2, 1),
        part=torch.tensor([2, 2, 2, 3, 3, 3]),
    )
    graph = lid_stencil(surface)
    labels = surface.part.float()
    torch.testing.assert_close(graph.smooth(labels), labels)
    assert torch.equal(rest[2], torch.tensor([0.0, 2.0, 0.0]))
    assert (graph.weight.sum(1) - 1).abs().max() < 1.0e-6
    rig.G["eyelid_thickness"][:] = 0
    with pytest.raises(ValueError):
        lid_stencil(surface)
