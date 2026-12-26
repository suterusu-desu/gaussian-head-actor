# SPDX-License-Identifier: MIT
import pytest
import torch

from gaussian_head_actor.volumetric.relight.globe_diffuse import Exchange


def fixture(supplied=True):
    generator = torch.Generator().manual_seed(120)
    coords = torch.randn(87, 3, dtype=torch.float64, generator=generator)
    side = torch.arange(len(coords)) % 2
    area = 0.1 + torch.rand(len(side), dtype=torch.float64, generator=generator)
    model = Exchange.bind(
        coords, side, 0.22, area=area if supplied else None, patches=80
    )
    x = torch.rand(len(coords), 3, dtype=coords.dtype, generator=generator)
    return model, side, x


@pytest.mark.parametrize("supplied", [True, False])
def test_positive_conservation(supplied):
    op, _, x = fixture(supplied)
    y = op.spread(x)
    for region in op.regions:
        i = region.index
        assert (y[i] >= x[i].amin(0) - 1.0e-9).all() and (
            y[i] <= x[i].amax(0) + 1.0e-9
        ).all()
        torch.testing.assert_close(region.area @ y[i], region.area @ x[i])
    torch.testing.assert_close(op.spread(torch.ones_like(x)), torch.ones_like(x))


def test_superposition_and_separate_eyes():
    op, side, x = fixture()
    z = x.flip(0)
    torch.testing.assert_close(
        op.spread(0.4 * x + 1.7 * z), 0.4 * op.spread(x) + 1.7 * op.spread(z)
    )
    assert not op.spread(x * 0).any()
    x[side == 1] = 0
    assert not op.spread(x)[side == 1].any()


def test_adjoint_and_bounds():
    op, side, x = fixture()
    source = x.requires_grad_()
    score = op.spread(source).square().sum()
    g = torch.autograd.grad(score, source)[0]
    assert torch.isfinite(g).all() and g.mean() > 0
    for bad in (0.0, -0.2, float("nan")):
        with pytest.raises(ValueError):
            Exchange.bind(x, side, bad)
    for invalid in [x * 0, x[:2], x.long(), x * float("nan")]:
        with pytest.raises(ValueError):
            Exchange.bind(invalid, side, 0.21)
    with pytest.raises(ValueError):
        op.spread(x[:4])
