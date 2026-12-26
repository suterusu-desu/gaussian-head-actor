# SPDX-License-Identifier: MIT
"""Reciprocal anisotropic scatter, independent of subject or renderer."""

from dataclasses import replace

import pytest
import torch

from gaussian_head_actor.volumetric.relight.globe_diffuse import Exchange
from gaussian_head_actor.volumetric.relight.ocular import Globe
from gaussian_head_actor.volumetric.relight.scleral_exchange import (
    Meridian,
    hemisphere,
    meridian,
)


def setup(vertical=False):
    rng = torch.Generator().manual_seed(913)
    center = torch.tensor([[-8.0, 1.0, 4.0], [8.0, 1.0, 4.0]], dtype=torch.float64)
    marks = center.new_tensor(
        [[-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, -4.4], [2.0, 0.0, -3.5]]
    )
    if vertical:
        marks[:2] = marks[:2, [1, 0, 2]]
    g = Globe.fit(center[:, None] + marks[None], center.new_full((2, 1), 2.6))
    n = 102
    side = torch.arange(n) % 2
    x = torch.randn(n, 3, dtype=center.dtype, generator=rng)
    partition = Meridian.from_rest(g, x, side)
    area = torch.rand(n, dtype=x.dtype, generator=rng) + 0.05
    filters = tuple(
        Exchange.bind(x, side, width, patches=32, area=area) for width in (0.19, 0.36)
    )
    return g, side, x, area, partition, filters


def test_canonical_meridian_independent_of_chart_order():
    for vertical in (True, False):
        g, _, _, _, part, _ = setup(vertical)
        direction = part.nasal[:, :1] * g.right + part.nasal[:, 1:] * g.down
        expected = torch.nn.functional.normalize(g.center.flip(0) - g.center, dim=1)
        torch.testing.assert_close(direction, expected)
        # Swapping both globe labels preserves anatomy.
        torch.testing.assert_close(
            meridian(g[torch.tensor([1, 0])]), part.nasal.flip(0)
        )
        # The meridian is nonsingular at the poles.
        axis = part.nasal
        zero = hemisphere(axis * 0.0, axis)
        torch.testing.assert_close(zero, zero.new_full((2,), 0.5))
        assert hemisphere(axis, axis).min() > 0.99
        assert hemisphere(-axis, axis).max() < 0.01


def test_exchange_has_unit_response_and_reciprocal_light_paths():
    _, side, x, a, part, filters = setup()
    basis = part.basis
    rng = torch.Generator().manual_seed(271)
    source = torch.rand(x.shape, generator=rng, dtype=x.dtype)
    other = torch.rand(x.shape, generator=rng, dtype=x.dtype)
    mix = x.new_tensor([[0.5, 0.1, 0.2, 0.0, 0.1, 0.1], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])

    def transfer(v):
        return part.mix(basis(v, v, filters), mix)

    a = a[:, None]
    torch.testing.assert_close(
        transfer(torch.ones_like(source)), torch.ones_like(source)
    )
    torch.testing.assert_close(
        transfer(source + other), transfer(source) + transfer(other)
    )
    torch.testing.assert_close((a * source).sum(0), (a * transfer(source)).sum(0))
    x1 = (source * a * transfer(other)).sum(0)
    x2 = (other * a * transfer(source)).sum(0)
    torch.testing.assert_close(x1, x2)
    assert transfer(source).min() >= 0
    # The two eyes exchange no power, even for the broadest scattering scale.
    one = source * (side == 0)[:, None]
    assert not transfer(one)[side == 1].count_nonzero()
    # Require reciprocity of each separate incoming radiance field, too.
    for order in (0, 1):

        def single(v, order=order):
            layers = [v, torch.zeros_like(v)]
            return part.mix(basis(layers[order], layers[1 - order], filters), mix)

        torch.testing.assert_close(
            (source * a * single(other)).sum(0), (other * a * single(source)).sum(0)
        )


def test_exchange_is_differentiable_and_rejects_invalid_shapes():
    g, side, x, _, part, filters = setup(vertical=True)
    bright = x.abs().requires_grad_()
    mix = x.new_ones((2, 6), requires_grad=True)
    y = part.mix(part.basis(bright, bright * 0, filters), mix.softmax(1))
    y.sum().backward()
    assert torch.isfinite(bright.grad).all() and torch.isfinite(mix.grad).all()
    with pytest.raises(ValueError):
        meridian(replace(g, center=g.center[:1].expand_as(g.center)))
    for value in [x * 0, x[:, :2], x * float("nan")]:
        with pytest.raises(ValueError):
            Meridian.from_rest(g, value, side)
    with pytest.raises(ValueError):
        part.basis(bright, bright[:1], filters)
    with pytest.raises(ValueError):
        part.mix(part.basis(bright, bright, filters), mix.flatten())
