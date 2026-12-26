# SPDX-License-Identifier: MIT
"""Synthetic geometry only. Exercise closed, moving trim rows and their caster."""

import numpy as np
import pytest

from gaussian_head_actor.raw.neckline import clip, metric_level, rows


def cylinder(count=25, heights=(-14, -6, 0, 3)):
    phi = np.arange(count) * (2.0 * np.pi / count)
    ray = np.stack([10.0 * np.cos(phi), np.zeros(count), 10.0 * np.sin(phi)], axis=1)
    v = np.vstack([ray + np.array([0, y, 0]) for y in heights])
    a = np.arange((len(heights) - 1) * count)
    b = a + (np.where((a + 1) % count == 0, 1 - count, 1))
    faces = np.vstack([np.c_[a, a + count, b], np.c_[a + count, b + count, b]])
    return v, faces


def test_moving_edge_no_cap():
    v, f = cylinder()
    level = metric_level(v, f, v[:, 1] + 0.81 + 0.15 * v[:, 0])
    cut = clip(f, level)
    # The inclined plane crosses each vertical, plus the two horizontal edges through y=0.
    assert len(cut.edges) == 52
    assert np.sum(v[cut.edges[:, 0], 1] == v[cut.edges[:, 1], 1]) == 2
    assert len(cut.edges) == len(np.unique(cut.edges, axis=0))
    assert np.all((cut.fraction > 0) & (cut.fraction < 1))
    x = np.vstack([v, cut.positions(v)])
    # The two triangles adjacent to a crossing reuse the same new vertex.
    ids = cut.triangles
    assert ids.max() == len(x) - 1
    a, b, c = x[ids].transpose(1, 0, 2)
    assert np.all((np.cross(b - a, c - a) * a).sum(1) > 0)
    perimeter = np.sort(
        np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]), axis=1
    )
    edges, use = np.unique(perimeter, axis=0, return_counts=True)
    assert np.all(use <= 2)
    assert np.sum(use == 1) == 25 + len(cut.edges)
    assert np.sum((use == 1) & (edges[:, 0] >= len(v))) == len(cut.edges)
    M = np.array([[1.0, 0.02, 0.07], [0.04, 0.95, 0.1], [0.0, -0.08, 1.0]])
    offset = np.array([3, 4, -7])
    np.testing.assert_allclose(
        cut.positions(v @ M + offset), cut.positions(v) @ M + offset, atol=1.0e-12
    )
    y = level[cut.edges]
    np.testing.assert_allclose(
        (1.0 - cut.fraction) * y[:, 0] + cut.fraction * y[:, 1], 0.0, atol=1.0e-12
    )


def test_level_exact_vertex_and_empty():
    v, f = cylinder()
    y = metric_level(v, f, v[:, 1])
    np.testing.assert_allclose(y, v[:, 1])
    cut = clip(f, y)
    assert len(cut.triangles) == 100
    assert len(cut.edges) == 0
    assert cut.positions(v).shape == (0, 3)
    empty = clip(f, np.ones(len(v)))
    assert empty.triangles.shape == (0, 3)
    keep = clip(f, -np.ones(len(v)))
    np.testing.assert_equal(keep.triangles, f)


def test_ring_support_spacing_and_alignment():
    v, f = cylinder()
    level = metric_level(v, f, v[:, 1])
    ids, bary, tan, s, depth = rows(v, f, level)
    values = (level[f[ids]] * bary).sum(1)
    np.testing.assert_allclose(values, -depth, atol=1.0e-11)
    assert np.all(bary >= 0)
    np.testing.assert_allclose(bary.sum(1), 1)
    np.testing.assert_allclose(np.linalg.norm(tan, axis=1), 1)
    np.testing.assert_allclose(tan[:, 1], 0.0, atol=1.0e-11)
    assert np.all(s > 0)
    x = np.einsum("ijk,ij->ik", v[f[ids]], bary)
    for d in np.unique(depth):
        ring = x[depth == d]
        step = np.linalg.norm(np.roll(ring, 1, axis=0) - ring, axis=1)
        assert step.max() <= 0.54 + 1.0e-10
        assert step.min() > 0.95 * step.max()
    # Degenerate intersections on one vertex should collapse gracefully.
    ids, bary, *_ = rows(v, f, level, bands=[(6.0, 0.4, 0.4, 0.25)])
    np.testing.assert_allclose((level[f[ids]] * bary).sum(1), -6.0)


def test_reject_open_multiloop_or_invalid_input():
    v, f = cylinder()
    for invalid in [f[:, ::-2], f - 1, f.astype(float)]:
        with pytest.raises(ValueError):
            clip(invalid, v[:, 1])
    with pytest.raises(ValueError):
        rows(v, f, np.full(len(v), np.nan))
    with pytest.raises(ValueError):
        rows(v, f, v[:, 1], bands=[])
    with pytest.raises(ValueError):
        rows(v, f, v[:, 1], bands=[(1.0, 0.3, 0.0, 1.0)])
    with pytest.raises(ValueError):
        rows(v, f, v[:, 1] + 30.0)
    # Removing a seam or joining disconnected tubes must not bridge them.
    with pytest.raises(ValueError):
        rows(v, f[~np.any(f % 25 == 0, axis=1)], v[:, 1])
    with pytest.raises(ValueError):
        rows(np.vstack([v, v]), np.vstack([f, f + len(v)]), np.tile(v[:, 1], 2))


def test_cpu_tensor_pivots_have_gradients():
    torch = pytest.importorskip("torch")
    v, f = cylinder()
    cut = clip(f, v[:, 1] + 0.84)
    p = torch.tensor(v, dtype=torch.float32, device="cpu", requires_grad=True)
    dynamic = cut.tensors(p)
    new = dynamic.positions(p)
    assert new.dtype == p.dtype
    np.testing.assert_allclose(new.detach().numpy(), cut.positions(v), atol=1.0e-6)
    new[:, 0].sum().backward()
    assert p.grad.isfinite().all()
    np.testing.assert_allclose(p.grad[:, 0].sum(), len(cut.edges), atol=1.0e-5)
