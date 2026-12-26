# SPDX-License-Identifier: MIT
"""Native calibration with a deterministic two-eye aperture and real optical paths."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_matched_optics import observed
from test_scleral_paths import coating

from gaussian_head_actor import cli
from gaussian_head_actor.volumetric.relight.matched_optics import ApertureFit
from gaussian_head_actor.volumetric.relight.physical import LitFrame
from gaussian_head_actor.volumetric.relight.render import encode
from gaussian_head_actor.volumetric.relight.scleral_fit import (
    _evaluate,
    _observe,
    refit_sclera,
)


class Photographs:
    def __init__(self, w, k, target):
        self.ids = [8, 2]
        self.w = w.expand(2, -1, -1)
        self.k = k
        self.size = len(target)
        self.backing = SimpleNamespace(
            frames=target.expand(2, -1, -1, -1),
            indices={8: 0, 2: 1},
            colors=w.new_zeros(2, 3),
        )

    def __getitem__(self, i):
        assert i in self.ids
        return self.w[self.ids.index(i)], self.k, 0, None


def calibration(monkeypatch, *, visible=True):
    f, p, *_, lamp = observed()
    p.size = 96
    p.k = p.w.new_tensor([[190.0, 0.0, 48.0], [0.0, 190.0, 48.0], [0.0, 0.0, 1.0]])
    g = torch.arange(96) + 0.5
    y, x = torch.meshgrid(g, g, indexing="ij")

    def draw(view, channels):
        rgb = channels.new_zeros(96, 96, channels.shape[1])
        if visible:
            for center, site in [(18.0, 1), (78.0, 7)]:
                area = (x - center).square() + (y - 48).square() < 17.0**2
                rgb[area] = channels[site]
        return rgb, channels.new_ones(96, 96)

    p.draw = draw
    monkeypatch.setattr(
        "gaussian_head_actor.volumetric.relight.integration.Integration.build",
        lambda *args, **kwargs: p,
    )
    f.scleral_paths().seen = torch.ones(len(f.actor.layer.inner))
    fit = ApertureFit.bind(f)
    m = coating(f.actor.eyes)
    truth = replace(m, shell=m.shell * 1.42, iris=m.iris * 1.28)
    f.actor.eyes = truth
    rgb = f.studio(p.w, p.k, p.size).color
    target = (encode(rgb).clamp(0.0, 1.0) * 255.0).round().byte()
    photos = Photographs(p.w, p.k, target)
    f.actor.eyes = f.actor.layer.seed
    poses = []

    def pose(*, gaze):
        poses.append(gaze.tolist())
        angle = gaze[0].deg2rad()
        a, b = angle.cos(), angle.sin()
        r = p.w.new_tensor([[a, 0.0, b], [0.0, 1.0, 0.0], [-b, 0.0, a]])
        initial = f.snapshot.globe
        rotated = replace(
            initial,
            right=initial.right @ r,
            axis=initial.axis @ r,
            pole=initial.center + (initial.pole - initial.center) @ r,
            apex=initial.center + (initial.apex - initial.center) @ r,
        )
        s = replace(f.snapshot, globe=rotated)
        frame = LitFrame(f.actor, s)
        frame.seen = f.seen
        frame.cap = SimpleNamespace(snapshot=s, lights=f.cap.lights)
        frame.prepare_studio = lambda **kwargs: None
        frame.scleral_paths().seen = torch.ones(len(f.actor.layer.inner))
        return frame

    f.actor.pose = pose
    return fit, photos, poses, lamp, truth


@torch.no_grad()
def test_premultiplied_calibration_matches_render(monkeypatch):
    fit, photos, _, _, truth = calibration(monkeypatch)
    eye = fit.frame.actor.eyes
    view = _observe(fit, photos, 8, 0, measured=True)
    f = fit.frame
    w, k, _, _ = photos[8]
    shot = f.studio_pass(w, k, photos.size)
    fit.frame.actor.eyes = truth
    replay = f.studio_pass(w, k, photos.size)
    # Same iris, isolate only the shell contribution.
    d, base, _ = view.coefficients(replace(eye, iris=truth.iris))
    actual = replay.compose(truth).reshape(-1, 3)[replay.pixel]
    assert torch.equal(shot.pixel, replay.pixel)
    torch.testing.assert_close(
        _evaluate(truth, d, view.basis, base), encode(actual).clamp(0.0, 1.0)
    )


def test_both_solves_reduce_measured_error_without_exposure_or_pose_edits(monkeypatch):
    fit, photos, poses, lamp, _ = calibration(monkeypatch)
    f = fit.frame
    w, k, _, _ = photos[2]
    reference = photos.backing.frames[0].float() / 255.0
    before = f.studio(w, k, photos.size)
    prior = f.actor.eyes
    report = refit_sclera(fit, photos, views=2, size=96, slices=32)
    assert report["applied"] and report["frames"] == report["pairs"] == 2
    assert poses == [[-20.0, 0.0], [20.0, 0.0]]
    after = f.studio(w, k, photos.size)
    assert torch.equal(before.alpha, after.alpha)
    assert prior.shell is None and f.actor.eyes.shell is not None
    assert torch.equal(prior.mix, f.actor.eyes.mix)
    assert not torch.equal(prior.iris, f.actor.eyes.iris)
    assert lamp.grad is None

    def error(render):
        return (encode(render.color).clamp(0.0, 1.0) - reference).square().mean()

    assert error(after) < 0.4 * error(before)


@pytest.mark.parametrize("visible", [False, True])
def test_missing_rays_or_black_source_retains_material(monkeypatch, visible):
    fit, photos, poses, lamp, _ = calibration(monkeypatch, visible=visible)
    before = fit.frame.actor.eyes
    with torch.no_grad():
        lamp.zero_()
    assert not refit_sclera(fit, photos, views=2)["applied"]
    assert fit.frame.actor.eyes is before and not poses
    with pytest.raises(ValueError):
        refit_sclera(fit, photos, views=0)


def test_scleral_fit_requires_opt_in():
    parser = cli.build_parser()
    common = ["--out", "result.npz", "--originals", "frames", "--targets", "targets"]
    for args in (
        ["neutral-fit", "bundle", "binding"],
        ["neutral-optics", "bundle", "binding", "seed.npz"],
    ):
        assert parser.parse_args(args + common).sclera_views == 0
        flags = args + common + ["--sclera-views", "80"]
        assert parser.parse_args(flags).sclera_views == 80
