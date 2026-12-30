"""Wet oral surfaces lit through the moving aperture.

Vertices and light blockers come from the same articulated mesh. In
particular, a seated arch is used in both shadow and camera passes.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .manifold import Camera, Hit, NormalField, barycentric, scan
from .mouth_light import exposure, hemisphere, scatter_matrix, visibility
from .wetting import dot, smooth, unit


class OralSamples(NamedTuple):
    pixel: Tensor
    z: Tensor
    tag: Tensor
    triangle: Tensor
    bary: Tensor
    irradiance: Tensor
    reflection: Tensor


def interpolate(value, tri, bc):
    return (value[tri] * bc[:, :, None]).sum(1)


class OralSurface(nn.Module):
    """Upper and lower enamel, gum, tongue and lining in this order.

    Input triangle indices address the complete rig. Vertex materials are
    supplied in sorted, unique oral vertex order. Front and down are head
    axes. Reflectance is linear RGB. Lamp energy is relative to the diffuse
    white used for the surrounding Gaussian appearance.
    """

    def __init__(
        self,
        rest: Tensor,
        faces: Tensor,
        tag: Tensor,
        blockers: Tensor,
        tissue: Tensor,
        tooth_id: Tensor,
        albedo: Tensor,
        lights: Tensor,
        front: Tensor,
        down: Tensor,
        *,
        samples=88,
        resolution=352,
        gradient=None,
    ):
        super().__init__()
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or tag.shape != (len(faces),)
        ):
            raise ValueError("invalid oral faces")
        idx, inv = torch.unique(faces.long(), return_inverse=True)
        if idx.min() < 0 or idx.max() >= len(rest):
            raise IndexError("bad oral topology")
        if (
            blockers.ndim != 2
            or blockers.shape[1] != 3
            or blockers.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected triangular shadow casters")
        if len(blockers) and (blockers.min() < 0 or blockers.max() >= len(rest)):
            raise IndexError("bad occluder index")
        if (
            tissue.shape != (len(idx), 5)
            or tooth_id.shape != (len(idx),)
            or albedo.shape != (len(idx), 3)
        ):
            raise ValueError("oral materials must match sorted unique vertex order")
        if (
            (tissue < 0).any()
            or (tissue.sum(1) <= 0).any()
            or (albedo < 0).any()
            or (albedo > 1).any()
            or not torch.isfinite(tissue).all()
            or not torch.isfinite(albedo).all()
        ):
            raise ValueError("invalid oral materials")
        if (
            lights.ndim != 2
            or not len(lights)
            or lights.shape[1] != 5
            or (lights[:, :3].norm(dim=1) < 1.0e-5).any()
            or (lights[:, 3:] <= 0).any()
            or not torch.isfinite(lights).all()
        ):
            raise ValueError(
                "light rows require direction, relative power and angular concentration"
            )
        self.resolution = resolution
        self.register_buffer("index", idx)
        self.register_buffer("tri", inv.view(-1, 3))
        self.register_buffer("tag", tag.long())
        self.register_buffer("blockers", torch.cat((blockers, faces), 0).long())
        self.register_buffer("rest", rest[idx])
        self.register_buffer("tissue", tissue / tissue.sum(1, keepdim=True))
        self.register_buffer("albedo", albedo)
        self.register_buffer("basis", hemisphere(front, down, samples))
        self.register_buffer("lights", lights)
        self.register_buffer("front", unit(front))
        self.register_buffer("down", unit(down))
        self.register_buffer("tooth_id", tooth_id.long())
        self.register_buffer(
            "film",
            rest.new_tensor(
                [
                    [0.12, 0.014, 32.0],
                    [0.138, 0.019, 41.0],
                    [0.048, 0.043, 16.0],
                    [0.18, 0.127, 29.0],
                    [0.009, 0.043, 11.0],
                ]
            ),
        )
        # A measured material-space gradient travels with the arch or tongue.
        if gradient is not None and gradient.shape != albedo.shape:
            raise ValueError("invalid oral height gradients")
        self.register_buffer(
            "gradient", torch.zeros_like(albedo) if gradient is None else gradient
        )
        labels = self.tissue.argmax(1)
        # Split diffusion at the tooth boundary, across arches, and across materials.
        region = torch.stack((labels, torch.where(labels < 2, tooth_id.long(), -1)), 1)
        _, component = torch.unique(region, dim=0, return_inverse=True)
        self.register_buffer("component", component)
        self.register_buffer("scatter", scatter_matrix(self.rest, self.tri, component))
        self.normal = NormalField(self.tri, len(idx))
        self.register_buffer("initial_normal", self.normal(self.rest))
        self.response = nn.Parameter(torch.zeros_like(self.film))
        self.tint = nn.Parameter(torch.zeros_like(albedo))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self.normal = NormalField(self.tri, len(self.index))
        return self

    def shade(self, all_vertices: Tensor, camera: Camera, rotation=None) -> OralSamples:
        v = all_vertices[self.index]
        n = self.normal(v)
        projected = camera.project(v)
        ids, z = scan(projected, self.tri, camera.width, camera.height)
        pixel = torch.where(ids.flatten() >= 0)[0]
        face = ids.flatten()[pixel].long()
        tri = self.tri[face]
        bc = barycentric(projected[tri], camera.pixel(pixel))

        def at(value):
            return interpolate(value, tri, bc)

        directions = unit(self.lights[:, :3])
        if rotation is not None:
            directions = directions @ rotation
        vis = visibility(all_vertices, self.blockers, v, n, self.basis, self.resolution)
        terms, windows = exposure(
            n,
            vis,
            self.basis,
            directions,
            self.lights[:, 4],
            self.lights[:, 3],
            self.scatter,
        )
        direct, access, aperture = terms.split(1, 1)
        # Integrate reflected light on each separate crown. Never normalize by
        # the darkest visible tooth or by a target frame's mean brightness.
        enamel = self.tissue[:, :2].sum(1, keepdim=True)
        weight = enamel * (0.25 + 0.75 * dot(n, self.front).clamp(0.0, 1.0))

        def pool(value):
            return torch.zeros_like(value).index_add(0, self.component, value)[
                self.component
            ]

        scattered = pool(weight * (0.66 * direct + 0.34 * access)) / pool(
            weight
        ).clamp_min(1.0e-6)
        light = 0.70 * direct + 0.18 * access + 0.12 * aperture
        light = torch.lerp(light, scattered, 0.28 * enamel)
        # Depth in the living oral cavity attenuates the diffuse bounce. Direct
        # lighting already contains lip and tooth shadows at the posed surface.
        depth = (v @ self.front).amax() - v @ self.front
        decay = torch.exp(-depth[:, None] / 23.0)
        lining = self.tissue[:, 3:].sum(1, keepdim=True)
        bounce = (
            (0.075 + 0.085 * enamel) * decay * aperture.sqrt() * (1 - 0.32 * lining)
        )
        irradiance = at(light + bounce)
        group = at(self.tissue)
        design = self.film * torch.exp(
            self.response.tanh() * self.film.new_tensor([0.75, 0.41, 0.64])
        )
        strength, slope, exponent = (group @ design).split(1, 1)
        current, original = unit(at(n)), unit(at(self.initial_normal))
        grad = at(self.gradient)
        tangent = grad - dot(original, grad) * original
        rotated = tangent - (original + current) * dot(current, tangent) / (
            1 + dot(current, original)
        ).clamp_min(0.14)
        normal = unit(current - slope * rotated)
        view = unit(camera.origin - at(v))
        cosine = dot(view, normal).clamp(0.0, 1.0)
        reflected = 2.0 * normal * cosine - view
        angle = (reflected @ directions.T).clamp(-1.0, 1.0) - 1
        lobe = 0.87 * (angle * exponent).exp() + 0.13 * (angle * 10.5).exp()
        energy = (lobe * self.lights[:, 3] * at(windows).clamp_min(0).pow(0.52)).sum(
            1, keepdim=True
        )
        reflection = (
            smooth(cosine / 0.23)
            * strength
            * energy
            * (1.0 + 2.78 * (1 - cosine).pow(5))
        )
        return OralSamples(
            pixel, z.flatten()[pixel], self.tag[face], tri, bc, irradiance, reflection
        )

    def color(self, samples: OralSamples):
        pigment = self.albedo * torch.exp(0.27 * self.tint.tanh())
        diffuse = interpolate(pigment, samples.triangle, samples.bary)
        return (
            (diffuse * samples.irradiance + samples.reflection)
            .clamp_min(1.0e-9)
            .pow(1 / 2.2)
        )

    def forward(self, vertices, camera, rotation=None):
        s = self.shade(vertices, camera, rotation)
        return Hit(s.pixel, s.z, self.color(s), s.tag)

    @torch.no_grad()
    def measure(self, observations, *, prior_weight=0.5):
        """Recover one view-independent linear reflectance from qualified rays.

        Each item is (samples, display_rgb[H,W,3], visible_mask[H,W]).
        Supply masks from the external skin depth and photographic support,
        excluding clipped pixels, seals and tracking errors.
        """
        if prior_weight < 0:
            raise ValueError("invalid prior weight")
        mass = torch.zeros_like(self.albedo[:, :1])
        sums = torch.zeros_like(self.albedo)
        for samples, color, mask in observations:
            if (
                mask.shape != color.shape[:2]
                or mask.dtype != torch.bool
                or color.shape[-1] != 3
            ):
                raise ValueError("expected RGB photo and bool support")
            y = color.reshape(-1, 3)[samples.pixel]
            ok = mask.flatten()[samples.pixel] & (y.amax(1) < 0.995) & (y.amin(1) > 0)
            ok = (
                ok
                & (samples.irradiance[:, 0] > 0.025)
                & (samples.reflection[:, 0] < 0.085)
            )
            a = (
                y.clamp_min(0).pow(2.2) - samples.reflection
            ) / samples.irradiance.clamp_min(0.025)
            ok = ok & torch.isfinite(a).all(1) & (a.amin(1) >= 0) & (a.amax(1) <= 1.2)
            idx = samples.triangle[ok].flatten()
            w = samples.bary[ok] * samples.irradiance[ok].sqrt()
            sums.index_add_(0, idx, (w[:, :, None] * a[ok, None]).view(-1, 3))
            mass.index_add_(0, idx, w.reshape(-1, 1))
        if not mass.any():
            raise ValueError("no qualified oral rays")
        estimate = (sums + prior_weight * self.albedo) / (
            mass + prior_weight
        ).clamp_min(1.0e-7)
        self.albedo.copy_(torch.where(mass > 0, estimate.clamp(0.0, 1.0), self.albedo))
        return mass[:, 0]
