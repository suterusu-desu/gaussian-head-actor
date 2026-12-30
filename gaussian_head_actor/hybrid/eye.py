"""Calibrated two-sphere anterior optics with a rotating pigment plane.

Inputs are measured per eye. The tear interface, finite-area reflections,
lash shadows and iris refraction are evaluated anew for each physical ray.
A camera, gaze or expression index is never used to select stored colors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import grid_sample

from .manifold import Camera, Hit
from .wetting import attenuation, distances, dot, junction, lid_film, smooth, unit


@dataclass(frozen=True)
class EyeShape:
    center: Tensor
    axis: Tensor
    down: Tensor
    # globe radius, center separation, dome radius, iris plane, iris radius
    dimensions: Tensor

    def validate(self):
        if (
            self.center.shape != (3,)
            or self.axis.shape != (3,)
            or self.down.shape != (3,)
            or self.dimensions.shape != (5,)
        ):
            raise ValueError("invalid calibrated eye shape")
        data = torch.cat((self.center, self.axis, self.down, self.dimensions))
        if (
            not torch.isfinite(data).all()
            or torch.linalg.cross(unit(self.axis), unit(self.down)).norm() < 0.1
        ):
            raise ValueError("degenerate optical axes")
        r, d, c, a, i = self.dimensions
        if not (abs(r - c) < d < r + c and r > c > 0 and 0 < a < d + c and 0 < i < c):
            raise ValueError(
                "expected intersecting globe, corneal dome and iris behind the apex"
            )

    def basis(self) -> Tensor:
        n = unit(self.axis)
        u = unit(torch.linalg.cross(n, self.down))
        return torch.stack((u, torch.linalg.cross(u, n), n), dim=1)


class KeyLight(NamedTuple):
    direction: Tensor  # from eye to lamp
    radiance: Tensor  # linear RGB
    radius: Tensor  # apparent angular radius in radians


class Path(NamedTuple):
    z: Tensor
    normal: Tensor
    globe: Tensor
    point: Tensor
    reflection: Tensor
    iris_uv: Tensor
    sclera_uv: Tensor
    iris_weight: Tensor
    film: Tensor
    valid: Tensor


def _sphere(center, radius, origin, direction):
    offset = center - origin
    perp = torch.linalg.cross(offset.expand_as(direction), direction)
    det = radius.square() - dot(perp, perp)
    t = dot(offset, direction) - det.clamp_min(1.0e-10).sqrt()
    return torch.where((det > 0) & (t > 0), t, torch.inf)


def trace(
    origin: Tensor,
    rays: Tensor,
    center: Tensor,
    basis: Tensor,
    dimensions: Tensor,
    widths: Tensor,
    ior: float = 1.336,
) -> Path:
    """Input rays have camera z = 1. Output depth uses the same parameter."""
    r, d, c, chamber, limbus = dimensions
    axis = basis[:, 2]
    direction = unit(rays)
    z = torch.minimum(
        _sphere(center, r, origin, direction),
        _sphere(center + d * axis, c, origin, direction),
    )
    valid = torch.isfinite(z[:, 0])
    fallback = dot(center - origin, direction)
    z = torch.where(valid[:, None], z, fallback)
    z, point, globe, normal, clear, film = junction(
        origin, direction, z, center, axis, r, d, c, widths
    )
    cosine = (-dot(normal, direction)).clamp(0, 1)
    eta = 1 / ior
    refracted = (
        eta * direction
        + (eta * cosine - (1 - eta**2 * (1 - cosine.square())).clamp_min(0).sqrt())
        * normal
    )
    denom = dot(refracted, axis)
    distance = (chamber - dot(point - center, axis)) / denom.clamp_max(-1.0e-4)
    pigment = point + refracted * distance.clamp(0, 2 * r)
    uv = ((pigment - center) @ basis[:, :2]) / limbus
    weight = (
        smooth((1.074 - uv.norm(dim=1, keepdim=True)) / 0.157)
        * smooth((distance + 0.18) / 0.53)
        * clear
        * smooth(-denom / 0.14)
    )
    local = globe @ basis
    spherical = torch.stack(
        (
            torch.atan2(local[:, 0], local[:, 2]) / torch.pi,
            torch.asin(local[:, 1].clamp(-1, 1)) * (2 / torch.pi),
        ),
        1,
    )
    reflected = direction + 2 * cosine * normal
    return Path(
        (z / rays.norm(dim=1, keepdim=True))[:, 0],
        normal,
        globe,
        point,
        reflected,
        uv,
        spherical,
        weight,
        film,
        valid,
    )


def sample(image, uv, *, wrap=False):
    if wrap:
        # Longitude wraps continuously, latitude reaches the poles.
        w = image.shape[-1]
        image = torch.cat((image[..., -1:], image, image[..., :1]), -1)
        uv = torch.stack((uv[:, 0] * w / (w + 1), uv[:, 1]), 1)
    return grid_sample(
        image[None], uv[None, None], align_corners=True, padding_mode="border"
    )[0, :, 0].T


class OpticalEye(nn.Module):
    """One eye with an independently articulated axis and measured color charts.

    Charts are channel-first display RGB without baked highlights. The light
    and both charts can be calibrated through the differentiable observation
    model. No fallback iris or default procedural eye is supplied.
    """

    def __init__(
        self,
        shape: EyeShape,
        iris: Tensor,
        sclera: Tensor,
        light: KeyLight,
        *,
        side: int,
        widths=(0.32, 0.18, 0.94, 0.82),
        ior=1.336,
    ):
        super().__init__()
        shape.validate()
        if side not in (0, 1) or ior <= 1:
            raise ValueError("expected eye index 0 or 1 and a refractive interface")
        self.side = side
        self.ior = ior
        for chart in (iris, sclera):
            if (
                chart.ndim != 3
                or chart.shape[0] != 3
                or min(chart.shape[1:]) < 2
                or not torch.isfinite(chart).all()
            ):
                raise ValueError("invalid measured RGB chart")
        if (
            light.direction.shape != (3,)
            or light.radiance.shape != (3,)
            or light.direction.norm() < 1.0e-5
            or not 0 < float(light.radius) < torch.pi / 2
            or (light.radiance < 0).any()
        ):
            raise ValueError("invalid source")
        self.register_buffer("center", shape.center.clone())
        self.register_buffer("basis", shape.basis())
        self.register_buffer("dimensions", shape.dimensions.clone())
        self.register_buffer("widths", self.center.new_tensor(widths))
        if self.widths.shape != (4,) or (self.widths[[0, 2, 3]] <= 0).any():
            raise ValueError("invalid corneal transition")
        self.register_buffer("direction", unit(light.direction))
        self.register_buffer("radiance", light.radiance)
        self.register_buffer(
            "angle", torch.as_tensor(light.radius).to(self.center).reshape(())
        )
        self.register_buffer("iris", iris)
        self.register_buffer("sclera", sclera)
        self.illumination = nn.Parameter(self.center.new_zeros(16))
        self.exposure = nn.Parameter(self.center.new_zeros(4))

    def path(self, origin, rays, rotation):
        return trace(
            origin,
            rays,
            self.center,
            rotation @ self.basis,
            self.dimensions,
            self.widths,
            self.ior,
        )

    def diffuse(self, n, contact, source):
        # Shape the direct and bounced light at the socket, keeping the vessel
        # chart in rotating globe coordinates. Contact is in millimetres.
        p = self.illumination.tanh()
        f = dot(n, source)
        f = 0.5 * (f + (f.square() + 0.0784).sqrt())
        front = dot(n, self.basis[:, 2]).clamp(0, 1)
        nasal = dot(n, self.basis[:, 0]) * (1 if self.side else -1)
        inner = smooth((nasal - 0.36) / 0.51)
        outer = smooth((-nasal - 0.40) / 0.52)
        room = 0.225 * torch.exp(0.8 * p[0])
        power = 0.728 * torch.exp(0.8 * p[1])
        fill = 0.15 * torch.exp(0.9 * p[3]) * front.pow(1.4)
        upper = torch.exp(-contact[:, :1] / (2.0 + 1.36 * p[4]))
        lower = torch.exp(-contact[:, 1:] / (1.25 + 0.75 * p[5]))
        shadow = (1.0 - (0.73 + 0.24 * p[6]) * upper) * (
            1.0 - (0.21 + 0.15 * p[7]) * lower
        )
        recess = (1.0 - (0.27 + 0.23 * p[8]) * outer) * (
            1.0 - (0.23 + 0.18 * p[9]) * inner
        )
        wrap = 0.92 + (0.17 + 0.13 * p[10]) * front
        direct = power * f.pow(1.0 + 0.66 * p[2]) * shadow.square()
        indirect = (room + fill) * shadow * wrap
        tint = 0.5 * upper + 0.6 * lower + 0.86 * inner + 0.34 * outer
        warm = 1 + tint * n.new_tensor([0.142, -0.074, -0.115]) * torch.exp(0.9 * p[11])
        balance = torch.exp(0.085 * p[12:15]) * (
            1.0 + 0.143 * p[15] * (1 if self.side else -1)
        )
        return (
            ((direct + indirect) * recess).clamp_min(0.01).pow(1 / 2.2) * warm * balance
        )

    def shade(self, path, rays, rim, *, shafts=None, light_rotation=None):
        source = (
            self.direction
            if light_rotation is None
            else light_rotation.T @ self.direction
        )
        distance = distances(path.globe, rim, self.center, self.dimensions[0])
        view = unit(rays)
        dim, tint, tear = lid_film(
            distance, path.globe, view, path.normal, rim, source, self.angle, self.ior
        )
        upper, lower = torch.exp(-distance / distance.new_tensor([2.15, 1.14])).split(
            1, 1
        )
        occlusion = (1.0 - 0.62 * upper - 0.17 * lower).clamp_min(0.33)
        ring = smooth((path.iris_uv.norm(dim=1, keepdim=True) - 0.955) / 0.205).maximum(
            1.0 - path.film
        )
        sclera = sample(self.sclera, path.sclera_uv, wrap=True)
        sclera = (
            sclera
            * self.diffuse(path.globe, distance, source)
            * (0.42 + 0.58 * ring)
            * (0.27 + 0.73 * dim)
            * tint
        )
        e = self.exposure.tanh()
        iris = (
            sample(self.iris, path.iris_uv)
            * torch.exp(0.4 * e[:3])
            * (0.68 + 0.43 * occlusion)
            * (0.31 + 0.69 * dim)
        )
        diffuse = torch.lerp(sclera, iris, path.iris_weight)
        cosine = (-dot(view, path.normal)).clamp(0, 1)
        f0 = ((self.ior - 1) / (self.ior + 1)) ** 2
        fresnel = f0 + (1 - f0) * (1 - cosine) ** 5
        edge = smooth((dot(path.reflection, source) - self.angle.cos() + 0.017) / 0.034)
        if shafts is not None:
            active = path.valid & (edge[:, 0] > 0)
            vis = torch.ones_like(edge)
            vis[active] = attenuation(
                path.point[active], path.reflection[active], shafts
            )
            edge = edge * vis
        specular = (
            edge
            * fresnel
            * torch.exp(0.30 * e[3])
            * occlusion
            * dim
            * (0.19 + 0.81 * path.film)
        )
        return (
            diffuse.clamp_min(0.0002).pow(2.2) + self.radiance * (specular + tear * f0)
        ).pow(1 / 2.2)

    def forward(
        self,
        camera: Camera,
        rotation: Tensor,
        rim: Tensor,
        *,
        shafts=None,
        light_rotation=None,
    ) -> Hit:
        # Enclose both spheres in the current view, including off-axis frusta.
        xyz = self.center @ camera.W[:3, :3].T + camera.W[:3, 3]
        radius = self.dimensions[1] + self.dimensions[2] + self.widths[0]
        if xyz[2] <= radius:
            if xyz[2] + radius <= 0:
                return Hit(
                    torch.empty(0, dtype=torch.long, device=xyz.device),
                    xyz.new_empty(0),
                    xyz.new_empty(0, 3),
                    self.side + 1,
                )
            raise ValueError("camera too near the optical envelope")
        half = (
            radius
            * camera.K.diagonal()[:2]
            * (1 + xyz[:2].abs() / xyz[2])
            / (xyz[2] - radius)
        ).ceil() + 1
        xy = camera.project(self.center)[:2]
        left, top = (xy - half).floor().int().tolist()
        right, bottom = (xy + half).ceil().int().tolist()
        left, top = max(0, left), max(0, top)
        xs = torch.arange(left, max(left, min(camera.width, right)), device=xy.device)
        ys = torch.arange(top, max(top, min(camera.height, bottom)), device=xy.device)
        ids = (ys[:, None] * camera.width + xs[None]).flatten()
        rays = camera.rays(ids)
        path = self.path(camera.origin, rays, rotation)
        take = path.valid
        subset = Path(*(value[take] for value in path))
        color = self.shade(
            subset, rays[take], rim, shafts=shafts, light_rotation=light_rotation
        )
        return Hit(ids[take], path.z[take], color, self.side + 1)
