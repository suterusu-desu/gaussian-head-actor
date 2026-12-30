# SPDX-License-Identifier: MIT
"""Retired surface/1 prototype.

A measured, rig-bound pigmented layer behind a transparent optical interface.

Only the existing inner tissue contributes mass. Both eyes, the surrounding
face and the occluding lids participate in the same volume integral. The
result of compose() is linear, premultiplied and has no display transform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
import torch
from gaussian_capture.relight.light import Rays
from gaussian_capture.relight.shading import along, gather

from ..volumetric.relight.cap_visibility import directional
from ..volumetric.relight.globe_diffuse import Exchange
from ..volumetric.relight.grazing import grazing_rays
from ..volumetric.relight.ocular import Globe, camera_grid, dot, glint, sample_chart, transport, unit
from ..volumetric.relight.render import rasterize
from ..volumetric.relight.scleral_exchange import Meridian
from ..volumetric.relight.tear_film import angular_filter

if TYPE_CHECKING:
    from ..volumetric.relight.optical_boundary import WetBoundary
    from ..volumetric.relight.surface import BoundSurface, Snapshot


@dataclass(frozen=True)
class OpticalMaterial:
    """Measured linear pigments and global, power-independent transport weights.

    The columns of mix are spectral convex combinations of direct, narrow
    and broad irradiance. The two offsets, in iris-radius units, express
    registration in the authored globe frame. Two optional shared radial
    pigment anchors extend the per-eye scleral color at the limbus.
    The optional shell has two profiles of three RGB knots and a convex
    six-path diffusion mixture per profile. The two eyes share these
    quantities. No camera, light, pose or image data is serialized.
    """

    iris: torch.Tensor
    sclera: torch.Tensor
    offset: torch.Tensor
    log_scale: torch.Tensor
    transition: torch.Tensor
    mix: torch.Tensor
    profile: torch.Tensor | None = None
    slope: torch.Tensor | None = None
    shell: torch.Tensor | None = None
    diffusion: torch.Tensor | None = None

    @property
    def film_slope(self):
        """RMS facet slope. Archives that predate the fit use a mirror."""
        return 0.0 if self.slope is None else float(self.slope.item())

    def validate(self):
        if (
            self.iris.ndim != 4
            or self.iris.shape[:2] != (2, 3)
            or min(self.iris.shape[2:]) < 2
        ):
            raise ValueError("expected two RGB pigment charts")
        for name, shape in (
            ("sclera", (2, 3)),
            ("offset", (2, 2)),
            ("log_scale", (1,)),
            ("transition", (1,)),
            ("mix", (3, 3)),
        ):
            if getattr(self, name).shape != shape:
                raise ValueError(f"invalid optical material shape for {name}")
        if self.profile is not None and self.profile.shape != (2, 3):
            raise ValueError("expected two shared RGB scleral anchors")
        if (self.shell is None) != (self.diffusion is None):
            raise ValueError("need both scleral pigments and diffusion")
        if self.shell is not None:
            if self.shell.shape != (2, 3, 3) or self.diffusion.shape != (2, 6):
                raise ValueError("invalid scleral shell shape")
            if not torch.allclose(
                self.diffusion.sum(1), self.diffusion.new_ones(2), atol=2.0e-6, rtol=0.0
            ):
                raise ValueError("nonconservative scleral diffusion")
        if self.slope is not None:
            if self.slope.shape != (1,):
                raise ValueError("expected one shared RMS film slope")
            angular_filter(self.film_slope)
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in ("profile", "slope", "shell", "diffusion") and value is None:
                continue
            if (
                value.device != self.iris.device
                or value.dtype != self.iris.dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"invalid optical field {f.name}")
        if self.iris.dtype not in (torch.float32, torch.float64):
            raise ValueError("expected floating optical data")
        if any(
            ((x < 0) | (x > 1)).any()
            for x in (
                self.iris,
                self.sclera,
                self.mix,
                self.transition,
                self.profile,
                self.shell,
                self.diffusion,
            )
            if x is not None
        ):
            raise ValueError("expected normalized pigments and transfer")
        if not (self.transition > 0).all() or not torch.allclose(
            self.mix.sum(0), self.mix.new_ones(3), atol=2.0e-6, rtol=0.0
        ):
            raise ValueError("invalid transition or nonconservative optical transfer")
        if (
            not torch.isfinite(self.log_scale.exp()).all()
            or self.log_scale.exp().min() <= 0
        ):
            raise ValueError("invalid optical magnification")
        return self

    def arrays(self, prefix="optical_"):
        self.validate()
        return {
            prefix + f.name: getattr(self, f.name).detach().cpu().numpy().copy()
            for f in fields(self)
            if getattr(self, f.name) is not None
        }

    @classmethod
    def from_arrays(cls, arrays, *, prefix="optical_", device="cpu"):
        values = []
        for f in fields(cls):
            name = prefix + f.name
            if name not in arrays and f.name in (
                "profile",
                "slope",
                "shell",
                "diffusion",
            ):
                values.append(None)
                continue
            if name not in arrays:
                raise ValueError(f"missing optical field {name}")
            values.append(
                torch.as_tensor(np.asarray(arrays[name]).copy(), device=device)
            )
        return cls(*values).validate()


def _registered_maps(coordinate, side, globe, source, resolution):
    """Interpolate actual bound color in the same chart used by refraction."""
    from scipy.spatial import cKDTree

    if not isinstance(resolution, int) or resolution < 2:
        raise ValueError("invalid iris resolution")
    local = coordinate.detach().cpu().numpy()
    colors = source.detach().cpu().numpy()
    which = side.detach().cpu().numpy()
    limbus = globe.limbus.detach().cpu().numpy()[:, 0]
    knots = (np.arange(resolution) + 0.5) * (2.0 / resolution) - 1.0
    grid = np.stack(np.meshgrid(knots, knots), -1)
    maps = []
    white = []
    for i in (0, 1):
        front = (which == i) & (local[:, 2] > 0)
        uv = local[:, :2] / limbus[i]
        tissue = np.linalg.norm(uv, axis=1) < 1.08
        iris = front & tissue
        sclera = front & ~tissue
        if not iris.any() or not sclera.any():
            raise ValueError("missing measured iris or sclera on a globe")
        k = min(5, int(iris.sum()))
        distance, index = cKDTree(uv[iris]).query(grid, k=np.arange(1, k + 1))
        squared = distance**2
        weights = np.exp(-(squared - squared.min(2, keepdims=True)) / 0.0028)
        weights /= weights.sum(2, keepdims=True)
        pigment = (colors[iris][index] * weights[..., None]).sum(2)
        maps.append(pigment.transpose(2, 0, 1))
        white.append(np.median(colors[sclera], axis=0))
    return source.new_tensor(np.stack(maps)), source.new_tensor(np.stack(white))


def _check_rays(rays, count):
    k = len(rays.spread)
    if rays.spread.shape != (k,):
        raise ValueError("expected one angular width per light")
    for t in (rays.toward, rays.power):
        if t.ndim != 3 or t.shape[1:] != (k, 3) or len(t) not in (1, count):
            raise ValueError("inconsistent emitter directions or powers")
    for t in (rays.shade, rays.veil, rays.depth):
        if t.ndim != 2 or t.shape[1] != k or len(t) not in (1, count):
            raise ValueError("inconsistent emitter visibility")


def _subset(rays, indices):
    def take(data):
        return data if len(data) == 1 else data[indices]

    return Rays(
        take(rays.toward),
        take(rays.power),
        rays.spread,
        take(rays.shade),
        take(rays.veil),
        take(rays.depth),
    )


def incident(points, globe, rays: Rays):
    """Diffuse irradiance of the measured globe, before redistribution.

    Use the measured axis over the anterior iris sheet. The near-tangent
    wrap is normalized over solid angle, independently of the emitter.
    """
    radial = unit(points - globe.center)
    flat = (8.0 * (dot(radial, globe.axis) - 0.77)).clamp(0.0, 1.0)
    inward = unit(torch.lerp(radial, globe.axis, flat))
    cosine = along(rays.toward, inward)
    wrap = 0.18
    receipt = (cosine + wrap).clamp_min(0.0) / (math.pi * (1.0 + wrap) ** 2)
    return gather(receipt * rays.shade, rays.power)


def scleral_distance(globe, outward):
    """Arc distance from the limbus in units of one limbal angle."""
    angle = torch.atan2(globe.limbus, globe.plane).clamp_min(1.0e-6)
    theta = torch.acos(dot(globe.axis, outward).clamp(-1.0, 1.0))
    return (theta / angle - 1.0).clamp(0.0, 1.0)


def scleral_knots(distance):
    """A partition of unity along the arc from the limbus to the outer globe."""
    t = distance * 2.0
    x = t.clamp(0.0, 1.0)
    y = (t - 1.0).clamp(0.0, 1.0)
    a, b = x.square() * (3.0 - 2.0 * x), y.square() * (3.0 - 2.0 * y)
    return torch.stack((1.0 - a, a - b, b), -1)


@dataclass
class OpticalSamples:
    """One row per contributing (pixel, eye), including the subpixel quadrature."""

    side: torch.Tensor
    coverage: torch.Tensor
    energy: torch.Tensor
    coordinate: torch.Tensor
    limit: torch.Tensor
    fresnel: torch.Tensor
    reflection: torch.Tensor
    distance: torch.Tensor | None = None
    shell_energy: torch.Tensor | None = None
    medial: torch.Tensor | None = None

    def __getitem__(self, rows):
        return type(self)(
            *(
                None if x is None else x[rows]
                for x in (getattr(self, f.name) for f in fields(self))
            )
        )

    def scleral_pigment(self, material):
        """Three bounded color knots in the material frame of the globe.

        Interpolate with zero derivative at each knot. Beyond the measured
        interval, hold the outer color without extrapolation.
        """
        if material.shell is not None:
            if self.medial is None or self.medial.shape != self.side.shape:
                raise ValueError("missing registered medial coordinates")
            if self.distance is None or self.distance.shape != self.limit.shape:
                raise ValueError("missing registered scleral distance")
            knots = torch.lerp(
                material.shell[1], material.shell[0], self.medial[:, None, None]
            )
            return scleral_knots(self.distance) @ knots
        start = material.sclera[self.side, None]
        if material.profile is None:
            return start
        if self.distance is None or self.distance.shape != self.limit.shape:
            raise ValueError("missing registered scleral distance")
        mid, end = material.profile.unbind(0)

        def smooth(t):
            x = t.clamp(0.0, 1.0)
            return x.square() * (3.0 - 2.0 * x)

        a = 2.0 * self.distance[..., None]
        return torch.lerp(torch.lerp(start, mid, smooth(a)), end, smooth(a - 1.0))

    def iris_support(self, material):
        """A refracted coordinate and continuous iris fraction per ray."""
        xy = (
            self.coordinate - material.offset[self.side, None]
        ) * material.log_scale.exp()
        pos = xy.norm(dim=2)
        fraction = ((1.0 - pos) / material.transition).clamp(0.0, 1.0)
        fraction = fraction.square() * (3.0 - 2.0 * fraction) * self.limit
        return xy, fraction

    def radiance(self, material: OpticalMaterial):
        """Premultiplied flux. Irradiance and glints have the same physical mass."""
        n, s = self.limit.shape
        xy, fraction = self.iris_support(material)
        group = self.side[:, None].expand(-1, s).reshape(-1)
        pigment = sample_chart(material.iris, group, xy.reshape(-1, 2)).reshape(n, s, 3)
        if material.shell is not None:
            if self.shell_energy is None or self.shell_energy.shape != (n, 3):
                raise ValueError("missing posed scleral irradiance")
            visibility = 1.0 - self.limit * self.fresnel
            iris = (pigment * (visibility * fraction)[..., None]).mean(1)
            white = (
                self.scleral_pigment(material)
                * (visibility * (1.0 - fraction))[..., None]
            ).mean(1)
            return (
                iris * (self.energy * material.mix).sum(1)
                + white * self.shell_energy
                + self.coverage * self.reflection
            )
        body = torch.lerp(self.scleral_pigment(material), pigment, fraction[..., None])
        transmitted = (body * (1.0 - self.limit * self.fresnel)[..., None]).mean(1)
        irradiance = (self.energy * material.mix).sum(1)
        return transmitted * irradiance + self.coverage * self.reflection


@dataclass
class OpticalObservation:
    samples: OpticalSamples
    base: torch.Tensor
    target: torch.Tensor


@dataclass
class OpticalPass:
    base: torch.Tensor
    alpha: torch.Tensor
    pixel: torch.Tensor
    samples: OpticalSamples

    def compose(self, material):
        return (
            self.base.reshape(-1, 3)
            .index_add(0, self.pixel, self.samples.radiance(material))
            .reshape_as(self.base)
        )

    @torch.no_grad()
    def observe(self, target, *, minimum=0.82):
        """Collect native sRGB observations. The gate affects calibration only.

        If no non-eye features were supplied, choose a high minimum to exclude
        mixed pixels. Never interpret a closed eye as black measured tissue.
        """
        if target.shape != self.base.shape or not 0.0 < minimum <= 1.0:
            raise ValueError("inconsistent target or coverage threshold")
        if target.dtype == torch.uint8:
            target = target.to(self.base) / 255.0
        elif not target.is_floating_point():
            raise ValueError("expected sRGB floats or bytes")
        else:
            target = target.to(self.base)
        mass = self.samples.coverage[:, 0]
        total = mass.new_zeros(self.alpha.numel()).index_add(0, self.pixel, mass)
        valid = (mass >= minimum) & (total[self.pixel] - mass < 1.0e-5)
        ids = self.pixel[valid]
        rgb = target.reshape(-1, 3)[ids]
        if not torch.isfinite(rgb).all() or (rgb < 0.0).any() or (rgb > 1.0).any():
            raise ValueError("invalid measured sRGB")
        return OpticalObservation(
            self.samples[valid], self.base.reshape(-1, 3)[ids], rgb
        )


@dataclass
class OpticalLayer:
    """A single binding for every viewpoint, expression, gaze and light."""

    inner: torch.Tensor
    side: torch.Tensor
    filters: tuple[Exchange, Exchange]
    seed: OpticalMaterial
    count: int
    meridian: Meridian | None = None

    @classmethod
    @torch.no_grad()
    def bind(cls, surface: BoundSurface, *, resolution=80, patches=384):
        i = surface.inner
        coords = surface.iris_xy
        side = surface.side
        g = Globe.fit(surface.rest[surface.markers], surface.iris_depth)
        source = surface.seed[i]
        iris, white = _registered_maps(coords, side, g, source, resolution)
        small = Exchange.bind(coords, side, 0.17, patches=patches)
        large = Exchange.bind(coords, side, 0.325, area=small.areas(), patches=patches)
        mix = source.new_zeros(3, 3)
        mix[0] = 1.0
        seed = OpticalMaterial(
            iris,
            white,
            source.new_zeros(2, 2),
            source.new_zeros(1),
            source.new_tensor([0.15]),
            mix,
        ).validate()
        return cls(
            i,
            side,
            (small, large),
            seed,
            len(surface.seed),
            Meridian.from_rest(g, coords, side),
        )

    def irradiance(self, snapshot: Snapshot, rays: Rays):
        """Three N x RGB basis functions, all sharing one area measure."""
        if len(snapshot.pose.x) != self.count:
            raise ValueError("incompatible optical binding")

        def local(field):
            return field[self.inner] if len(field) == self.count else field

        rays = Rays(
            local(rays.toward),
            local(rays.power),
            rays.spread,
            local(rays.shade),
            local(rays.veil),
            local(rays.depth),
        )
        _check_rays(rays, len(self.inner))
        g = snapshot.globe[self.side]
        direct = incident(snapshot.pose.x[self.inner], g, rays)
        return torch.stack([direct, *[f.spread(direct) for f in self.filters]], 1)

    def project(
        self,
        snapshot: Snapshot,
        w,
        k,
        size,
        rays: Rays,
        *,
        features=None,
        cap=None,
        samples=3,
        variance=0.006,
        draw=rasterize,
        shadow_size=1024,
        shadow_samples=12,
        boundary: WetBoundary | None = None,
        shell_energy=None,
        grazing=False,
        slope=0.0,
    ):
        """Integrate all sites once and trace the visible optical paths.

        rays can describe one shared lamp bank, all posed sites, or just the
        bound inner sites. A custom cap(contact, normal) supplies actual source
        samples at the interface. For shared distant emitters the default
        recasts the full scene, including its partial hair transmittance.

        Supply a WetBoundary to use the actual wet exterior for camera
        integration and the original measured sites for incident light.
        grazing=True integrates narrow reflected arcs at the cap silhouette
        with an additional conic quadrature. A measured positive RMS slope
        integrates a masked dielectric over the same wet surface. The
        variance is the remaining source filter. All options preserve opacity.

        Optional shell_energy is linear irradiance at the inner sites after
        conservative redistribution on the measured wet exterior. It occupies
        three extra channels of the same integral, never a new opacity.

        features is N by 3 linear light at all sites. Its inner sites are
        replaced, not added twice. Omitting it yields just the eye contribution
        with the original full-scene coverage in both cases.
        """
        if (
            not isinstance(samples, int)
            or samples < 1
            or not math.isfinite(variance)
            or variance < 0
            or not math.isfinite(slope)
            or slope < 0
        ):
            raise ValueError("invalid optical quadrature")
        p = snapshot.pose
        if features is not None and features.shape != p.x.shape:
            raise ValueError("expected one linear RGB feature per site")
        if getattr(cap, "snapshot", snapshot) is not snapshot:
            raise ValueError("stale optical interface geometry")
        energy = self.irradiance(snapshot, rays)
        columns = 13 if shell_energy is not None else 10
        pack = p.x.new_zeros(len(p.x), 3 + 2 * columns)
        if features is not None:
            pack[:, :3] = features
            pack[self.inner, :3] = 0.0
        tissue = pack[:, 3:].view(len(p.x), 2, columns)
        tissue[self.inner, self.side, 0] = 1.0
        tissue[self.inner, self.side, 1:10] = energy.flatten(1)
        if shell_energy is not None:
            if self.meridian is None or shell_energy.shape != (len(self.inner), 3):
                raise ValueError("missing ocular coordinates or invalid shell energy")
            tissue[self.inner, self.side, 10:] = shell_energy
        if boundary is not None and (
            boundary.inner is not self.inner or boundary.side is not self.side
        ):
            raise ValueError("bind the wet boundary and pigments on the same surface")
        camera = p if boundary is None else boundary.pose(snapshot)
        image, alpha = draw(camera.x, camera.q, camera.s, p.o, pack, w, k, size)
        slots = image[:, :, 3:].reshape(*image.shape[:2], 2, columns)
        y, x, side = torch.where(slots[..., 0] > 0.0)
        mass = slots[y, x, side]
        pixel = y * image.shape[1] + x
        count = samples * samples
        xy = torch.stack([x, y], 1).to(w) + 0.5
        if len(side):
            origin, view = camera_grid(xy, w, k, samples)
            geometry = snapshot.globe[side.repeat_interleave(count)]
            hit = transport(geometry, origin, view.reshape(-1, 3))
            reflectance = hit.fresnel
            if cap is None and (
                len(rays.spread) == 0
                or (
                    (len(rays.toward) != 1 or len(rays.power) != 1)
                    and not rays.power.requires_grad
                    and not torch.count_nonzero(rays.power)
                )
            ):
                specular = p.x.new_zeros(len(side), 3)
            else:
                contact, normal = hit.contact, hit.normal
                if grazing:
                    ids, blend, arc, weights = grazing_rays(
                        snapshot.globe[side], xy, w, k
                    )
                    contact = torch.cat([contact, arc.contact])
                    normal = torch.cat([normal, arc.normal])
                source = (
                    directional(
                        snapshot,
                        contact,
                        normal,
                        rays,
                        size=shadow_size,
                        samples=shadow_samples,
                        draw=draw,
                    )
                    if cap is None
                    else cap(contact, normal)
                )
                _check_rays(source, len(contact))
                total = len(hit.contact)

                def interface(sample, emitters):
                    if slope == 0.0:
                        return glint(
                            sample, emitters, variance=variance
                        ), sample.fresnel
                    from ..volumetric.relight.tear_film import reflect

                    return reflect(sample, emitters, variance=variance, slope=slope)

                flux, reflectance = interface(hit, _subset(source, slice(None, total)))
                specular = flux.reshape(-1, count, 3).mean(1)
                if grazing and len(ids):
                    fine, _ = interface(arc, _subset(source, slice(total, None)))
                    fine = fine.reshape(*weights.shape, 3)
                    fine = (fine * weights[:, :, None]).sum(1)
                    corrected = torch.lerp(specular[ids], fine, blend[:, None])
                    specular = specular.index_copy(0, ids, corrected)
            coord = hit.coordinate.reshape(-1, count, 2)
            limit = hit.corneal_weight.reshape(-1, count)
            fresnel = reflectance.reshape(-1, count)
            distance = scleral_distance(geometry, hit.outer).reshape(-1, count)
        else:
            coord = p.x.new_empty(0, count, 2)
            limit = fresnel = distance = p.x.new_empty(0, count)
            specular = p.x.new_empty(0, 3)
        values = OpticalSamples(
            side,
            mass[:, :1],
            mass[:, 1:10].reshape(-1, 3, 3),
            coord,
            limit,
            fresnel,
            specular,
            distance,
            None if shell_energy is None else mass[:, 10:],
            None
            if shell_energy is None
            else self.meridian.projected(snapshot.globe, side, xy, w, k),
        )
        return OpticalPass(image[:, :, :3], alpha, pixel, values)
