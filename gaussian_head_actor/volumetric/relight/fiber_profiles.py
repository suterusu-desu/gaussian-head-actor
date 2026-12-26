# SPDX-License-Identifier: MIT
"""Optional material profiles for measured, tissue-free volumetric fibers.

Profiles belong to one binding. They store no colors, poses or lights. The
ordinary center draw still integrates all sites, optical features and coverage.
Only the selected carriers' premultiplied radiance is integrated per band.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gaussian_capture.relight.fiber_profile import BANDS, band_light, illumination
from gaussian_capture.relight.fiber_projection import (
    FiberRaster,
    check_coverage,
    reference,
)

from ..base_rig import quat_to_rotmat
from .extinction import eligible

FORMAT = "gaussian-head-actor.fiber-profiles/1"
COLUMNS = 4 + 2 * BANDS


def _signature(actor):
    """Tie absolute reflectance to the fitted coating and its camera model.

    Hash stored parameters once on attachment, before any device-dependent
    arithmetic. Lights and articulated poses remain independently editable.
    """
    digest = hashlib.sha256()
    digest.update(bytes([actor.material.conserve]))
    terms = dict(actor.material.named_parameters())
    extinction = getattr(actor, "extinction", None)
    if extinction is not None:
        if extinction.binding != actor.surface.binding_id:
            raise ValueError("Stale camera extinction binding")
        terms["camera_extinction"] = extinction.coefficients
    for name, value in sorted(terms.items()):
        data = value.detach().cpu().contiguous().numpy()
        digest.update(f"{name} {data.shape} {data.dtype}\n".encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


@lru_cache
def _kernel(device):
    # Never load the CUDA driver during package import, on CPU, or when off.
    from ..accel.device import Program

    program = Program(device, "fiber_profiles")
    i, f = torch.int32, torch.float32
    return program.bind("fiber_integral", i, i, i, f, f, f, i, f, f, f, f, f, f)


def _integrate(raster, light, backend):
    if backend == "torch" or (
        backend == "auto" and (not light.is_cuda or raster.tile != 16)
    ):
        return reference(raster, light)
    if not light.is_cuda or raster.tile != 16 or light.dtype != torch.float32:
        raise ValueError("Fused profiles require float32 CUDA data and 16x16 tiles")
    raster.check_light(light)
    mass = raster.mass
    h, w = mass.shape
    n = len(raster.sites)
    inputs = (
        raster.offsets,
        raster.sites,
        raster.xy,
        raster.conic,
        raster.opacity,
        raster.lookup,
        raster.slope,
        raster.inverse,
        light,
        mass,
    )
    threads = 128 * len(raster.offsets)
    if max(threads, n + 128, 3 * h * w, *(x.numel() for x in inputs)) >= 2**31:
        raise ValueError("Fiber raster exceeds the kernel's address range")
    image = mass.new_empty(h, w, 3)
    error = torch.empty_like(mass, memory_format=torch.contiguous_format)
    if not n:
        return image.zero_(), mass.abs().amax()
    with torch.cuda.device(light.device):
        try:
            launch = _kernel(light.device)
        except (OSError, AttributeError):
            # Missing driver bindings or an optional NVRTC installation.
            if backend == "auto":
                return reference(raster, light)
            raise
        sizes = raster.offsets.new_tensor([w, h, n])
        launch(threads, sizes, *(x.contiguous() for x in inputs), image, error)
    return check_coverage(raster, light, image, error)


def available(actor):
    """Use binding order, excluding mixed tissue, surface charts and eye sites."""
    idx = eligible(actor.surface)
    mask = actor.charts.index == 0
    mask[actor.surface.inner] = False
    return idx[mask[idx]]


def _valid_table(table, index):
    if (
        table.shape != (len(index), COLUMNS)
        or table.device != index.device
        or table.dtype != torch.float32
        or not torch.isfinite(table).all()
    ):
        raise ValueError("Invalid fiber profile table")
    # A zero row is an unsupported carrier. It keeps its original material.
    active = table.ne(0).any(1)
    if not active.any():
        raise ValueError("No supported fibers")
    normals, width, reflectance, polarity = table[active].split((3, 1, BANDS, BANDS), 1)
    if (
        ((normals.norm(dim=1) - 1).abs() > 0.002).any()
        or ((width < 1e-3) | (width > 2.0)).any()
        or ((reflectance < 0.0003) | (reflectance > 0.097)).any()
        or (polarity.abs() > reflectance).any()
    ):
        raise ValueError("Invalid coordinate, width or dielectric population")
    return active


class FiberProfiles:
    """A row for every available fiber in binding order.

    Each row stores a unit vector in standardized Gaussian coordinates, a
    positive width in those coordinates, nine effective reflectances and
    nine signed directed shares. A completely zero row disables that site.
    Install with actor.fiber_profiles = profiles after fitting the lighting.
    Remove or set the attribute to None to restore ordinary center shading.
    """

    def __init__(self, actor, table, *, backend="auto"):
        if backend not in ("auto", "torch", "cuda"):
            raise ValueError("Expected auto, torch or cuda profile backend")
        self.backend = backend
        index = available(actor)
        self.binding = actor.surface.binding_id
        self._surface = actor.surface
        self._table = table.detach().clone()
        active = _valid_table(self._table, index)
        self.index = index[active]
        normal, width, self.reflectance, self.polarity = self._table[active].split(
            (3, 1, BANDS, BANDS), 1
        )
        self.normal = F.normalize(normal, dim=1)
        self.width = width.flatten()
        self.signature = _signature(actor)
        self._material = actor.material
        self._extinction = getattr(actor, "extinction", None)

    def save(self, path):
        """Write an immutable sidecar, with no externally supplied site indices."""
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                schema=FORMAT,
                binding=self.binding,
                coating=self.signature,
                profiles=self._table.cpu().numpy(),
            )

    @classmethod
    def load(cls, actor, path, *, backend="auto"):
        """Read only a numeric table bound to the current surface."""
        with np.load(path, allow_pickle=False) as data:
            if (
                sorted(data.files) != ["binding", "coating", "profiles", "schema"]
                or data["schema"].shape != ()
                or data["schema"].item() != FORMAT
                or data["binding"].shape != ()
                or data["binding"].item() != actor.surface.binding_id
            ):
                raise ValueError("Missing or incompatible fiber profile binding")
            table = data["profiles"]
            if table.dtype != np.float32 or table.shape != (
                len(available(actor)),
                COLUMNS,
            ):
                raise ValueError("Invalid fiber profile table")
            result = cls(
                actor,
                torch.as_tensor(table, device=actor.surface.device),
                backend=backend,
            )
            if (
                data["coating"].shape != ()
                or data["coating"].item() != result.signature
            ):
                raise ValueError("Fiber profiles belong to a different coating")
            return result

    def basis(self, actor, p, w, light):
        """Compute incident light with exactly the visibility law of Coating."""
        i = self.index
        rays = light(i)
        c = actor.material.channels(i)
        eye = -(w[:3, :3].T @ w[:3, 3])
        view = F.normalize(eye - p.x[i], dim=-1)
        visibility = (rays.shade * rays.veil.clamp(0.002, 1.0).pow(-0.63)).clamp(
            0.0, 1.0
        )
        return illumination(
            p.axis[i], view, c.roughness, c.specular, c.albedo, rays, visibility
        )

    def draw(self, actor, quadrature, camera, payload, light):
        """Integrate once using the posed exterior and actual center opacity."""
        if (
            actor.surface is not self._surface
            or actor.surface.binding_id != self.binding
            or actor.material is not self._material
            or getattr(actor, "extinction", None) is not self._extinction
        ):
            raise ValueError("Stale fiber profile binding")
        i = self.index
        # Aperture samples replace only a supported surface chart. This
        # indicator is an extra center channel and never enters that solve.
        features = F.pad(payload, (0, 1))
        features[i, :3] = 0.0
        features[i, -1] = 1.0
        info = {}
        result, alpha = quadrature.draw(camera, features, metadata=info)
        cross = (
            quat_to_rotmat(camera.q[i]) @ (self.normal * camera.s[i])[..., None]
        ).squeeze(-1)
        raster = FiberRaster.prepare(
            i, cross, self.width, quadrature.w, quadrature.k, result[..., -1], info
        )
        basis = self.basis(actor, camera, quadrature.w, light)
        energy = band_light(basis, self.reflectance, self.polarity)
        volume, disagreement = _integrate(raster, energy, self.backend)
        if not (
            (disagreement <= 0.002) & torch.isfinite(volume).all() & (volume >= 0).all()
        ):
            raise ValueError(
                "Invalid fiber integral or mismatched raster coverage "
                f"(maximum coverage error {float(disagreement):.7g}, "
                f"RGB range {float(volume.amin()):.7g} to {float(volume.amax()):.7g})"
            )
        return torch.cat((result[..., :3] + volume, result[..., 3:-1]), dim=-1), alpha
