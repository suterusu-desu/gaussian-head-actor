"""Real SH3 in gsplat order. Rotate the measured basis, never a learned view residual."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from .wetting import unit

C0 = 0.28209479177387814


def harmonics(d):
    """Real gsplat convention, orthonormal bands 1, 2 and 3."""
    x, y, z = d.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    return (
        torch.stack((-y, z, -x), -1) * 0.4886025119029199,
        torch.stack(
            (
                1.0925484305920792 * x * y,
                -1.0925484305920792 * y * z,
                0.31539156525252005 * (2 * zz - xx - yy),
                -1.0925484305920792 * x * z,
                0.5462742152960396 * (xx - yy),
            ),
            -1,
        ),
        torch.stack(
            (
                -0.5900435899266435 * y * (3 * xx - yy),
                2.890611442640554 * x * y * z,
                -0.4570457994644658 * y * (4 * zz - xx - yy),
                0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
                -0.4570457994644658 * x * (4 * zz - xx - yy),
                1.445305721320277 * z * (xx - yy),
                -0.5900435899266435 * x * (xx - 3 * yy),
            ),
            -1,
        ),
    )


def color(sh: Tensor, direction: Tensor):
    bands = torch.cat(harmonics(direction), -1)
    return 0.5 + C0 * sh[:, 0] + (sh[:, 1:] * bands[:, :, None]).sum(1)


@lru_cache(maxsize=8)
def _collocation(device, dtype):
    # Pick a well-conditioned, fixed sample set in double precision.
    # Nine equations suffice for every individual band up to order three.
    d = unit(torch.from_numpy(np.random.default_rng(53).normal(size=(256, 9, 3))))
    y = harmonics(d)
    i = torch.stack([torch.linalg.cond(x) for x in y]).amax(0).argmin()
    return d[i].to(device, dtype), [
        torch.linalg.pinv(x[i]).to(device, dtype) for x in y
    ]


def rotate(sh: Tensor, rotation: Tensor, *, block=32768):
    """Band-wise exact change of basis, f_posed(d) = f_rest(R^T d)."""
    if sh.shape != (len(rotation), 16, 3) or rotation.shape[1:] != (3, 3):
        raise ValueError("expected matched SH3 and rotations")
    d, inv = _collocation(sh.device, sh.dtype)
    result = []
    for values, r in zip(sh.split(block), rotation.split(block)):
        fields = [values[:, :1]]
        for band, (y, p) in enumerate(zip(harmonics(d @ r), inv), 1):
            fields.append((p @ y) @ values[:, band**2 : (band + 1) ** 2])
        result.append(torch.cat(fields, 1))
    return torch.cat(result, 0)


class Gaussians(NamedTuple):
    """Physical wxyz, sigma in mm, linear opacity and world-frame SH."""

    x: Tensor
    q: Tensor
    scale: Tensor
    opacity: Tensor
    sh: Tensor

    def color(self, origin):
        return color(self.sh, unit(self.x - origin)).clamp_min(0.0)

    def subset(self, ids):
        return Gaussians(*(v[ids] for v in self))

    @classmethod
    def join(cls, *sets):
        return cls(*(torch.cat(items, 0) for items in zip(*sets)))

    def write_ply(self, path):
        """Materialize a posed SH3 cloud as an ordinary binary Gaussian PLY."""
        n = len(self.x)
        if self.sh.shape != (n, 16, 3) or any(
            not torch.isfinite(v).all() for v in self
        ):
            raise ValueError("invalid Gaussian attributes")
        if (
            (self.scale <= 0).any()
            or (self.opacity <= 0).any()
            or (self.opacity >= 1).any()
        ):
            raise ValueError("invalid physical opacity or scale")
        names = ["x", "y", "z", "nx", "ny", "nz"]
        for prefix, k in (("f_dc", 3), ("f_rest", 45)):
            names.extend(f"{prefix}_{i}" for i in range(k))
        names.append("opacity")
        names.extend(f"scale_{i}" for i in range(3))
        names.extend(f"rot_{i}" for i in range(4))
        with open(path, "wb") as writer:
            header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
            header.extend(f"property float {name}" for name in names)
            writer.write(("\n".join(header + ["end_header", ""])).encode("ascii"))
            for k in range(0, n, 32768):
                x, q, s, a, h = self.subset(slice(k, k + 32768))
                columns = (
                    x,
                    torch.zeros_like(x),
                    h[:, 0],
                    h[:, 1:].transpose(1, 2).flatten(1),
                    torch.logit(a)[:, None],
                    s.log(),
                    q,
                )
                data = (
                    torch.cat(columns, 1)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype("<f4", copy=False)
                )
                writer.write(data.tobytes())
