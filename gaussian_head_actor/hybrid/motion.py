"""Pickle-free interchange with the upstream GNM Prediction fitter.

This layer consumes the fitted coefficients, transforms and calibration.
It does not run a second face detector, silently re-fit identity, infer a
head pose from expression, or use the two-angle gaze summary for skinning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from torch import Tensor

from .manifold import Camera


def _subject(data, digest):
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or str(data["subject_sha256"]) != digest
    ):
        raise ValueError("registered subject fingerprint mismatch")


def _rigid(array):
    r = array[..., :3, :3]
    if (
        not np.allclose(array[..., 3, :], [0, 0, 0, 1], atol=1.0e-6)
        or not np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=1.0e-5)
        or not np.allclose(np.linalg.det(r), 1.0, atol=1.0e-5)
    ):
        raise ValueError("expected rigid transforms")


def _read(data, key, shape):
    value = data[key]
    if (
        value.shape != shape
        or value.dtype.kind not in "iuf"
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"invalid {key} (expected finite {shape})")
    return value


@dataclass(frozen=True)
class NativePose:
    e: Tensor
    local: Tensor
    camera: Camera
    frame_id: int | str

    @property
    def eyes(self):
        return self.local[2:, :3, :3]

    def skin(self, vertices: Tensor, basis: Tensor, weights: Tensor):
        """Native linear blend skinning in mm. The head pose is already in W."""
        n = len(vertices)
        if basis.shape != (383, n, 3) or weights.shape != (4, n):
            raise ValueError("expected [383,V,3] expression and [4,V] joint weights")
        if vertices.is_cuda and torch.get_float32_matmul_precision() != "highest":
            raise ValueError("native playback requires full FP32 matrix precision")
        raw = vertices + (self.e @ basis.reshape(383, -1)).reshape(n, 3)
        transformed = raw @ self.local[:, :3, :3].transpose(1, 2) + self.local[
            :, :3, 3, None
        ].transpose(1, 2)
        return raw + ((transformed - raw) * weights[:, :, None]).sum(0)


@dataclass(frozen=True)
class Reference:
    expression: np.ndarray
    bind: np.ndarray
    correction: np.ndarray
    source: tuple[str, str, int]


class Motion:
    def __init__(
        self, path: Path | str, identity, *, subject_sha256: str, training=False
    ):
        with np.load(path, allow_pickle=False) as data:
            _subject(data, subject_sha256)
            locked = data["identity_locked"]
            if (
                str(data["schema"]) != "gnm-motion-v1"
                or locked.dtype.kind != "b"
                or locked.shape != ()
                or not locked
            ):
                raise ValueError("expected identity-locked gnm-motion-v1")
            self.split = str(data["split"])
            if self.split not in ("training", "replay", "stills") or (
                training and self.split == "replay"
            ):
                raise ValueError("invalid prediction split for this use")
            if (
                str(data["precision"]) != "float32"
                or not 0 <= float(_read(data, "max_transfer_mm", ())) <= 0.005
            ):
                raise ValueError("invalid motion precision or transfer error")
            if tuple(data["joint_names"]) != ("neck", "head", "left_eye", "right_eye"):
                raise ValueError("invalid native joint order")
            self.clip = str(data["clip"])
            count = _read(data, "source_count", ())
            if count.dtype.kind not in "iu" or count < 1:
                raise ValueError("invalid source length")
            self.source = (subject_sha256, self.clip, int(count))
            expected = np.asarray(identity)
            if expected.shape != (253,) or not np.allclose(
                _read(data, "identity", (253,)), expected, atol=1.0e-5, rtol=0.0
            ):
                raise ValueError("motion identity differs from this actor")
            self.ids = data["ids"]
            n = len(self.ids)
            if (
                n < 1
                or self.ids.ndim != 1
                or len(np.unique(self.ids)) != n
                or (self.split == "stills" and self.ids.dtype.kind != "U")
                or (
                    self.split != "stills"
                    and (
                        self.ids.dtype.kind not in "iu"
                        or (self.ids < 0).any()
                        or (self.ids[1:] <= self.ids[:-1]).any()
                    )
                )
            ):
                raise ValueError("invalid or unordered source ids")
            self.time_s = None
            if self.split == "stills":
                excluded = data["surface_ids"]
                if (
                    n + len(excluded) != int(count)
                    or len(set(self.ids).union(excluded)) != int(count)
                    or any(not x for x in self.ids)
                ):
                    raise ValueError("invalid still routing")
            else:
                self.time_s = _read(data, "time_s", (n,))
                if (
                    self.ids[-1] >= count
                    or (np.diff(self.time_s) <= 0).any()
                    or self.time_s[0] < 0
                    or (self.split == "replay" and n != int(count))
                ):
                    raise ValueError("invalid motion timestamps or source coverage")
            self.e = _read(data, "e", (n, 383))
            self.local = _read(data, "local", (n, 4, 4, 4))
            self.W = _read(data, "W", (n, 4, 4))
            self.K = _read(data, "K", (n, 3, 3))
            self.resolution = _read(data, "resolution", (n, 2))
            self.landmark = _read(data, "index", (729,))
            self.observation = _read(data, "observed_xy", (n, 729, 2))
            self.weight = _read(data, "weight", (n, 729))
            if (
                (self.K[:, 0, 1] != 0).any()
                or (self.K[:, 1, 0] != 0).any()
                or not np.equal(self.K[:, 2], [0.0, 0.0, 1.0]).all()
                or (self.K[:, [0, 1], [0, 1]] <= 0).any()
                or (self.weight.sum(1) <= 0).any()
            ):
                raise ValueError(
                    "invalid pinhole calibration or missing facial support"
                )
            _rigid(self.W)
            _rigid(self.local)
            if not np.allclose(self.local[:, 1], np.eye(4), atol=1.0e-5):
                raise ValueError("head pose would be applied twice")
            if (
                self.resolution.dtype.kind not in "iu"
                or (self.resolution <= 0).any()
                or (self.weight < 0).any()
                or self.landmark.dtype.kind not in "iu"
                or self.landmark.min() < 0
            ):
                raise ValueError("invalid resolution or landmark support")

    def reference(self, ids, vertices, joints, exterior) -> Reference:
        """Optional single neutral change of frame for a stationary performance camera.

        Calibrate from explicitly named training frames and external skin
        landmarks. Never infer this transform separately in each expression.
        """
        if self.split != "training":
            raise ValueError("neutral references must come from training only")
        use = np.flatnonzero(np.isin(self.ids, ids))
        if (
            not len(use)
            or len(use) != len(ids)
            or not np.allclose(self.K[use], self.K[use[0]])
        ):
            raise ValueError("need neutral ids from a single calibrated camera")
        if self.landmark.max() >= len(vertices) or np.shape(joints) != (4, 3):
            raise ValueError("wrong bind geometry")
        weights = self.weight[use].astype(np.float64)
        confidence = np.sqrt(weights.mean(0))
        good = (confidence > 0) & np.asarray(exterior)[self.landmark].astype(bool)
        if good.sum() < 6:
            raise ValueError("insufficient visible skin landmarks")
        points = np.asarray(vertices)[self.landmark[good]]
        target = (self.observation[use] * weights[..., None]).sum(0)[
            good
        ] / weights.sum(0)[good, None]
        rho = (confidence[good] / np.median(confidence[good])).clip(0.0, 2.65)
        K = self.K[use[0]]
        W = self.W[use].mean(0).astype(np.float64)
        W[:3, :3] = Rotation.from_matrix(self.W[use, :3, :3]).mean().as_matrix()
        pivot = np.average(points, axis=0, weights=rho)

        def transform(x):
            r = Rotation.from_rotvec(x[:3]).as_matrix()
            mat = np.eye(4)
            mat[:3, :3] = r
            mat[:3, 3] = x[3:] + pivot - r @ pivot
            return mat

        def loss(x):
            mat = W @ transform(x)
            p = (points @ mat[:3, :3].T + mat[:3, 3]) @ K.T
            residual = (p[:, :2] / p[:, 2:] - target) * rho[:, None]
            return np.r_[residual.ravel(), x[:3] * 102.0, x[3:] * [1.1, 1.1, 0.21]]

        fit = least_squares(
            loss, np.zeros(6), loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=60
        )
        bind = np.tile(np.eye(4), (4, 1, 1))
        for k in (0, 2, 3):
            r = Rotation.from_matrix(self.local[use, k, :3, :3]).mean().as_matrix()
            bind[k, :3, :3] = r
            pivot_k = joints[max(k, 1)]
            bind[k, :3, 3] = pivot_k - r @ pivot_k
        return Reference(self.e[use].mean(0), bind, transform(fit.x), self.source)

    def pose(
        self, i: int, reference: Reference | None = None, *, device="cpu"
    ) -> NativePose:
        e, local, w = self.e[i], self.local[i], self.W[i]
        if reference is not None:
            if self.source != reference.source or self.split == "stills":
                raise ValueError("neutral reference belongs to a different performance")
            e = e - reference.expression
            local = local @ np.linalg.inv(reference.bind)
            w = w @ reference.correction

        def t(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        camera = Camera(t(w), t(self.K[i]), *map(int, self.resolution[i]))
        return NativePose(t(e), t(local), camera, self.ids[i].item())


@dataclass(frozen=True)
class Articulation:
    vertices: Tensor
    eyes: Tensor
    face: Tensor
    bary: Tensor
    points: Tensor
    radius: Tensor
    color: Tensor

    @classmethod
    def load(cls, path, rest, faces, *, subject_sha256):
        """Load upstream rigid arches, tongue, lids and observed shaft paths."""
        with np.load(path, allow_pickle=False) as data:
            _subject(data, subject_sha256)
            if str(data["schema"]) != "gnm-articulation-v1":
                raise ValueError("expected gnm-articulation-v1")
            if not np.array_equal(data["triangles"], faces.detach().cpu().numpy()):
                raise ValueError("articulation topology differs from binding")
            n = len(data["lash_face"])
            v = rest.new_tensor(_read(data, "vertices", tuple(rest.shape)))
            rot = _read(data, "eye_rotation", (2, 3, 3))
            if not np.allclose(
                rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=2.0e-5
            ) or np.any(np.linalg.det(rot) < 0.9999):
                raise ValueError("invalid gaze")
            idx = _read(data, "lash_face", (n,))
            if (
                idx.dtype.kind not in "iu"
                or (idx < 0).any()
                or (idx >= len(faces)).any()
            ):
                raise ValueError("invalid lash host")
            host = torch.as_tensor(idx, device=v.device, dtype=torch.long)
            bary = v.new_tensor(_read(data, "lash_bary", (n, 3)))
            if (bary < 0).any() or not torch.allclose(
                bary.sum(1), torch.ones_like(bary[:, 0]), atol=1.0e-5
            ):
                raise ValueError("invalid lash coordinates")
            if data["lash_points"].ndim != 3:
                raise ValueError("expected measured centerlines")
            p = data["lash_points"].shape[1]
            shaft = v.new_tensor(_read(data, "lash_points", (n, p, 3)))
            radius = v.new_tensor(_read(data, "lash_radius", (n, p)))
            if (p < 2 and n) or (radius < 0).any():
                raise ValueError("invalid measured strands")
            if n:
                root = (v[faces[host]] * bary[:, :, None]).sum(1)
                if (root - shaft[:, 0]).norm(dim=1).amax() > 0.05:
                    raise ValueError("lash root detached from the posed rim")
            pigment = v.new_tensor(_read(data, "lash_color", (n, 3)))
            if (pigment < 0).any():
                raise ValueError("expected linear lash color")
            return cls(v, v.new_tensor(rot), host, bary, shaft, radius, pigment)
