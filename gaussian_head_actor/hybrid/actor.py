"""An independent pose can be reused at every calibrated camera."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from .binding import Shafts
from .cervical import Platysma, recruitment
from .contact import Vermilion
from .controls import ControlBank
from .dentition import OralSurface
from .eye import OpticalEye
from .fusion import integrate
from .harmonics import C0
from .independence import check_actor
from .manifold import Camera, nearest, scan
from .motion import Articulation
from .population import Population
from .rig import Pose, Rig


class HybridActor(nn.Module):
    """Outer Gaussian volume and anatomical solids share a single pinhole.

    Build all components on the same device. Whole-head pose is optional
    and independent of camera motion. A turn drives the neck while gaze
    moves the eye optics inside the rigid skull.
    """

    def __init__(
        self,
        rig: Rig,
        volume: Population,
        eyes: list[OpticalEye],
        mouth: OralSurface,
        *,
        bank: ControlBank | None = None,
        shafts: Shafts | None = None,
        throat: Platysma | None = None,
        landmarks=None,
        lips: Vermilion | None = None,
    ):
        super().__init__()
        if len(eyes) != 2 or [e.side for e in eyes] != [0, 1]:
            raise ValueError("two calibrated eyes required in anatomical order")
        if not torch.equal(volume.faces, rig.faces) or not torch.equal(
            volume.rest, rig.surface
        ):
            raise ValueError("binding differs from registered rig")
        if (shafts is None) != (not bool(volume.lash.any())):
            raise ValueError("lash binding and shaft inputs disagree")
        if (throat is None) != (landmarks is None):
            raise ValueError("neck tissue and contraction landmarks are paired")
        self.rig = rig
        self.volume = volume
        self.eyes = nn.ModuleList(eyes)
        self.mouth = mouth
        self.bank = bank
        self.shafts = shafts
        self.throat = throat
        self.landmarks = landmarks
        self.lips = lips
        self.register_buffer(
            "head_weight",
            rig.subdivide((1.0 - rig.weights[0])[:, None])[:, 0].clamp(0.0, 1.0),
        )

    def _complete(self, pose, points=None):
        if self.throat is not None and pose.cage is not None:
            modes = recruitment(pose.cage - self.rig.rest, self.landmarks)
            v, gain = self.throat(pose.vertices, modes)
            pose = replace(pose, vertices=v, log_gain=gain)
        if self.shafts is not None:
            centers = torch.stack([e.center for e in self.eyes])
            shaft_pose = self.shafts.pose(
                self.volume, pose.vertices, centers, points=points
            )
            pose = replace(pose, lash_pose=shaft_pose)
        return pose

    def author(self, controls, *, independent_gaze=None):
        if self.bank is None:
            raise ValueError("no calibrated control bank")
        return self._complete(
            self.rig.authored(
                controls, self.bank, self.eyes, independent_gaze=independent_gaze
            )
        )

    def raw(self, controls, rotation=None):
        return self._complete(self.rig.raw(controls, rotation))

    def native(self, frame):
        return self._complete(self.rig.native(frame))

    def articulated(self, pose: Articulation):
        if self.shafts is not None and (
            not torch.equal(self.shafts.face, pose.face)
            or not torch.allclose(self.shafts.bary, pose.bary)
        ):
            raise ValueError("posed fibers use another attachment")
        return self._complete(
            Pose(pose.vertices, pose.eyes, pose.vertices[self.rig.surface_rims]),
            points=pose.points,
        )

    def _volume(self, pose, vertices=None):
        cloud = self.volume.transport(
            pose.vertices if vertices is None else vertices,
            local_expression=pose.vertices,
            lash_pose=pose.lash_pose,
            log_gain=pose.log_gain,
        )
        if self.lips is not None:
            shading = self.lips(pose.vertices, cloud.rotation)
            change = torch.zeros_like(cloud.sh[:, 0]).index_copy(
                0, self.lips.site, shading.expand(-1, 3) / C0
            )
            sh = torch.cat((cloud.sh[:, :1] + change[:, None], cloud.sh[:, 1:]), 1)
            cloud = cloud._replace(sh=sh)
        return cloud

    def _place(self, pose, root):
        if root is None:
            return self._volume(pose)
        # Inverse motion of the planted torso, expressed in skull space.
        # Keep the ocular scene in its local frame and transform the camera.
        r, t = root[:3, :3], root[:3, 3]
        fixed = (pose.vertices - t) @ r
        vertices = torch.lerp(pose.vertices, fixed, (1.0 - self.head_weight)[:, None])
        return self._volume(pose, vertices)

    def materialize(self, pose: Pose, *, root=None):
        moved = self._place(pose, root)
        if root is not None:
            from ..rig import quat_to_rotmat, rotmat_to_quat

            r, t = root[:3, :3], root[:3, 3]
            moved = moved._replace(
                x=moved.x @ r.T + t,
                q=rotmat_to_quat(r @ quat_to_rotmat(moved.q)),
                rotation=r @ moved.rotation,
            )
        return moved.materialize()

    def render(
        self,
        pose: Pose,
        camera: Camera,
        *,
        root=None,
        background=0.0,
        antialiased=True,
        eps=0.15,
    ):
        cloud = self._place(pose, root)
        light = pose.light_rotation
        if root is not None:
            camera = Camera(camera.W @ root, camera.K, camera.width, camera.height)
            light = root[:3, :3] if light is None else light @ root[:3, :3]
        shafts = None
        if self.shafts is not None:
            shafts = tuple(x[self.volume.lash] for x in cloud[:4])
        hits = []
        for j, eye in enumerate(self.eyes):
            optical, margin, fibers = camera, pose.rims[j], shafts
            if pose.eye_shift is not None:
                # Evaluate the translated globe in its own frame. Shift
                # every participating ray, rim and shaft by the same amount.
                shift = pose.eye_shift[j]
                world = camera.W.clone()
                world[:3, 3] += world[:3, :3] @ shift
                optical = replace(camera, W=world)
                margin = margin - shift
                if shafts is not None:
                    fibers = (shafts[0] - shift, *shafts[1:])
            hits.append(
                eye(
                    optical,
                    pose.eye_rotation[j],
                    margin,
                    shafts=fibers,
                    light_rotation=light,
                )
            )
        hits.append(self.mouth(pose.vertices, camera, rotation=light))
        surface = nearest(camera, hits, background)
        return integrate(
            *cloud.view(camera.origin),
            camera,
            surface,
            eps=eps,
            antialiased=antialiased,
        )

    def forward(self, controls, camera, **kwargs):
        return self.render(self.author(controls), camera, **kwargs)

    @torch.no_grad()
    def check_independence(self, held):
        isolation = self.rig.isolation

        def evaluate(control):
            pose = self.author(control)
            return pose, self.materialize(pose)

        return check_actor(
            evaluate,
            held,
            isolation.by_face[self.volume.face],
            isolation.permitted,
            midline=float(self.rig.joints[1, 0]),
        )

    @torch.no_grad()
    def exposure(self, pose, camera):
        """Separate bare-mesh occlusion errors from sparse volume coverage.

        Returns the unobstructed counts and actual fractional exposure to
        each ocular and oral surface, with every Gaussian present.
        """
        frame = self.render(pose, camera)
        g = self.rig.surface_groups
        tri = self.rig.faces
        skin = (g["skin"][tri].mean(1) > 0.5) & (g["mouth_sock"][tri].mean(1) < 0.5)
        _, depth = scan(
            camera.project(pose.vertices), tri[skin], camera.width, camera.height
        )
        return {
            i: (
                int(((frame.surface.tag == i) & (frame.surface.z < depth)).sum()),
                float(frame.visible(i).sum()),
            )
            for i in range(1, 7)
        }
