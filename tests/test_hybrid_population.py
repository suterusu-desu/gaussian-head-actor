import numpy as np
import pytest
import torch

from gaussian_head_actor.hybrid.controls import (
    ControlBank,
    authorization,
    command,
    features,
)
from gaussian_head_actor.hybrid.density import Density
from gaussian_head_actor.hybrid.fusion import integrate
from gaussian_head_actor.hybrid.harmonics import Gaussians, color, rotate
from gaussian_head_actor.hybrid.independence import (
    EyeIsolation,
    Subdivision,
    assert_independent,
    check_commands,
)
from gaussian_head_actor.hybrid.manifold import Camera, nearest
from gaussian_head_actor.hybrid.population import Population
from gaussian_head_actor.rig import quat_to_rotmat, rodrigues


def fixture():
    vertices = torch.tensor(
        [
            [-2.0, -1.0, 15.0],
            [-1.0, -1.0, 15.0],
            [-1.0, 1.0, 15.0],
            [1.0, -1.0, 15.0],
            [2.0, -1.0, 15.0],
            [1.0, 1.0, 15.0],
            [-2.0, 2.0, 15.0],
            [2.0, 2.0, 15.0],
            [0.0, 3.0, 15.0],
        ]
    )
    faces = torch.arange(9).view(-1, 3)
    face = torch.tensor([0, 0, 1, 2])
    bary = torch.tensor(
        [[0.4, 0.3, 0.3], [0.1, 0.6, 0.3], [0.23, 0.39, 0.38], [0.32, 0.45, 0.23]]
    )
    pos = (vertices[faces[face]] * bary[:, :, None]).sum(1)
    pos[:, 2] += 0.02
    q = torch.tensor([0.9, 0.1, 0.3, -0.15]).repeat(4, 1)
    scale = torch.tensor(
        [[0.44, 0.18, 0.1], [0.14, 0.08, 0.12], [0.52, 0.13, 0.23], [0.36, 0.18, 0.25]]
    )
    alpha = torch.tensor([0.6, 0.36, 0.45, 0.12])
    sh = torch.randn((4, 16, 3), generator=torch.Generator().manual_seed(91)) * 0.06
    cloud = Gaussians(pos, q, scale, alpha, sh)
    return Population(vertices, faces, face, bary, cloud), cloud


def test_physical_cloud_and_material_radiance(tmp_path):
    m, seed = fixture()
    for a, b in zip(m.canonical(), seed):
        if a.shape == (4, 4):
            torch.testing.assert_close(quat_to_rotmat(a), quat_to_rotmat(b))
        else:
            torch.testing.assert_close(a, b)
    R = rodrigues(
        torch.tensor(
            [[0.0, 0.6, 0.1], [-0.18, 0.66, -0.2], [0.05, -0.8, 0.0], [0.0, 0.0, 0.0]]
        )
    )
    d = torch.nn.functional.normalize(torch.tensor([[0.3, 0.7, 0.8]]).repeat(4, 1))
    world = rotate(seed.sh, R)
    torch.testing.assert_close(
        color(world, d), color(seed.sh, (d[:, None, :] @ R)[:, 0])
    )
    angles = rodrigues(torch.tensor([0.0, -0.65, 0.0]))
    pose = m.rest @ angles.T
    moved = m.transport(pose)
    cloud = moved.materialize()
    torch.testing.assert_close(cloud.x, seed.x @ angles.T)
    torch.testing.assert_close(cloud.scale, seed.scale)
    torch.testing.assert_close(cloud.opacity, seed.opacity)
    torch.testing.assert_close(
        cloud.color(torch.zeros(3)), moved.view(torch.zeros(3))[-1]
    )
    path = tmp_path / "posed.ply"
    cloud.write_ply(path)
    header, raw = path.read_bytes().split(b"end_header\n")
    assert b"element vertex 4" in header
    packed = torch.tensor(np.frombuffer(raw, "<f4").reshape(4, -1))
    torch.testing.assert_close(
        packed[:, 9:54].reshape(4, 3, 15).transpose(1, 2), cloud.sh[:, 1:]
    )


def test_fit_and_authorization():
    generator = torch.Generator().manual_seed(137)
    controls = torch.randn((800, 24), generator=generator)
    controls[:, 13:15] *= 25.0
    w = torch.randn(78, 383, generator=generator) * 0.08
    with pytest.raises(ValueError):
        ControlBank(w)
    with pytest.raises(ValueError):
        ControlBank(torch.zeros(80, 383))
    bank = ControlBank(w * authorization(w))
    assert bank(command()).abs().sum() == 0
    assert not torch.equal(
        bank(command(jaw=0.4, smile=1)), bank(command(jaw=1.0, smile=1))
    )
    c = command(jaw=0.51, smile=0.88, blink_l=0.7, gaze_x=12.0)
    other = c.clone()
    other[4] = 1.0
    a = bank.branches(c)
    b = bank.branches(other)
    assert (
        torch.equal(a[0], b[0])
        and torch.equal(a[1], b[1])
        and not torch.equal(a[2], b[2])
    )
    ref = bank(controls)
    fit = ControlBank.fit(controls, ref.detach(), ridge=1.0e-7)
    torch.testing.assert_close(fit(controls), ref, atol=1.0e-4, rtol=1.0e-4)
    x = command(jaw=0.79, smile=0.8).requires_grad_()
    features(x).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_one_side_materialized_independence_under_a_held_jaw():
    m, _ = fixture()
    support = torch.zeros(9, 2)
    support[:3, 0] = 1.0
    support[3:6, 1] = 1.0
    protected = torch.zeros(9)
    protected[6:] = 1.0
    # Deliberately leak a moving neighbor into the subdivided neck.
    matrix = torch.eye(9)
    matrix[6, 0] = 0.15
    matrix[6, 6] = 0.85
    isolation = EyeIsolation(
        Subdivision(matrix.to_sparse()), m.faces, support, {"neck": protected}
    )
    assert isolation.site_bands(m.face, m.bary)["neck"][-1] > 0.5
    with torch.no_grad():
        m.response.normal_(std=0.6)

    def pose(c):
        base = m.rest.clone()
        base[6:, 1] += c[0]
        left = base + torch.tensor([0.1, 0.7, 0.8]) * c[3]
        right = base + torch.tensor([-0.1, 0.7, 0.8]) * c[4]
        return m(isolation.combine(base, left, right))

    allowed = isolation.by_face[m.face]
    held = torch.stack(
        [
            command(),
            command(jaw=0.85, smile=0.9),
            command(jaw=0.33, snarl=1, blink_r=0.7),
        ]
    )
    check_commands(pose, held, allowed)
    with pytest.raises(AssertionError, match="independence"):
        assert_independent(pose(command()), pose(command(blink_r=1)), allowed[:, 0])


def test_optimizer_moments_split_clone_and_prune():
    m, _ = fixture()
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    cam = Camera(
        torch.eye(4),
        torch.tensor([[45.0, 0.0, 16.0], [0.0, 45.0, 16.0], [0.0, 0.0, 1.0]]),
        32,
        32,
    )
    density = Density(m)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        field = m.transport(m.rest)
        shot = integrate(*field.view(cam.origin), cam, nearest(cam, [], 0.1))
        shot.rgb.square().mean().backward()
        density.collect(shot)
        assert torch.isfinite(m.q_local.grad).all()
        opt.step()
    assert (density.trace[:2, 0] > 0).all()
    orig = opt.state[m.dc]["exp_avg"][2].clone()
    with torch.no_grad():
        m.logit[3] = -10.0
        density.trace[2] = 0.0
        density.trace[3] = torch.tensor([0.0, 0.0, 31.0, 1.0])
    update = density.update(opt, 2)
    assert (update.split, update.cloned, update.pruned) == (1, 1, 1)
    assert len(m) == 5
    assert torch.equal(opt.state[m.dc]["exp_avg"][2], orig)
    assert not opt.state[m.dc]["exp_avg"][[0, 1, 3, 4]].any()
    assert torch.equal(m.face, torch.tensor([0, 0, 1, 0, 0]))
    m(m.rest).x.sum().backward()
    opt.step()


def test_lash_offsets_and_fission_survive_measured_shaft_motion():
    m, seed = fixture()
    m.lash[0] = True
    m.amplitude[0] = 0.0
    moved = seed.x[:1] + torch.tensor([0.0, 3.0, 0.1])
    rot = torch.eye(3).unsqueeze(0)
    posed = m(m.rest, lash_pose=(moved, rot))
    torch.testing.assert_close(posed.x[:1], moved)
    posed.x[0].sum().backward()
    assert m.offset.grad[0].norm() > 0
    opt = torch.optim.Adam(m.parameters())
    alloc = Density(m)
    alloc.trace[0] = torch.tensor([0.1, 0.01, 4.0, 1.0])
    alloc.update(opt, 1)
    posed = m(m.rest, lash_pose=(moved.repeat(2, 1), rot.repeat(2, 1, 1)))
    child = posed.x[m.lash]
    torch.testing.assert_close(child.mean(0), moved[0])
    assert (child[1] - child[0]).norm() > 0.1


def test_rigid_world_motion_cannot_recruit_wrinkles():
    m, seed = fixture()
    with torch.no_grad():
        m.response.normal_(std=1.0)
    rigid = rodrigues(torch.tensor([0.4, -0.1, 0.3]))
    t = torch.tensor([1.0, -0.5, 3.0])
    result = m(m.rest @ rigid.T + t)
    torch.testing.assert_close(result.x, seed.x @ rigid.T + t)
    torch.testing.assert_close(result.sh[:, 0], seed.sh[:, 0])
    torch.testing.assert_close(result.scale, seed.scale)
