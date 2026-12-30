"""Optional synthetic CUDA parity check. Run on an admitted CUDA device."""

import torch
from gaussian_capture.raster import ensure_gsplat

from gaussian_head_actor.hybrid.fusion import integrate
from gaussian_head_actor.hybrid.manifold import Camera, Surface, nearest, scan
from gaussian_head_actor.hybrid.mouth_light import hemisphere, visibility
from gaussian_head_actor.hybrid.wetting import attenuation, distances

torch.set_float32_matmul_precision("highest")
device = "cuda"
torch.manual_seed(8421)
print(torch.cuda.get_device_name())
t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
w, h = 89, 65
cam = Camera(
    torch.eye(4, device=device), t([[142, 0, 46], [0, 143, 31], [0, 0, 1]]), w, h
)
v = t([[-8, -8, 60], [7, -7, 61], [0, 7, 57]])
tri = torch.tensor([[0, 1, 2]], device=device)


def test(f):
    ids, z = scan(cam.project(v).to(f), tri.to(f), w, h)
    n = t([0.0, 0.0, -1.0]).repeat(3, 1).to(f)
    basis = hemisphere(t([0, 0, -1]).to(f), t([0, 1, 0]).to(f), 16)
    vis = visibility(v.to(f), tri.to(f), v.to(f), n, basis, 64)
    d = distances(
        n, v.to(f)[None].repeat(2, 1, 1), t([1.0, 5.0, 12.0]).to(f), t(5).to(f)
    )
    a = attenuation(
        v.to(f),
        n,
        (
            (v + n.to(device)).to(f),
            t([[1, 0, 0, 0]]).repeat(3, 1).to(f),
            t([[0.25, 0.2, 0.1]]).repeat(3, 1).to(f),
            t([0.25, 0.5, 0.91]).to(f),
        ),
    )
    return ids, z, vis, d, a


for a, b in zip(test("cpu"), test("cuda"), strict=True):
    torch.testing.assert_close(a, b.cpu(), rtol=0.0002, atol=0.0002)
print("camera, shadow, chord, lash parity")
N = 260
xyz = torch.rand(N, 3, device=device) * 18 + t([-9.0, -9.0, 55.0])
q = torch.nn.functional.normalize(torch.randn(N, 4, device=device))
s = torch.rand(N, 3, device=device) * 0.45 + 0.08
o = torch.rand(N, device=device) * 0.81
c = torch.rand(N, 3, device=device)


def render(stock):
    args = [u.detach().clone().requires_grad_() for u in (xyz, q, s, o, c)]
    if stock:
        raster, _ = ensure_gsplat()
        y, a, info = raster(
            *args,
            cam.W[None],
            cam.K[None],
            w,
            h,
            eps2d=0.15,
            near_plane=1.0,
            far_plane=5000.0,
            packed=False,
            rasterize_mode="antialiased",
            absgrad=True,
        )
        y, a = y[0], a[0]
        uv = info["means2d"]
    else:
        im = integrate(*args, cam, nearest(cam, [], 0.0))
        y, a, uv = im.rgb, im.alpha, im.means2d
    (y.square().sum() + 0.2 * a.sum()).backward()
    return y.detach(), a.detach(), *[v.grad for v in args], uv.absgrad


for a, b in zip(render(False), render(True), strict=True):
    print(tuple(a.shape), float((a - b).abs().max()), float((a - b).norm() / b.norm()))
    assert torch.isfinite(a).all() and float((a - b).norm() / b.norm()) < 0.0005


def clipped(device):
    u = [v.detach().to(device).clone().requires_grad_() for v in (xyz, q, s, o, c)]
    sensor = Camera(cam.W.to(device), cam.K.to(device), w, h)
    depth = torch.linspace(50.0, 76.0, w, device=device).repeat(h, 1)
    rgb = torch.ones(h, w, 3, device=device) * 0.47
    limit = Surface(depth, rgb, torch.ones(h, w, dtype=torch.int, device=device))
    frame = integrate(*u, sensor, limit)
    frame.rgb.square().sum().backward()
    return [frame.rgb, frame.alpha, *[x.grad for x in u]]


for a, b in zip(clipped("cpu"), clipped("cuda"), strict=True):
    err = float((a.detach() - b.detach().cpu()).norm() / a.norm())
    print("solid clip", tuple(a.shape), err)
    assert err < 0.001
