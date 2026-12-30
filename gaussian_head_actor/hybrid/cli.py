"""Command line entry points for the current hybrid pipeline."""

from __future__ import annotations

from pathlib import Path


def add_commands(sub):
    def parser(name, help_):
        p = sub.add_parser("hybrid-" + name, help=help_)
        p.add_argument("head", type=Path, help="registered head directory")
        p.add_argument(
            "--model", type=Path, required=True, help="external v4 head model archive"
        )
        p.add_argument("--level", type=int, choices=(0, 2), default=2)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if name != "bind":
            p.add_argument("actor", type=Path, help="hybrid-actor-v1 numeric archive")
        if name != "check":
            p.add_argument("--out", type=Path, required=True)
        return p

    p = parser("bind", "Bind a measured volume, optical eyes and oral geometry")
    p.add_argument("bundle", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--bank", type=Path)
    p.add_argument(
        "--retain", type=Path, help="optional boolean .npy mask over the source bundle"
    )
    p.add_argument("--lash-open", type=Path)
    p.add_argument("--lash-closed", type=Path)
    p.add_argument("--neck", action="store_true")
    p.add_argument("--lips", action="store_true")
    p = parser("train", "Fit against native sensor photographs and training poses")
    p.add_argument("sources", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--tile", type=int, default=720)
    p.add_argument("--interval", type=int, default=128)
    p.add_argument("--new-sites", type=int, default=0)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fit-solids", action="store_true")
    p = parser("play", "Render calibrated native motion or explicit control sequences")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--motion", type=Path)
    g.add_argument("--sequence", type=Path)
    p.add_argument(
        "--ply", action="store_true", help="also export each posed exterior in SH3"
    )
    p.add_argument("--background", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser(
        "check", "Verify ocular isolation over all surface vertices and all Gaussians"
    )


def execute(a):
    import numpy as np
    import torch
    from gaussian_capture.bundle import read_bundle

    from .archive import load_actor, save_actor
    from .controls import command
    from .pipeline import bind, directed, fit, playback, render
    from .rig import Rig

    torch.set_float32_matmul_precision("highest")
    if a.op != "hybrid-check" and a.out.exists():
        raise ValueError("choose a new destination")
    rig = Rig.load(a.head, a.model, device=a.device, level=a.level)
    if a.op == "hybrid-bind":
        mask = np.load(a.retain, allow_pickle=False) if a.retain else None
        actor, ids = bind(
            rig,
            read_bundle(a.bundle),
            a.calibration,
            bank=a.bank,
            retain=mask,
            lash_open=a.lash_open,
            lash_closed=a.lash_closed,
            neck=a.neck,
            lips=a.lips,
        )
        save_actor(a.out, actor)
        return dict(sites=len(actor.volume), captured=len(ids))
    actor = load_actor(a.actor, rig)
    if a.op == "hybrid-train":
        n = fit(
            actor,
            a.sources,
            epochs=a.epochs,
            tile=a.tile,
            rate=a.rate,
            seed=a.seed,
            new_sites=a.new_sites,
            interval=a.interval,
            fit_solids=a.fit_solids,
        )
        save_actor(a.out, actor)
        return dict(steps=n, sites=len(actor.volume))
    if a.op == "hybrid-play":
        sequence = (
            playback(actor, a.motion) if a.motion else directed(actor, a.sequence)
        )
        count = render(
            actor,
            sequence,
            a.out,
            background=rig.rest.new_tensor(a.background),
            ply=a.ply,
        )
        return dict(frames=count)
    if a.op == "hybrid-check":
        held = torch.stack(
            [
                command(),
                command(smile=1.0),
                command(jaw=0.86, smile=0.55),
                command(nose=0.75, snarl=0.72),
                command(blink=0.43, smile=-0.5),
            ]
        )
        try:
            checks = actor.check_independence(held.to(rig.rest))
        except AssertionError as error:
            raise ValueError(str(error)) from error
        return dict(comparisons=len(checks), sites=len(actor.volume))
    raise ValueError("unexpected hybrid command")
