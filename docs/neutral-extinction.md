# Calibrate hair coverage on a legacy surface/1 actor

This step reproduces a [legacy lighting archive](PBR.md). For new actors, use [the hybrid pipeline](HYBRID.md).

Use this optional camera step when wisps that should disappear into the backing leave thin dark streaks at grazing angles. It needs a completed lighting fit, a binding with tissue confidence, and both registered image stacks from the same capture. Install a matching gaussian-capture checkout containing the sheet_density module. The calibration uses the same CUDA rasterizer as replay.

Run after the final density or scale solve. The input lighting archive stays unchanged.

    gaussian-head-actor legacy-surface neutral-extinction capture/ actor.json lighting.npz \
        --targets matte.npy --originals native.npy --out filtered.npz

    gaussian-head-actor legacy-surface neutral-render actor.json filtered.npz \
        --yaw 35 --size 800 --out filtered.png

Compare against the input archive at identical cameras and light powers. Inspect full turns in both directions. Check raw bright plates as well as dark composites because over-coverage is hard to see on dark hair against dark gray. Watch for lost tips, haloing and distracting motion at the temples.

## What changes

A fixed pixel kernel can enlarge the projection of a thin sheet most strongly when it turns edge-on. The calibration estimates a reference opacity and a bounded response to projected area from the training cameras. All foreground sites participate in visibility and transmission. Only fibers below the tissue confidence cutoff of 0.2 can change. The solver protects their contribution to opaque parts of the image. It leaves unobserved sites alone.

The lighting archive stores two coefficients per eligible fiber in binding order. Each camera recomputes the area from the current pose and camera intrinsics. Projection, aperture sampling and visibility all use the same corrected coverage. Incoming shadows use the original volume. This step does not change centers, scales, binding, pigment or lights.

Earlier archives use their original camera behavior. This calibration is specific to the binding, training split, fitted density and rasterizer. Recalibrate after changing any of them. Generic PLY and GLB viewers display the underlying static opacity unless they implement the same camera filter.
