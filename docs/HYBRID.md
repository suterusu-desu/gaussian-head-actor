# A moving volume and two optical interfaces

Use this route when you have a calibrated splat bundle, a registered v4 head
and photographs showing the eyes and oral surfaces. Supply your own permitted
model, captures and material measurements. There is no generic iris or
universal action bank in this package.

## Coordinates and motion

The input frame is millimetres, +X right, +Y down and +Z away from the camera.
A world-to-camera matrix `W` and rectified intrinsic matrix `K` form a
right-handed pinhole. Pixel (0, 0) has center (0.5, 0.5). All three renderers
use camera Z. A moving camera can reveal a previously hidden tooth or
reflection without selecting a different texture.

* `Rig.load` checks the registered subject, pose dictionary and review before
  creating the Catmull-Clark stencil. Level 2 follows the actual child edges
  at the lid margin. Level 0 is useful for small tests.
* `Rig.native` takes `gnm-motion-v1` from a full-precision fit. The 383
  expression coefficients and four local joint transforms are independent
  of camera pose. The head transform is already in W. Use the complete
  source replay for viewing only. The trainer rejects it. A stationary
  video can optionally use a single neutral reference measured on training
  frames. Absolute playback remains available.
* `Rig.raw` uses all 68 OpenXR rows in the registered dictionary's order.
  Pass two explicit eye rotations for independent optical gaze. A
  `gnm-articulation-v1` pose can instead carry measured dental alignment,
  tongue position, globe-following lids and individual lash paths.
* `HybridActor.author` uses a subject-specific `ControlBank`. The dimensions
  are 75 or 78 by 383. Fit with `ControlBank.fit` on paired commands and
  measured expressions. See `hybrid.controls.CHANNELS`. Gaze uses degrees
  and positive X/Y point right/down. Check bare seals and independent
  commands before fitting the exterior. The bank does not participate in
  native playback.

## Calibrate in Python

With `priors` built from measured pivots and axes, `measurements` a list
of two lists of `optometry.Landmarks`, and a shared `KeyLight`, the following
builds a numerical calibration. The optical dimensions are the globe radius,
distance between sphere centers, cornea radius, iris plane distance from the
globe center and iris radius, in that order. Supply separate
`optometry.Exposure` lists for each eye. Exclude reflections, lashes, clipped
pixels and hidden areas. Inspect the returned iris and scleral support maps.
Continuation into a gap is an estimate.

```python
from gaussian_head_actor.hybrid.rig import Rig
from gaussian_head_actor.hybrid.eye import OpticalEye
from gaussian_head_actor.hybrid.optometry import fit_shapes, measure_pigment
from gaussian_head_actor.hybrid.anatomy import oral_topology, oral_surface
from gaussian_head_actor.hybrid.archive import save_calibration

rig = Rig.load(head_directory, model_path)
shapes, light, clearances = fit_shapes(priors, measurements, key)
eyes = []
for side, shape in enumerate(shapes):
    iris, sclera, iris_seen, sclera_seen = measure_pigment(shape, photos[side])
    eyes.append(OpticalEye(shape, iris, sclera, light, side=side))

topology = oral_topology(rig)
mouth = oral_surface(rig, linear_rgb[topology.index], lamps)
observations = []
for vertices, camera, rgb, valid_rays in open_views:
    samples = mouth.shade(vertices, camera)
    observations.append((samples, rgb, valid_rays))
support = mouth.measure(observations)
save_calibration("materials.npz", rig, eyes, mouth)
```

`linear_rgb` is a measured prior on the registered surface. The five
material columns distinguish upper and lower enamel, gum, tongue and lining.
Each lamp is a row of direction toward the source, relative power and angular
concentration. Oral fitting accepts display RGB, a boolean visible mask and
the same posed geometry used to find those rays. Mask the skin depth,
unreliable lip seals and annotation errors. `support` counts confidence
after rejecting shadows and highlights. Use `gradient=` on `oral_surface`
to supply a material-space height gradient in sorted oral vertex order.

## Bind, fit and replay

```sh
gaussian-head-actor hybrid-bind head neutral materials.npz --model model.npz --bank controls.npz --lash-open open.npz --lash-closed closed.npz --neck --lips --out initial.npz
gaussian-head-actor hybrid-train head initial.npz sources.json --model model.npz --tile 720 --epochs 2 --new-sites 2500 --interval 128 --device cuda --out trained.npz
gaussian-head-actor hybrid-check head trained.npz --model model.npz --device cuda
gaussian-head-actor hybrid-play head trained.npz --model model.npz --motion replay.npz --device cuda --out frames
gaussian-head-actor hybrid-play head trained.npz --model model.npz --sequence controls.json --device cuda --out rehearsal
```

Pass `--retain` with an optional boolean NPY array of the original primitive
count to restrict binding by source evidence. The open and closed lash
inputs are paired articulated poses in the same strand order, with neutral
roots on the open surface. Fiber segments become anisotropic Gaussians with
their own learnable material, geometry and adaptive children. No shaft
generator runs during playback. Omit both arguments when a measured set is
unavailable. The optional bank archive contains the matrix `W`.

`sources.json` is an array of source descriptions. Paths are relative to
this file. Use a bundle's training frames and mattes or specify
`images` keyed by *exactly* its training IDs. For a motion archive use the
original image IDs from that archive. This minimal still example assumes a
single face observation. Multiple stills, orbits and videos can share one
training cycle.

```json
[
  {"bundle":"neutral","background":[0.1,0.1,0.1]},
  {"motion":"stills.npz","sharp":true,"repeat":8,
   "images":{"front":{"rgb":"front.png","mask":"visible.png"}}}
]
```

Masks are grayscale confidence in [0, 255]. Set invalid support to zero
before training. A sharp sensor contributes native-resolution structure and
crease contrast. Smaller images use area integration. `relative` removes
bounded low-frequency exposure mismatch during supervision only. For a
stationary training video `reference` can list known neutral frame IDs.
Each cycle visits all input rows. Split, clone and prune preserve the
triangle attachments, opposed lip sites and optimizer state of untouched
rows. Use `--fit-solids` only with qualified views for eye and oral material
refinement. Keep the original calibration for comparison.

`controls.json` accepts an array of rows with `W`, `K`, `resolution`
(width, height) and exactly one of `control` (named commands), `xr` (68
values with optional `eye_rotation`), or `articulation` (a file path).
Output is a numbered PNG per input row. Preserve the source timestamps
for video encoding. Optional `--ply` writes the exterior as standard SH3.
The two optical interfaces and oral triangles require the hybrid renderer
and are absent from a Gaussian-only PLY.

## Checks and limits

The CPU implementation is intended for test scenes and small sensor regions.
CUDA uses stock gsplat projection and tiling with a depth-aware compositor and
its analytic backward pass. With the CUDA dependencies installed, run
`python examples/check_hybrid_cuda.py` to compare synthetic forward and
backward values against stock gsplat and a clipped CPU rendering. The
accelerated eye shadow and mouth visibility queries treat blocker membership
as discrete. They do not optimize shadow geometry by differentiating a hit ID.

`hybrid-check` checks all material fields and the subdivided surface through
held jaw and mouth poses, then varies one eye and tests gaze. It requires the
authored bank. It cannot establish likeness, photographic quality or lid
coverage. Review the bare mesh, `HybridActor.exposure`, the complete display
render and the untouched photos together, including both obliques, blinks,
opposing gaze, held expressions, transitions and reversals. The calibration
and trained archives contain numeric data and fingerprints. Reload them with
the same registered subject, topology and subdivision level.
