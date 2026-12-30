# Reproducing legacy surface/1 lighting

For new actors, use [the hybrid pipeline](HYBRID.md). The commands on this
page are available only under `legacy-surface`. They reproduce the retired
optical eye and lid model on [a surface/1 binding](BINDING.md). The resulting
materials and renders are unsuitable for hybrid initialization or evaluation.

## Inputs

- Install compatible current versions of this package and `gaussian-capture`,
  with PyTorch and the CUDA gsplat extension available for fitting and rendering.
- Use the calibrated bundle that produced the binding. Keep the registered
  field, rig, groups, and control map referenced by `actor.json` together.
- Supply two square RGB uint8 NumPy arrays shaped `[views, size, size, 3]`.
  `native.npy` contains the original views on a uniform background.
  `matte.npy` contains the same frames with the backing replaced by a
  contrasting flat color. Keep all views in bundle order, including holdouts.
  Supply final camera intrinsics for this raster. Avoid rescaling, clipping
  the silhouette and changing the foreground when replacing the backing.
- Leave the four corners clear. The renderer estimates the backing from
  them. An almost identical pair of backgrounds cannot constrain transparency.
  For multiple lighting setups set `metadata.take_ids` on the bundle to
  one take ID per frame. The studio numbers its takes from zero in order of
  first appearance in the training subset.

## Fit and check

```sh
gaussian-head-actor legacy-surface neutral-fit volume actor/actor.json --originals native.npy --targets matte.npy --out lighting.npz
gaussian-head-actor legacy-surface neutral-render actor/actor.json lighting.npz --take 0 --out studio.png
gaussian-head-actor legacy-surface neutral-render actor/actor.json lighting.npz --toward -0.8 -0.3 -0.7 --power 3 3 3 --radius 0.024 --samples 5 --yaw 35 --gaze 14 0 --out side.png
gaussian-head-actor legacy-surface neutral-render actor/actor.json lighting.npz --pitch 25 --toward 0 -1 -1 --power 0 0 0 --out dark.npz
```

Use fresh output names. The fit verifies the binding against the bundle.
The lighting archive is tied to the content of the registered assets and
can move with them. It carries the material, eye maps, source calibration
and training metadata. The renderer checks the binding again on load.

The fit starts with a light calibration. It uses only training frames,
including for the measured corneal reflection and iris map. If the key
source is unobservable, inspect the recorded source and compare a run
with `--no-measure-key`. During `--coverage`, the fit can adjust hair
opacity, fiber tangent and the size of eligible skin footprints. The centers,
triangle coordinates, expression mapping and contact boundaries stay fixed.
During `--polish`, the frozen projection supports a second surface integral
for texture detail. Increase `--cache-views` only when device memory allows.
A full cache can use many gigabytes. Zero recomputes projections on demand.

The default orbit fits the complete head in an 800-pixel square frame.
Angles are degrees. `--gaze` takes horizontal and vertical angles.
`--controls` reads a JSON object mapping OpenXR names from the bound rig
to weights in [0, 1]. A new pose recasts shadows.

`--toward` points from the subject towards the lamp in head coordinates
(+x to viewer right, +y down, front facing -z). Powers are linear RGB.
Use an angular radius in radians for a distant lamp. Add `--distance`
for a near source with both distance and radius in millimeters. A PNG
is display encoded over black or the linear color given by `--backing`.
An NPZ preserves unclipped premultiplied `linear` RGB, `alpha`, and the
camera matrices `W` and `K`. Check that the dark render has zero radiance,
including both eyes, and that `outer_alpha` is zero. Inspect the entire
outline under a hard moving lamp.

After the final fit you can [calibrate the camera footprint of hair](neutral-extinction.md).
Use the resulting archive for both rendering and export.

## Finite shadows

To integrate shadows over both a physical lamp and the footprint of the
receiving tissue, use `--shadow-rays` with `--toward`.

```sh
gaussian-head-actor legacy-surface neutral-render actor/actor.json lighting.npz --toward -1 -1 -1 --radius 0.025 --shadow-rays 32 --out shadows.png
```

The default is a filtered depth map. Set 1 for a single central ray,
or an even count through 512 for paired samples. This count applies to
each directional sample supplied by `--samples`. Start with one such
direction. A larger count is useful near narrow occluders and during
slow light motion. The CUDA ray path uses CuPy. The tensor reference
is intended for small tests. The medium, studio fit and posed geometry
are unchanged. This option changes the solid visibility integral,
including shadows on the eye, and the blocker depth used by the coating.

## Resolving strand highlights

After **all** coating, eye and extinction passes, use a dense sweep to
separate the glints crossing a hair bundle. Use the same registered
images and order as the neutral fit. The sidecar is optional.

```sh
gaussian-head-actor legacy-surface neutral-fibers volume actor/actor.json final.npz --targets matte.npy --originals native.npy --out profiles.npz
gaussian-head-actor legacy-surface neutral-render actor/actor.json final.npz --fiber-profiles profiles.npz --out studio-hair.png
gaussian-head-actor legacy-surface neutral-render actor/actor.json final.npz --fiber-profiles profiles.npz --toward -1 -1 -1 --radius 0.03 --out lamp-hair.png
```

The fit estimates reflectance and the proportions of tilted fibers
across each eligible Gaussian. All bands share pigment, strand axis,
density and light visibility. The renderer integrates the bands over
the pixel footprint while preserving coverage and depth order.
Use `--stride 1` for every training view during the initial axis fit.
`--groups 0` skips the interlaced calibration after the two full passes.

Check the result with and without the option during an orbit and
a lamp sweep. Look for glints that stay on the same locks, temporal
sparkle, color drift and halos against both light and dark backgrounds.
The renderer checks the binding and hair material when loading. Refit
the profiles after changing either. GLB and PLY previews omit this
runtime extension.

## Recovering surface detail

Use this optional step after fitting the neutral and before refining the
eyes. Supply the same training set and take order. To compare the effect of
the extra angular response, run both commands from the same archive.

```sh
gaussian-head-actor legacy-surface neutral-detail volume actor/actor.json lighting.npz --targets matte.npy --originals native.npy --epochs 5 --out texture.npz
gaussian-head-actor legacy-surface neutral-detail volume actor/actor.json lighting.npz --targets matte.npy --originals native.npy --epochs 5 --site-moment --out detail.npz
```

Both passes compare three bands of native luminance at their measured
locations. The fit adjusts reflectance, shading normals and exposure
without moving the surface, changing opacity or changing the light
directions. As in the initial fit, `--cache-views` trades device memory for
speed. The default recomputes projections. For another pass, use a fresh
output path. The archive keeps each pass in `fit.texture_passes`.

With `--site-moment`, each bound skin, ear and neck site can refine
the broad angular response interpolated from its vertices. The correction
rotates with its host. Both terms share one reflectance limit and the
same reciprocal response to incident and outgoing directions. No new
directional coefficients are assigned to the moving eyelids, lips, hair
or ocular surface. A subsequent pass without the flag preserves any
previously fitted site vectors and holds them fixed.

Compare held-out photographs at native resolution, then move the view
under a fixed light and sweep a hard lamp with a fixed camera. Reject
high-frequency changes that follow the camera, introduce streaks or
turn into dark flecks when the light moves. Pass the preferred archive
as the input material in the next step.

## Optional eye refinement

Use `--refine-optics` during the fit, or run the following on a saved
lighting archive to compare the result without another full fit.

```sh
gaussian-head-actor legacy-surface neutral-optics volume actor/actor.json lighting.npz --targets matte.npy --originals native.npy --out optics.npz
gaussian-head-actor legacy-surface neutral-render actor/actor.json optics.npz --yaw 55 --gaze -16 0 --out gaze.png
```

The upper lid solve uses the visible pigment and an estimate of how much of
each fold unfolds on closure. A synthetic blink supplies geometric support.
It supplies no new photographs. The film calibration estimates a single
angular slope from matched reflections with a fixed light. It leaves a
smooth interface when the observations disagree. Use `--lid-views 0` or
`--film-views 0` to isolate the other change. Check closed lids, oblique
gaze and the reflected peak under a narrow moving source separately.

### Iris and sclera

To compare an existing fit with one additional eye solve, use the same
bundle, original sources and matte stack. Keep the input archive for a
matched comparison.

```sh
gaussian-head-actor legacy-surface neutral-optics volume actor/actor.json optics.npz --originals native.npy --targets matte.npy --lid-views 0 --film-views 0 --sclera-views 80 --out shell.npz
gaussian-head-actor legacy-surface neutral-render actor/actor.json shell.npz --yaw 0 --gaze 22 0 --out lateral.png
gaussian-head-actor legacy-surface neutral-render actor/actor.json shell.npz --yaw -55 --gaze -22 0 --toward 1 -0.3 -1 --power 3 3 3 --radius 18 --distance 900 --samples 5 --out near.png
```

Both `neutral-fit` and `neutral-optics` accept `--sclera-views N`. The
default of zero skips this step. A positive count limits how many eligible
training views supply native RGB. On a fresh fit add `--refine-optics` to
solve the lids and film first. On a saved archive those two passes run by
default. The two zero counts above isolate the new solve.

The fit adjusts one measured iris map per eye, its registration and a
shared magnification. It fits one pair of pigment profiles and one pair of
scattering mixtures for the nasal and temporal regions shared across both
eyes. Two gaze probes use the training cameras to discourage a change in
relative brightness between eyes. These probes have no image targets.
There is no gaze-dependent exposure or runtime gain.

During rendering, the recessed pigment and wet surface receive separate
shadow queries. Light can spread within each eye before the renderer
integrates it through the original aperture. The wet surface adds no
opacity. A near lamp recomputes direction and falloff at both depths.
The archive includes transport weights and pigment profiles when the solve
succeeds. Existing archives without them retain the earlier single-depth
transport. To check a newly requested solve, inspect its record.

```python
import json
import numpy as np

with np.load("shell.npz", allow_pickle=False) as archive:
    report = json.loads(archive["manifest"].item())["fit"]["optics"]["sclera"]
    print(report)
    if report["applied"]:
        np.testing.assert_allclose(archive["optical_diffusion"].sum(axis=1), 1, atol=2e-6)
```

If the report says `applied: false`, read the recorded reason. Insufficient
paired visibility or inconclusive scleral evidence leaves the previous eye
material intact for this step. Compare against untouched held-out views,
including the far eye. Sweep a narrow lamp and check both directions of
lateral gaze and a full blink. Compare unclipped linear output as well as
the display image. A saturated catchlight in the PNG can hide changes in
peak radiance.

## Multiple sources and calibrated cameras

```python
from gaussian_capture.relight.light import Lamp
from gaussian_head_actor.legacy.archive import load_fit
from gaussian_head_actor.volumetric.relight.surface import BoundSurface
from gaussian_head_actor.legacy.intrinsics import camera

surface = BoundSurface.open("actor/actor.json")
actor = load_fit("lighting.npz", surface)
frame = actor.pose()
w, k = camera(frame.snapshot.pose, 0, 0, 800)
key = Lamp((-1, -0.3, -1), (3, 3, 3), radius=0.05)
rim = Lamp((1, 0, 0.5), (1, 0.8, 0.6), radius=15, distance=700)
lit = frame.light([key, rim])
shot = lit.render(w, k, 800)
image = shot.bytes()
```

For capture-space evaluation replace the orbit camera with the corresponding
bundle matrices on the same device and use the native size. Reuse a lit
pose across camera moves. Compare `shot.color` before display encoding with
the sum of separately lit images. Compositing the backdrop twice invalidates
the check. The custom lamp path uses no fitted studio power or additive
image residual. The wet optical boundary, two-sided neck and strand
transmission require the complete renderer.

## Limits

Multiple views under one light cannot uniquely identify pigment, surface
slope and source power. The registered unlit atlas anchors that ambiguity.
Check under hair, behind ears, inside the nose and on the folded upper lid
where the photographs constrain appearance weakly. Reserve entire motions
as an independent test if the capture permits. A neutral-only solution
does not establish expression fidelity.

## Export for an engine

```sh
gaussian-head-actor legacy-surface neutral-export actor/actor.json lighting.npz --out neutral.glb --ply
```

This command runs on CPU and reads both files back for validation. The GLB
contains the [registered carrier and standard attachment data](ENGINE_EXPORT.md),
intrinsic channels and a display-encoded preview of unlit reflectance. The
optional PLY carries just the same static points and unlit preview. Its
log-odds representation clips opacity to [0.000001, 0.999999].

- `_SHADING_NORMAL` and `_FIBER_AXIS` are rest-space directions in glTF
  axes. The fiber vector is zero outside hair. `_NORMAL_OFFSET` is a
  carrier-frame approximation near grazing or folded tissue.
- `_DIFFUSE_BIAS` is the bounded first moment in the same rest axes. Rotate
  it with the local material frame and use it on both light and view paths.
- `_SUPPORT_FACTOR` is already included in the file's standard deviations.
  As in `splat_export.pose`, apply it to world-space thickness and size
  limits as well when deforming those footprints.
- Optional `_CAMERA_EXTINCTION` holds log peak and area slope. Apply
  [the camera filter](neutral-extinction.md) only to viewing rays, after
  deforming the footprints. Leave the stored opacity unchanged for shadows.
- `source_sha256` identifies the lighting archive and
  `lighting.binding_sha256` identifies its binding. Keep both with the GLB.
  A generic point viewer displays the preview without wet-eye optics,
  sensor integration, light-space transmittance or live rig controls.
  Use `neutral-render` for a physically illuminated reference.

## Registered moving light

Use a compatible `gaussian-capture olat` archive or its corresponding
reflectance archive on the current bind. The coordinates must match the
registered neutral vertices in millimetres. Fitting a new neutral requires
fresh registration or an explicitly transferred reflectance file.

```sh
gaussian-head-actor legacy-surface neutral-fit volume actor/actor.json --originals native.npy --targets matte.npy --olat sweep.npz --out measured.npz
gaussian-head-actor legacy-surface neutral-detail volume actor/actor.json measured.npz --originals native.npy --targets matte.npy --olat sweep.npz --out measured-detail.npz
```

Supply the prior at each stage where it is wanted. The second command
continues the same constrained fit. Neither command adds the sweep as
illumination. Check the archive's `fit.moving_light` and the texture pass
records for its digest, relative gain and site counts. The median gain is
relative to the registered pigment. Light distance and intensity can trade
off. Hold back independent views and lamps before fitting. Compare a run
with the same split, seed and schedule without the prior. Response estimates
are weak where the lamp misses the specular lobe or registration drifts.

## Tissue colour bleeding into hair

When hair and skin are distinguishable and the light backing is neutral,
compare the finished material with this optional pass. It needs a bound
ear or neck envelope and per-sample tissue confidence.

```sh
gaussian-head-actor legacy-surface neutral-finish volume actor/actor.json lighting.npz --originals native.npy --targets matte.npy --isolate-fibers --out separated.npz
```

For each training camera, render the solid anatomy without hair. Near its
silhouette, rays showing skin outside the registered surface can teach a
second ear or neck to the hair behind it. The derivative of compositing
assigns the evidence to the visible fibres. The pass estimates local
colour and reflectance limits from nearby strands free of this evidence.
It changes only intrinsic hair colour and specular strength. The original
anatomy, opacity, cameras, orientations and binding stay fixed. It can run
alongside `--lid-fold` and records the number of changed samples under
`fit.fiber_isolation`. Run it once after fitting and detail refinement.
The vote uses the camera-specific extinction in the lighting archive when
present. Fit directional fibre profiles afterwards, since they depend on
the material and the optical weights.

Review the full turn in studio light and under a moving source, including
low and profile views of both ears. The pass may darken legitimate warm
highlights or reduce agreement with a photograph whose ear is misplaced.
It requires darker hair, a clear colour difference and independent donors.
Do not use it to infer a new ear shape or repair bad camera registration.

## Upper lid in motion

An open-eye photograph can bake shadow into the dry fold. After optical
fitting, try same-side pigment transport on newly exposed upper-lid area.

```sh
gaussian-head-actor legacy-surface neutral-finish volume actor/actor.json lighting.npz --originals native.npy --targets matte.npy --lid-fold --out fold.npz
gaussian-head-actor legacy-surface neutral-render actor/actor.json fold.npz --take 0 --out neutral.png
```

Use the original take order. The result records `lid-area/1` and rebuilds
its local surface quadrature on load. No new expression channels are
required. The evaluated area of the posed triangles drives the effect.
It cannot close an anatomically open eye. Run the native rig check first.
Inspect neutral, intermediate and peak closure in frontal and oblique
views, then wink independently under two opposing lights. Excess diffusion
can soften a valid crease. Keep the original file for comparison.
The GLB and PLY neutral previews do not carry this runtime transport.

### Measuring the exposed upper lid

When the nearby pigment estimate still carries a dark open-eye crease,
try the other estimator on the same finished material. It can also replace
the local estimate in a `lid-area/1` archive.

```sh
gaussian-head-actor legacy-surface neutral-finish volume actor/actor.json lighting.npz --originals native.npy --targets matte.npy --measure-fold --out measured.npz
```

The estimator projects the fitted diffuse material into the training
cameras. It uses the same optical footprint for reflectance and coverage.
Only rays supported by the outer dry tissue of one upper lid contribute.
A robust curve along each lid estimates the underlying colour in the
fold. Posed area change exposes the estimate and redistributes the
reflected energy on that sheet. Narrowing of each pair of eye rims limits
the release independently. With an unchanged or wider opening, a brow
raise or a single stretched triangle cannot bleach the fold. The rest
mesh must have two open eye rims. The same release drives a separate
energy-conserving exchange on the skin immediately above the crease.
No colour or energy crosses the chart boundary. The wet seam, other lid and ocular
interface retain their own materials. Neutral pigment and all opacity
and positions are unchanged.

The archive records `lid-dorsal/1`, a pair of RGB curves in linear
reflectance, and the numbers of contributing views and rays. The loader
rejects missing, malformed or out-of-range curves. Detail, optical and
camera extinction refits remeasure an installed estimate. Fit directional
fibre profiles last.

An open-eye capture does not observe the full closed lid. This estimates
the colour of that surface. The estimate is least certain near the crease.
It cannot recover a missing eyelash or an individual mark hidden at rest.
Check each side in a slow wink, a rapid blink and grazing illumination.
Lack of independent views of either eye stops calibration.

### Ear reflectance under partial hair coverage

After the studio fit, a lock of hair can leave a sharp shadow in the
diffuse colour of the ear. Keep the original fit for comparison. Supply
the original take order and the same binding. If you also separate hair
reflectance, apply that first. Fit directional fibre profiles last.

```sh
gaussian-head-actor legacy-surface neutral-finish volume actor/actor.json lighting.npz --originals native.npy --targets matte.npy --measure-ears --out ears.npz
```

The optional pass renders the full studio image and attributes the
brightness error to attached ear samples along the central sensor ray.
Only training views contribute. Coverage, foreground purity and agreement
between observations limit the change. Where views disagree and the
estimated reflectance is substantially darker than the diffuse seed,
nearby observations on the same connected ear surface constrain the fit.
The pass stores the new diffuse reflectance and an `ear_measurement`
summary. Geometry, binding, opacity, light sources and shadows stay fixed.

Run the pass once. It needs at least three cameras with usable ear
observations and cannot recover anatomy or texture hidden in every view.
Inspect the front, both profiles and a lamp sweep. Reject a result that
erases a genuine fold or introduces a visible shadow boundary.
