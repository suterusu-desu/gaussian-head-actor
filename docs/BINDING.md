# Reproducing a legacy surface/1 binding

For new actors, use [the hybrid pipeline](HYBRID.md). The historical
`legacy-surface from-bundle` command generates fixed-radius surface samples
and uses an atlas for hidden tissue. Keep these bindings out of hybrid training.

This page covers reproduction from existing reconstruction and fitting
artifacts. The independent raw-video commands remain available. For old
lighting archives, see [legacy neutral material fitting and replay](PBR.md).

## Inputs and sequence

Install the current compatible `gaussian-capture` alongside this package.
The fitting tool can run separately. Only its artifacts are required here.

1. Finish reconstruction and refinement. Keep the final calibrated volume,
   frame order, training split and RGB uint8 frame stack together.
2. Associate that **same volume** with a native v4 fit. Supply the matching
   fitter groups and the original HEAD and OPENXR_HEAD checkpoints to
   `gaussian-gnm-fit head-fit`. If the clean anatomy comes from a separate
   scan, use `--scan` in the fitter to keep the appearance volume out of the
   geometry solve. Inspect the complete raking-light plates, then use
   `head-accept` on the reviewed candidate. Keep the **whole** fitted directory
   including its reports, reference surfaces and plates. See the
   [fitter guide](https://github.com/suterusu-desu/gaussian-gnm-fit/blob/main/docs/CAPTURE.md).
3. Supply a registered, unlit sRGB atlas with `albedo.<UDIM>.png` for each
   used tile, including the measured eye and mouth tissue. Keep the original
   topology, triangle order and UVs.
4. Measure the original volume in training views. The optional line solve
   estimates unsigned 3D strand directions and confidence. It requires
   sufficient oriented texture and angular support. The observation command
   uses the CUDA rasterizer. The binding step runs on CPU.

```sh
gaussian-capture validate volume
gaussian-capture observe volume images.npy observed.npz --lines
gaussian-head-actor legacy-surface from-bundle volume fitted --model model.npz --groups groups --atlas atlas --observed observed.npz --envelope --out actor
```

Use a fresh output directory. Both the splat and camera digests have to match
the fit. Refit after changing the volume. Recompute the observations after
changing the primitive layout, source photographs or training split. Check
the images yourself. The geometry fingerprint cannot detect a frame stack
that has been reordered while retaining its dimensions.

## What the result contains

`actor/actor.json` references the original model, group files, subject and
controls. Keep them together with `actor/field.npz`. Verify them before use.

```python
from gaussian_capture.bundle import read_bundle
from gaussian_head_actor.raw.from_bundle import load_actor

context = load_actor("actor/actor.json", read_bundle("volume"))
```

New bindings require a reviewed `gaussian-gnm-fit.head/2` registration.
The loader verifies the paired motion archives, bind hashes, both subdivision
levels, the closed-lid gaze sweep and the review images. Keep the original
names and relative locations of the reviewed files. A historical actor can
still play through its original loader. Refit a legacy neutral before using
it for a new binding. Copying its old controls or replacing its neutral mesh
invalidates the review.

### Replay a registered rig on CPU

```python
import torch
from gaussian_head_actor.volumetric.base_rig import OfficialGNMRig

rig = OfficialGNMRig(context, "cpu")
channels = torch.zeros(68)
for name in ("eyes_closed_l", "eyes_closed_r"):
    channels[rig.openxr_names.index(name)] = 1
closed, *_ = rig.forward(None, openxr_68=channels)
rest, *_ = rig.forward(torch.zeros(383))
```

Choose one input domain per sample. Pass native OpenXR weights in the
recorded order, or pass a calibrated PCA vector directly. A zero PCA
placeholder is permitted with OpenXR. The actor never fits the 68 values
back into PCA and never adds a blink replacement to this rig. Explicit
joint rotation vectors are in the actor's capture axes. For rotation
vectors from the original model frame, multiply the row vectors by
`rig.model_to_capture` once before calling `forward`. Material sampling
measures the same closure used at playback.

The field is the **initialization** for appearance training. It separates
material from motion ownership, carries measured filament directions only
on the matching primitive IDs, and transfers fine surface relief in the
normal direction. The initializer samples the lid strip at open, intermediate
and closed poses to budget coverage for a blink. It keeps oral and ocular
interfaces on their own carriers. The color seed and unlit prior are separate.

`--density` controls ordinary exterior samples per square millimetre. Contact
surfaces and the concealed shell have their own sampling floors. With
`--envelope`, the fitted skin supplies continuous ear and neck support. A
periodic fit to observed tissue sets the lower edge. This needs an orbit
with enough neck coverage. Without the flag, the rigid support layer
retains measured volume outside deforming skin. It can preserve an outline
even when registration is imperfect, but disparate depths can produce
broken shadows. Inspect both directions under a moving lamp.

## Measured trim and socket support

For a complete orbit of a bust, include the untouched source frames as a
second RGB stack if the observation stack has a replaced background.

```sh
gaussian-head-actor legacy-surface from-bundle volume fitted --model model.npz --groups groups --atlas atlas --observed observed.npz --envelope --contour-frames native.npy --socket-lining --out detailed
```

`--contour-frames` uses only training cameras in the calibrated order.
It estimates a common lower edge in the registered surface chart from the
silhouette and the transition to the underside. The measured rows follow the
skin bindings. The shadow caster clips the same triangles in each pose.
Inspect the underside from low elevation as well as frontal and profile
views. A missing edge or incomplete sweep cannot identify a reliable cut.

`--socket-lining` adds registered samples on the inner wall behind each
lid. It addresses oblique rays that otherwise expose distant tissue through
a gap between the lid and globe. Validate by tracing what is visible in the
eye aperture at the extremes of gaze. An opaque layer behind the gap can
make a check of total alpha look perfect.

When every unrepresented triangle lies strictly inside its globe's convex
hull at rest, there is no safe place for additional support. In that case
the original field is returned unchanged. This check uses all the triangle
corners. A partly exposed wall with no safe samples still raises an error.

These options change the layout. Start a new material solve and recompute
visibility when the field changes.

## Shorter presentation from below

A turn and a tilt can disagree about where the bust ends. A point on bright
skin in a rear photograph may fall on the empty backing in an upward view.
If you prefer a shorter bust for low cameras, keep the measured actor and
build a separate presentation.

```sh
gaussian-head-actor legacy-surface from-bundle volume fitted --model model.npz --groups groups --atlas atlas --observed observed.npz --envelope --contour-frames native.npy --socket-lining --short-back --out short
```

With a measured contour the binding also discards free samples whose
attachment lies on the discarded side of the cut. A strand can extend
past the edge when its anchor is on the retained surface.

`--short-back` needs the same raw stack, uniform background and training
split as the measured trim. Include at least three distinct upright views
from below the front, spanning several degrees, with a clear margin below
the bust. The binder checks the projected posterior edge in these views.
Where multiple cameras show excess, it intersects the existing cut with
one slanted plane. The plane rises 1.45 units per unit of posterior depth.
Its distance is fitted to leave a pixel of backing clearance at the sampled
rear edge. A smooth join preserves the front lip. Missing measurements,
an infeasible front constraint or a cut into protected tissue stop the bind.

The fitted anatomy stays fixed. The shorter edge, surface samples and
shadow caster all follow the same posed triangles. No camera selects a
different cut at playback. A good low silhouette can hide a **loss of
visible rear skin**. In the conflicting rear view, the near wall may be
shorter and the opposite interior more visible even when the outer
silhouette is unchanged. Compare the skin-to-interior transition as well
as overall coverage in held rear, side and below-front views. Fit a fresh
material to each binding.

For a second alternative add `--balance-cut` to `--short-back`. When the
posterior edge needs shortening, this also fits the sides of the rim.
Use a full range of training azimuths, including both profiles, with the
same empty backing. The fit samples a band on the original surface and
balances the views by angular density. It limits how far the sides can
recede and tries to return some central back coverage while preserving
clearance in every low witness. The resulting boundary is fixed on the rig.
It may show less neck than the photo in profile. Check for missing coverage
as well as excess. This option never changes a camera or crops the output.

For a smaller adjustment within the measured surface, Python callers can
pass `support_budget=0.01` to `raw.contour.Contour`. This separately enables
a conservative correction from views that agree on empty backing. The
budget limits the estimated supported area removed per camera to a strip
averaging 1% of the eye spacing. This first-order estimate does not bound
the number of pixels that can change visibility. Its default is zero.

## Exterior registration between neutral sessions

When the fitted neutral and the capture differ, measure the discrepancy
before giving individual primitives freedom to move. Start with an envelope
actor from the original fit. Use the *same camera bundle* throughout.

```sh
gaussian-head-actor exterior-evidence volume actor/actor.json --targets images.npy --originals native.npy --out proposal.npz
gaussian-gnm-fit head-register fitted model.npz proposal.npz adjusted
# Inspect adjusted/qa-skin and adjusted/qa-rig before continuing.
gaussian-gnm-fit head-accept adjusted model.npz --reviewed "$REVIEWED_CANDIDATE_DIGEST"
gaussian-head-actor legacy-surface from-bundle volume adjusted --model model.npz --groups groups --atlas atlas --observed observed.npz --envelope --contour-frames native.npy --socket-lining --out adjusted-actor
```

The evidence command needs CUDA, square calibrated views, a neutral light
backing visible at the margins of the native stack, and a contrasting
flat replacement backing in the targets. Both are RGB uint8 NumPy arrays
with shape (views, height, width, 3). It fits a coarse and a fine cubic
displacement lattice on training cameras. Projected errors and silhouettes
constrain one continuous displacement per rest vertex. A smoothness cost,
an area barrier and protected contact rings constrain the deformation.
Temporary colour, exposure and transmittance estimates are discarded.

The proposal is a measurement. The **fitter** owns the new neutral and
performs independent contact locks and mesh validation. Compare its shape
to depth and its actor to native held views before using it. A strong
silhouette fit to inconsistent captures can distort the ears or neck.
Retain the original head. Never accumulate proposals from repeated fits
to the same systematic error.

## Inward-facing tissue

Include the recessed skin triangles lining the nostrils. The exterior
selection ends at the rim, even though these triangles can be the first
hit from below and in profile. The extra samples inherit their actual
triangle, barycentrics and measured texture and join the shadow caster.
Check visible triangle IDs against ray intersections of the posed cage.
Also verify the color contributors in the image. A ray can otherwise reach
the far cheek through an omitted triangle and still have full opacity.

## Validation

Keep held cameras and native targets fixed. Show the entire head over
both backings, with an empty outer margin. Compare the complete spatial
forehead band during a blink, including primitives identified as skin.
Check the peak central aperture and eye-layer transmittance separately.
Inspect profile and elevated views in motion. A good static match alone
does not qualify the rig. Preserve camera, geometry and material provenance
when comparing stages.

## Ear ownership

An envelope can include a duplicate of the ear among its free volume
samples. With `--envelope --surface-ears`, keep the complete registered
ear surface and omit nearby free samples with a high tissue posterior.
The distance uses the spacing between the two ocular pivots. This option
requires a new material fit and changes the binding digest. It leaves
the anatomical carrier and its motion dictionaries alone.

Use the default first. Inspect both profiles, the lower lobes during
turns and the hair behind the pinna. Compare held views with the same
cameras and pixel support. An incorrect photo registration can still
paint a second edge into hair, and removing mixed samples can leave a
gap. Discard the alternative if either effect worsens.

To resolve a tight ear fold, use `--envelope --ear-density 19.2` when
binding a separate actor. The default is 4.8 sites per square millimetre.
Quadrupling the area budget halves the tangent radius. Triangles still
receive at least one site. Other surfaces keep their samples and the
separate `--surface-ears` switch controls the removal of duplicate tissue.
This trades memory and rendering time for depth precision. Check coverage
and depth through the turn, using the registered surface from the same
camera. Retrain materials for the resulting binding.
