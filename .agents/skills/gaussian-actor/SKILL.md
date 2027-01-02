---
name: gaussian-actor
description: Use for deformable Gaussian head training, expression transfer, eye and oral calibration, or actor export when preserving identity and measured motion across playback.
---

# Gaussian Actor

Recover the requested actor's actual parent, rest field, checkpoint, calibrated controller and source performance. Separate the [hybrid architecture](../../../docs/HYBRID.md) from [volumetric checkpoint restoration](../../../docs/RETENTION.md). Determine the active loader, rendering path and calibration tables before experimenting.

## Test the performance

- Match rest geometry, topology, units, splat order, camera, light and action indices. Reopen the best earlier uncropped performance and raw source. Compare absolute motion against the source first. Apply the rest correction once when transferring a relative expression. Include an onset, reversal, held pose and return to rest. Keep training frames separate from withheld directions and sequences.
- Follow one error from source tracking through binding, learned response, visibility and depth compositing to the image. Preserve measured motion and error fields after checkpoint reload. Check a disabled-term control with the same inputs and state which parts of the proposed method were actually trained and used.
- Check skin, eyes, wet margins, mouth, teeth, brows and hair together at full head scale. Verify eye motion under refraction and occlusion, the lip seal and release around the teeth, and scalp displacement by anatomical bands across **all** splats. Part labels alone can miss contamination. Inspect novel views and temporal stability.
- Use [engine export](../../../docs/ENGINE_EXPORT.md) for the applicable route, reopen the saved actor in its actual consumer and verify that the same controls still produce the same response. Preserve private calibration inputs separately.

## Synthetic checks

From the repository root with the test dependencies and GPU visibility disabled, run

```sh
python -m pytest -q tests/test_hybrid_motion.py tests/test_hybrid_depth.py tests/test_hybrid_optics.py tests/test_hybrid_oral.py tests/test_volumetric_runtime.py
```

A successful fixture does not certify a trained performance. When a failure in transfer or playback is fixed, keep the smallest reproducer with the owning module and refresh the affected step here.
