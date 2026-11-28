# ACCAD Male2 B9 independent geometry diagnostic

The frozen 85-motion selection assigns Male2 B9 to development. This scope checks its geometry and does not create train.txt, native arrays, captions or training/cache rows. It retains the original archives and both prior root and marker qualification reports.

The diagnostic reads only the exact B9 BVH, corresponding walking C3D and calibration C3D. It selects the 41 exact male2: full label names in their original order. The other 41 calibration slots are never used as marker coordinates. Motion uses BVH frames 0–127 at nominal 30 Hz and C3D frames 0,4,…,508 from the original 120 Hz acquisition, with the existing zero lag and proper axis transform. Any constant heading offset is estimated only on frames 0–63. Frames 64–127 supply an untouched within-take comparison. It includes reflected yaw and foot swap controls; their available projected frame counts can differ.

The actual native BVH ZXY FK and independent quaternion route agree to 8.88e-16. The Wooden 22-name and parent graph matches, the derived alignment is proper handed, and the in-memory rotation-6D roundtrip error is 3.34e-8. Maximum rest-branch direction residual is 40.090 degrees. After the first-half offset, the target's held-out marker RMS angles are 0.904 degrees lateral pelvis, 3.471 degrees forward pelvis, 17.092 degrees left foot and 9.792 degrees right foot. Direct BVH pelvis-forward projection from the mapped hip and ToSpine vectors had zero reliable horizontal observations. These observations do not certify every local anatomical axis or rest-twist direction. The previous independent positional gate remains 25.599 mm <40 mm. Angular measurements do not share that millimetre threshold.

## Reproduction

From the existing checkout, use the exact private publisher-material directories and a new private result path:

```sh
python -B code/bw1000/training-hymotion-accad-male2-b9-native-source-v1/audit_b9.py \
  --bvh local-only/HY-Motion-ACCAD-public-BVH-20261124-first \
  --c3d local-only/hymotion-accad-male2-walking-and-calibration-20261128-v1 \
  --wooden local-only/HY-Motion-ACCAD-public-BVH-20261124-first/wooden-publisher-76957e3 \
  --output /absolute/local-only/new-existing-private-parent/result.json
```

The first actual private receipt is local-only/hymotion-accad-male2-b9-geometry-heading-native-source-v1/result.json, SHA-256 461810d0996d231f2e1ee82dfd7cde67d0e41bc0dbb8b66cf10e400248de9e7f. It remains unchanged.

The smallest train-only follow-up already on disk is Female1 B10, a walking left-turn take in the frozen training split. Female1_bvh.zip contributes Female1_B10_WalkTurnLeft45.bvh (135,139 bytes, b42b1f60a27ab93b2e333f35f91fedad0fa78b0415efeb85afee764715b833b4). Female1Walking_c3d.zip contributes B10 - walk turn left (45).c3d (319,792 bytes, d31901d87a1b37c7cd71f483304af60ae52cac03e115617b2e3af4e7dff0a6dd). Its old independently held temporal root result was 29.865 mm. It still needs an independently frozen marker/rest-axis and source preparation admission on that identity. This run did not fit Female1 B10 or prepare replacement arrays. The existing native prepare_hy_motion_training_cache.py --check-source-only is downstream of such qualification.
