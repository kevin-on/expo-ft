# WS cube position recorder

This optional tool records cube positions on WS independently of online FT/eval.
It does not control robots, start episodes, alter replay, or contact ILIAD/Delta.
The existing WS robot client owns the cameras. An opt-in Unix socket copies one
raw, rectified **side** frame from its already-running camera buffer. Capture
waits for that camera's SDK IMAGE timestamp to exceed the WS request time. Capture never calls `get_observation`, changes the rollout freshness threshold,
starts a camera producer, or performs another SDK grab. With the option enabled,
client environment setup primes the existing configured producer once, so it
is available even before the first manual rollout; it is the same producer the
rollout subsequently uses. Estimation and saving run in a
separate web-server process. PNG encoding runs in the client's auxiliary thread.
There is small CPU/copy overhead only on Capture; no continuous preview/export.

## Execution and persistence

Use [Experiment operations](operations.md) for the robot-client socket option,
web-server command, Mac port forward, per-run save root and online/eval switching.
The recorder needs the existing client camera buffer; it never opens hardware as
a fallback. A socket option missing at client startup requires a later authorized
client restart. Client disconnect/reset can invalidate an in-flight capture.

Collection also supports this web UI, with a separate socket and port 8766 (see
the operating guide). Its camera buffer stays disabled: a pending request copies
one raw side frame from an existing synchronous collection read started after
the request. PNG encoding is in the socket thread; detection and saving stay in
the separate web process. Capture is allowed only after reset and before initial
SpaceMouse movement. The Cube source `collection_attempt_id` is also saved as
`cube_collection_attempt_id` in the trajectory HDF5 attributes and is included in
JSON/CSV exports. This supplies a stable join key, not an automatic success label
or a change to the UI's per-robot trajectory numbering. Discarded attempts retain
their independent Cube history but have no successful trajectory file.

Capture saves its raw image and record immediately. Detection failure saves the
image with an error; camera/transport errors do not invent a position. Recapture
supersedes a pending capture while retaining its history. Capture/results do not
control rollout and are not automatically assigned to inference episode numbers.

The UI reuses the Cube sampler layout: records, success rates, robot-at-top maps,
and Overlap. **Capture all / Space** and each robot's **Capture** replace random
sampling. **A/S** mark robot0 Success/Fail; **K/L** mark robot1. Outcomes do not
advance to another position. **Frame** shows the saved side image with plate,
segmentation and cube-fit overlays. These controls never start/reset an episode.

Every Capture saves immediately; outcome edits and deletions also persist before
the UI reports Saved. The experiment label saves after typing stops. Export JSON/
CSV downloads the current active records; it is not needed to preserve captures.
Records remain independent of eval logs: no episode numbers, success flags or
files in ILIAD are automatically updated. The trajectory numbers displayed in the
UI are per-robot order among active captures, not inference episode IDs.

Delete/Clear mark records deleted in `records.jsonl`; images remain on disk.
Undo delete restores the last deleted record while the page stays open. Recapture
uses `supersedes` so a replacement counts once. Neither superseded nor deleted
records appears in stats or exports. Use a fresh save root for a new experiment.

```
<save-root>/
  session.json                 # experiment label
  calibration.json             # exact configuration used for these records
  records.jsonl                # independent capture IDs, not episode IDs
  images/<capture-id>.png
  .recorder.lock               # prevents two writers for the same directory
```

Changing calibration requires a new save root. No copies are automatically sent
to ILIAD. The server listens only on loopback, accepts only same-origin JSON
mutation requests, and can only expose its own capture images.

## Calibration and limitations

`configs/cube_tracker/robot-{0,1}.json` contain **prototype**, not verified,
calibrations copied from the saved-frame experiment. They assume a 200 mm plate
and a 30 mm cube. Intrinsics are archived rectified ZED parameters; current SDK
self-calibration may differ. A/B/C/D plate corners were manually marked as far,
right, near, left corners of the floor in an original 1080p image. Check actual
physical dimensions and recalibrate after moving a camera or plate. The tool
checks camera serial/eye and resolution, but cannot reliably detect a moved plate.
Do not mark `accuracy_validated: true` until position accuracy is measured.

Stored coordinates remain centered plate-local X/Y in each camera's A/B/C/D
reference, not robot-base XYZ. `robot_edge` identifies the robot-facing edge:
AB for robot0 and DA for robot1 in the prototype images. The diagram rotates
that edge to the top and draws a robot marker there. The diagram and JSON/CSV export retain the original Cube sampler convention:
X goes away from the robot (down the diagram), Y goes right, and angle is measured
from +X toward +Y, modulo 90 degrees. Exports identify this as
`plate-centered-x-away-y-right` and retain the flat sampler fields plus
`capture_id`, `coordinate_frame`, and `image_path`. This is not physical robot-base
XYZ. Raw `result` coordinates in `records.jsonl` and the original-image overlay
stay in the calibration's original reference. This is a rotation, not image mirroring.
Update `robot_edge` together with the corners when recalibrating. Cube orientation
is modulo 90 degrees. Orange segmentation and a fixed-size 3D cuboid silhouette
fit require a visible, upright cube. Occlusion, similar-colored objects, lighting,
plate calibration or size errors can bias the estimate. IoU and contour error
measure image fit, not millimeter accuracy. The UI marks low-quality fits for
review; all prototype positions remain labelled approximate.

## Device-free demo and checks

The normal client environment already supplies OpenCV and SciPy via DROID. No new
packages or GPU runtime are needed. An offline demo explicitly supplies a saved
raw frame for every selected robot and never connects to the robot-client socket:

```bash
client/.venv/bin/python -m client.cube_tracker.server \
  --save-root /scr/kevinon/tmp/cube-demo --robots 0 \
  --offline-frame 0=/absolute/path/to/side-first-frame.png
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 client/.venv/bin/python -m unittest \
  client.tests.test_cube_tracker client.tests.test_camera_buffer
```

Buffer support lives in the separately managed nested DROID checkout:
`camera_utils/wrappers/{latest_frame,multi_camera_wrapper}.py`. Deploy those changes
alongside the EXPO client changes. Parent Git status does not show nested changes.
