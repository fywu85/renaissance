# Reproducing the 2019 cube opening with a Shadow E3M5

This example reproduces our **215.40-second simulated solve** from the estimated
opening of [OpenAI’s 2019 uncut demonstration](https://openai.com/index/solving-rubiks-cube/?video=776384926).
The controller uses feedback to select and check calibrated motions on a
MuJoCo hand. A second simulation checks the generated motor commands from
a fresh initialization.

We inferred the board from visible stickers and fitted a simulated hand and
cube to the opening frames. The stored coordinates specify the simulation
precisely. The video cannot establish the physical pose to that precision.
Our planner, controller and motion library reproduce the trajectory behind
our comparison video, including the original assisted cube’s sinusoidal
detents. The [standalone renderer](#render-the-full-solve) uses the simulated poses.
No OpenAI footage or policy weights are bundled.

**Only the exact reference trajectory has succeeded.** The grasp and transfer
rules were calibrated on this one opening. The controller receives exact
facelets and angles and estimates translation from the hand.
It measures between motions, forecasts the next motion and can stop if
the checks fail. It issues queued commands between measurements. We have
no evidence of successful recovery from a perturbed opening, generalization
to other starts or hardware performance.

In 20 separate trials we changed the initial cube position, yaw or one hand
joint. None reached the first turn. The controller stopped 17 trials and
the physical audit stopped three. In the cube-only trials, commands issued
before the stop matched the reference exactly.

Even changing the initial y coordinate by **one floating-point step** stopped
the controller at command 182. To repeat this check, change only the second
coordinate of [`POSE`](shadow/release.py) from `0.112442371325` to
`0.11244237132500001` metres before settling. Run the solve command below
with `--strokes 1` and a new output directory. Restore the original coordinate
for the reference run. In separate trials, adding just 10 µm to x triggered
the transfer audit at physics step 2,213, adding 0.3 mm to x stopped the
controller at command 85, and subtracting 0.5 mm from y triggered the audit
at physics step 1,478. The controller did not correct these deviations.

## Run

From this directory on Linux x86-64, use CPython 3.12.12 and a C compiler for
Kociemba. The pinned packages run headless on CPU. The repository includes
the hand, puzzle geometry and all calibrated servo targets.

```bash
uv venv --python 3.12.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m shadow solve out/opening
python -m shadow verify out/opening
```

Use a new directory for each solve. For a shorter run append `--strokes 3` to
both commands. The tests exercise this first triple turn, its replay and rejection
of a perturbed command. A prefix reports `solved: false`. On an AMD EPYC 7763
with glibc 2.35 the tests, solve and replay together took about 14 minutes.
Physics forecasting can take seconds between commands. The 20 ms control
interval measures simulated time.

The first command after the tests writes `solve.json` and `motors.npz`. The
second rebuilds the hand and puzzle, replays the commands without constructing
the controller, and checks each recorded integration state by digest. After
validating the stroke count, it removes any previous `verify.json` and writes
a new one only after all checks pass. The replay never loads recorded poses.

### Start from the recorded motor commands

The command file is optional. From this directory, after installing the
dependencies, you can skip command generation and replay the
[released recording](../checkpoints/README.md) in a fresh simulation.

```bash
python ../checkpoints.py rubikcube out/replay --gh
python -m shadow verify out/replay
```

Use `out/replay` in place of `out/opening` below. Both routes check the
same command and integration digests.

## Render the full solve

[Download the complete MP4](https://github.com/fywu85/renaissance/releases/tag/shadow-solve-v1)
to watch without installing anything. The 75 MB release uses procedural
materials, the CPU renderer and `--samples 12`. It plays at simulation speed
and includes a chapter for the opening grip and each of the 24 strokes.

The optional film renderer makes a **standalone** H.264 MP4 from the
commands in `out/opening/motors.npz`. It needs a C++17 compiler with
OpenMP, for example g++ on Linux. The Python dependencies supply Embree 3
and FFmpeg. A display, GPU, external assets and the 2019 footage are all
optional.

In the environment used for the solve, run

```bash
uv pip install -r shadow/film/requirements.txt
python -m shadow.film out/opening --threads 16
```

The command repeats the physical audit and checks the exact demo digest
before rendering. It samples the freshly simulated body frames at 25 fps.
The first frame shows the settled opening. The last shows the end of the
one-second solved hold at 215.40 s. The encoder writes 5,386 frames at
1920 × 1080 with chapters for all 24 strokes and checks the decoded
frame count before saving `out/opening/solve.mp4`. Use a new directory
or move the MP4 before rendering again.

Full-resolution ray tracing can take hours. Add `--width 640 --samples 2`
for a faster video of the entire solve. The default is 16 lens samples
per pixel. Both settings show the same trajectory at the same speed.

For optional NVIDIA acceleration on Linux x86-64 with CUDA 12, we tested
the [Warp CUDA 12 wheel](https://github.com/NVIDIA/warp/releases/tag/v1.19.0).

```bash
uv pip install 'https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl'
python -m shadow.film out/opening --device cuda:0
```

The camera, moving cable harnesses, fingertips, motor enclosure and lab
fixtures are visual reconstructions. They never enter the simulation.
The default draws them with procedural materials. The original film also
used measured surface colours. To reproduce that treatment, pass
`--textures /path/to/uncut.mp4 --samples 24` with your own copy of the
1920 × 1080 uncut source. The program checks the clip digest before
sampling colours on the hand and fixed housing. It never inserts source
frames into the output. The cube geometry and colours always come from
the simulation. Rendering hardware, sampling and video codecs can affect
pixel values. The exact digest checks apply to the physics.

## Reference result

For a complete reproduction, check **both** `solved` and `matches_demo` in
`verify.json`. The former requires a physically audited solution. The latter
compares the trajectory to the original recording independently of the local
solve. Different processors, math libraries or simulator builds can change
contacts enough to stop the run. Treat a failure or a digest mismatch
as a failed reproduction.

| Check | Original comparison |
| --- | ---: |
| Planner moves / pinky quarter turns | 12 / 24 |
| Commands at 50 Hz | 10,770 |
| Simulated time after settling | 215.40 s |
| Physics steps at 500 Hz | 107,700 |
| Steps with opposed support during strokes | 24,380 |
| Matching integration checkpoints | 258 |
| Additional solved hold | 501 samples over 1 s |

The command digest is
`fe63b548e2253969356e4f9abd4bf21e070bf49eca3287cea480a8f722adc5b1`.
It covers the row-major little-endian float32 action matrix. The full
[recording digest](shadow/__main__.py) also includes zero-based reach indices
as little-endian int64 and the raw SHA-256 digests of integration states
(little-endian float64, including warm starts). States are checked at release,
every 50 commands, after the first command of each reach and on completed holds.

## Opening and plan

[The reconstruction test](tests/test_opening.py) records sticker readings and
timestamps from the uncut clip. It enumerates legal corner and edge assignments
and checks the visible patterns after the first two single-layer turns.
Under those observations only one opening remains. In white-up, green-front
URFDLB order, the board and the plan chosen by our solver are

```text
RFUDULRLFDUFRRULDDBBLRFDBRFRBUBDLUFLDBDULFBUURDFRBFBLL
L D B L R' F' U2 R2 D' L2 R2 U'
```

[Initialization](shadow/release.py) supplies the estimated 24 hand angles,
cube center and quaternion. The inverse of the primary Kociemba solution fixes
the hidden center hinge angles. Gravity compensation sets the initial servo
targets, then the system settles for two seconds. After initialization the
controller can act only through the 20 servos.

[Planning](shadow/planning.py) compares two-phase solutions in rotated notation
frames for the puzzle and its inverse. A prime move costs one pinky stroke,
a half turn two and a clockwise quarter turn three. Changing the working face
costs another three strokes in the ranking. The planner can reorder commuting
opposite faces to favor forward wrist pivots. It checks the resulting sequence
by sticker permutation. The rest of the video does not supply
the move plan or timing.

## Feedback and physics

* [Sensing](shadow/sensors.py) supplies hand joint angles and velocities,
  actuator forces, pad contacts, local forces and contact centroids. The
  controller also knows its last command. The oracle supplies board state,
  alignment, core quaternion and cubelet angles. [Registration](shadow/observer.py)
  fits translation from wrist reaction and simulated hand contacts. It can
  refine a loaded grip using the thumb and ring pads.
* [Control](shadow/control.py) chooses short servo motions from the estimated
  pose and measured grip. [Turnovers](shadow/turnover.py) expose a covered face.
  [Transfer forecasts](shadow/transfers.py) test shorter paths at the estimated
  placement and four offsets. These local checks give no tolerance guarantee
  for the initial pose. [Linked turns](shadow/linked.py) can start a repeat
  immediately after a verified hold or shift the loaded grip for 200 ms.
  [The library](shadow/motions.npz) contains 341 named arrays of servo targets
  in radians, one column per actuator and one row per 20 ms. Several grips
  share targets. The controller generates the full motor sequence at run time.
* [The scene](shadow/scene.py) uses a free core, six hinges, 20 ball joints and
  325 internal contact pairs. The original detent torque is
  `−0.002 sin(4θ)` N·m on each center hinge. Internal sliding friction is 0.012.
  Inertia, detents and other contacts contribute to layer travel.

## Physical checks

[The audit](shadow/audit.py) uses native contacts and poses on the evaluation
hand. Transfers require an active hand contact, no active floor contact and
at most 8° of rotation from each piece’s seated orientation. Contact can be
light. Sampling [the total hand normal load](shadow/scene.py) at each 2 ms
step of the reference replay gave a minimum of 0.023 N during transfers.

During a turn the core may move up to 8 mm and rotate up to 8°. Inactive
pieces must stay within 8° of their seated orientation relative to the core.
Opposing sides must load stationary pieces. The smallest weaker-side load
during strokes was 1.0697 N. Each turn ends with a full second of fixed commands
on the expected board within 4°. In the extra second after the solve the
largest layer error was 2.714°.

**Pinky travel.** We count new forward hinge travel only once, even if the
layer reverses. Contact requires more than 0.05 N total normal load on the
little-finger pad from the cube, with its strongest contact on the moving layer.

* `pinky_arc_deg` credits travel with contact in the current or immediately
  preceding 2 ms step. The acceptance threshold is 30°. Results range from
  30.67° to 38.91°.
* `pinky_same_step_deg` credits only steps with qualifying contact in that
  same step. Results range from 26.26° to 36.93°. **13 of 24** strokes
  reach 30° under this stricter measure.

Neither measure establishes how much motion the pinky caused. MuJoCo’s soft
contacts also permit overlap. `max_hand_cube_overlap_mm` reports the magnitude
of the most negative hand–cube contact distance, including unloaded contacts.
The maximum reached 0.98 mm in strokes and 2.89 mm in transfers. These are
diagnostics, outside the acceptance criteria.

## Assets

The [Shadow hand files](shadow/assets/shadow_hand/README.md) include their
upstream revision and Apache 2.0 license. The cube uses a 19 mm chamfered
[mesh](shadow/assets/cubelet.obj), 0.12 mm clearance and 68.5 g total mass.
The articulated layout follows [mujoco_cube](https://github.com/kevinzakka/mujoco_cube).
