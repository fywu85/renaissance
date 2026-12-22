# In-hand cube solving with the Shadow E3M5

This CPU example solves one seeded TNoodle 3×3×3 scramble in MuJoCo. A classical
planner chooses 19 moves. A feedback controller realizes them as **39 little-finger
quarter turns** with 18 changes of working face. A second simulation checks the
issued motor commands from a fresh release.

**Scope of the result.** The grasp library and its selection rules were calibrated
on this scramble and release. The experiment demonstrates a continuous physical
solve in simulation. It gives no estimate of success on unseen scrambles, hardware
performance or real-time control. The controller receives exact puzzle angles and
facelets. It estimates the cube's translation from hand sensing.

We kept the board and plan fixed and changed the seed passed to `release`
to each integer from 1 through 6. The calibrated controller stopped before
the first hold in all six trials.

## Reproduce the result

Run from this directory on Linux x86-64. We used CPython 3.12.12, the CPU wheels
in [requirements.txt](requirements.txt) and a C compiler for the Kociemba extension.
The simulator runs headless. No external checkpoints, graphics driver, Java
runtime or additional data are needed after installation.

```bash
uv venv --python 3.12.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m shadow solve out/tnoodle
python -m shadow verify out/tnoodle
```

The tests include a live first turn, replay and rejection of a perturbed command.
Use a new output directory for each solve. For a shorter run, append
`--strokes 2` to **both** commands. A partial run reports `solved: false`.
Allow tens of minutes for the full experiment. A 20 ms command interval is
simulated time. Physics forecasting can take seconds between commands.

The solve writes `solve.json` and `motors.npz`. Verification rebuilds the scene,
resamples the release with the same seed and applies the recorded commands
without constructing the policy. It removes any previous `verify.json` before
rechecking and writes a new one only on success. Both reports include
the move sequence, per-turn measurements, final facelets and wall time.

| Reference check | Expected |
| --- | ---: |
| Stable release attempt | 1 |
| Completed holds | 39 |
| Commands at 50 Hz | 19,852 |
| Simulated time after settling | 397.04 s |
| Native steps at 500 Hz | 198,520 |
| Steps under opposed support during strokes | 39,560 |
| Matching integration checkpoints | 476 |
| Additional solved hold | 501 samples over 1 s |

On an AMD EPYC 7763, a clean installation generated and graded the commands
in 913.5 s. A separate replay took 324.1 s. The weakest supporting side
carried at least 1.216 N during strokes. In the final hold the maximum
layer error was 2.73°.

The reference `commands_sha256` is
`a540b0de6dd1b0e8f1cdf070dfcdcfe851786e7a45918407e2eab2dad96c6b21`.
This hashes the row-major little-endian float32 command matrix. The archive
also contains the zero-based reach indices and SHA-256 digests of integration
states at release, every 50 commands, on reach and on completed holds. Digests
are used only for comparison. The replay never restores a saved state.
Different math libraries, processors or simulation versions can change contact
trajectories. Check the first mismatch before comparing scores across machines.

## Method

1. [Release](shadow/release.py) constructs the puzzle from the inverse of the
   primary two-phase solution. This fixes otherwise ambiguous center angles.
   It samples a placement with seed 20261122, lets gravity act for 2 s and checks
   a further 240 ms in a copy. After release the hand acts exclusively through
   20 position servos. The free cube has six center hinges with sinusoidal
   detents, 20 ball joints and 325 internal contact pairs.
2. [Planning](shadow/planning.py) evaluates Kociemba solutions in rotated
   notation frames for the puzzle and its inverse. It prices a change of face
   at three strokes and verifies the selected route by sticker permutation.
   Each prime move takes one stroke, a half turn takes two and a clockwise
   quarter turn takes three.
3. [Sensing](shadow/sensors.py) supplies 24 hand joint positions and velocities,
   20 actuator forces, pad contacts, local forces and centroids. The angular
   oracle supplies the board, alignment, core quaternion and cubelet angles,
   including consecutive angular samples. [Registration](shadow/observer.py)
   uses the wrist reaction to locate a load on the palm and refines contact
   hypotheses in private simulations. In a pinch it can refit using the thumb
   and ring pads.
4. [Control](shadow/control.py) selects short motions using the estimated
   center, face bearing and grip. It forecasts support and clearance, issues
   queued targets, and checks the measured state between motions. It keeps
   opposed support through strokes and can open the pinch while rolling the
   puzzle on the hand. [The library](shadow/motions.npz) contains 160 calibrated
   arrays of absolute joint targets in radians, one column per MJCF actuator
   and one row per 20 ms. [Selection rules](shadow/motions.py) use millimeters
   and degrees. The full motor sequence is generated at run time.

[The audit](shadow/audit.py) uses native contacts and poses on the evaluation
hand. During transfers the hand must support the puzzle and every piece must
stay within 8° of its seated orientation. During a turn, the core may move up
to 8 mm and rotate up to 8°, with at most 8° of inactive-piece rotation relative
to the core. Opposing sides must load stationary pieces. Each turn ends
with a full second of fixed commands on the expected board within 4°.
After the last turn the audit tests an extra second of fixed commands.

**Pinky contact.** We count new forward hinge travel only once, even if a
layer reverses and then recovers. Contact requires more than 0.05 N total
normal load on the little-finger pad from the cube, with its strongest
contact on the moving layer. The reports give two measurements per stroke.

* `pinky_arc_deg` is the calibrated acceptance measure. It requires contact
  in the current or immediately preceding 2 ms step and must reach 30°.
  The reference run ranges from 30.70° to 48.46°.
* `pinky_same_step_deg` counts only steps in which MuJoCo applied the
  qualifying contact force. It ranges from 24.92° to 41.35°. **36 of 39**
  strokes reach 30° by this stricter measure. Strokes 12, 13 and 16 reach
  28.32°, 24.92° and 29.21°, respectively.

Neither measurement establishes how much of the turn the finger caused.
Inertia, detents and the other contacts also affect the hinge.

**Contact compliance.** MuJoCo's soft contacts permit overlap.
`max_hand_cube_overlap_mm` reports the magnitude of the most negative
hand–cube contact distance, including unloaded contacts, separately for
strokes and transfers. The reference replay reached 0.92 mm during
strokes and 4.60 mm during transfers. These diagnostics describe collision
geometry and do not serve as acceptance thresholds.

## Scramble and assets

The [starting board](shadow/release.py) is the first event 333 draw from
[TNoodle-WCA-1.2.3](https://github.com/thewca/tnoodle/releases/download/v1.2.3/TNoodle-WCA-1.2.3.jar)
using Java seed 20261122. To check it separately with JDK 17, put the release
JAR in the current directory and run

```bash
echo 'e9ff6a164effee8a7ecdcc5c18111d4aa09d1de471b71de224889a1282d98cd5  TNoodle-WCA-1.2.3.jar' | sha256sum -c -
jshell --class-path TNoodle-WCA-1.2.3.jar -s - <<'JAVA'
import org.worldcubeassociation.tnoodle.puzzle.ThreeByThreeCubePuzzle;
System.out.println(new ThreeByThreeCubePuzzle().generateWcaScramble(new java.util.Random(20261122)));
JAVA
```

```text
F L' F' D2 B' D L F' D2 B2 R F2 U2 R U2 R U2 R2 F'
```

The [Shadow hand files](shadow/assets/shadow_hand/README.md) include their
upstream revision and Apache 2.0 license. The cube uses a 19 mm chamfered
[mesh](shadow/assets/cubelet.obj), 0.12 mm clearance and 68.5 g total mass.
The articulated layout follows [mujoco_cube](https://github.com/kevinzakka/mujoco_cube).

## Codex usage during development

The main cube thread and a parallel Shadow Hand thread recorded 14,283,603,629
tokens across 94,065 responses. That work includes both hands, unsuccessful
experiments and rendering. The workspace total below also includes 123 responses
for terminal recovery (7,838,579 tokens). We counted the migrated main thread once.
Reproducing the solve uses no model API.

| Model | Responses | Input | Cache reads | Cache writes | Output | Reasoning | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-6.2-astra` | 51,563 | 7,923,413,489 | 7,848,581,094 | 9,500,111 | 30,614,901 | 11,036,418 | 7,954,028,390 |
| `gpt-6.3-astra` | 42,625 | 6,324,974,827 | 6,278,550,036 | 160,615 | 12,438,991 | 2,929,209 | 6,337,413,818 |
| Total | 94,188 | 14,248,388,316 | 14,127,131,130 | 9,660,726 | 43,053,892 | 13,965,627 | 14,291,442,208 |

Input includes cache reads and writes. Output includes reasoning.
See [development costs](../USAGE.md) for the shared cutoff, counting method
and API-equivalent prices.
