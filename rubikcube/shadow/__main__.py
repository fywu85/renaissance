"""Generate commands with feedback, or audit them on a fresh simulation."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from .audit import TurnAudit, terminal_hold
from .cube import SOLVED_STR, extract_cube_state
from .physics import ForwardModel, snapshot
from .planning import (
    apply_logical_moves,
    pinky_quarters,
    pinky_two_phase_plan,
    prefer_forward_pivots,
)
from .release import BOARD, release
from .scene import build_scene
from .sensors import SEATED_ANGLE, OracleAngleSensor, observe

MAX_COMMANDS = 30000
# Computed from the original demo recording, independently of the port.
DEMO_SHA256 = "bc6fcde5abcf2bf42b608b75041af65eb7941747e47099c745b1c7601d0f5048"


def validate_actions(actions, starts, strokes):
    if (
        actions.ndim != 2
        or actions.shape[1] != 20
        or actions.dtype != np.float32
        or not 0 < len(actions) <= MAX_COMMANDS
        or not np.isfinite(actions).all()
        or np.abs(actions).max() > 1.0
    ):
        raise ValueError("expected finite normalized float32 commands with 20 columns")
    if (
        strokes < 1
        or starts.shape != (strokes,)
        or starts.dtype != np.int64
        or starts[0] < 0
        or starts[-1] >= len(actions)
        or np.any(starts[1:] <= starts[:-1])
    ):
        raise ValueError("expected one ordered reach index per requested stroke")


def run(output: Path, *, verify: bool, strokes: int | None, capture=None):
    started = perf_counter()
    mode = "verify" if verify else "solve"
    report_path = output / f"{mode}.json"
    plan = prefer_forward_pivots(pinky_two_phase_plan(BOARD))
    moves = pinky_quarters(plan)
    if apply_logical_moves(BOARD, moves) != SOLVED_STR:
        raise RuntimeError("invalid puzzle plan")
    count = len(moves) if strokes is None else strokes
    if not 1 <= count <= len(moves):
        raise ValueError(f"expected between 1 and {len(moves)} strokes")
    print(f"Plan ({len(moves)} strokes): {' '.join(plan)}", flush=True)
    archive = output / "motors.npz"
    if verify:
        # A failed or interrupted recheck must not leave an old success report.
        report_path.unlink(missing_ok=True)
        with np.load(archive, allow_pickle=False) as record:
            actions, starts = record["actions"], record["starts"]
            expected = record["checkpoints"]
        validate_actions(actions, starts, count)
        if expected.ndim != 1 or expected.dtype != np.dtype("U64"):
            raise ValueError("expected a vector of SHA-256 checkpoint strings")
        events = dict(zip(starts, moves[:count], strict=True))
        budget = len(actions)
    else:
        from .linked import LinkedOpeningPolicy

        output.mkdir(parents=True, exist_ok=False)
        actions, starts = [], []
        budget = MAX_COMMANDS

    model = ForwardModel(build_scene())
    scene = model.scene
    data = release(model)
    audit = TurnAudit(scene, data, BOARD, moves)
    if not verify:
        policy = LinkedOpeningPolicy(scene, model.physics, moves)
        sensor = OracleAngleSensor(scene)
        action = model.action(data.ctrl[scene.actuators])
    state = extract_cube_state(scene, data, BOARD, SEATED_ANGLE)
    checkpoints = []

    def checkpoint(tick):
        # Hash complete integration states, including warm starts. Never restore
        # a recorded pose to correct a diverging replay.
        digest = sha256(snapshot(model, data).astype("<f8", copy=False)).hexdigest()
        if verify and (len(checkpoints) >= len(expected) or expected[len(checkpoints)] != digest):
            raise RuntimeError(f"state mismatch after {tick} commands")
        checkpoints.append(digest)

    def native(world):
        if not verify:
            sensor.sample(world)
        audit.sample(world, fixed)

    checkpoint(0)
    if capture is not None:
        capture(0, data)
    for tick in range(budget):
        if verify:
            action, reach = actions[tick], events.get(tick)
        else:
            reading = sensor.reading(data, state.facelet_str, state.is_aligned and not state.is_mid_turn)
            obs = observe(scene, data)
            obs["prev_action"] = action
            action = policy.act(obs, reading)
            if policy.failure:
                raise RuntimeError(f"command {tick} in {policy.phase}: {policy.failure}")
            reach = policy.reach
            actions.append(action)
            if reach:
                starts.append(tick)
        if reach:
            audit.reach(data, tick, reach)
        previous = data.ctrl.copy()
        data.ctrl[scene.actuators] = model.targets(action)
        fixed = bool(np.allclose(data.ctrl, previous, atol=1.0e-7, rtol=0.0))
        model.integrate(data, contact_sample=native)
        state = extract_cube_state(scene, data, state.facelet_str, SEATED_ANGLE)
        end = tick + 1
        held = audit.finish(data, end, state)
        if capture is not None:
            capture(end, data)
        if held or reach or end % 50 == 0:
            checkpoint(end)
        if held:
            print(
                f"{len(audit.turns)}/{count}  {audit.move}  command {end}  {perf_counter() - started:.1f} s",
                flush=True,
            )
            if len(audit.turns) == count:
                break
    else:
        raise RuntimeError("ran out of commands before the required hold")
    if verify and (end != budget or len(checkpoints) != len(expected)):
        raise RuntimeError("unexpected trailing commands or checkpoints")

    actions = np.asarray(actions)
    starts = np.asarray(starts, dtype=np.int64)
    validate_actions(actions, starts, count)
    full = count == len(moves)
    if not state.confirms(apply_logical_moves(BOARD, moves[:count])):
        raise RuntimeError("wrong final facelets")
    # Bind each reach and every sampled physical state to the motor sequence.
    digest = sha256(actions.astype("<f4", copy=False))
    commands_sha256 = digest.hexdigest()
    digest.update(starts.astype("<i8", copy=False))
    digest.update(bytes.fromhex("".join(checkpoints)))
    report = {
        "mode": mode,
        "mujoco": mujoco.__version__,
        "initial_facelets": BOARD,
        "plan": " ".join(plan),
        "solved": full,
        "facelets": state.facelet_str,
        "commands": end,
        "simulated_s": end * model.physics.control_dt,
        "checkpoints": len(checkpoints),
        "native_samples": audit.samples,
        "opposed_samples": audit.active_samples,
        "max_hand_cube_overlap_mm": audit.max_overlap_mm,
        "commands_sha256": commands_sha256,
        "turns": audit.turns,
    }
    if full:
        report["terminal_hold"] = terminal_hold(model, data, moves[-1])
        report["recording_sha256"] = digest.hexdigest()
        report["matches_demo"] = digest.hexdigest() == DEMO_SHA256
        print("Exact demo match" if report["matches_demo"] else "Trajectory differs from the demo")
    report["wall_s"] = perf_counter() - started
    if not verify:
        np.savez_compressed(archive, actions=actions, starts=starts, checkpoints=checkpoints)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    result = "Solved" if full else "Prefix complete"
    print(
        f"{result} with {end} commands, {len(checkpoints)} checkpoints and {audit.samples} native samples."
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("solve", "verify"))
    parser.add_argument(
        "output", type=Path, help="new directory for solve, existing recording for verify"
    )
    parser.add_argument("--strokes", type=int, help="check just the first N strokes in both commands")
    args = parser.parse_args()
    run(args.output, verify=args.mode == "verify", strokes=args.strokes)


if __name__ == "__main__":
    main()
