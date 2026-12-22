"""Check the training schedule, its public numeric inputs and interrupted runs."""

import hashlib
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import train
from training import sampling
from training.store import sha


class TestSchedule(TestCase):
    def test_schedule(self):
        path = Path(sampling.__file__).with_suffix(".npz")
        self.assertEqual(sha(path), sampling.SCHEDULE)
        with np.load(path, allow_pickle=False) as f:
            self.assertEqual(
                set(f),
                {
                    "prefix",
                    "opponent",
                    "exclude",
                    "transfer",
                    "color_prefix",
                    "color_tail",
                    "profiles",
                    "fusion",
                    "ranks",
                    "arbiter",
                    "extension",
                    "dev_duplicates",
                    "full_duplicates",
                },
            )
            for k, n, limit in (
                ("prefix", 180000, 1231167),
                ("color_prefix", 360000, 1231167),
                ("color_tail", 50000, 50000),
                ("opponent", 3000, 1231167),
                ("exclude", 443, 50000),
                ("profiles", 5000, 50000),
                ("fusion", 8000, 50000),
                ("ranks", 5000, 50000),
                ("arbiter", 9393, 50000),
                ("transfer", 3607, 50000),
                ("extension", 90000, 1281167),
                ("dev_duplicates", 144, 50000),
                ("full_duplicates", 139, 50000),
            ):
                a = f[k]
                self.assertIn(a.dtype.kind, "iu")
                self.assertEqual(a.shape, (n,))
                self.assertEqual(len(np.unique(a)), n)
                self.assertGreaterEqual(a.min(), 0)
                self.assertLess(a.max(), limit)
            groups = ("profiles", "fusion", "ranks", "arbiter", "transfer", "exclude")
            stack = np.concatenate([f[k] for k in groups])
            self.assertEqual(len(np.unique(stack)), len(stack))
        steps = train.stages()
        self.assertEqual(steps["gallery"][0], "dev")
        self.assertEqual(steps["refit-patches"][0], "full")
        self.assertEqual(list(steps)[-1], "freeze")

    def test_order_checks_indices_in_sequence(self):
        digest = hashlib.sha256(np.arange(8, dtype="<i4").tobytes()).hexdigest()
        with patch.dict(train.ORDERS, test=digest):
            groups = np.split(np.arange(8, dtype=">i8"), 2)
            train.check_order("test", groups)
            with self.assertRaises(ValueError):
                train.check_order("test", groups[::-1])

    def test_interrupt_and_resume(self):
        calls = []

        def train_head(run, plan):
            calls.append(plan)

        def interrupted(run, plan):
            raise InterruptedError()

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            dest = Path(tmp) / "local"
            run = SimpleNamespace(root=dest, phase=calls.append, device="cpu")
            spec = {"code": train.source_digest()}
            schedule = {"first": ("dev", train_head), "second": ("full", interrupted)}
            with patch.object(train, "stages", return_value=schedule):
                with train.progress(dest, False, spec) as state:
                    with self.assertRaises(InterruptedError):
                        train.execute(run, "fit", state, "second")
                with (
                    self.assertRaises(ValueError),
                    train.progress(dest, True, {"code": "changed"}),
                ):
                    self.fail("Mixed settings")
                with train.progress(dest, True, spec) as state:
                    self.assertEqual(set(state["completed"]), {"first"})
                    schedule["second"] = ("full", train_head)
                    train.execute(run, "retry", state, "second")
            self.assertEqual(calls, ["dev", "fit", "full", "full", "retry"])
