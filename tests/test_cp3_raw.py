"""CP3 recording checks using the checked-in CP2 trace and a CPU camera stub."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from telepix import cp3_raw as raw
from telepix.task import make_model


class Camera:
    """Distinct frame, camera, orientation and colour codes without OpenGL."""

    def update_scene(self, data, camera):
        self.ms = round(data.time * 1000)
        self.camera = camera

    def render(self):
        frame = np.empty(raw.SHAPE, dtype=np.uint8)
        frame[:, :, 0] = np.arange(raw.SHAPE[1]) % 256
        frame[:, :, 1] = self.ms % 256
        frame[:, :, 2] = {"external": 80, "wrist": 160}[self.camera]
        return frame


class RawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        path = Path(__file__).resolve().parents[1] / "results/cp2/case_01.json"
        cls.report = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
            cls.trace = dict(archive)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.save(self.report, self.trace)

    def save(self, report, trace):
        raw.write_json(self.folder / "trial.json", report)
        np.savez(self.folder / "trace.npz", **trace)

    def short_trace(self):
        # Simulate an interruption just after the six home intervals. Failed
        # attempts have a terminal state and no training labels.
        report = dict(self.report, success=False, duration_s=.3, failure="interrupted")
        trace = {k: v[:6 + (k != "action")].copy() for k, v in self.trace.items()}
        self.save(report, trace)
        return report, trace

    def test_float32_rows_are_pre_action_without_terminal_or_peg(self):
        _, trace = raw.load_trace(self.folder)
        state, action = raw.targets(trace)
        for values in (state, action):
            self.assertEqual(values.shape, (272, 7))
            self.assertEqual(values.dtype, np.float32)
        np.testing.assert_array_equal(state[:, :6], trace["qpos"][6:278, :6].astype("f4"))
        np.testing.assert_array_equal(state[:, 6], trace["gap"][6:278].astype("f4"))
        np.testing.assert_array_equal(action, trace["action"][6:278].astype("f4"))
        self.assertEqual(trace["time"][6], .3)
        self.assertEqual(trace["time"][-2], 13.85)
        audit = raw.replay(self.model, self.folder, learned=action)
        self.assertTrue(audit["success"])
        self.assertLessEqual(audit["tip_mm"], .1)

    def test_rejects_wrong_units_timing_shapes_and_nonfinite_values(self):
        t = self.trace
        degrees = t["action"].copy()
        degrees[6:, :6] = np.degrees(degrees[6:, :6])
        corrupt = [
            ("action", t["action"].astype("f4")),
            ("action", t["action"][:, :-1]),
            ("action", t["action"] * np.r_[np.ones(6), 255.]),
            ("time", t["time"][:, None]),
            ("time", np.roll(t["time"], -1)),
            ("time", np.r_[t["time"][:-1], t["time"][-1] - .001]),
            ("time", np.r_[t["time"][:-1], np.nan]),
            ("gap", t["gap"] * 1000),
            ("gap", t["gap"][:, None]),
            ("qpos", t["qpos"][:, :-1]),
            ("qvel", t["qvel"][:-1]),
        ]
        for key, bad in corrupt:
            with self.subTest(key=key, shape=bad.shape):
                self.save(self.report, {**t, key: bad})
                with self.assertRaises((ValueError, AssertionError)):
                    raw.load_trace(self.folder)
        self.save(self.report, {**t, "action": degrees})
        with self.assertRaisesRegex(ValueError, "joint margin"):
            raw.replay(self.model, self.folder)

    def test_shifted_learning_labels_and_initial_pose_are_rejected(self):
        _, actions = raw.targets(self.trace)
        with self.assertRaises(AssertionError):
            raw.replay(self.model, self.folder, learned=np.roll(actions, 1, axis=0))
        self.save(dict(self.report, xy_m=[.601, -.14]), self.trace)
        with self.assertRaisesRegex(ValueError, "Divergence at 0"):
            raw.replay(self.model, self.folder)

    def test_partial_interval_in_the_middle_of_a_failed_trial(self):
        report, t = self.short_trace()
        t["time"][2] -= .001
        self.save(report, t)
        with self.assertRaisesRegex(ValueError, "Partial tick"):
            raw.replay(self.model, self.folder)

    def test_camera_alignment_and_tolerance(self):
        self.short_trace()
        camera = Camera()
        audit = raw.capture(self.model, self.folder, camera, events=False)
        self.assertEqual((audit["n"], audit["anchors"], audit["max_rgb_delta"]), (6, 3, 0))
        self.assertEqual(raw.verify_files(self.folder)["sha256"], audit["sha256"])
        ext = self.folder / "external.npy"
        frames = np.load(ext)
        np.testing.assert_array_equal(frames[:, 0, 0, 1], np.arange(6)*50)
        altered = frames.copy()
        altered[3, 0, 0, 0] += 1
        np.save(ext, altered)
        self.assertEqual(raw.check_images(self.model, self.folder, camera)["max_rgb_delta"], 1)
        altered[3, 0, 0, 0] += 1
        corrupt = {
            "channel error": altered,
            "camera swap": np.load(self.folder / "wrist.npy"),
            "BGR": frames[..., ::-1],
            "flipped": frames[:, :, ::-1, :],
            "one frame early": np.roll(frames, -1, axis=0),
            "frozen": np.repeat(frames[:1], len(frames), axis=0),
            "short": frames[:-1],
            "long": np.concatenate([frames, frames[-1:]]),
            "float": frames.astype("f4"),
        }
        for reason, images in corrupt.items():
            with self.subTest(reason=reason):
                np.save(ext, images)
                with self.assertRaisesRegex(ValueError, "Image array|Camera mismatch"):
                    raw.check_images(self.model, self.folder, camera)

    def test_audit_requires_both_cameras_and_checks_every_byte(self):
        self.short_trace()
        audit = raw.capture(self.model, self.folder, Camera(), events=False)
        p = self.folder / "audit.json"
        for missing in ("external.npy", "wrist.npy", "trace.npz", "trial.json"):
            with self.subTest(missing=missing):
                hashes = audit["sha256"].copy()
                hashes.pop(missing)
                raw.write_json(p, dict(audit, sha256=hashes))
                with self.assertRaisesRegex(ValueError, "audit file set"):
                    raw.verify_files(self.folder)
        raw.write_json(p, audit)
        # Change a pixel away from the rendered inspection anchors.
        wrist = np.load(self.folder / "wrist.npy", mmap_mode="r+")
        wrist[1, 0, 0, 0] = 45
        wrist.flush()
        with self.assertRaisesRegex(ValueError, "Checksum failure"):
            raw.verify_files(self.folder)

    def test_black_frame_is_rejected_at_capture(self):
        self.short_trace()
        camera = Camera()
        camera.render = lambda: np.zeros(raw.SHAPE, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "RGB at 0"):
            raw.capture(self.model, self.folder, camera, events=False)
        self.assertFalse((self.folder / "audit.json").exists())


if __name__ == "__main__":
    unittest.main()
