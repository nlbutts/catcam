import unittest

from catcam.config import load_settings, TrackingSettings
from catcam.detection.yolo import Detection
from catcam.tracking import MultiTrackTracker, TrackerParams


def det(x1, y1, x2, y2, conf=0.8, label="cat"):
    return Detection(label=label, confidence=conf, bbox_xyxy=[x1, y1, x2, y2])


class TestTrackerConfirmation(unittest.TestCase):
    def test_single_frame_detection_is_not_confirmed(self):
        tracker = MultiTrackTracker(TrackerParams())
        out = tracker.update([det(100, 100, 200, 200)], 0.0)
        self.assertEqual(out, [])
        self.assertEqual(tracker.track_count, 1)

    def test_persistent_detection_confirms_and_keeps_id(self):
        tracker = MultiTrackTracker(TrackerParams())
        self.assertEqual(tracker.update([det(100, 100, 200, 200)], 0.0), [])
        self.assertEqual(tracker.update([det(102, 100, 202, 200)], 0.1), [])
        out = tracker.update([det(104, 100, 204, 200)], 0.2)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].track_id, 1)
        out = tracker.update([det(106, 100, 206, 200)], 0.3)
        self.assertEqual(out[0].track_id, 1)
        self.assertFalse(out[0].coasting)

    def test_tentative_track_expires_after_max_age(self):
        tracker = MultiTrackTracker(
            TrackerParams(tentative_max_age_sec=0.2, confirm_hits=3)
        )
        tracker.update([det(100, 100, 200, 200)], 0.0)
        # No hit for 0.3 s -> tentative track is dropped.
        out = tracker.update([], 0.3)
        self.assertEqual(out, [])
        self.assertEqual(tracker.track_count, 0)


class TestTrackerCoasting(unittest.TestCase):
    def test_confirmed_track_coasts_then_expires(self):
        params = TrackerParams(coast_sec=0.3, confirm_hits=2, confirm_window=5)
        tracker = MultiTrackTracker(params)
        tracker.update([det(100, 100, 200, 200)], 0.0)
        out = tracker.update([det(102, 100, 202, 200)], 0.1)
        self.assertEqual(len(out), 1)
        # Missed detection: still returned as a coasting track.
        out = tracker.update([], 0.2)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].coasting)
        # Past coast_sec (0.3 s after last hit at 0.1): dropped.
        out = tracker.update([], 0.45)
        self.assertEqual(out, [])

    def test_moving_cat_drifts_forward_while_coasting(self):
        params = TrackerParams(coast_sec=5.0, confirm_hits=2, confirm_window=5,
                               damping_tau_sec=10.0)
        tracker = MultiTrackTracker(params)
        for i, x in enumerate([100, 110, 120]):
            tracker.update([det(x, 100, x + 100, 200)], i * 0.1)
        out = tracker.update([], 0.3)
        self.assertEqual(len(out), 1)
        # Predicted centre should have moved past the last detection.
        self.assertGreater(out[0].bbox_xyxy[0], 120)


class TestTrackingConfig(unittest.TestCase):
    def test_load_settings_exposes_tracking_defaults(self):
        settings = load_settings("config.yaml.example")
        self.assertIsInstance(settings.tracking, TrackingSettings)
        self.assertEqual(settings.version, "1.0.10")
        defaults = settings.runtime_defaults()
        self.assertTrue(defaults["tracking_enabled"])
        self.assertEqual(defaults["tracking_confirm_hits"], 3)
        self.assertEqual(defaults["tracking_gate_mahalanobis_sq"], 9.21)


if __name__ == "__main__":
    unittest.main()