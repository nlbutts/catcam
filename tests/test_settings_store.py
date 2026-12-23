import tempfile
import unittest
from pathlib import Path

from catcam.settings_store import SettingsStore
from catcam.storage.db import Database


class TestSettingsStoreTracking(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "test.db")

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def _store(self):
        return SettingsStore(self.db, {
            "tracking_enabled": True,
            "tracking_confirm_hits": 3,
            "tracking_confirm_window": 5,
            "tracking_tentative_age_sec": 0.5,
            "tracking_coast_sec": 2.0,
            "tracking_damping_tau_sec": 1.0,
            "tracking_gate_mahalanobis_sq": 9.21,
            "tracking_gate_iou_min": 0.1,
        })

    def test_tracking_update_roundtrip_and_clamp(self):
        store = self._store()
        store.update({"tracking_enabled": False, "tracking_coast_sec": 99.0})
        self.assertFalse(store.get("tracking_enabled"))
        self.assertEqual(store.get("tracking_coast_sec"), 10.0)

    def test_unknown_setting_rejected(self):
        store = self._store()
        with self.assertRaises(KeyError):
            store.update({"not_a_setting": 1})


if __name__ == "__main__":
    unittest.main()