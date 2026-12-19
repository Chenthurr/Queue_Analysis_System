import unittest

import numpy as np

from tracker import CentroidTracker


class CentroidTrackerTests(unittest.TestCase):
    def test_registers_detections_with_stable_ids(self):
        tracker = CentroidTracker(max_distance=50)
        first = tracker.update([(10, 20), (100, 100)])
        self.assertEqual(list(first), [0, 1])
        second = tracker.update([(12, 22), (102, 101)])
        self.assertEqual(list(second), [0, 1])
        np.testing.assert_allclose(second[0], [12, 22])

    def test_keeps_track_during_configured_grace_period(self):
        tracker = CentroidTracker(max_disappeared=1)
        tracker.update([(10, 20)])
        self.assertIn(0, tracker.update([]))
        self.assertNotIn(0, tracker.update([]))

    def test_registers_new_detection_after_old_track_expires(self):
        tracker = CentroidTracker(max_disappeared=0)
        tracker.update([(0, 0)])
        current = tracker.update([(200, 200)])
        self.assertEqual(list(current), [1])
        np.testing.assert_allclose(current[1], [200, 200])

    def test_empty_detection_list_is_supported(self):
        tracker = CentroidTracker()
        self.assertEqual(tracker.update([]), {})


if __name__ == '__main__':
    unittest.main()
