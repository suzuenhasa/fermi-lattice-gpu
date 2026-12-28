"""NumPy-only tests for post-weight, pre-truncation TT selection."""
import unittest
import numpy as np
from prep_fermi_target import select_weighted_window

REF = 51910.00074287037
HEADER = dict(MJDREFI=51910, MJDREFF=0.00074287037, TIMESYS="TT", TIMEREF="LOCAL", TIMEUNIT="s")


class WindowTests(unittest.TestCase):
    def test_left_closed_right_open(self):
        lo, hi = (56026-REF)*86400, (57370-REF)*86400
        t = np.array([lo-1, lo, hi-1, hi, hi+1])
        w = np.array([1, .5, .4, .9, .8])
        np.testing.assert_array_equal(select_weighted_window(t, w, HEADER, (56026, 57370), 2), [1, 2])
        np.testing.assert_array_equal(select_weighted_window(t, w, HEADER, (57370, 58714), 2), [3, 4])

    def test_select_before_truncation(self):
        t = np.arange(5000.) + (56026-REF)*86400 - 2800
        w = np.r_[np.ones(2800), np.linspace(.04, .95, 2200)]
        idx = select_weighted_window(t, w, HEADER, (56026, 57370), 2000)
        np.testing.assert_array_equal(idx, np.arange(3000, 5000))

    def test_sparse(self):
        with self.assertRaises(ValueError):
            select_weighted_window([0, 1, 2], [.5, .005, .02], HEADER, (51910, 51912), 3)

    def test_bad_input(self):
        for patch in [dict(TIMESYS='TDB'), dict(TIMEREF='SOLARSYSTEM'), dict(TIMEZERO=2),
                      dict(TIMEUNIT='d'), dict(MJDREFI=0)]:
            with self.assertRaises(ValueError):
                select_weighted_window([0], [.5], dict(HEADER, **patch), (51910, 51911), 1)
        for win in [(3, 3), (3, 2), (1, np.nan)]:
            with self.assertRaises(ValueError):
                select_weighted_window([0], [.5], HEADER, win, 1)

    def test_weight_ties_and_order(self):
        idx = select_weighted_window([0, 1, 2, 3], [.5, .5, .7, .4], HEADER, (51910, 51911), 2)
        np.testing.assert_array_equal(idx, [0, 2])


if __name__ == "__main__":
    unittest.main()
