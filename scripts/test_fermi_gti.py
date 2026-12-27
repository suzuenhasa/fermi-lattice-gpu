"""Run python3 scripts/test_fermi_gti.py in the repository environment."""
import unittest
from types import SimpleNamespace as NS

import numpy as np
from prep_fermi_target import ordered_gti, ft1_good_times, filter_ft2_timing_gti


def fake_file(intervals):
    rows = np.array(intervals, dtype=[('START','f8'), ('STOP','f8')])
    return {'GTI': NS(data=rows)}


class TestGoodTimes(unittest.TestCase):
    def test_file_scope(self):
        t = np.array([2., 8., 11.])
        a = ft1_good_times(fake_file([(0., 4.)]), t, 'file A')
        b = ft1_good_times(fake_file([(6., 10.)]), t, 'file B')
        np.testing.assert_array_equal(a, [True, False, False])
        np.testing.assert_array_equal(b, [False, True, False])

    def test_nested_and_shared_start(self):
        t = np.array([-1., 0., 3., 8., 10., 10.1, 11., 12., np.nan])
        f = fake_file([(2., 4.), (0., 10.), (2., 3.), (11., 12.)])
        np.testing.assert_array_equal(ft1_good_times(f, t, 'f'),
                                      [0, 1, 1, 1, 1, 0, 1, 1, 0])

    def test_missing_empty_invalid(self):
        t = np.array([1., 2.])
        with self.assertRaises(ValueError):
            ft1_good_times({}, t, 'no GTI')
        for bad in [[(3., 2.)], [(np.nan, 2.)]]:
            with self.assertRaises(ValueError):
                ft1_good_times(fake_file(bad), t, 'bad')
        self.assertFalse(ft1_good_times(fake_file([]), t, 'empty').any())
        self.assertFalse(filter_ft2_timing_gti(t, *ordered_gti([], [])).any())

    def test_intersection(self):
        t = np.arange(6.)
        a = ft1_good_times(fake_file([(0., 3.)]), t, 'file')
        b = filter_ft2_timing_gti(t, *ordered_gti([2.], [5.]))
        np.testing.assert_array_equal(a & b, [0, 0, 1, 1, 0, 0])

    def test_union_matches_direct_membership(self):
        rng = np.random.default_rng(8334)
        t = np.arange(-10, 111)/2.
        for count in range(101):
            starts = rng.integers(0, 40, count)
            ends = starts + rng.integers(0, 12, count)
            g = ordered_gti(starts, ends)
            direct = np.any((t[:,None] >= starts) & (t[:,None] <= ends), axis=1)
            np.testing.assert_array_equal(filter_ft2_timing_gti(t, *g), direct)


if __name__ == '__main__':
    unittest.main()
