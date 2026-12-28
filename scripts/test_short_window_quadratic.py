"""Regressions for the diagnostic fit on years of photon times, in seconds."""
import unittest
import numpy as np
from benchmark_short_window_timing import best_quadratic_fit_params


class TestTimingProjection(unittest.TestCase):
    def setUp(self):
        self.s = 2.9e8
        self.u = np.array([-1., -.74, -.43, -.03, .12, .26, .42, .76, .93, 1.])
        self.w = np.linspace(.05, .99, len(self.u))
        self.S = np.vstack((np.ones_like(self.u), self.s * self.u))
        self.base = [0., 0., 0., 0.02, -0.01]

    def check_projection(self, f2=0., glitch_df=0.):
        p, rms = best_quadratic_fit_params(self.base, self.S, self.w, f2, glitch_df)
        y = f2 * self.S[1] ** 3 / 6 + glitch_df * np.maximum(0, self.S[1])
        A = np.vander(self.u, 3, increasing=True)
        WA = self.w[:, None] * A
        ref = np.linalg.solve(WA.T @ WA, WA.T @ (self.w * y))
        self.assertGreater(abs(ref[0]), .01)
        np.testing.assert_allclose([p[0], p[1]*self.s, .5*p[2]*self.s**2], ref,
                                   rtol=1e-11, atol=1e-12)
        self.assertAlmostEqual(rms, np.sqrt(np.average((y - A @ ref)**2, weights=self.w**2)), 12)
        self.assertEqual(p[3:], self.base[3:])

    def test_glitch(self):
        self.check_projection(glitch_df=1.48e-8)

    def test_curvature(self):
        self.check_projection(f2=6e-25)

    def test_identity(self):
        self.assertEqual(best_quadratic_fit_params(self.base, self.S, self.w), (self.base, 0.))

    def test_deficient_support(self):
        with self.assertRaisesRegex(ValueError, "three distinct"):
            best_quadratic_fit_params(self.base, self.S, self.w > .84, f2=6e-25)


if __name__ == "__main__":
    unittest.main()
