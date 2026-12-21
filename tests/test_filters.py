"""
Tests of the filters module.

Analytic functions for this test are defined in "analytic_filter.ipynb"
in the development/ directory.
"""

import warnings
from typing import ClassVar

import mpmath
import numpy as np
import pytest
from numpy import cos, pi, sin
from scipy.special import beta as beta_fn

from hmf.density_field import filters

# Need to do the following to catch repeated warnings.
warnings.simplefilter("always", UserWarning)


class TestTopHat:
    @pytest.fixture(scope="class")
    def cls(self):
        k = np.logspace(-6, 0, 10000)
        pk = k**2
        return filters.TopHat(k, pk)

    def test_sigma(self, cls):
        R = 1.0
        true = (
            9 * R**2 * sin(R) ** 2 / 2
            + 9 * R**2 * cos(R) ** 2 / 2
            + 9 * R * sin(R) * cos(R) / 2
            - 9 * sin(R) ** 2
        ) / (2 * pi**2 * R**6)

        print(true, cls.sigma(R) ** 2)
        assert np.isclose(cls.sigma(R)[0] ** 2, true)

    def test_sigma1(self, cls):
        R = 1.0
        true = (
            3 * R**2 * sin(R) ** 2 / 2
            + 3 * R**2 * cos(R) ** 2 / 2
            + 9 * R * sin(R) * cos(R) / 2
            - 9 * sin(R) ** 2 / 4
            + 45 * cos(R) ** 2 / 4
            - 45 * sin(R) * cos(R) / (4 * R)
        ) / (2 * pi**2 * R**6)

        print(true, cls.sigma(R, 1) ** 2)
        assert np.isclose(cls.sigma(R, 1)[0] ** 2, true)

    def test_dwdlnkr(self, cls):
        x = 1.0
        true = x * (3 * sin(x) / x**2 - 3 * (-3 * x * cos(x) + 3 * sin(x)) / x**4)
        assert np.isclose(cls.dw_dlnkr(x), true)

    def test_dlnssdlnr(self, cls):
        R = 1.0
        true = (
            2
            * R**4
            * (
                -45 * sin(R) ** 2 / (4 * R**2)
                - 27 * cos(R) ** 2 / (4 * R**2)
                - 81 * sin(R) * cos(R) / (4 * R**3)
                + 27 * sin(R) ** 2 / R**4
            )
            / (
                9 * R**2 * sin(R) ** 2 / 2
                + 9 * R**2 * cos(R) ** 2 / 2
                + 9 * R * sin(R) * cos(R) / 2
                - 9 * sin(R) ** 2
            )
        )

        print(true, cls.dlnss_dlnr(R))
        assert np.isclose(cls.dlnss_dlnr(R), true)

    @pytest.mark.parametrize("x", np.logspace(-6, 0, 25))
    def test_small_x_window_matches_exact(self, cls, x):
        """W and dW/dlnx are accurate at small x, where the closed forms cancel."""
        with mpmath.workdps(50):
            xm = mpmath.mpf(float(x))
            sin_m, cos_m = mpmath.sin(xm), mpmath.cos(xm)
            w_exact = float(3 * (sin_m - xm * cos_m) / xm**3)
            dw_exact = float((9 * xm * cos_m + 3 * (xm**2 - 3) * sin_m) / xm**3)

        assert cls.k_space(x) == pytest.approx(w_exact, rel=1e-9, abs=0)
        assert cls.dw_dlnkr(x) == pytest.approx(dw_exact, rel=1e-9, abs=0)

    def test_small_x_dwdlnkr_series(self, cls):
        """dW/dlnx follows its analytic series -x^2/5 + x^4/70 - x^6/2520 at small x."""
        x = np.logspace(-4, -2, 21)
        series = -(x**2) / 5 + x**4 / 70 - x**6 / 2520
        np.testing.assert_allclose(cls.dw_dlnkr(x), series, rtol=1e-12, atol=0)
        # The fused evaluation of W and dW/dlnx must agree.
        np.testing.assert_allclose(cls._window_and_derivative(x)[1], series, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("kc_r", [1e-4, 1e-3, 3e-3, 1e-2])
    def test_dlnssdlnr_truncated_power_small_r(self, kc_r):
        r"""For P(k) truncated at k_c, dlnss/dlnR -> -4 (k_c R)^2 / 15 when k_c R << 1.

        With :math:`P = k` for :math:`k < k_c` and zero above, :math:`W dW/d\ln x
        \approx -x^2/5`, so :math:`d\ln\sigma^2/d\ln R = -2R^2 \int k^5 P\, d\ln k
        / (5 \int k^3 P\, d\ln k) = -4 (k_c R)^2/15`, with relative corrections of
        order :math:`(k_c R)^2`. The whole integral comes from :math:`kR \ll 1`.
        """
        kc = 2.0
        k = np.logspace(-8, np.log10(kc), 4001)
        filt = filters.TopHat(k, k.copy())
        r = kc_r / kc

        expected = -4 * kc_r**2 / 15
        assert filt.dlnss_dlnr(r)[0] == pytest.approx(expected, rel=1e-5, abs=0)
        assert filt.sigma_and_dlnss_dlnr(r)[1][0] == pytest.approx(expected, rel=1e-5, abs=0)

    def test_real_space_edges(self, cls):
        R = 1.0
        r = np.array([0.5, 1.0, 1.5])

        assert np.array_equal(cls.real_space(R, r), np.array([1.0, 0.5, 0.0]))

    def test_k_space_small(self, cls):
        kr = np.array([1e-8, 1e-7, 1e-2])
        w = cls.k_space(kr)

        assert np.allclose(w[:2], 1.0)
        assert np.isfinite(w[2])

    def test_nu(self, cls):
        R = 1.0
        nu = cls.nu2(R)

        assert np.isfinite(nu).all()

    def test_mass_radius_roundtrip(self, cls):
        rho = 2.0
        m = 1.0e12
        r = cls.mass_to_radius(m, rho)

        assert np.isclose(cls.radius_to_mass(r, rho), m)

    def test_dlnr_dlnm(self, cls):
        r = np.array([0.5, 1.0])

        assert np.allclose(cls.dlnr_dlnm(r), 1.0 / 3.0)
        assert np.allclose(cls.dlnss_dlnm(r), cls.dlnss_dlnr(r) / 3.0)


class TestSharpK:
    @pytest.fixture(scope="class")
    def cls(self):
        k = np.logspace(-6, 0, 10000)
        pk = k**2
        return filters.SharpK(k, pk)

    def test_sigma(self, cls):
        R = 1.0
        t = 2 + 2 + 1
        true = 1.0 / (2 * pi**2 * t * R**t)

        print(true, cls.sigma(R) ** 2)
        assert np.isclose(cls.sigma(R)[0] ** 2, true, rtol=1e-8, atol=0)

    def test_sigma1(self, cls):
        R = 1.0
        t = 4 + 2 + 1
        true = 1.0 / (2 * pi**2 * t * R**t)

        print(true, cls.sigma(R, 1) ** 2)
        assert np.isclose(cls.sigma(R, 1)[0] ** 2, true, rtol=1e-8, atol=0)

    def test_dlnssdlnr(self, cls):
        R = 1.0
        t = 2 + 2 + 1
        sigma2 = 1.0 / (2 * pi**2 * t * R**t)
        true = -1.0 / (2 * pi**2 * sigma2 * R ** (3 + 2))

        print(true, cls.dlnss_dlnr(R))
        assert np.isclose(cls.dlnss_dlnr(R), true, rtol=1e-8, atol=0)

    def test_sigma_R3(self, cls):
        R = 3.0
        t = 2 + 2 + 1
        true = 1.0 / (2 * pi**2 * t * R**t)

        print(true, cls.sigma(R) ** 2)
        assert np.isclose(cls.sigma(R)[0] ** 2, true, rtol=1e-8, atol=0)

    def test_sigma1_R3(self, cls):
        R = 3.0
        t = 4 + 2 + 1
        true = 1.0 / (2 * pi**2 * t * R**t)

        print(true, cls.sigma(R, 1) ** 2)
        assert np.isclose(cls.sigma(R, 1)[0] ** 2, true, rtol=1e-8, atol=0)

    def test_dlnssdlnr_R3(self, cls):
        R = 3.0
        t = 2 + 2 + 1
        sigma2 = 1.0 / (2 * pi**2 * t * R**t)
        true = -1.0 / (2 * pi**2 * sigma2 * R ** (3 + 2))

        print(true, cls.dlnss_dlnr(R))
        assert np.isclose(cls.dlnss_dlnr(R), true, rtol=1e-8, atol=0)

    def test_sigma_Rhalf(self, cls):
        thisr = 1.0 / cls.k.max()
        t = 2 + 2 + 1
        true = 1.0 / (2 * pi**2 * t * thisr**t)

        # should also raise a warning
        R = 0.5
        with pytest.warns(UserWarning, match=""):
            s2 = cls.sigma(R)[0] ** 2
        assert np.isclose(s2, true)

    def test_sigma1_Rhalf(self, cls):
        thisr = 1.0 / cls.k.max()

        t = 4 + 2 + 1
        true = 1.0 / (2 * pi**2 * t * thisr**t)

        # should also raise a warning
        R = 0.5
        with pytest.warns(UserWarning, match=""):
            s2 = cls.sigma(R, 1)[0] ** 2
        assert np.isclose(s2, true)

    def test_dlnssdlnr_Rhalf(self, cls):
        R = 3.0
        t = 2 + 2 + 1
        sigma2 = 1.0 / (2 * pi**2 * t * R**t)
        true = -1.0 / (2 * pi**2 * sigma2 * R ** (3 + 2))

        print(true, cls.dlnss_dlnr(R))
        assert np.isclose(cls.dlnss_dlnr(R), true, rtol=1e-8, atol=0)

    def test_k_space_edges(self, cls):
        kr = np.array([0.5, 1.0, 1.5])

        assert np.array_equal(cls.k_space(kr), np.array([1.0, 0.5, 0.0]))

    def test_real_space_and_dw(self, cls):
        R = 2.0
        r = np.array([1.0, 2.0])

        assert np.isfinite(cls.real_space(R, r)).all()
        assert np.array_equal(cls.dw_dlnkr(np.array([1.0, 2.0])), np.array([1.0, 0.0]))

    def test_mass_radius_roundtrip(self, cls):
        rho = 2.5
        m = 1.0e12
        r = cls.mass_to_radius(m, rho)

        assert np.isclose(cls.radius_to_mass(r, rho), m)

    def test_sigma_independent_of_position_in_array(self):
        """sigma(R) must not depend on where R sits in the input array (regression).

        The integration grid used to have ``max(100, len(k) - i)`` points for the i-th
        radius, so the same R gave values differing at the ~1e-5 level.
        """
        k = np.logspace(-4, 2, 600)
        filt = filters.SharpK(k, k / (1 + (k / 0.02) ** 2) ** 1.5)
        radii = np.logspace(-1, 1.5, 300)
        together = filt.sigma(radii)
        alone = np.array([filt.sigma(np.array([r]))[0] for r in radii])
        np.testing.assert_array_equal(together, alone)
        assert filt.sigma(np.array([radii[0], radii[150]]))[1] == filt.sigma(radii[150])[0]

    @pytest.mark.parametrize("R", [1.37, 3.1])
    def test_sigma_coarse_k_grid(self, R):
        """Log-space interpolation of P(k) makes sigma accurate on a coarse k grid.

        For P = k^2, sigma^2 = 1/(10 pi^2 R^5). With linear-k interpolation on 200 points
        the error was ~4e-4; P is a power law, so log-log interpolation is exact and only
        the ln(k) quadrature error (~2e-5) remains.
        """
        k = np.logspace(-6, 0, 200)
        filt = filters.SharpK(k, k**2)
        true = 1.0 / (2 * pi**2 * 5 * R**5)
        assert np.isclose(filt.sigma(R)[0] ** 2, true, rtol=5e-5, atol=0)
        true_dlnss = -1.0 / (2 * pi**2 * true * R**5)
        assert np.isclose(filt.dlnss_dlnr(R), true_dlnss, rtol=5e-5, atol=0)

    def test_sigma_with_zero_power(self):
        """P(k) with zeros (e.g. a truncated spectrum) can't be log-interpolated.

        It falls back to interpolating linear P in ln k. Below the truncation P = k^2, so
        the analytic sigma^2 = 1/(10 pi^2 R^5) still holds for 1/R below it.
        """
        k = np.logspace(-6, 0, 10000)
        filt = filters.SharpK(k, np.where(k < 0.5, k**2, 0.0))
        R = 4.0
        true = 1.0 / (2 * pi**2 * 5 * R**5)
        assert np.isclose(filt.sigma(R)[0] ** 2, true, rtol=1e-8, atol=0)
        assert np.isclose(filt.dlnss_dlnr(R), -1.0 / (2 * pi**2 * true * R**5), rtol=1e-8, atol=0)

    def test_sigma_r_beyond_kmin_raises(self, cls):
        with pytest.raises(ValueError, match=r"k\.min"):
            cls.sigma(1e7)


class TestGaussian:
    @pytest.fixture(scope="class")
    def cls(self):
        k = np.logspace(-6, 1, 151)
        pk = k**2
        return filters.Gaussian(k, pk)

    def test_sigma(self, cls):
        R = 10.0
        true = 3.0 / (16 * pi ** (3.0 / 2.0) * R**5)

        print(true, cls.sigma(R) ** 2)
        assert np.isclose(cls.sigma(R)[0] ** 2, true)

    def test_sigma1(self, cls):
        R = 10.0
        true = 15 / (32 * pi ** (3.0 / 2.0) * R**7)

        print(true, cls.sigma(R, 1) ** 2)
        assert np.isclose(cls.sigma(R, 1)[0] ** 2, true)

    def test_dlnssdlnr(self, cls):
        R = 10.0
        true = -5

        print(true, cls.dlnss_dlnr(R))
        assert np.isclose(cls.dlnss_dlnr(R), true)

    def test_real_space_and_k_space(self, cls):
        R = 2.0
        r = np.array([1.0, 2.0])
        kr = np.array([0.0, 1.0])

        assert np.isfinite(cls.real_space(R, r)).all()
        assert np.allclose(cls.k_space(kr), np.exp(-(kr**2) / 2.0))

    def test_mass_radius_roundtrip(self, cls):
        rho = 1.5
        m = 3.0e11
        r = cls.mass_to_radius(m, rho)

        assert np.isclose(cls.radius_to_mass(r, rho), m)


class TestSharpKEllipsoid:
    @pytest.fixture(scope="class")
    def cls(self):
        k = np.logspace(-3, 1, 200)
        pk = np.ones_like(k)
        return filters.SharpKEllipsoid(k, pk)

    def test_shape_helpers(self, cls):
        g = 0.5
        v = 1.2
        xm = cls.xm(g, v)
        em = cls.em(xm)
        pm = cls.pm(xm)

        assert np.isfinite(xm)
        assert np.isfinite(em)
        assert np.isfinite(pm)
        assert np.isfinite(cls.a3a1(em, pm))
        assert np.isfinite(cls.a3a2(em, pm))

    def test_gamma_xi_a3(self, cls):
        r = np.array([0.5])
        g = cls.gamma(r)
        xm = cls.xm(g, cls.nu2(r))
        em = cls.em(xm)
        pm = cls.pm(xm)

        assert np.isfinite(cls.xi(pm, em)).all()
        assert np.isfinite(cls.a3(r)).all()

    def test_r_a3_and_derivatives(self, cls):
        spline = cls.r_a3(0.2, 1.0)
        r = np.array([0.4, 0.5, 0.6, 0.7])

        a3 = cls.a3(r)
        assert np.isfinite(spline(a3)).all()
        assert np.isfinite(cls.dlnss_dlnr(r)).all()
        assert np.isfinite(cls.dlnr_dlnm(r)).all()


def _smoothk_sigma2_powerlaw(beta, n, R, order=0):
    r"""Closed-form :math:`\sigma_j^2(R)` for the smooth-k filter with :math:`P(k)=k^n`.

    With :math:`x=kR` and :math:`a = n + 3 + 2j`,

    .. math:: \sigma_j^2 = \frac{1}{2\pi^2 R^a}\int_0^\infty
              \frac{x^{a-1}}{(1+x^\beta)^2}dx
              = \frac{1}{2\pi^2 R^a}\frac{1}{\beta}B(a/\beta, 2-a/\beta),

    obtained by substituting :math:`t=x^\beta`. Valid for :math:`0 < a < 2\beta`.
    """
    a = n + 3 + 2 * order
    assert 0 < a < 2 * beta
    return beta_fn(a / beta, 2 - a / beta) / beta / (2 * pi**2 * R**a)


class TestSmoothK:
    @pytest.fixture(scope="class")
    def cls(self):
        # k_max must be large: the sigma_1 integrand only falls as (kR)^(-2.6) per ln k.
        k = np.logspace(-6, 4, 10000)
        pk = k**2
        return filters.SmoothK(k, pk)

    def test_defaults(self, cls):
        assert cls.params["beta"] == 4.8
        assert cls.params["c"] == 3.3

    def test_k_space(self, cls):
        kr = np.array([0.0, 1e-3, 0.5, 1.0, 2.0, 10.0])
        assert np.allclose(cls.k_space(kr), 1 / (1 + kr**4.8), rtol=1e-12, atol=0)
        assert cls.k_space(np.array([1.0]))[0] == 0.5

    def test_k_space_large_beta_no_overflow(self):
        f = filters.SmoothK(np.array([1.0]), np.array([1.0]), beta=1000)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            w = f.k_space(np.array([0.0, 0.5, 1e3]))
            dw = f.dw_dlnkr(np.array([0.0, 0.5, 1e3]))
        assert np.allclose(w, [1.0, 1.0, 0.0])
        assert np.all(np.isfinite(dw))

    def test_dwdlnkr(self, cls):
        x = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
        h = 1e-4
        fd = (cls.k_space(x * np.exp(h)) - cls.k_space(x * np.exp(-h))) / (2 * h)
        # Central difference: O(h^2) truncation plus roundoff where W ~ 1.
        assert np.allclose(cls.dw_dlnkr(x), fd, rtol=1e-6, atol=0)
        b = 4.8
        assert np.allclose(cls.dw_dlnkr(x), -b * x**b / (1 + x**b) ** 2, rtol=1e-12)

    @pytest.mark.parametrize("x", np.logspace(-6, 1, 29))
    def test_small_x_dwdlnkr_matches_exact(self, cls, x):
        """dW/dlnx stays accurate where W is within rounding error of 1."""
        b = cls.params["beta"]
        with mpmath.workdps(50):
            xm = mpmath.mpf(float(x))
            dw_exact = float(-b * xm**b / (1 + xm**b) ** 2)

        assert cls.dw_dlnkr(x) == pytest.approx(dw_exact, rel=1e-12, abs=0)
        # The fused evaluation of W and dW/dlnx must agree.
        assert cls._window_and_derivative(np.array([x]))[1][0] == pytest.approx(
            dw_exact, rel=1e-12, abs=0
        )

    @pytest.mark.parametrize("kc_r", [1e-4, 1e-3, 1e-2])
    def test_dlnssdlnr_truncated_power_small_r(self, kc_r):
        r"""For P(k) truncated at k_c, dlnss/dlnR -> -8 beta (k_c R)^beta / (beta + 4).

        With :math:`P = k` for :math:`k < k_c` and zero above, :math:`W \approx 1` and
        :math:`dW/d\ln x \approx -\beta x^\beta` for :math:`kR \ll 1`, so
        :math:`d\ln\sigma^2/d\ln R = 2\int (dW/d\ln x) k^4 d\ln k / \int k^4 d\ln k
        = -8\beta (k_c R)^\beta/(\beta + 4)`, with relative corrections of order
        :math:`(k_c R)^\beta`.
        """
        kc = 2.0
        k = np.logspace(-8, np.log10(kc), 4001)
        filt = filters.SmoothK(k, k.copy())
        beta = filt.params["beta"]
        r = kc_r / kc

        expected = -8 * beta * kc_r**beta / (beta + 4)
        assert filt.dlnss_dlnr(r)[0] == pytest.approx(expected, rel=1e-5, abs=0)
        assert filt.sigma_and_dlnss_dlnr(r)[1][0] == pytest.approx(expected, rel=1e-5, abs=0)

    @pytest.mark.parametrize("R", [1.0, 3.0])
    def test_sigma(self, cls, R):
        true = _smoothk_sigma2_powerlaw(4.8, 2, R)
        assert np.isclose(cls.sigma(R)[0] ** 2, true, rtol=1e-6, atol=0)

    @pytest.mark.parametrize("R", [1.0, 3.0])
    def test_sigma1(self, cls, R):
        true = _smoothk_sigma2_powerlaw(4.8, 2, R, order=1)
        assert np.isclose(cls.sigma(R, 1)[0] ** 2, true, rtol=1e-6, atol=0)

    def test_sigma_r_scaling(self, cls):
        # For P ~ k^n, sigma^2 ~ R^-(n+3) for any filter shape.
        s1, s3 = cls.sigma(np.array([1.0, 3.0])) ** 2
        assert np.isclose(s1 / s3, 3.0**5, rtol=1e-6)

    @pytest.mark.parametrize("R", [1.0, 3.0])
    def test_dlnssdlnr(self, cls, R):
        # For P ~ k^n, d ln sigma^2 / d ln R = -(n+3) exactly.
        assert np.isclose(cls.dlnss_dlnr(R)[0], -5.0, rtol=1e-6, atol=0)

    def test_mass_radius_roundtrip(self, cls):
        rho = 2.5
        m = np.array([1.0e10, 1.0e12, 1.0e14])
        r = cls.mass_to_radius(m, rho)
        assert np.allclose(cls.radius_to_mass(r, rho), m, rtol=1e-12)
        assert np.allclose(r, (3 * m / (4 * pi * rho)) ** (1 / 3) / 3.3, rtol=1e-12)

    def test_dlnr_dlnm(self, cls):
        r = np.array([0.5, 1.0])
        assert np.allclose(cls.dlnss_dlnm(r), cls.dlnss_dlnr(r) / 3.0)

    def test_real_space_bad_beta(self):
        f = filters.SmoothK(np.array([1.0]), np.array([1.0]), beta=1.0)
        with pytest.raises(ValueError, match="beta > 1"):
            f.real_space(1.0, np.array([1.0]))


class TestSmoothKSharpKLimit:
    """As beta -> infinity, SmoothK tends to SharpK (Leo et al. 2018, fig. 2)."""

    @pytest.fixture(scope="class")
    def filts(self):
        k = np.logspace(-6, 2, 10000)
        pk = k**2
        return (
            filters.SmoothK(k, pk, beta=100, c=2.5),
            filters.SharpK(k, pk, c=2.5),
        )

    def test_sigma_m(self, filts):
        smooth, sharp = filts
        rho = 1.0
        m = sharp.radius_to_mass(np.logspace(0, 1.5, 7), rho)
        s_smooth = smooth.sigma(smooth.mass_to_radius(m, rho))
        s_sharp = sharp.sigma(sharp.mass_to_radius(m, rho))
        # With P ~ k^n the ratio is scale-free. To leading order in 1/beta,
        # sigma_smooth/sigma_sharp - 1 = -(n+3)/(2 beta), i.e. -2.5% for n=2,
        # beta=100. The measured offset is -2.33% at every mass, so 3% is the
        # tolerance. (n=2 is a harsh case: realistic spectra have n+3 < 5.)
        assert np.allclose(s_smooth, s_sharp, rtol=0.03, atol=0)
        assert np.all(s_smooth < s_sharp)

    def test_real_space(self, filts):
        smooth, sharp = filts
        r = np.array([0.5, 1.0, 2.0, 5.0])
        # Measured agreement is ~0.15%.
        assert np.allclose(smooth.real_space(1.0, r), sharp.real_space(1.0, r), rtol=5e-3)


@pytest.mark.filterwarnings("ignore:matter_species was not set")
def test_smoothk_in_mass_function():
    from hmf import MassFunction

    mf = MassFunction(filter_model="SmoothK", transfer_params={"extrapolate_with_eh": True})
    assert isinstance(mf.filter, filters.SmoothK)
    assert np.all(np.isfinite(mf.dndm))
    assert np.all(mf.dndm > 0)


class TestSharpKEllipsoidAnalytic:
    r"""Analytic tests of SharpKEllipsoid with :math:`P(k) = A k^2`.

    With a sharp-k filter the spectral moments are

    .. math:: \sigma_j^2(R) = \frac{A}{2\pi^2} \int_0^{1/R} k^{2j+4} dk
              = \frac{A}{2\pi^2 (2j+5) R^{2j+5}},

    so :math:`\gamma = \sigma_1^2/(\sigma_0\sigma_2) = \sqrt{45}/7` for all R, and
    :math:`\nu = \delta_c^2/\sigma_0^2`. The short axis :math:`a_3` then follows from
    Schneider+13 Eqs. A6, A7 and A3, using :math:`R^3 = a_1 a_2 a_3`, i.e.
    :math:`a_3 = R [(a_3/a_1)(a_3/a_2)]^{1/3}`. Finally, Eq. 36 gives
    :math:`d\ln\sigma^2/d\ln a_3 = -P(1/a_3)/(2\pi^2\sigma^2(a_3) a_3^3) = -5`.

    A is chosen so that :math:`\nu = 1` at R = 1, where the ellipsoidal correction
    is significant.
    """

    delta_c = 1.68647
    amp = 10 * pi**2 * delta_c**2
    radii = np.array([0.5, 1.0, 2.0, 4.0])

    @pytest.fixture(scope="class")
    def cls(self):
        k = np.logspace(-6, 1, 10000)
        return filters.SharpKEllipsoid(k, self.amp * k**2)

    def sigma2(self, R, order=0):
        t = 2 * order + 5
        return self.amp / (2 * pi**2 * t * R**t)

    def a3(self, R):
        g = np.sqrt(45) / 7
        gv = g * self.delta_c**2 / self.sigma2(R)
        xm = gv + (
            3 * (1 - g**2) + (1.1 - 0.9 * g**4) * np.exp(-g * (1 - g**2) * (gv / 2) ** 2)
        ) / (np.sqrt(3 * (1 - g**2) + 0.45 + (gv / 2) ** 2) + gv / 2)
        e = 1 / np.sqrt(5 * xm**2 + 6)
        p = 30 / (5 * xm**2 + 6) ** 2
        a3_a1 = np.sqrt((1 - 3 * e + p) / (1 + 3 * e + p))
        a3_a2 = np.sqrt((1 - 2 * p) / (1 + 3 * e + p))
        return R * (a3_a1 * a3_a2) ** (1.0 / 3.0)

    @pytest.mark.parametrize("order", [0, 1, 2])
    def test_sigma(self, cls, order):
        assert np.allclose(
            cls.sigma(self.radii, order) ** 2, self.sigma2(self.radii, order), rtol=1e-6
        )

    def test_gamma(self, cls):
        assert np.allclose(cls.gamma(self.radii), np.sqrt(45) / 7, rtol=1e-6)

    def test_nu(self, cls):
        assert np.allclose(
            cls.nu2(self.radii), self.delta_c**2 / self.sigma2(self.radii), rtol=1e-6
        )

    def test_a3(self, cls):
        # At nu ~ 1 the correction is O(10%), so this discriminates the xi formula.
        assert np.allclose(cls.a3(self.radii), self.a3(self.radii), rtol=1e-6)

    def test_dlnss_dlnr(self, cls):
        assert np.allclose(cls.dlnss_dlnr(self.radii), -5.0, rtol=1e-6)

    def test_sigma_scale_is_amplitude(self, cls):
        # The ellipticity depends only on the physical amplitude of the power: a filter
        # on P/s^2 with sigma_scale=s must give the same a3 (and peak height) as one on P.
        s = 37.0
        scaled = filters.SharpKEllipsoid(cls.k, cls.power / s**2, sigma_scale=s)
        assert np.allclose(scaled.peak_height(self.radii), cls.nu2(self.radii), rtol=1e-6)
        assert np.allclose(scaled.a3(self.radii), self.a3(self.radii), rtol=1e-6)


@pytest.mark.filterwarnings("ignore:matter_species was not set")
class TestSharpKEllipsoidInMassFunction:
    r"""Physical tests of the ellipsoidal correction as wired up by MassFunction.

    The correction (Schneider, Smith & Reed 2013, Sec. 4.5 and Appendix A) depends on
    the physical peak height :math:`\nu = \delta_c^2/\sigma^2(R, z)`. Comparing to
    plain SharpK with the same ``c`` isolates it: the two only differ through
    :math:`a_3(R) \neq R`.
    """

    kw: ClassVar[dict] = {"transfer_model": "EH", "Mmin": 8, "Mmax": 16, "dlog10m": 0.05}

    def mfs(self, z):
        from hmf import MassFunction

        ell = MassFunction(filter_model="SharpKEllipsoid", z=z, **self.kw)
        sph = MassFunction(filter_model="SharpK", filter_params={"c": 2.0}, z=z, **self.kw)
        return ell, sph

    def test_correction_is_significant_at_nu_one(self):
        ell, sph = self.mfs(0.0)
        i = np.argmin(np.abs(ell.nu2 - 1))
        assert np.isclose(ell.nu2[i], 1, atol=0.1)

        # Schneider+13 Eqs. A6-A7: for gamma ~ 0.5-0.7 and nu ~ 1, x_m ~ 1.5-2, so
        # e_m ~ 0.2 and p_m ~ 0.05, and Eq. 33 gives a3/R = 1/xi ~ 0.7-0.8: patches
        # at nu ~ 1 are markedly aspherical (cf. their Fig. 7).
        a3_r = ell.filter.a3(ell.radii[i]) / ell.radii[i]
        assert 0.6 < a3_r < 0.85

        # In dn/dm the shift R -> a3 largely cancels between dln(sigma^2)/dln(a3) and
        # dln(a3)/dln(m), leaving a ~3% effect at nu ~ 1 for CDM. This is consistent with
        # Schneider+13 Sec. 4.5: at z=0 the corrected model barely changes the CDM mass
        # function. Before the fix, the difference was ~1e-6.
        assert np.abs(ell.dndm[i] / sph.dndm[i] - 1) > 0.01

    def test_high_peak_limit(self):
        # Rare, high peaks are nearly spherical (BBKS; Schneider+13 Appendix A):
        # e_m ~ 1/(sqrt(5) gamma nu) -> 0, so a3 -> R and the two mass functions agree.
        ell, sph = self.mfs(0.0)
        a3_r = ell.filter.a3(ell.radii) / ell.radii
        assert ell.nu2[-1] > 25
        # More spherical with increasing nu (once nu dominates over the slow
        # variation of gamma with R).
        assert np.all(np.diff(a3_r[ell.nu2 > 1]) > 0)
        assert np.isclose(a3_r[-1], 1, atol=0.03)

        ratio = ell.dndm / sph.dndm
        hi = ell.nu2 > 25
        assert np.allclose(ratio[hi], 1, atol=0.05)

    def test_correction_depends_on_redshift(self):
        # At fixed mass, sigma(z) decreases with z so nu grows and the patches become
        # more spherical (Schneider+13 Fig. 7, z=0 vs z=4.4).
        ell, _ = self.mfs(0.0)
        a3_r0 = ell.filter.a3(ell.radii) / ell.radii
        ell.update(z=4.4)
        a3_r4 = ell.filter.a3(ell.radii) / ell.radii
        assert np.all(a3_r4 > a3_r0)
        i = np.argmin(np.abs(ell.m - 1e12))
        assert a3_r4[i] - a3_r0[i] > 0.05

    @pytest.mark.parametrize("key", ["delta_c", "sigma_scale"])
    def test_framework_args_not_in_filter_params(self, key):
        from hmf import MassFunction

        with pytest.raises(ValueError, match="cannot be set in filter_params"):
            MassFunction(filter_model="SharpKEllipsoid", filter_params={key: 1.0}, **self.kw).filter
