r"""A module containing various smoothing filter models.

Filters handle the calculation of the mass variance from the power
spectrum, via a window function. Subclasses of :class:`~BaseFilter` implement
specific window functions.

Besides the raw filter function itself, two quantities are of primary interest:
firstly the mass variance (see :meth:`sigma`), which appears in many cosmological
applications, and secondly its logarithmic derivative with mass, which appears in
the Press-Schechter formalism for the halo mass function.

To remain extensible and general, the methodology in these classes is to calculate the
latter quantity as

.. math:: \frac{d\ln\sigma}{d\ln m} = \frac{1}{2} \frac{d \ln \sigma^2}{d\ln R}
            \frac{d\ln R}{d\ln m}.

Each of the quantities on the right can be separately calculated, improving
extensibility.

The factor :math:`\frac{d\ln R}{d\ln m}` is typically 1/3, but this is not
necessarily the case for window functions of arbitrary shape.
"""

import warnings
from typing import ClassVar, override

import numpy as np
import scipy.integrate as intg
from scipy.interpolate import InterpolatedUnivariateSpline as Spline
from scipy.special import expit

from .._internals import _framework, _utils
from .._internals import _references as refs


def _overrides(obj, base: type, *names: str) -> bool:
    """Whether the class of ``obj`` overrides any of the methods ``names`` of ``base``."""
    cls = type(obj)
    return any(getattr(cls, name) is not getattr(base, name) for name in names)


@_framework.pluggable
class BaseFilter(_framework.Component):
    r"""
    Base class for Filter components.

    Filters handle the calculation of the mass variance from the power
    spectrum, via a window function. Subclasses of :class:`~BaseFilter` implement
    specific window functions.

    The general design is to specify all quantities in terms of length scales,
    rather than equivalent masses, but conversion methods are provided.

    Any explicit subclass need only specify `k_space`, `mass_to_radius`,
    `radius_to_mass` and `dw_dlnkr`, with `dlnr_dlnm` optional if the
    mass assignment is unconventional.

    Parameters
    ----------
    k : array_like
        Wavenumbers at which the power spectrum is defined.
    power : array_like
        The power spectrum at `k`.
    \*\*model_parameters : unpacked-dict
        As for any :class:`hmf._framework.Component` subclass, any particular
        parameters of the model may be passed to the constructor. Allowed
        parameters are found in the :attr:`~._defaults` attribute.

    Notes
    -----
    Besides the raw filter function itself, two quantities are of primary interest:
    firstly the mass variance (see :meth:`sigma`), which appears in many cosmological
    applications, and secondly its logarithmic derivative with mass, which appears in
    the Press-Schechter formalism for the halo mass function.

    To remain extensible and general, the methodology in this class is to calculate the
    latter quantity as

    .. math:: \frac{d\ln\sigma}{d\ln m} = \frac{1}{2} \frac{d \ln \sigma^2}{d\ln R}
              \frac{d\ln R}{d\ln m}.

    Each of the quantities on the right can be separately calculated, improving
    extensibility.

    The factor :math:`\frac{d\ln R}{d\ln m}` is typically 1/3, but this is not
    necessarily the case for window functions of arbitrary shape.
    """

    def __init__(self, k, power, **model_parameters):
        self.k = k
        self.power = power

        super().__init__(**model_parameters)

    def real_space(self, R, r):
        r"""
        Filter definition in real space.

        Parameters
        ----------
        R : float
            The smoothing scale

        r : array_like
            The radial co-ordinate
        """

    def k_space(self, kr):
        r"""
        Fourier-transform of the real-space filter.

        Parameters
        ----------
        kr : array_like
            The scales at which to return the filter function

        Returns
        -------
        w : array_like
            The filter in fourier space, ``len(kr)``
        """

    def mass_to_radius(self, m, rho_mean):
        r"""
        Return radius of a region of space given its mass.

        Parameters
        ----------
        m : array_like
            Masses
        rho_mean : float
            Mean density of the Universe.

        Returns
        -------
        r : array_like
            The corresponding radii to m

        Notes
        -----
        The units of `m` don't matter as long as they are consistent with `rho_mean`.
        """

    def radius_to_mass(self, r, rho_mean):
        r"""
        Return mass of a region of space given its radius.

        Parameters
        ----------
        r : array_like
            Radii
        rho_mean : float
            Mean density of the Universe.

        Returns
        -------
        m : float or array of floats
            The corresponding masses to r

        Notes
        -----
        The units of `r` don't matter as long as they are consistent with `rho_mean`.
        """

    def dw_dlnkr(self, kr):
        r"""
        Compute the derivative of the (fourier-transformed) filter with :math:`\ln(kr)`.

        Parameters
        ----------
        kr : array_like
            Scale(s) at which the derivative is evaluated.

        Notes
        -----
        In terms of :math:`\frac{dw^2}{dm}`, which is a commonly used
        quantity, this has the relationship

        .. math:: w\frac{dw}{d\ln r} = \frac{2}{r}\frac{dw^2}{dm}\frac{dm}{dr}.
        """

    def dlnss_dlnr(self, r):
        r"""
        Compute the derivative of the mass variance with radius.

        Parameters
        ----------
        r : array_like
            Radii

        Returns
        -------
        dlnss_dlnr : array_like
            The derivative of the mass variance with radius.

        Notes
        -----
        Given a prescription for how radius grows with mass (typically with
        a log-slope of 1/3, and set in :meth:`dlnr_dlnm`), this specifies
        the quantity :math:`\frac{d \ln \sigma^2}{d\ln m}`.

        The general formula is

        .. math:: \frac{d\ln \sigma^2}{d\ln R} = \frac{1}{\pi^2\sigma^2} \int_0^\infty
                  W(kR) \frac{dW(kR)}{d\ln(kR)} P(k)k^2 dk
        """
        if _overrides(self, BaseFilter, "sigma"):
            # A custom sigma must be respected, so the integrals can't be fused.
            s = self.sigma(r)
            rk = np.outer(r, self.k)
            w, dw = self._window_and_derivative(rk)
            return self._dlnss_dlnr_integral(w, dw, s)
        return self._fused_sigma_dlnss_dlnr(r)[1]

    def _window_and_derivative(self, kr):
        r"""Return :meth:`k_space` and :meth:`dw_dlnkr` evaluated at `kr`.

        Subclasses may override this to share work between the two (e.g. the
        trigonometric functions of the top-hat), as long as the result is identical
        to calling the two methods separately.
        """
        return self.k_space(kr), self.dw_dlnkr(kr)

    def _sigma_integral(self, w, order=0):
        """Square root of the order-th moment integral, given the window ``w(kR)``."""
        dlnk = np.log(self.k[1] / self.k[0])

        # we multiply by k because our steps are in logk.
        rest = self.power * self.k ** (3 + order * 2)
        integ = rest * w**2
        sigma = (0.5 / np.pi**2) * intg.simpson(integ, dx=dlnk, axis=-1)
        return np.sqrt(sigma)

    def _dlnss_dlnr_integral(self, w, dw, sigma):
        r"""The :math:`d\ln\sigma^2/d\ln R` integral given ``W``, ``dW/dln(kR)`` and sigma."""
        dlnk = np.log(self.k[1] / self.k[0])
        rest = self.power * self.k**3
        integ = w * dw * rest
        return intg.simpson(integ, dx=dlnk, axis=-1) / (np.pi**2 * sigma**2)

    def _fused_sigma_dlnss_dlnr(self, r):
        """Compute sigma and dlnss_dlnr from a single evaluation of the window."""
        rk = np.outer(r, self.k)
        w, dw = self._window_and_derivative(rk)
        s = self._sigma_integral(w)
        return s, self._dlnss_dlnr_integral(w, dw, s)

    def sigma_and_dlnss_dlnr(self, r):
        r"""
        Compute :meth:`sigma` and :meth:`dlnss_dlnr` together.

        The result is identical to calling the two methods separately, but the
        window function and its derivative are evaluated only once on the
        :math:`(R, k)` grid (when neither method is overridden by a subclass).

        Parameters
        ----------
        r : array_like
            Radii.

        Returns
        -------
        sigma : array_like
            The mass variance, :math:`\sigma(r)` (see :meth:`sigma`).
        dlnss_dlnr : array_like
            The log-derivative of the mass variance with radius.
        """
        if _overrides(self, BaseFilter, "sigma", "dlnss_dlnr"):
            return self.sigma(r), self.dlnss_dlnr(r)
        return self._fused_sigma_dlnss_dlnr(r)

    def sigma_and_dlnss_dlnm(self, r):
        r"""
        Compute :meth:`sigma` and :meth:`dlnss_dlnm` together.

        The result is identical to calling the two methods separately, but shares
        work between them where possible (see :meth:`sigma_and_dlnss_dlnr`).

        Parameters
        ----------
        r : array_like
            Radii.

        Returns
        -------
        sigma : array_like
            The mass variance, :math:`\sigma(r)` (see :meth:`sigma`).
        dlnss_dlnm : array_like
            The log-derivative of the mass variance with mass.
        """
        if _overrides(self, BaseFilter, "dlnss_dlnm"):
            return self.sigma(r), self.dlnss_dlnm(r)
        s, dlnss_dlnr = self.sigma_and_dlnss_dlnr(r)
        return s, dlnss_dlnr * self.dlnr_dlnm(r)

    def dlnr_dlnm(self, r):
        r"""
        Compute the derivative of log radius with log mass.

        For the usual :math:`m\propto r^3` mass assignment, this is just 1/3.

        Parameters
        ----------
        r : array_like
            Radii.
        """
        return 1.0 / 3.0

    def dlnss_dlnm(self, r):
        r"""
        Compute the logarithmic slope of mass variance with mass.

        This is an important quantity, and is used directly to calculate
        :math:`\frac{dn}{dm}`.

        Parameters
        ----------
        r : array_like
            Radii.
        """
        return self.dlnss_dlnr(r) * self.dlnr_dlnm(r)

    def sigma(self, r, order=0, rk=None):
        r"""
        Calculate the nth-moment of the smoothed density field, :math:`\sigma_n(r)`.

        .. note :: This is not :math:`\sigma_n^2(r)`!

        Parameters
        ----------
        r : float or array_like
            The radii of the spheres at which to calculate the nth moment.

        order : int, optional
            The order of the moment. Default 0 corresponds to common
            mass variance.

        Returns
        -------
        sigma : array_like
            The square root of the moment at `r`.

        Notes
        -----
        The general definition for the nth-moment of the smoothed density field is (see
        Bardeen et al. 1986, Eq 4.6c)

        .. math:: \sigma^2_n(R) = \frac{1}{2\pi^2} \int_0^\infty dk\ k^{2(1+n)}
                  P(k) W^2(kR)
        """
        if rk is None:
            rk = np.outer(r, self.k)

        return self._sigma_integral(self.k_space(rk), order)

    def nu2(self, r: np.ndarray, delta_c: float = 1.68647) -> np.ndarray:
        r"""
        Squared peak height, :math:`\nu^2 = \frac{\delta_c^2}{\sigma^2(r)}`.

        Parameters
        ----------
        r : array_like
            Radii

        delta_c : float, optional
            Critical overdensity for collapse.
        """
        return (delta_c / self.sigma(r)) ** 2

    def nu(self, r, delta_c=1.68647):
        r"""
        Deprecated: the *squared* peak height, :math:`\frac{\delta_c^2}{\sigma^2(r)}`.

        .. deprecated:: 3.7
            ``nu`` is :math:`\nu^2`, not the peak height :math:`\nu`. It will be
            removed in v4. Use :meth:`nu2` instead.

        Parameters
        ----------
        r : array_like
            Radii

        delta_c : float, optional
            Critical overdensity for collapse.
        """
        warnings.warn(
            "BaseFilter.nu is the *squared* peak height (delta_c/sigma)^2, not the peak "
            "height. It is deprecated and will be removed in v4. Use BaseFilter.nu2 for "
            "(delta_c/sigma)^2, or MassFunction.peak_height for delta_c/sigma.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.nu2(r, delta_c)


#: Alias of :class:`BaseFilter`, kept for backwards compatibility.
Filter = BaseFilter


@_utils.inherit_docstrings
class TopHat(BaseFilter):
    r"""
    Real-space top-hat window function.

    This class is based on :class:`~Filter`, which can be consulted for
    details of how to instantiate it.

    Notes
    -----
    This filter specifically implements the real-space filter:

    .. math:: F(r) = H(R-r)

    for a filter size of *R*, where *H* is the Heaviside step-function.

    Its fourier-transform is

    .. math:: W(x=kR) = 3\frac{\sin x - x\cos x}{x^3}.

    Furthermore the mass-assignment is

    .. math:: m(R) = \frac{4\pi}{3} R^3 \bar{\rho}

    and the derivative of the window function is

    .. math:: \frac{dW}{d\ln x}(x=kR) = \frac{1}{x^3}[9x\cos x + 3(x^2-3)\sin x].

    Both closed forms suffer catastrophic cancellation at small :math:`x`, so below
    :math:`x = 0.05` they are replaced by their Taylor series,

    .. math:: W(x) = 1 - \frac{x^2}{10} + \frac{x^4}{280} - \frac{x^6}{15120},

    .. math:: \frac{dW}{d\ln x} = -\frac{x^2}{5} + \frac{x^4}{70} - \frac{x^6}{2520}.

    This matters for power spectra truncated at high :math:`k` (e.g. warm dark matter),
    for which :math:`d\ln\sigma^2/d\ln R` at small :math:`R` comes entirely from
    :math:`kR \ll 1`.
    """

    @override
    def real_space(self, R, r):
        a = np.where(r < R, 1, 0)
        return np.where(r == R, 0.5, a)

    #: Below this value of :math:`x=kR`, the window and its derivative are evaluated
    #: from their Taylor series, since the closed forms lose precision to cancellation
    #: (the closed-form :math:`dW/d\ln x` has a relative error of ~1e-3 at x=1e-3 and
    #: is entirely wrong by x=1e-4). With terms up to :math:`x^6`, the relative error
    #: of either branch is below ~1e-9 everywhere.
    _series_threshold: ClassVar[float] = 0.05

    @classmethod
    def _window(cls, kr, sin, cos):
        """Top-hat window given ``sin(kr)`` and ``cos(kr)``, accurate at small ``kr``."""
        small = kr < cls._series_threshold
        x = np.where(small, 1.0, kr)
        x2 = kr**2
        series = 1 - x2 / 10 + x2**2 / 280 - x2**3 / 15120
        return np.where(small, series, (3 / x**3) * (sin - x * cos))

    @classmethod
    def _window_derivative(cls, kr, sin, cos):
        """Top-hat ``dW/dln(kr)`` given ``sin(kr)`` and ``cos(kr)``, accurate at small ``kr``."""
        small = kr < cls._series_threshold
        x = np.where(small, 1.0, kr)
        x2 = kr**2
        series = -x2 / 5 + x2**2 / 70 - x2**3 / 2520
        return np.where(small, series, (9 * x * cos + 3 * (x**2 - 3) * sin) / x**3)

    @override
    def k_space(self, kr):
        return self._window(kr, np.sin(kr), np.cos(kr))

    @override
    def mass_to_radius(self, m, rho_mean):
        return (3.0 * m / (4.0 * np.pi * rho_mean)) ** (1.0 / 3.0)

    @override
    def radius_to_mass(self, r, rho_mean):
        return 4 * np.pi * r**3 * rho_mean / 3

    @override
    def dw_dlnkr(self, kr):
        return self._window_derivative(kr, np.sin(kr), np.cos(kr))

    @override
    def _window_and_derivative(self, kr):
        if _overrides(self, TopHat, "k_space", "dw_dlnkr"):
            return super()._window_and_derivative(kr)

        # Same expressions as k_space and dw_dlnkr, sharing the trigonometric functions.
        sin, cos = np.sin(kr), np.cos(kr)
        return self._window(kr, sin, cos), self._window_derivative(kr, sin, cos)


@_utils.inherit_docstrings
class Gaussian(BaseFilter):
    r"""
    Gaussian window function.

    This class is based on :class:`~Filter`, which can be consulted for
    details of how to instantiate it.

    Notes
    -----
    The real-space filter is

    .. math:: F(r) = \frac{\exp(-r^2/2R^2)}{R^3 (2\pi)^{3/2}}

    for a filter scale of *R*.

    The fourier-transform of the filter is

    .. math:: W(x=kR) = \exp(-x^2/2).

    The mass-assignment is

    .. math:: m(R) = R^3(2\pi)^{3/2}\bar{\rho},

    and the derivative of the window function is

    .. math:: \frac{dW}{d\ln x}(x=kR) = -xW(x).
    """

    @override
    def real_space(self, R, r):
        return np.exp(-(r**2) / 2 / R**2) / (2 * np.pi) ** 1.5 / R**3

    @override
    def k_space(self, kr):
        return np.exp(-(kr**2) / 2.0)

    @override
    def mass_to_radius(self, m, rho_mean):
        return (m / rho_mean) ** (1.0 / 3.0) / np.sqrt(2 * np.pi)

    @override
    def radius_to_mass(self, r, rho_mean):
        return (2 * np.pi) ** 1.5 * r**3 * rho_mean

    @override
    def dw_dlnkr(self, kr):
        return -(kr**2) * self.k_space(kr)


@_utils.inherit_docstrings
class SharpK(BaseFilter):
    r"""
    Fourier-space top-hat window function.

    This class is based on :class:`~Filter`, which can be consulted for
    details of how to instantiate it.

    Notes
    -----
    The real-space filter is

    .. math:: F(r) = \frac{\sin(r/R) -(r/R)\cos(r/R)}{2\pi^2r^3},

    for a filter scale of *R*.

    The fourier-transform of the filter is

    .. math:: W(x=kR) = H(kR-1)

    where *H* is the Heaviside step-function. The mass-assignment is

    .. math:: m(R) = \frac{4\pi}{3}[cR]^3\bar{\rho},

    where *c* is a free parameter, typically c~2.5. The derivative of the window
    function is

    .. math:: \frac{dW}{d\ln x}(x=kR) = \delta_D(x-1),

    where :math:`\delta_D` is the Dirac delta. Furthermore, the derivative of the mass
    variance takes a particularly simple form in this filter:

    .. math:: \frac{d\ln \sigma^2}{d \ln R} = -\frac{P(1/R)}{2\pi^2\sigma^2(R)R^3}.
    """

    _defaults: ClassVar[dict[str, float]] = {"c": 2.5}

    @override
    def k_space(self, kr):
        a = np.where(kr > 1, 0, 1)
        return np.where(kr == 1, 0.5, a)

    @override
    def real_space(self, R, r):
        return (np.sin(r / R) - (r / R) * np.cos(r / R)) / (2 * np.pi**2 * r**3)

    @override
    def dw_dlnkr(self, kr):
        return np.where(kr == 1, 1.0, 0.0)

    @override
    def dlnss_dlnr(self, r):
        return self._dlnss_dlnr_given_sigma(r, self.sigma(r))

    def _dlnss_dlnr_given_sigma(self, r, sigma):
        power = self._power_interpolator()(-np.log(r))
        return -power / (2 * np.pi**2 * sigma**2 * r**3)

    def _power_interpolator(self):
        """Return P(ln k), interpolated in log-log space where possible."""
        if np.all(self.power > 0):
            spl = Spline(np.log(self.k), np.log(self.power))
            return lambda lnk: np.exp(spl(lnk))
        return Spline(np.log(self.k), self.power)

    @override
    def sigma_and_dlnss_dlnr(self, r):
        if _overrides(self, SharpK, "sigma", "dlnss_dlnr"):
            return super().sigma_and_dlnss_dlnr(r)
        sigma = self.sigma(r)
        return sigma, self._dlnss_dlnr_given_sigma(r, sigma)

    @override
    def mass_to_radius(self, m, rho_mean):
        return (1.0 / self.params["c"]) * (3.0 * m / (4.0 * np.pi * rho_mean)) ** (1.0 / 3.0)

    @override
    def radius_to_mass(self, r, rho_mean):
        return 4 * np.pi * (self.params["c"] * r) ** 3 * rho_mean / 3

    @override
    def sigma(self, r, order=0):
        r = np.atleast_1d(np.asarray(r, dtype=float))

        if self.k.max() < 1 / r.min():
            warnings.warn("Warning: Maximum r*k less than 1!", stacklevel=2)
        if self.k.min() >= 1 / r.max():
            raise ValueError(
                f"SharpK.sigma needs 1/r > k.min()={self.k.min():.4g}, got r={r.max():.4g}."
            )

        # The integral must end exactly at k = 1/r, or sigma 'jitters' with r. We
        # integrate in ln(k) on a uniform grid from k.min() to the cutoff, with P(k)
        # interpolated in log-log space. The grid depends only on r (not on its position
        # in the input array), and is at least as fine as the input k grid.
        lnkmin = np.log(self.k.min())
        dlnk = min(0.05, (np.log(self.k.max()) - lnkmin) / (len(self.k) - 1))
        power = self._power_interpolator()
        sigma = np.zeros(len(r))
        for i, rr in enumerate(r):
            lnkmax = np.log(min(self.k.max(), 1.0 / rr))
            n = max(50, int(np.ceil((lnkmax - lnkmin) / dlnk / 2)))
            lnk = np.linspace(lnkmin, lnkmax, 2 * n + 1)  # odd, for Simpson's rule
            integ = power(lnk) * np.exp((3 + 2 * order) * lnk)
            sigma[i] = (0.5 / (np.pi**2)) * intg.simpson(integ, x=lnk)

        return np.sqrt(sigma)


@_utils.inherit_docstrings
class SmoothK(BaseFilter):
    r"""
    Smooth-k window function of Leo et al. (2018).

    This class is based on :class:`~Filter`, which can be consulted for
    details of how to instantiate it.

    Parameters
    ----------
    k : array_like
        Wavenumbers at which the power spectrum is defined.
    power : array_like
        The power spectrum at `k`.
    \*\*model_parameters : unpacked-dict
        Model parameters ``beta`` (:math:`\hat{\beta}`, the steepness of the
        cut-off, must be positive) and ``c`` (:math:`\hat{c}`, the mass-assignment
        constant). Defaults are the best-fit values of Leo et al. (2018), section 5:
        ``beta=4.8`` and ``c=3.3``.

    Notes
    -----
    This filter was introduced by [1]_ (their eq. 4.1) as a smooth interpolation
    between the real-space top-hat and the sharp-k filter, for use with models whose
    linear power spectrum is truncated at small scales (e.g. warm dark matter).
    The fourier-space filter is

    .. math:: W(x=kR) = \frac{1}{1 + x^{\hat{\beta}}},

    with :math:`\hat{\beta} > 0`. As :math:`\hat{\beta}\rightarrow\infty` it tends to
    the sharp-k filter (:class:`SharpK`). The mass-assignment has the same form as
    for :class:`SharpK`:

    .. math:: m(R) = \frac{4\pi}{3}[\hat{c}R]^3\bar{\rho}.

    The derivative of the window function is

    .. math:: \frac{dW}{d\ln x} = -\hat{\beta}\frac{x^{\hat{\beta}}}
              {(1+x^{\hat{\beta}})^2} = -\hat{\beta}W(1-W).

    There is no closed form for the real-space filter, so :meth:`real_space`
    evaluates the inverse Fourier transform numerically with
    :func:`scipy.integrate.quad` (it converges for :math:`\hat{\beta} > 1`).

    Leo et al. (2018) pair this filter with the Sheth-Tormen mass function using
    :math:`q=1` rather than the usual :math:`q=0.707`. That value is *not* set
    automatically: pass ``hmf_params={"q": 1.0}`` (with ``hmf_model="ST"``) to
    :class:`~hmf.MassFunction` to reproduce their setup.

    References
    ----------
    .. [1] Leo M., Baugh C. M., Li B., Pascoli S., 2018, JCAP, 04, 010,
       arXiv:1801.02547.
    """

    references: ClassVar[tuple[str, ...]] = (refs.LEO18,)

    _defaults: ClassVar[dict[str, float]] = {"beta": 4.8, "c": 3.3}

    def _steepness_log(self, kr):
        """Return ``beta * ln(kr)``, which is ``-inf`` at ``kr = 0``."""
        kr = np.asarray(kr, dtype=float)
        with np.errstate(divide="ignore"):
            return self.params["beta"] * np.log(kr)

    @override
    def k_space(self, kr):
        # W = 1/(1 + x^beta) = expit(-beta ln x), which avoids overflow for large
        # beta*ln(x) and gives W=1 exactly at x=0.
        return expit(-self._steepness_log(kr))

    @override
    def dw_dlnkr(self, kr):
        # 1 - W = expit(beta ln x) is evaluated directly rather than as a difference,
        # which would lose all precision to cancellation where W is close to 1.
        z = self._steepness_log(kr)
        return -self.params["beta"] * expit(-z) * expit(z)

    @override
    def _window_and_derivative(self, kr):
        if _overrides(self, SmoothK, "k_space", "dw_dlnkr"):
            return super()._window_and_derivative(kr)
        z = self._steepness_log(kr)
        w = expit(-z)
        return w, -self.params["beta"] * w * expit(z)

    @override
    def real_space(self, R, r):
        r"""
        Filter definition in real space, computed numerically.

        Parameters
        ----------
        R : float
            The smoothing scale.
        r : array_like
            The radial co-ordinate. Must be positive.

        Returns
        -------
        f : array_like
            The real-space filter at `r`.

        Notes
        -----
        Evaluates

        .. math:: F(r) = \frac{1}{2\pi^2 R^3 y}\int_0^\infty
                  \frac{x\sin(xy)}{1+x^{\hat{\beta}}} dx,\qquad y = r/R,

        with a Fourier-weighted :func:`scipy.integrate.quad`. This requires
        :math:`\hat{\beta} > 1`.
        """
        beta = self.params["beta"]
        if beta <= 1:
            raise ValueError("SmoothK.real_space requires beta > 1 for convergence.")

        r = np.asarray(r, dtype=float)
        y = np.atleast_1d(r / R)
        out = np.empty_like(y)
        for i, yy in enumerate(y):
            integral = intg.quad(lambda x: x / (1 + x**beta), 0, np.inf, weight="sin", wvar=yy)[0]
            out[i] = integral / (2 * np.pi**2 * R**3 * yy)
        return out.reshape(r.shape)

    @override
    def mass_to_radius(self, m, rho_mean):
        return (1.0 / self.params["c"]) * (3.0 * m / (4.0 * np.pi * rho_mean)) ** (1.0 / 3.0)

    @override
    def radius_to_mass(self, r, rho_mean):
        return 4 * np.pi * (self.params["c"] * r) ** 3 * rho_mean / 3


@_utils.inherit_docstrings
class SharpKEllipsoid(SharpK):
    r"""
    Fourier-space top-hat window function with ellipsoidal correction.

    See Schneider, Smith, Reed 2013.

    Refer to :class:`~Filter` for more details.

    Parameters
    ----------
    k : array_like
        Wavenumbers at which the power spectrum is defined.
    power : array_like
        The power spectrum at `k`. It need not be normalised, or be at the redshift
        of interest: see `sigma_scale`.
    delta_c : float, optional
        Critical overdensity for collapse, used in the peak height that sets the
        ellipticity of the patches.
    sigma_scale : float, optional
        Factor converting ``self.sigma`` to the physical mass variance at the
        redshift of interest, i.e. the normalisation of `power` times the growth
        factor. The default of 1 assumes `power` is already the normalised power
        spectrum at that redshift.
    \*\*model_parameters : unpacked-dict
        Model parameters, see :attr:`~._defaults`.

    Notes
    -----
    The ellipticity of a patch depends on its peak height (Schneider et al. 2013,
    Appendix A), and therefore on the *physical* amplitude of the power spectrum and
    on redshift, unlike the other quantities computed by the filter, which are
    independent of the amplitude of the power. :class:`~hmf.MassFunction` builds
    its filter from the un-normalised :math:`z=0` power spectrum, and passes
    `delta_c` and `sigma_scale` so that :meth:`peak_height` is the physical one.
    """

    references: ClassVar[tuple[str, ...]] = (refs.SCHNEIDER13,)

    _defaults: ClassVar[dict[str, float]] = {"c": 2.0}

    def __init__(
        self,
        k,
        power,
        *,
        delta_c: float = 1.68647,
        sigma_scale: float = 1.0,
        **model_parameters,
    ):
        self.delta_c = delta_c
        self.sigma_scale = sigma_scale
        super().__init__(k, power, **model_parameters)

    def peak_height(self, r):
        r"""
        Physical peak height, :math:`\nu = \delta_c^2/\sigma^2(r)`, at the redshift of interest.

        This is :meth:`nu2` with :math:`\sigma` rescaled by `sigma_scale` and with the
        filter's `delta_c`. Schneider et al. 2013 define :math:`\nu` as the *square*
        of the ratio (their Eqs. 13, 20), and use the same :math:`\nu` in Eq. A6.

        Parameters
        ----------
        r : array_like
            Radii
        """
        return (self.delta_c / (self.sigma_scale * self.sigma(r))) ** 2

    def xm(self, g, v):
        """
        Peak of the distribution of x.

        Here, x is the sum of the eigenvalues of the inertia tensor (?) of an
        ellipsoidal peak, divided by the second spectral moment.

        Equation A6. in Schneider et al. 2013
        """
        top = 3 * (1 - g**2) + (1.1 - 0.9 * g**4) * np.exp(-g * (1 - g**2) * (g * v / 2) ** 2)
        bot = (3 * (1 - g**2) + 0.45 + (g * v / 2) ** 2) ** 0.5 + g * v / 2
        return g * v + top / bot

    def em(self, xm):
        """Compute the average ellipticity of a patch as a function of peak tensor."""
        return 1 / np.sqrt(5 * xm**2 + 6)

    def pm(self, xm):
        """Compute the average prolateness of a patch as a function of peak tensor."""
        return 30.0 / (5 * xm**2 + 6) ** 2

    def a3a1(self, e, p):
        """Compute the short:long axis ratio of an ellipsoid."""
        return np.sqrt((1 - 3 * e + p) / (1 + 3 * e + p))

    def a3a2(self, e, p):
        """Compute the short:medium axis ratio of an ellipsoid given its ellipticity/prolateness."""
        return np.sqrt((1 - 2 * p) / (1 + 3 * e + p))

    def gamma(self, r):
        """Bardeen et al. 1986 equation 6.17."""
        sig_0 = self.sigma(r)
        sig_1 = self.sigma(r, order=1)
        sig_2 = self.sigma(r, order=2)
        return sig_1**2 / (sig_0 * sig_2)

    def xi(self, pm, em):
        """
        Ellipsoid axis ratio correction factor.

        Computed from ellipticity and prolateness parameters, such that
        ``xi**3 = (a1/a3) * (a2/a3)``. Note that Eq. 33 of Schneider et al. 2013
        has a typo in the numerator (``3 p_m`` should be ``3 e_m``).
        """
        return ((1 + 3 * em + pm) ** 2 / (1 - 3 * em + pm) / (1 - 2 * pm)) ** (1.0 / 6.0)

    def a3(self, r):
        """Short-axis scale with ellipsoidal correction."""
        g = self.gamma(r)
        xm = self.xm(g, self.peak_height(r))
        em = self.em(xm)
        pm = self.pm(xm)
        return r / self.xi(pm, em)

    def r_a3(self, rmin, rmax):
        """
        Spline interpolant for radius-to-axis ratio relationship.

        Created from computed a3 values over the radius range.
        """
        r = np.logspace(np.log(rmin), np.log(rmax), 200, base=np.e)
        a3 = self.a3(r)
        return Spline(a3, r)

    @override
    def dlnss_dlnr(self, r):
        a3 = self.a3(r)
        sigma = self.sigma(a3)
        power = Spline(self.k, self.power)(1 / a3)
        return -power / (2 * np.pi**2 * sigma**2 * a3**3)

    @override
    def dlnr_dlnm(self, r):
        a3 = self.a3(r)
        xi = r / a3
        drda = Spline(a3, r).derivative()(a3)
        return xi / 3 / drda
