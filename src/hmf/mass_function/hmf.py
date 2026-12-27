"""
The primary module for user-interaction with the :mod:`hmf` package.

The module contains a single class, `MassFunction`, which wraps almost all the
functionality of :mod:`hmf` in an easy-to-use way.
"""

import copy
import warnings
from typing import Any, Self, override

import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline as Spline
from scipy.optimize import brentq

from .._internals._cache import (
    _clear_quantity_index,
    cached_quantity,
    hidden_loc,
    parameter,
)
from .._internals._framework import Component, get_mdl
from ..density_field import transfer
from ..density_field import transfer_models as tm
from ..density_field.filters import BaseFilter, SharpKEllipsoid, TopHat
from ..halos.mass_definitions import BaseMassDefinition as MassDef
from ..halos.mass_definitions import SOGeneric, SOMean
from . import fitting_functions as ff
from .integrate_hmf import hmf_integral_gtm as int_gtm

# Bounds of the k-grid used to estimate how much of sigma(R) is lost by truncating the
# user's k-range (see ``MassFunction._sigma_k_truncation_error``).
_LNK_COVERAGE_FLOOR = -20.0  # power at k < e^-20 h/Mpc is negligible for any sigma(R)
_KR_COVERAGE_CEIL = 1e3  # TopHat high-k tail beyond kR = 1e3 is < 1e-4 of sigma
_K_COVERAGE_RTOL = 0.01  # warn when the estimated error in sigma exceeds this


class _LogLogSpline:
    """A picklable cubic spline of ``ln y`` vs ``ln x``, taking and returning linear values."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self._spl = Spline(np.log(x), np.log(y), k=3)

    def __call__(self, x):
        return np.exp(self._spl(np.log(x)))


class MassFunction(transfer.Transfer):
    """
    An object containing all relevant quantities for the mass function.

    The purpose of this class is to calculate many quantities associated with
    the dark matter halo mass function (HMF). The class is initialized to form a
    cosmology and takes in various options as to how to calculate all
    further quantities.

    Most outputs are provided as ``@cached_quantity`` attributes for ease of
    access.

    Contains an :meth:`~update` method which can be passed arguments to update, in the
    most optimal manner. All output quantities are calculated only when needed
    (but stored after first calculation for quick access).

    In addition to the parameters directly passed to this class, others are available
    which are passed on to its superclass (:class:`Transfer`).
    To read a standard documented list of (all) available
    parameters, use :func:`~parameter_info`. If you want to just see the plain
    list of available parameters, use :func:`~get_all_parameters`. To see the
    actual defaults for each parameter, use :func:`get_all_parameter_defaults`.

    Parameters
    ----------
    Mmin
        The log10 of the minimum halo mass to compute quantities for (units Msun/h).
    Mmax
        The log10 of the minimum halo mass to compute quantities for (units Msun/h).
    dlog10m
        The resolution of the mass array (logarithmically spaced).
    hmf_model
        The HMF fitting function to use.
    hmf_params
        Parameters specific to the chosen HMF.
    mdef_model
        The mass definition model to use. By default, use the mass definition in which
        the chosen HMF was measured. If that does not exist, use ``SOMean(200)``. If set,
        this must be compatible with the halo definition used in measuring the chosen
        HMF -- unless ``disable_mass_conversion`` is set to False, in which case the
        HMF is automatically translated to a new mass definition.
    mdef_params
        Parameters specific to the mass definition model. Typically "overdensity" or
        "linking_length".
    delta_c
        The critical overdensity for collapse.
    filter_model
        A model to compute the

    Examples
    --------
    Since all parameters have reasonable defaults, the most obvious thing to do is

    >>> h = MassFunction()
    >>> h.dndm

    Many different parameters may be passed, both models and parameters of those models.
    For instance:

    >>> h = MassFunction(z=1.0,Mmin=8,hmf_model="SMT")
    >>> h.dndm

    Once instantiated, changing parameters should be done through the :meth:`update`
    method:

    >>> h.update(z=2)
    >>> h.dndm
    """

    #: Switch to turn off exceptions for mdef's not matching hmf_model
    ERROR_ON_BAD_MDEF = True

    def __init__(
        self,
        Mmin: float = 10.0,
        Mmax: float = 15.0,
        dlog10m: float = 0.01,
        hmf_model: str | ff.BaseFittingFunction = ff.Tinker08,
        hmf_params: dict[str, Any] | None = None,
        mdef_model: str | MassDef | None = None,
        mdef_params: dict | None = None,
        delta_c: float = 1.68647,
        filter_model: str | BaseFilter = TopHat,
        filter_params: dict | None = None,
        disable_mass_conversion: bool = True,
        **transfer_kwargs,
    ):
        # Call super init MUST BE DONE FIRST.
        super().__init__(**transfer_kwargs)

        # Set all given parameters.
        self.hmf_model = hmf_model
        self.Mmin = Mmin
        self.Mmax = Mmax
        self.dlog10m = dlog10m
        self.mdef_model = mdef_model
        self.mdef_params = mdef_params or {}
        self.delta_c = delta_c
        self.hmf_params = hmf_params or {}
        self.filter_model = filter_model
        self.filter_params = filter_params or {}
        self.disable_mass_conversion = disable_mass_conversion

    # ===========================================================================
    # PARAMETERS
    # ===========================================================================
    @override
    def validate(self):
        super().validate()
        if not self.Mmin < self.Mmax:
            raise ValueError(f"Mmin must be less than Mmax, got Mmin={self.Mmin}, Mmax={self.Mmax}")
        if len(self.m) == 0:
            raise ValueError(
                f"The mass vector is empty: no masses between Mmin={self.Mmin} and "
                f"Mmax={self.Mmax} with dlog10m={self.dlog10m}."
            )

        if self._sigma_k_truncation_error > _K_COVERAGE_RTOL:
            warnings.warn(
                f"The k-range [{self.k[0]:.3g}, {self.k[-1]:.3g}] h/Mpc does not cover the "
                f"filter at the extreme radii [{self.radii[0]:.3g}, {self.radii[-1]:.3g}] "
                f"Mpc/h: sigma(M) is in error by ~{100 * self._sigma_k_truncation_error:.1f}%. "
                "Decrease lnk_min / increase lnk_max, or narrow Mmin/Mmax.",
                UserWarning,
                stacklevel=2,
            )

        # Check whether the hmf component validates.
        self.hmf

    @parameter("res")
    def Mmin(self, val):
        r"""
        Minimum mass at which to perform analysis [units :math:`\log_{10}M_\odot h^{-1}`].

        :type: float
        """
        return val

    @parameter("res")
    def Mmax(self, val):
        r"""
        Maximum mass at which to perform analysis [units :math:`\log_{10}M_\odot h^{-1}`].

        :type: float
        """
        return val

    @parameter("res")
    def dlog10m(self, val) -> float:
        """
        log10 interval between mass bins.

        :type: float
        """
        return val

    @parameter("switch")
    def disable_mass_conversion(self, val) -> bool:
        """Disable converting mass function from builtin definition to that provided.

        :type: bool
        """
        return bool(val)

    @parameter("model")
    def filter_model(self, val):
        """
        A model for the window/filter function.

        :type: :class:`hmf.filters.Filter` subclass
        """
        return get_mdl(val, "BaseFilter")

    @parameter("param")
    def filter_params(self, val):
        """
        Model parameters for `filter_model`.

        :type: dict
        """
        return val

    @parameter("param")
    def delta_c(self, val):
        r"""
        The critical overdensity for collapse, :math:`\delta_c`.

        :type: float
        """
        try:
            val = float(val)
        except ValueError as e:
            raise ValueError(f"delta_c must be a number, got {val!r}") from e

        if val <= 0:
            raise ValueError(f"delta_c must be > 0, got {val}")
        if val > 10.0:
            raise ValueError(f"delta_c must be ≤ 10, got {val}")

        return val

    @parameter("model")
    def hmf_model(self, val):
        r"""
        A model to use as the fitting function :math:`f(\sigma)`.

        :type: str or `hmf.fitting_functions.FittingFunction` subclass
        """
        if val is None:
            return val
        return get_mdl(val, "BaseFittingFunction")

    @parameter("param")
    def hmf_params(self, val):
        """
        Model parameters for `hmf_model`.

        :type: dict
        """
        return val

    @parameter("model")
    def mdef_model(self, val):
        """
        A model to use as the mass definition.

        :type: str or :class:`hmf.halos.mass_definitions.MassDefinition` subclass
        """
        if val is None or (isinstance(val, str) and val.lower() == "none"):
            return None
        return get_mdl(val, "BaseMassDefinition")

    @parameter("param")
    def mdef_params(self, val):
        """
        Model parameters for `mdef_model`.

        :type: dict.
        """
        return val

    # --------------------------------  PROPERTIES ------------------------------
    @cached_quantity
    def mean_density(self):
        """Mean density of universe at redshift z."""
        return self.mean_density0 * (1 + self.z) ** 3

    @cached_quantity
    def mdef(self) -> MassDef:
        """The halo mass-definition model instance.

        Default mass definition is the one the chosen hmf model was measured with.
        """
        if self.mdef_model is None:
            # Get the default from the mass function definition
            mdef = self.hmf_model.get_measured_mdef()

            # Generic SO definitions, like in Tinker08, which can natively support
            # any SO definition, also provide a "preferred" definition to use as
            # the default.
            if isinstance(mdef, SOGeneric):
                mdef = mdef.preferred

            if mdef is None:
                # Some mass functions don't have any set mass definition (eg. PS)
                mdef = SOMean(**self.mdef_params)
            elif self.mdef_params:
                # Update the actual parameters if the user has supplied any explicitly.
                mdef.params.update(self.mdef_params)
        else:
            mdef = self.mdef_model(**self.mdef_params)

            # Note we need to do the != in this order so that SOGeneric can compare.
            if self.hmf_model.get_measured_mdef() != mdef:
                if self.disable_mass_conversion and self.ERROR_ON_BAD_MDEF:
                    raise ValueError(
                        f"Your input mass definition '{mdef}' does not match the mass "
                        f"definition in which the hmf fit {self.hmf_model.__name__} was "
                        f"measured: '{self.hmf_model.get_measured_mdef()}' Either allow "
                        f"automatic mass conversion by setting `disable_mass_conversion=False, "
                        "or use the correct mass definition."
                    )
                extra_msg = (
                    "The mass function will be "
                    "converted to your input definition, "
                    "but note that some properties do not survive the conversion, eg. "
                    "the integral of the hmf over mass yielding the total mean density."
                )

                warnings.warn(
                    f"Your input mass definition '{mdef}' does not match the mass "
                    f"definition in which the hmf fit {self.hmf_model.__name__} was measured:"
                    f"'{self.hmf_model.get_measured_mdef()}'. "
                    f"{extra_msg if not self.disable_mass_conversion else ''}",
                    stacklevel=2,
                )

        return mdef

    @cached_quantity
    def hmf(self):
        """Instantiated model for the hmf fitting function."""
        return self.hmf_model(
            m=self.m,
            nu2=self.nu2,
            z=self.z,
            mass_definition=self.mdef,
            cosmo=self.cosmo,
            delta_c=self.delta_c,
            n_eff=self.n_eff,
            **self.hmf_params,
        )

    @cached_quantity
    def filter(self):
        r"""Instantiated model for filter/window functions.

        Note that this filter is *not* normalised -- i.e. the output of `filter.sigma(8)`
        will not be the input `sigma_8`.

        Filters whose shape depends on the physical peak height (i.e.
        :class:`~hmf.density_field.filters.SharpKEllipsoid`) are also given
        :attr:`delta_c` and the factor converting their :math:`\sigma` to the
        normalised :math:`\sigma` at redshift `z`.
        """
        kwargs = {}
        if issubclass(self.filter_model, SharpKEllipsoid):
            if clash := {"delta_c", "sigma_scale"} & set(self.filter_params):
                raise ValueError(
                    f"{sorted(clash)} cannot be set in filter_params: the filter's delta_c "
                    "and sigma_scale are set by the MassFunction (use its delta_c instead)."
                )
            kwargs = {
                "delta_c": self.delta_c,
                "sigma_scale": self._normalisation * self.growth_factor,
            }
        return self.filter_model(self.k, self._unnormalised_power, **kwargs, **self.filter_params)

    @cached_quantity
    def halo_overdensity_mean(self):
        """The halo overdensity with respect to the mean background."""
        return self.mdef.halo_overdensity_mean(self.z, self.cosmo)

    @cached_quantity
    def halo_overdensity_crit(self):
        """The halo overdensity with respect to the critical density."""
        return self.mdef.halo_overdensity_crit(self.z, self.cosmo)

    @cached_quantity
    def normalised_filter(self):
        """A normalised filter, such that filter.sigma(8) == sigma8."""
        return self.filter_model(self.k, self.power, **self.filter_params)

    @cached_quantity
    def m(self):
        """Halo masses (defined via ``mdef``)."""
        return 10 ** np.arange(self.Mmin, self.Mmax, self.dlog10m)

    @cached_quantity
    def _unn_sigma0_and_dlnss_dlnm(self):
        """Un-normalised mass variance at z=0 and its log-slope, computed together."""
        return self.filter.sigma_and_dlnss_dlnm(self.radii)

    @cached_quantity
    def _unn_sigma0(self):
        """Un-normalised mass variance at z=0."""
        return self._unn_sigma0_and_dlnss_dlnm[0]

    @cached_quantity
    def _sigma_k_truncation_error(self) -> float:
        r"""Estimated fractional error in :math:`\sigma` at the extreme radii from the k-range.

        The power spectrum is extended (with the same ``dlnk``) down to
        :math:`\ln k = -20` and up to :math:`kR_{\rm min} = 10^3`, and :math:`\sigma` at
        the smallest and largest radii is compared between the extended and user grids.
        Outside the user's range, the power spectrum takes the shape of a BBKS
        (no-baryon) transfer function, rescaled to match :attr:`_unnormalised_power` at
        each boundary. This avoids re-evaluating the (possibly expensive, e.g. CAMB)
        transfer model, and handles any transfer model or power-spectrum modification
        (e.g. WDM) approximately, which is sufficient for a percent-level check.
        """
        lnk = np.log(self.k)
        dlnk = lnk[1] - lnk[0]
        r = np.array([self.radii.min(), self.radii.max()])

        n_lo = max(int(np.ceil((lnk[0] - _LNK_COVERAGE_FLOOR) / dlnk)), 0)
        n_hi = max(int(np.ceil((np.log(_KR_COVERAGE_CEIL / r[0]) - lnk[-1]) / dlnk)), 0)
        if n_lo == 0 and n_hi == 0:
            return 0.0

        shape = tm.BBKS(self.cosmo, use_liddle_baryons=False)

        def tail(lnk_tail, i_boundary, p_boundary):
            # lnk_tail[i_boundary] is the edge of the user grid, where the extrapolated
            # power is matched to p_boundary (that point is then dropped by the caller).
            p = np.exp(self.n * lnk_tail + 2 * shape.lnt(lnk_tail))
            return p * p_boundary / p[i_boundary]

        p_ext = self._unnormalised_power
        if n_lo:
            lnk_lo = lnk[0] + dlnk * np.arange(-n_lo, 1)
            p_ext = np.concatenate([tail(lnk_lo, -1, p_ext[0])[:-1], p_ext])
        if n_hi:
            lnk_hi = lnk[-1] + dlnk * np.arange(0, n_hi + 1)
            p_ext = np.concatenate([p_ext, tail(lnk_hi, 0, p_ext[-1])[1:]])

        k_ext = np.exp(lnk[0] + dlnk * np.arange(-n_lo, len(lnk) + n_hi))
        full = self.filter_model(k_ext, p_ext, **self.filter_params).sigma(r)
        return float(np.max(np.abs(self.filter.sigma(r) / full - 1)))

    @cached_quantity
    def _sigma_0(self):
        r"""The normalised mass variance at z=0 :math:`\sigma`."""
        return self._normalisation * self._unn_sigma0

    @cached_quantity
    def sigma8_z(self):
        """sigma(8) at redshif z."""
        return self.normalised_filter.sigma(8.0)

    @cached_quantity
    def radii(self):
        """The radii corresponding to the masses `m`.

        Note that these are not the halo radii -- they are the radii containing mass
        m given a purely background density.
        """
        return self.filter.mass_to_radius(self.m, self.mean_density0)

    @cached_quantity
    def _dlnsdlnm(self):
        r"""
        The value of :math:`\left|\frac{\d \ln \sigma}{\d \ln m}\right|`, ``len=len(m)``.

        Notes
        -----
        .. math:: frac{d\ln\sigma}{d\ln m} = \frac{3}{2\sigma^2\pi^2R^4}\int_0^\infty
                  \frac{dW^2(kR)}{dM}\frac{P(k)}{k^2}dk
        """
        return 0.5 * self._unn_sigma0_and_dlnss_dlnm[1]

    @cached_quantity
    def sigma(self):
        """The sqrt of the mass variance at `z`, ``len=len(m)``."""
        return self._sigma_0 * self.growth_factor

    @cached_quantity
    def peak_height(self):
        r"""The peak height, :math:`\nu = \delta_c/\sigma`, ``len=len(m)``.

        This is the same :math:`\nu` as the fitting function's ``hmf.nu``.
        """
        return self.delta_c / self.sigma

    @cached_quantity
    def nu2(self):
        r"""The squared peak height, :math:`\nu^2 = \left(\frac{\delta_c}{\sigma}\right)^2`, ``len=len(m)``."""  # noqa: E501
        return self.peak_height**2

    @property
    def nu(self):
        r"""Deprecated: the *squared* peak height, :math:`(\delta_c/\sigma)^2`.

        .. deprecated:: 3.7
            ``nu`` is :math:`\nu^2`, not the peak height :math:`\nu`. It will be
            removed in v4. Use :attr:`nu2` for :math:`\nu^2`, or
            :attr:`peak_height` for :math:`\nu = \delta_c/\sigma`.
        """
        warnings.warn(
            "MassFunction.nu is the *squared* peak height (delta_c/sigma)^2, not the "
            "peak height. It is deprecated and will be removed in v4. Use "
            "MassFunction.nu2 for (delta_c/sigma)^2, or MassFunction.peak_height for "
            "delta_c/sigma.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.nu2

    @cached_quantity
    def nu_fn(self):
        r"""
        The squared peak height as a callable function of mass.

        A spline of :attr:`nu2`, :math:`\nu^2 = \left(\frac{\delta_c}{\sigma}\right)^2`,
        against ``m``.

        The spline is a cubic in :math:`\ln m`-:math:`\ln \nu^2` space, in which
        :math:`\nu^2(m)` is close to a power law, so interpolation is accurate between
        the grid points. It extrapolates (as a cubic in log-log space) outside ``m``.
        """
        return _LogLogSpline(self.m, self.nu2)

    @cached_quantity
    def mass_nonlinear(self):
        r"""The nonlinear mass, :math:`\nu(M_\star) = 1`.

        This is found by root-finding :math:`\sigma(M_\star) = \delta_c` directly on the
        filter, so it does not need to lie within the mass grid ``m``.

        Raises
        ------
        ValueError
            If :math:`\nu = 1` is not reached for any radius supported by the k grid.
        """
        return self.filter.radius_to_mass(self._radius_nonlinear, self.mean_density0)

    @cached_quantity
    def _radius_nonlinear(self) -> float:
        r"""Lagrangian radius at which :math:`\sigma(R) = \delta_c`."""
        scale = self._normalisation * self.growth_factor

        def lnsig_over_dc(lnr):
            return np.log(scale * self.filter.sigma(np.exp(lnr))[0] / self.delta_c)

        # sigma(R) decreases monotonically with R. Try to bracket the root with the mass
        # grid first, and fall back to the widest range of radii the k grid supports.
        lnr_grid = np.log(self.radii)
        lo, hi = lnr_grid.min(), lnr_grid.max()
        if lnsig_over_dc(lo) < 0:
            lo = -np.log(self.k.max()) + 1e-8
        if lnsig_over_dc(hi) > 0:
            hi = -np.log(self.k.min()) - 1e-8

        f_lo, f_hi = lnsig_over_dc(lo), lnsig_over_dc(hi)
        if not (f_lo >= 0 >= f_hi):
            raise ValueError(
                "Cannot find the nonlinear mass (sigma = delta_c): sigma ranges from "
                f"{np.exp(f_lo) * self.delta_c:.4g} to {np.exp(f_hi) * self.delta_c:.4g} over "
                "the radii supported by the k grid. Extend lnk_min/lnk_max."
            )
        return float(np.exp(brentq(lnsig_over_dc, lo, hi, xtol=1e-12, rtol=1e-12)))

    @cached_quantity
    def lnsigma(self):
        """Natural log of inverse mass variance, ``len=len(m)``."""
        return np.log(1 / self.sigma)

    @cached_quantity
    def n_eff(self):
        """
        Effective spectral index at scale of halo radius, ``len=len(m)``.

        Notes
        -----
        This function, and any derived quantities, can show small non-physical
        'wiggles' at the 0.1% level, if too coarse a grid in ln(k) is used. If
        applications are sensitive at this level, please use a very fine k-space
        grid.

        Uses eq. 42 in Lukic et. al 2007.
        """
        return -3.0 * (2.0 * self._dlnsdlnm + 1.0)

    @cached_quantity
    def n_eff_at_collapse(self):
        r"""Effective spectral index at the scale of the nonlinear mass, :math:`\nu = 1`.

        Evaluated directly from the filter at the radius of :attr:`mass_nonlinear`
        (which need not lie within ``m``), using eq. 42 of Lukic et al. (2007), as for
        :attr:`n_eff`.

        Raises
        ------
        ValueError
            If :math:`\nu = 1` is not reached for any radius supported by the k grid.
        """
        # Some filters (e.g. SharpKEllipsoid) need several radii to evaluate the slope,
        # so use a small grid centred on R_nl and take its central value.
        r = self._radius_nonlinear * np.exp(np.linspace(-0.1, 0.1, 11))
        return float(-3.0 * (self.filter.dlnss_dlnm(r)[5] + 1.0))

    @cached_quantity
    def fsigma(self):
        r"""The multiplicity function, :math:`f(\sigma)`, for `hmf_model`. ``len=len(m)``."""
        return self.hmf.fsigma

    @cached_quantity
    def dndm(self):
        r"""The number density of haloes, ``len=len(m)``.

        Units: :math:`h^4 M_\odot^{-1} Mpc^{-3}`].
        """
        if self._mass_conversion_active:
            return self._converted_dndm

        # if self.z2 is None:  # #This is normally the case
        dndm = self.fsigma * self.mean_density0 * np.abs(self._dlnsdlnm) / self.m**2
        if isinstance(self.hmf, ff.Behroozi):
            ngtm_tinker = self._gtm(dndm)

            # THe Behroozi paper corrections assume masses in Msun, not Msun/h
            dndm = self.hmf._modify_dndm(
                self.m / self.cosmo.h, dndm, self.z, ngtm_tinker, h=self.cosmo.h
            )

        return dndm

    @property
    def _mass_conversion_active(self) -> bool:
        """Whether :attr:`dndm` is converted from the fit's measured mass definition."""
        return (
            self.hmf.measured_mass_definition is not None
            and self.hmf.measured_mass_definition != self.mdef
            and not self.disable_mass_conversion
        )

    @cached_quantity
    def _converted_dndm(self):
        r"""The mass function in ``mdef``, converted from the fit's measured definition.

        Masses in ``mdef``, :math:`M`, map one-to-one onto masses in the fit's measured
        definition, :math:`M'(M)` (via an NFW profile, see
        :meth:`~hmf.halos.mass_definitions.BaseMassDefinition.change_definition`). Number
        conservation then gives

        .. math:: \frac{dn}{dM}(M) = \frac{dn'}{dM'}\big(M'(M)\big) \frac{dM'}{dM},

        so the fit is evaluated at :math:`M'(M)` (with :math:`\sigma`, its slope and
        :math:`n_{\rm eff}` computed at those masses), and multiplied by the Jacobian.
        """
        measured = self.hmf.measured_mass_definition

        # this uses NFW, but we can change that in halomod.
        m_meas = self.mdef.change_definition(self.m, measured, z=self.z, cosmo=self.cosmo)[0]

        # The NFW mapping M'(M) is smooth, so its log-slope is well-estimated by finite
        # differences on the (log-uniform) mass grid.
        dlnmeas_dlnm = np.gradient(np.log(m_meas), np.log(self.m))
        jacobian = dlnmeas_dlnm * m_meas / self.m

        # sigma and its slope at the measured-definition masses, computed directly from the
        # filter (as for the main grid) rather than interpolated, so that masses outside
        # the user's grid are handled without extrapolation.
        radii = self.filter.mass_to_radius(m_meas, self.mean_density0)
        unn_sigma, dlnss_dlnm = self.filter.sigma_and_dlnss_dlnm(radii)
        sigma = self._normalisation * unn_sigma * self.growth_factor
        dlnsdlnm = 0.5 * dlnss_dlnm

        fit = self.hmf_model(
            m=m_meas,
            nu2=(self.delta_c / sigma) ** 2,
            z=self.z,
            mass_definition=measured,
            cosmo=self.cosmo,
            delta_c=self.delta_c,
            n_eff=-3.0 * (2.0 * dlnsdlnm + 1.0),
            **self.hmf_params,
        )

        dndm_meas = fit.fsigma * self.mean_density0 * np.abs(dlnsdlnm) / m_meas**2

        if isinstance(fit, ff.Behroozi):
            # The correction needs the cumulative Tinker mass function in the measured
            # definition at m_meas, which by number conservation equals the cumulative
            # converted mass function at m.
            ngtm_tinker = self._gtm(dndm_meas * jacobian)
            dndm_meas = fit._modify_dndm(m_meas / self.cosmo.h, dndm_meas, self.z, ngtm_tinker)

        return dndm_meas * jacobian

    @cached_quantity
    def dndlnm(self):
        r"""The differential mass function in terms of natural log of `m`, ``len=len(m)``.

        Units: :math:`h^3 Mpc^{-3}`
        """
        return self.m * self.dndm

    @cached_quantity
    def dndlog10m(self):
        r"""The differential mass function in terms of log of `m`, ``len=len(m)``.

        Units: :math:`h^3 Mpc^{-3}`
        """
        return self.m * self.dndm * np.log(10)

    def _gtm(self, dndm, mass_density=False):
        """
        Calculate number or mass density above mass thresholds in `m`.

        This function is here, separate from the properties, due to its need
        of being passed ``dndm`` in the case of the :class:`~fitting_functions.Behroozi`
        fit only, in which case an infinite recursion would occur otherwise.

        Parameters
        ----------
        dndm : array_like, ``len(self.m)``
            Should usually just be exactly :attr:`dndm`, except in Behroozi fit.

        mass_density : bool, ``False``
            Whether to get the mass density, or number density.
        """
        # Get required local variables
        size = len(dndm)
        m = self.m
        # If the highest mass is very low, we try calculating it to higher masses
        # The dlog10m is NOT CHANGED, so the input needs to be finely spaced.
        # If the top value of dndm is NaN, don't try calculating higher masses.
        if (m[-1] < 10**16.5 and not np.isnan(dndm[-1]) and dndm[-1] != 0) and not isinstance(
            self.hmf, ff.Behroozi
        ):
            m_ext, dndm_ext = self._gtm_extension_dndm()
            dndm = np.concatenate((dndm, dndm_ext))
            m = np.concatenate((m, m_ext))

        ngtm = int_gtm(m[dndm > 0], dndm[dndm > 0], mass_density)

        # We need to set ngtm back in the original length vector with nans where
        # they were originally
        if len(ngtm) < len(m):  # Will happen if some dndlnm are NaN
            ngtm_temp = np.zeros(len(dndm))
            ngtm_temp[dndm > 0] = ngtm
            ngtm = ngtm_temp

        # Since ngtm may have been extended, we cut it back
        return ngtm[:size]

    def _copy_framework(self, *shared: Component) -> Self:
        """A deep copy of this framework that can be made while evaluating a quantity.

        Any components in ``shared`` are not copied, but used by both frameworks.
        """
        new = copy.deepcopy(self, {id(component): component for component in shared})
        # Forget any quantities that were mid-evaluation on self when copied
        # (e.g. ngtm): they will never finish on the copy.
        for name in list(getattr(new, hidden_loc(new, "active_q"))):
            _clear_quantity_index(new, name)
        return new

    def _gtm_extension_dndm(self):
        """Masses and ``dndm`` above the top of ``m``, up to 1e18, for :meth:`_gtm`.

        These come from a copy of this framework with ``Mmin=log10(m[-1]) + dlog10m``
        and ``Mmax=18``, so every quantity in the chain to ``dndm`` (including any
        overridden by a subclass) is computed exactly as for ``m``. The copy is made
        once and kept: on later calls its parameters are synced with this framework's,
        so its cache only recomputes what changed (e.g. not the z-independent sigma
        when only z changes).
        """
        ext = self.__dict__.get("_gtm_extension_framework")
        if ext is None:
            ext = self._gtm_extension_framework = self._copy_framework()

        params = {
            name: getattr(self, name)
            for name in self.get_all_parameter_names()
            if name not in ("Mmin", "Mmax")
        }
        ext.update(Mmin=np.log10(self.m[-1]) + self.dlog10m, Mmax=18, **params)
        return ext.m, ext.dndm

    @cached_quantity
    def ngtm(self):
        r"""
        The cumulative mass function above `m`, ``len=len(m)`` [units :math:`h^3 Mpc^{-3}`].

        In the case that `m` does not extend to sufficiently high masses, this
        routine will auto-generate ``dndm`` for an extended mass range.

        In the case of the ff.Behroozi fit, it is impossible to auto-extend the mass
        range except by the power-law fit, thus one should be careful to supply
        appropriate mass ranges in this case.
        """
        return self._gtm(self.dndm)

    @cached_quantity
    def rho_gtm(self):
        r"""
        Mass density in haloes `>m`, ``len=len(m)`` [units :math:`M_\odot h^2 Mpc^{-3}`].

        In the case that `m` does not extend to sufficiently high masses, this
        routine will auto-generate ``dndm`` for an extended mass range.

        In the case of the ff.Behroozi fit, it is impossible to auto-extend the mass
        range except by the power-law fit, thus one should be careful to supply
        appropriate mass ranges in this case.
        """
        return self._gtm(self.dndm, mass_density=True)

    @cached_quantity
    def rho_ltm(self):
        r"""
        Mass density in haloes `<m`, ``len=len(m)`` [units :math:`M_\odot h^2 Mpc^{-3}`].

        .. note :: As of v1.6.2, this assumes that the entire mass density of
                   halos is encoded by the ``mean_density0`` parameter (ie. all
                   mass is found in halos). This is not explicitly true of all
                   fitting functions (eg. Warren), in which case the definition
                   of this property is somewhat inconsistent, but will still
                   work.

        In the case that `m` does not extend to sufficiently high masses, this
        routine will auto-generate ``dndm`` for an extended mass range.

        In the case of the ff.Behroozi fit, it is impossible to auto-extend the mass
        range except by the power-law fit, thus one should be careful to supply
        appropriate mass ranges in this case.
        """
        return self.mean_density0 - self.rho_gtm

    @cached_quantity
    def how_big(self):
        r"""
        Expected simulation volume per halo.

        Size of simulation volume in which to expect one halo of mass m
        (with 95% probability), in units :math:`Mpch^{-1}`, with length ``len(m)``.

        """
        return (0.366362 / self.ngtm) ** (1.0 / 3.0)
