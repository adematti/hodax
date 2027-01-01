"""Mean numbers of centrals and satellites of a halo, differentiable with respect to the HOD parameters."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, erfc


class Occupation(NamedTuple):
    """
    Mean numbers of galaxies of a halo.

    Parameters
    ----------
    ncen : array
        Mean number of centrals, which is the probability to have one.
    nsat : array
        Mean number of satellites. With conformity, this is the one of the halos without a central galaxy.
    nsat_conformity : array, optional
        Mean number of satellites of the halos with a central galaxy (default: ``nsat``, there is no conformity).
    nsat_others : dict, optional
        Mean number of satellites of the halos whose central galaxy belongs to another tracer, given by its name (default: ``nsat``).
        It matters when :func:`compute_correlation2` and :func:`compute_density` are given several tracers.
    """
    ncen: jax.Array
    nsat: jax.Array
    nsat_conformity: jax.Array = None
    nsat_others: dict = None


def _get_mass_shifts(params, properties):
    # Assembly bias shifts the characteristic mass of the centrals by the first parameter times the property, and that of the satellites by the second one
    shift_central, shift_satellite = 0., 0.
    for name, central, satellite in [('deltac', 'Acent', 'Asat'), ('fenv', 'Bcent', 'Bsat')]:
        if properties is None or name not in properties:
            if central in params or satellite in params: raise ValueError(f'{central} and {satellite} need the halo property {name}')
        else:
            shift_central = shift_central + params.get(central, 0.) * properties[name]
            shift_satellite = shift_satellite + params.get(satellite, 0.) * properties[name]
    return shift_central, shift_satellite


def _power_law_satellites(logmass, logM_cut, logM1, alpha, kappa, width=None):

    def get_power(logmass, alpha):
        # Mass above the satellite threshold, in units of M1. The double where keeps the gradient finite below the threshold.
        excess = 10.**(logmass - logM1) - kappa * 10.**(logM_cut - logM1)
        above = excess > 0.
        return jnp.where(above, jnp.where(above, excess, 1.)**alpha, 0.)

    if width is None: return get_power(logmass, alpha)
    # Mean over the masses of the interval
    lower, upper = logmass - width / 2., logmass + width / 2.
    return (get_power(upper, alpha + 1.) - get_power(lower, alpha + 1.)) / ((alpha + 1.) * (10.**(upper - logM1) - 10.**(lower - logM1)))


def zheng07(params, logmass, properties=None, modulate_satellites=True):
    """
    Occupation of Zheng et al. 2007 (arXiv:astro-ph/0703457), with the assembly bias of AbacusHOD (arXiv:2110.11412).

    Parameters
    ----------
    params : dict
        HOD parameters 'logM_cut', 'logM1', 'sigma', 'alpha', 'kappa'. The assembly bias parameters, 0 by default, are
        'Acent', 'Asat' for the property 'deltac', and 'Bcent', 'Bsat' for the property 'fenv'.
        The number of satellites is averaged over an interval of halo mass of width 'width' in log10, if it is given. With the width of the cells of a table,
        the predictions are smooth functions of the threshold of the satellites, 'kappa' times 10**'logM_cut', even if 'alpha' is small.
    logmass : array
        Logarithm (base 10) of the halo mass, in Msun/h.
    properties : dict, optional
        Secondary properties of the halos, 'deltac' and 'fenv', ranked in [-0.5, 0.5].
    modulate_satellites : bool, default=True
        Multiply the number of satellites by the number of centrals, as the LRG slot of AbacusHOD does (the QSO slot does not).

    Returns
    -------
    occupation : Occupation
    """
    shift_central, shift_satellite = _get_mass_shifts(params, properties)
    logM_cut = params['logM_cut'] + shift_central
    ncen = 0.5 * erfc((logM_cut - logmass) / (jnp.sqrt(2.) * params['sigma']))
    nsat = _power_law_satellites(logmass, logM_cut, params['logM1'] + shift_satellite, params['alpha'], params['kappa'], width=params.get('width'))
    if modulate_satellites:
        nsat = nsat * ncen
    return Occupation(ncen, nsat)


def high_mass_quenched(params, logmass, properties=None):
    """
    Occupation of emission line galaxies of Alam et al. 2020 (arXiv:1910.05095), with the conformity of AbacusHOD.

    Parameters
    ----------
    params : dict
        HOD parameters 'logM_cut', 'sigma', 'gamma', 'p_max', 'Q' of the centrals, 'logM1', 'alpha', 'kappa', 'A_s' of the satellites.
        For the halos which have a central galaxy, 'logM1_EE' and 'alpha_EE' replace 'logM1' and 'alpha', their default values.
        For those whose central galaxy is a LRG, it is 'logM1_EL', and 'logM1_EQ' if it is a QSO, if they are given.
        With 'A_s' = 1, strict conformity (no satellite without a central galaxy) is the limit of a large 'logM1'.
        The assembly bias parameters, and 'width', are those of :func:`zheng07`.
    logmass : array
        Logarithm (base 10) of the halo mass, in Msun/h.
    properties : dict, optional
        Secondary properties of the halos, 'deltac' and 'fenv', ranked in [-0.5, 0.5].

    Returns
    -------
    occupation : Occupation
    """
    shift_central, shift_satellite = _get_mass_shifts(params, properties)
    logM_cut = params['logM_cut'] + shift_central
    reduced = (logmass - logM_cut) / params['sigma']
    gaussian = jnp.exp(-reduced**2 / 2.) / (jnp.sqrt(2. * jnp.pi) * params['sigma'])
    ncen = (params['p_max'] - 1. / params['Q']) * gaussian * (1. + erf(params['gamma'] * reduced / jnp.sqrt(2.)))

    def get_satellites(logM1, alpha):
        return params.get('A_s', 1.) * _power_law_satellites(logmass, logM_cut, logM1 + shift_satellite, alpha, params['kappa'], width=params.get('width'))

    nsat = get_satellites(params['logM1'], params['alpha'])
    nsat_conformity = get_satellites(params.get('logM1_EE', params['logM1']), params.get('alpha_EE', params['alpha']))
    nsat_others = {tracer: get_satellites(params[name], params['alpha']) for tracer, name in {'LRG': 'logM1_EL', 'QSO': 'logM1_EQ'}.items() if name in params}
    return Occupation(ncen, nsat, nsat_conformity, nsat_others or None)


def conditional_luminosity_function(params, logmass, properties=None, magnitudes=(-np.inf, -20.)):
    """
    Occupation of the galaxies in an interval of absolute magnitude, from the conditional luminosity function of Cacciato et al. 2013 (arXiv:1207.0503).

    The parameters describe the galaxies of all magnitudes. Samples of different magnitudes are different tracers for :func:`compute_correlation2` and :func:`compute_density`,
    with the same parameters, and the limits of the sample given by :func:`functools.partial`. A halo then has one central galaxy at most, in one of the samples.

    Parameters
    ----------
    params : dict
        Parameters of the conditional luminosity function:

        - 'mag0', 'logM1', 'gamma1', 'gamma2': the mean luminosity of the centrals is a double power law of the halo mass M, L0 (M / M1)^gamma1 / (1 + M / M1)^(gamma1 - gamma2),
          with 'mag0' the absolute magnitude of L0;
        - 'sigma': scatter of the luminosity of the centrals at fixed halo mass, in log10;
        - 'alpha', 'b0', 'b1', 'b2': the number of satellites per unit of luminosity is phi / Ls (L / Ls)^alpha exp(-(L / Ls)^2), with log10(phi) = b0 + b1 x + b2 x^2 and x = log10(M) - 12;
        - 'satellite_luminosity': ratio of Ls to the mean luminosity of the centrals (default: 0.562);
        - 'f_cen', 'f_sat': fractions of the centrals and satellites of the interval that belong to the sample, for example because of a selection in colour (default: 1).

        The assembly bias parameters are those of :func:`zheng07`: they shift the halo mass at which the luminosity function of the centrals or of the satellites is taken.
    logmass : array
        Logarithm (base 10) of the halo mass, in Msun/h.
    properties : dict, optional
        Secondary properties of the halos, 'deltac' and 'fenv', ranked in [-0.5, 0.5].
    magnitudes : tuple, default=(-inf, -20.)
        Absolute magnitudes of the brightest and faintest galaxies of the sample, with the units of 'mag0'.

    Returns
    -------
    occupation : Occupation
    """
    def get_central_magnitude(logmass):
        x = logmass - params['logM1']
        return params['mag0'] - 2.5 * (params['gamma1'] * x - (params['gamma1'] - params['gamma2']) * jnp.logaddexp(0., x * jnp.log(10.)) / jnp.log(10.))

    shift_central, shift_satellite = _get_mass_shifts(params, properties)
    # No galaxy is brighter than -30. An infinite limit would have undefined gradients.
    bright, faint = max(magnitudes[0], -30.), magnitudes[1]
    central_magnitude = get_central_magnitude(logmass - shift_central)
    ncen_bright, ncen_faint = [0.5 * erfc((central_magnitude - magnitude) / (jnp.sqrt(2.) * 2.5 * params['sigma'])) for magnitude in [bright, faint]]

    logmass_satellite = logmass - shift_satellite
    satellite_magnitude = get_central_magnitude(logmass_satellite) - 2.5 * jnp.log10(params.get('satellite_luminosity', 0.562))
    # Integral over log(L / Ls) with the Gauss-Legendre quadrature. There is no satellite above 4 Ls
    lower, upper = [jnp.minimum(-0.4 * jnp.log(10.) * (magnitude - satellite_magnitude), jnp.log(4.)) for magnitude in [faint, bright]]
    nodes, weights = np.polynomial.legendre.leggauss(24)
    logluminosity = (upper + lower)[..., None] / 2. + (upper - lower)[..., None] / 2. * nodes
    integral = (upper - lower) / 2. * jnp.sum(weights * jnp.exp((params['alpha'] + 1.) * logluminosity - jnp.exp(2. * logluminosity)), axis=-1)
    nsat = 10.**(params['b0'] + params['b1'] * (logmass_satellite - 12.) + params['b2'] * (logmass_satellite - 12.)**2) * integral
    return Occupation(params.get('f_cen', 1.) * (ncen_faint - ncen_bright), params.get('f_sat', 1.) * nsat)
