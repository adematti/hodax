"""Tables of pair and triplet counts, drawn galaxies and measurements of a survey, against sums over all the particles of toy boxes."""

import dataclasses
from functools import partial

import jax
import numpy as np
import pytest
from scipy import integrate, special

jax.config.update('jax_enable_x64', True)

from cucount.numpy import Particles
from hodax import (Candidates, Count2Table, Count3Table, Occupation, compute_box_particle2_correlation, compute_box_particle3_correlation, compute_correlation2, compute_correlation3,
                   compute_count2_table, compute_count3_table, compute_density, compute_effective_density, compute_particle2_correlation, conditional_luminosity_function, draw_galaxies,
                   high_mass_quenched, zheng07)


def get_candidates(nhalos=400, boxsize=60., max_nparticles=12, radius=0.5, dispersion=3., rates=(0.5, 1.), masses=(12., 12.5, 13., 13.5), seed=42):
    """
    Random halos of a few masses, with particles around them.

    Parameters
    ----------
    nhalos : int, default=400
    boxsize : float, default=60.
    max_nparticles : int, default=12
        The number of particles of a halo is lower than this one.
    radius : float, default=0.5
        Dispersion of the positions of the particles around the centre of their halo.
    dispersion : float, default=3.
        Dispersion of the displacements due to the velocities.
    rates : tuple, default=(0.5, 1.)
        Sampling rates of the halos.
    masses : tuple, default=(12., 12.5, 13., 13.5)
        Logarithm of the masses of the halos.
    seed : int, default=42

    Returns
    -------
    candidates : Candidates
    """
    rng = np.random.default_rng(seed)
    nparticles, logmass, halo_weights = rng.integers(0, max_nparticles, nhalos), rng.choice(masses, nhalos), 1. / rng.choice(rates, nhalos)
    halo = np.concatenate([np.arange(nhalos), np.repeat(np.arange(nhalos), nparticles)])
    is_satellite = np.arange(len(halo)) >= nhalos
    positions = rng.uniform(0., boxsize, (nhalos, 3))[halo] + is_satellite[:, None] * rng.normal(0., radius, (len(halo), 3))
    return Candidates(positions=positions % boxsize, velocity_displacements=rng.normal(0., dispersion, len(halo)), is_satellite=is_satellite,
                      weights=halo_weights[halo] * np.where(is_satellite, 1. / np.maximum(nparticles[halo], 1), 1.), logmass=logmass[halo], properties={},
                      halo_id=rng.permutation(nhalos)[halo], halo_weights=halo_weights[halo], boxsize=boxsize)


def occupy_lrg(params, logmass, properties):
    """Occupation without conformity."""
    return Occupation(params['amplitude'] * (logmass - 11.5), params['amplitude'] * 0.3 * (logmass - 11.8))


def occupy_elg(params, logmass, properties):
    """Occupation with conformity, also with the central galaxies of another tracer."""
    return Occupation(params['amplitude'] * (14.5 - logmass), 0.1 * (logmass - 11.8), 2. * (logmass - 11.8), {'LRG': 0.7 * (logmass - 11.8)})


def sum_pairs(candidates, positions, occupations, names, edges, pimax=None, ells=None):
    """
    Expected correlation function of two tracers, or of one if they have the same name, from a sum over all the pairs of candidates.

    Parameters
    ----------
    candidates : Candidates
    positions : array of shape (size, 3)
        Positions with velocity bias.
    occupations : dict
        Occupation of the halo of each candidate by each tracer.
    names : tuple of str
        Names of the two tracers.
    edges : array
    pimax : float, optional
    ells : tuple, optional

    Returns
    -------
    correlation : array
    """
    # Probability of each state of a halo, given by its central galaxy, and mean number of satellites in this state
    ncen = {name: occupation.ncen for name, occupation in occupations.items()}
    ncen[None] = 1. - sum(ncen.values())
    nsat = {name: {state: (occupation.nsat_others or {}).get(state, occupation.nsat) for state in ncen} for name, occupation in occupations.items()}
    for name, occupation in occupations.items():
        if occupation.nsat_conformity is not None: nsat[name][name] = occupation.nsat_conformity
    mean1, mean2 = [np.where(candidates.is_satellite, sum(ncen[state] * nsat[name][state] for state in ncen), ncen[name]) for name in names]
    weights, is_satellite, (name1, name2) = candidates.weights, candidates.is_satellite, names
    pairs = np.outer(weights * mean1, weights * mean2)
    # The galaxies of a same halo are correlated, and its sampling is weighted once
    same_halo = candidates.halo_id[:, None] == candidates.halo_id[None]
    mean = np.where(is_satellite[:, None], np.where(is_satellite, sum(ncen[state] * nsat[name1][state] * nsat[name2][state] for state in ncen), ncen[name2] * nsat[name1][name2]),
                    ncen[name1] * nsat[name2][name1])
    pairs[same_halo] = (np.outer(weights, weights) / candidates.halo_weights * mean)[same_halo]
    np.fill_diagonal(pairs, 0.)

    separation = np.abs(positions[:, None] - positions[None])
    separation = np.minimum(separation, candidates.boxsize - separation)
    distance = np.sqrt(np.sum((separation[..., :2] if ells is None else separation)**2, axis=-1))
    norm = candidates.boxsize**3 / (np.sum(weights * mean1) * np.sum(weights * mean2))
    if ells is None:
        npairs = np.histogram(distance, bins=edges, weights=pairs * (separation[..., 2] < pimax))[0]
        return npairs * norm / (np.pi * np.diff(edges**2)) - 2. * pimax
    mu = separation[..., 2] / np.where(distance > 0., distance, 1.)
    npairs = np.array([(2 * ell + 1) * np.histogram(distance, bins=edges, weights=pairs * special.eval_legendre(ell, mu))[0] for ell in ells])
    return npairs * norm / (4. / 3. * np.pi * np.diff(edges**3)) - (np.array(ells) == 0)[:, None]


@pytest.mark.parametrize('occupation', [occupy_lrg, occupy_elg])
@pytest.mark.parametrize('statistic', [dict(pimax=15.), dict(ells=(0, 2, 4))])
def test_correlation2(occupation, statistic, tmp_path):
    """One tracer with velocity biases, with and without conformity, from a table read from disk."""
    candidates, edges, mass_edges = get_candidates(), np.geomspace(0.1, 12., 7), np.arange(11.75, 14., 0.5)
    table = compute_count2_table(candidates, edges, {'logmass': mass_edges}, {'logmass': mass_edges}, alpha_c=[0., 0.3], alpha_s=[0.5, 1.4, 2.], **statistic)
    table.write(tmp_path / 'table.h5')
    table = Count2Table.read(tmp_path / 'table.h5')
    params = {'amplitude': 0.2}
    expected = sum_pairs(candidates, candidates.get_positions(alpha_c=0.3, alpha_s=1.4), {'galaxies': occupation(params, candidates.logmass, {})}, ('galaxies', 'galaxies'), edges, **statistic)
    np.testing.assert_allclose(compute_correlation2(table, params | {'alpha_c': 0.3, 'alpha_s': 1.4}, occupation), expected, rtol=1e-9)

    # Derivatives, between the velocity biases of the table
    params |= {'alpha_c': 0.2, 'alpha_s': 1.1}
    jacobian, step = jax.jacfwd(compute_correlation2, argnums=1)(table, params, occupation), 1e-5
    for name in params:
        upper, lower = [compute_correlation2(table, params | {name: params[name] + sign * step}, occupation) for sign in [1, -1]]
        np.testing.assert_allclose(jacobian[name], (upper - lower) / (2. * step), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('statistic', [dict(pimax=15.), dict(ells=(0, 2))])
def test_correlation2_fields(statistic):
    """Two tracers in the same halos, and their cross-correlation."""
    candidates, edges, mass_edges = get_candidates(), np.geomspace(0.1, 12., 7), np.arange(11.75, 14., 0.5)
    table = compute_count2_table(candidates, edges, {'logmass': mass_edges}, {'logmass': mass_edges}, **statistic)
    params, occupation = {'LRG': {'amplitude': 0.2}, 'ELG': {'amplitude': 0.1}}, {'LRG': occupy_lrg, 'ELG': occupy_elg}
    occupations = {name: occupation[name](params[name], candidates.logmass, {}) for name in params}
    correlations = compute_correlation2(table, params, occupation)
    assert list(correlations) == [('LRG', 'LRG'), ('LRG', 'ELG'), ('ELG', 'ELG')]
    for names, correlation in correlations.items():
        np.testing.assert_allclose(correlation, sum_pairs(candidates, candidates.positions, occupations, names, edges, **statistic), rtol=1e-9)
    np.testing.assert_allclose(correlations['LRG', 'LRG'], compute_correlation2(table, params['LRG'], occupy_lrg), rtol=1e-12)
    selected = compute_correlation2(table, params, occupation, fields=[('LRG', 'ELG')])
    assert list(selected) == [('LRG', 'ELG')]
    np.testing.assert_allclose(selected['LRG', 'ELG'], correlations['LRG', 'ELG'], rtol=1e-12)
    with pytest.raises(ValueError): compute_correlation2(table, params['LRG'], occupy_lrg, fields=[('LRG', 'LRG')])

    # The ELG satellites depend on the central LRGs
    densities = compute_density(table, params, occupation)
    assert list(densities) == ['LRG', 'ELG']
    lrg, elg = occupations['LRG'], occupations['ELG']
    nsat = {'LRG': lrg.nsat, 'ELG': lrg.ncen * elg.nsat_others['LRG'] + elg.ncen * elg.nsat_conformity + (1. - lrg.ncen - elg.ncen) * elg.nsat}
    for name, density in densities.items():
        expected = np.sum(candidates.weights * np.where(candidates.is_satellite, nsat[name], occupations[name].ncen)) / candidates.boxsize**3
        np.testing.assert_allclose(density, expected, rtol=1e-12)


def test_density():
    """Density, and number of satellites averaged over the masses of a cell."""
    candidates, cell_edges = get_candidates(), {'logmass': np.arange(11.75, 14., 0.5)}
    table = compute_count2_table(candidates, np.geomspace(0.1, 12., 7), cell_edges, cell_edges)
    params = {'logM_cut': 12.3, 'logM1': 13., 'sigma': 0.4, 'alpha': 0.9, 'kappa': 0.5}
    occupation = zheng07(params, candidates.logmass)
    expected = np.sum(candidates.weights * np.where(candidates.is_satellite, occupation.nsat, occupation.ncen)) / candidates.boxsize**3
    np.testing.assert_allclose(compute_density(table, params, zheng07), expected, rtol=1e-12)
    width = 0.1
    logmass = 12.7 + width * ((np.arange(10000) + 0.5) / 10000 - 0.5)
    mean = np.average(zheng07(params, logmass, modulate_satellites=False).nsat, weights=10**logmass)
    np.testing.assert_allclose(zheng07(params | {'width': width}, 12.7, modulate_satellites=False).nsat, mean, rtol=1e-6)


def test_conformity():
    """The satellites of a tracer do not depend on the central galaxies if their parameters are the same."""
    params = {'logM_cut': 12.3, 'sigma': 0.3, 'gamma': 3., 'p_max': 0.2, 'Q': 100., 'logM1': 13., 'alpha': 0.8, 'kappa': 1.}
    logmass = np.linspace(12., 14., 21)
    occupation = high_mass_quenched(params | {'logM1_EL': 13.}, logmass)
    np.testing.assert_allclose(occupation.nsat_conformity, occupation.nsat)
    np.testing.assert_allclose(occupation.nsat_others['LRG'], occupation.nsat)
    assert np.all(high_mass_quenched(params | {'logM1_EE': 12.5}, logmass).nsat_conformity >= occupation.nsat)
    with pytest.raises(ValueError): zheng07({'logM_cut': 12.3, 'logM1': 13., 'sigma': 0.4, 'alpha': 0.9, 'kappa': 0.5, 'Bcent': 0.1}, logmass)


@pytest.mark.parametrize('magnitudes', [(-np.inf, -21.), (-21., -20.)])
def test_conditional_luminosity_function(magnitudes):
    """Numbers of galaxies in an interval of magnitude against integrals over the luminosity, and derivatives."""
    params = {'mag0': -20., 'logM1': 11.2, 'gamma1': 3., 'gamma2': 0.25, 'sigma': 0.16, 'alpha': -1.2, 'b0': -1.2, 'b1': 1.5, 'b2': -0.2}
    logmass = np.linspace(11.5, 15., 8)
    occupation = conditional_luminosity_function(params, logmass, magnitudes=magnitudes)
    # Logarithms of luminosities in units of L0. Nothing is brighter than 100 L0
    upper, lower = [min((params['mag0'] - magnitude) / 2.5, 2.) for magnitude in magnitudes]
    for x, ncen, nsat in zip(logmass - params['logM1'], occupation.ncen, occupation.nsat):
        mean, logphi = np.log10(10**(3. * x) / (1. + 10**x)**2.75), -1.2 + 1.5 * (x - 0.8) - 0.2 * (x - 0.8)**2
        centrals = integrate.quad(lambda logl: np.exp(-((logl - mean) / 0.16)**2 / 2.) / (np.sqrt(2. * np.pi) * 0.16), lower, upper, epsabs=1e-12, limit=200)[0]
        satellites = integrate.quad(lambda ratio: ratio**-1.2 * np.exp(-ratio**2), 10**(lower - mean) / 0.562, min(10**(upper - mean) / 0.562, 10.), epsabs=1e-12, limit=200)[0]
        np.testing.assert_allclose([ncen, nsat], [centrals, 10**logphi * satellites], rtol=1e-5, atol=1e-7)

    # The bins of magnitude add up, and a part of their galaxies may be missing
    middle = magnitudes[1] - 0.7
    bins = [conditional_luminosity_function(params | {'f_cen': 0.8, 'f_sat': 0.5}, logmass, magnitudes=limits) for limits in [(magnitudes[0], middle), (middle, magnitudes[1])]]
    np.testing.assert_allclose(sum(np.stack(one[:2]) for one in bins), [0.8 * occupation.ncen, 0.5 * occupation.nsat], atol=1e-9)
    function, step = partial(conditional_luminosity_function, magnitudes=magnitudes), 1e-5
    jacobian = jax.jacfwd(lambda params: jax.numpy.stack(function(params, logmass)[:2]))(params)
    for name in params:
        upper, lower = [np.stack(function(params | {name: params[name] + sign * step}, logmass)[:2]) for sign in [1, -1]]
        np.testing.assert_allclose(jacobian[name], (upper - lower) / (2. * step), rtol=1e-5, atol=1e-7)


def test_nodes():
    """Occupation that depends on a secondary property, resolved by nodes."""
    rng = np.random.default_rng(42)
    candidates = get_candidates(nhalos=20000, boxsize=100., max_nparticles=3, radius=0.3, rates=(1.,), masses=(12.5,))
    halo_property = rng.uniform(-0.5, 0.5, 20000)
    candidates = dataclasses.replace(candidates, properties={'fenv': halo_property[candidates.halo_id]})
    edges, mass_edges = np.geomspace(0.1, 10., 5), {'logmass': [12., 13.]}
    table = compute_count2_table(candidates, edges, mass_edges, mass_edges, nodes={'fenv': np.linspace(-0.5, 0.5, 5)}, pimax=20.)

    def occupation(params, logmass, properties):
        ncen = 0.3 + 0.3 * properties['fenv'] + params['curvature'] * properties['fenv']**2
        return Occupation(ncen, 0.8 * ncen)

    for curvature in [0., 0.6]:
        ncen, nsat = occupation({'curvature': curvature}, candidates.logmass, candidates.properties)[:2]
        probabilities = candidates.weights * np.where(candidates.is_satellite, nsat, ncen)
        # The random choice of the nodes leaves some noise
        np.testing.assert_allclose(compute_density(table, {'curvature': curvature}, occupation), probabilities.sum() / candidates.boxsize**3, rtol=5e-3)
        expected = compute_box_particle2_correlation(Particles(candidates.positions, probabilities), edges=edges, boxsize=candidates.boxsize, pimax=20.) + 40.
        np.testing.assert_allclose(compute_correlation2(table, {'curvature': curvature}, occupation) + 40., expected, rtol=0.03)
    with pytest.raises(ValueError): compute_count2_table(candidates, edges, mass_edges, mass_edges, nodes={'fenv': [-0.5, 0., 0.3]}, pimax=20.)


def test_candidates():
    """Changes of the candidates that keep the mean number of galaxies."""
    candidates = get_candidates(nhalos=5000, rates=(1.,))
    is_centre = ~candidates.is_satellite
    candidates = dataclasses.replace(candidates, scale_radii=0.05 * is_centre, dispersions=3. * is_centre)
    displacements = np.full(candidates.size, 1.5 * candidates.boxsize)
    np.testing.assert_allclose(candidates.displace(displacements).displace(-displacements).positions, candidates.positions, atol=1e-9)
    outer = candidates.add_outer_satellites(0.4)
    has_particles = np.isin(candidates.halo_id, candidates.halo_id[candidates.is_satellite])
    np.testing.assert_allclose(outer.weights[outer.is_satellite].sum(), 0.6 * np.sum(has_particles & is_centre) + 0.4 * is_centre.sum())
    thinned = candidates.subsample((300, 600))
    assert thinned.size < candidates.size
    for is_satellite in [False, True]:
        np.testing.assert_allclose(*[values.weights[values.is_satellite == is_satellite].sum() for values in [thinned, candidates]], rtol=0.15)
    assert len(candidates.concatenate(candidates[is_centre]).positions) == candidates.size + is_centre.sum()


@pytest.mark.parametrize('statistic', [dict(pimax=15.), dict(ells=(0, 2))])
def test_box_particle2_correlation(statistic):
    """Direct counts of one sample and of two, for candidates that are independent."""
    candidates, edges = get_candidates(rates=(1.,)), np.geomspace(0.1, 12., 7)
    occupations = {name: occupy_lrg({'amplitude': amplitude}, candidates.logmass, {}) for name, amplitude in {'LRG': 0.2, 'QSO': 0.1}.items()}
    particles = {name: Particles(candidates.positions, candidates.weights * np.where(candidates.is_satellite, occupation.nsat, occupation.ncen)) for name, occupation in occupations.items()}
    for names in [('LRG', 'LRG'), ('LRG', 'QSO')]:
        correlation = compute_box_particle2_correlation(*[particles[name] for name in dict.fromkeys(names)], edges=edges, boxsize=candidates.boxsize, **statistic)
        np.testing.assert_allclose(correlation, sum_pairs(candidates, candidates.positions, occupations, names, edges, **statistic), rtol=1e-9)


def test_draw_galaxies():
    """Mean numbers of galaxies and of pairs of drawn catalogues, against the predictions."""
    candidates, edges, pimax, mass_edges = get_candidates(rates=(1.,)), np.geomspace(0.5, 12., 4), 15., {'logmass': np.arange(11.75, 14., 0.5)}

    def occupy_elg_faint(params, logmass, properties):
        # The probabilities do not exceed 1, even in the halos with one particle
        return Occupation(params['amplitude'] * (14.5 - logmass), 0.2 * (logmass - 11.8), 0.55 * (logmass - 11.8), {'LRG': 0.05 * (logmass - 11.8)})

    params, occupation = {'LRG': {'amplitude': 0.2}, 'ELG': {'amplitude': 0.1}}, {'LRG': occupy_lrg, 'ELG': occupy_elg_faint}
    table = compute_count2_table(candidates, edges, mass_edges, mass_edges, pimax=pimax)
    densities, correlations = compute_density(table, params, occupation), compute_correlation2(table, params, occupation)
    maximum = {'ELG': 0.7 * float(densities['ELG'])}
    size = {name: min(float(density), maximum.get(name, np.inf)) * candidates.boxsize**3 for name, density in densities.items()}
    numbers, npairs = [], []
    # The counts are short: one thread is faster than many
    for seed in range(600):
        galaxies = draw_galaxies(candidates, params, occupation, density=maximum, seed=seed)
        centrals = np.concatenate([sample.halo_id[~sample.is_satellite] for sample in galaxies.values()])
        assert len(np.unique(centrals)) == len(centrals), 'a halo has two central galaxies'
        numbers.append([sample.size for sample in galaxies.values()])
        particles, pairs = {name: Particles(sample.positions) for name, sample in galaxies.items()}, []
        for names in correlations:
            correlation = compute_box_particle2_correlation(*[particles[name] for name in dict.fromkeys(names)], edges=edges, boxsize=candidates.boxsize, pimax=pimax, nthreads=1)
            pairs.append((correlation + 2. * pimax) * particles[names[0]].size * particles[names[1]].size)
        npairs.append(pairs)
    expected = [(correlation + 2. * pimax) * size[name1] * size[name2] for (name1, name2), correlation in correlations.items()]
    for values, mean in [(np.array(numbers), list(size.values())), (np.array(npairs), np.array(expected))]:
        assert np.all(np.abs(values.mean(axis=0) - mean) < 4. * values.std(axis=0) / len(values)**0.5)

    # One tracer, with satellites only around its own central galaxies, and velocity biases
    params = {'logM_cut': 12.5, 'sigma': 0.3, 'gamma': 1., 'p_max': 0.3, 'Q': 100., 'logM1': 30., 'logM1_EE': 13., 'alpha': 0.8, 'kappa': 0.5}
    galaxies = [draw_galaxies(candidates, params | biases, high_mass_quenched) for biases in [{}, {'alpha_c': 0.3, 'alpha_s': 1.4}]]
    assert galaxies[0].is_satellite.any() and np.isin(galaxies[0].halo_id, galaxies[0].halo_id[~galaxies[0].is_satellite]).all()
    np.testing.assert_allclose(galaxies[1].positions, galaxies[0].get_positions(alpha_c=0.3, alpha_s=1.4))


@pytest.mark.parametrize('pimax', [10., None])
@pytest.mark.parametrize('ntracers', [1, 2])
def test_particle2_correlation(pimax, ntracers):
    """Pairs of a survey, against a sum over all the pairs, and jackknife regions."""
    pytest.importorskip('sklearn')
    from cucount.utils import KMeansSubsampler
    rng, edges, samples = np.random.default_rng(42), np.array([0.5, 1.5, 6., 12.]), []
    for size in [300, 200][:ntracers]:
        samples.append({name: Particles(rng.uniform(0., 60., (size * factor, 3)) + [0., 100., 400.], rng.uniform(0.5, 1.5, size * factor)) for name, factor in {'data': 1, 'randoms': 5}.items()})

    def sum_pairs_survey(sample1, sample2):
        separation, midpoint = sample2.positions - sample1.positions[:, None], sample2.positions + sample1.positions[:, None]
        pi, distance = np.sum(separation * midpoint, axis=-1) / np.sqrt(np.sum(midpoint**2, axis=-1)), np.sqrt(np.sum(separation**2, axis=-1))
        if pimax is None: coordinates, bins = (distance, pi / np.where(distance > 0., distance, 1.)), (edges, np.linspace(-1., 1., 201))
        else: coordinates, bins = (np.sqrt(np.maximum(distance**2 - pi**2, 0.)), pi), (edges, np.linspace(-pimax, pimax, 21))
        weights = sample1.get('weights')[0][:, None] * sample2.get('weights')[0]
        return np.histogram2d(*[np.ravel(coordinate) for coordinate in coordinates], bins=bins, weights=np.ravel(weights))[0]

    options = {'mode': 'cartesian', 'nside': None, 'nsplits': 4}
    correlation = compute_particle2_correlation(*samples, edges=edges, pimax=pimax, jackknife=options, nthreads=1)
    subsampler = KMeansSubsampler(Particles.concatenate([sample['data'] for sample in samples]), nsplits=4, random_state=42)
    first, second = samples[0], samples[-1]
    for name, pair in {'DD': (first['data'], second['data']), 'DR': (first['data'], second['randoms']), 'RD': (first['randoms'], second['data']), 'RR': (first['randoms'], second['randoms'])}.items():
        counts = correlation.get(name)
        np.testing.assert_allclose(counts.values('counts'), sum_pairs_survey(*pair), rtol=1e-10, atol=1e-10)
        # Without a region
        others = [sample[subsampler.label(sample) != 1] for sample in pair]
        np.testing.assert_allclose(counts.realization(1, correction=None).values('counts'), sum_pairs_survey(*others), rtol=1e-10, atol=1e-10)
    # The same without errors
    projection = dict(mode='poles', ells=(0, 2)) if pimax is None else dict(mode='wp')
    observable, covariance = correlation.project(**projection, kw_covariance={})
    np.testing.assert_allclose(observable.value(), compute_particle2_correlation(*samples, edges=edges, pimax=pimax, nthreads=1).project(**projection).value())
    assert covariance.value().shape == (observable.size,) * 2


def test_correlation3(tmp_path):
    """Three-point correlation function against a sum over all the triplets."""
    candidates, edges, ells, grid_size = get_candidates(nhalos=60, boxsize=40., max_nparticles=6, radius=1., rates=(1.,), masses=(12., 13., 13.5)), np.geomspace(0.5, 12., 5), (0, 1, 2, 3), 4
    params = {'amplitude': 0.3}
    ncen, nsat = occupy_lrg(params, candidates.logmass, {})[:2]
    probabilities = candidates.weights * np.where(candidates.is_satellite, nsat, ncen)
    axis = (np.arange(grid_size) + 0.5) * candidates.boxsize / grid_size
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)

    def sum_triplets(primaries, weights):
        # Pairs, and triplets of three different particles, around the primaries
        pairs, triplets = np.zeros(len(edges) - 1), np.zeros((len(ells),) + (len(edges) - 1,) * 2)
        for primary, weight in zip(primaries, weights):
            separation = candidates.positions - primary
            separation -= candidates.boxsize * np.rint(separation / candidates.boxsize)
            distance = np.sqrt(np.sum(separation**2, axis=-1))
            selected = np.flatnonzero((distance >= edges[0]) & (distance < edges[-1]))
            ibin, direction = np.digitize(distance[selected], edges) - 1, separation[selected] / distance[selected, None]
            np.add.at(pairs, ibin, weight * probabilities[selected])
            products = weight * np.outer(probabilities[selected], probabilities[selected])
            np.fill_diagonal(products, 0.)
            for ill, ell in enumerate(ells):
                np.add.at(triplets[ill], (ibin[:, None], ibin[None]), (2 * ell + 1) * products * special.eval_legendre(ell, np.clip(direction @ direction.T, -1., 1.)))
        return pairs, triplets

    ngalaxies = probabilities.sum()
    pairs, triplets = [value / ngalaxies for value in sum_triplets(candidates.positions, probabilities)]
    uniform_pairs, uniform_triplets = sum_triplets(grid, np.full(len(grid), 1. / len(grid)))
    nuniform = ngalaxies * 4. / 3. * np.pi * np.diff(edges**3) / candidates.boxsize**3
    expected, excess = triplets - uniform_triplets, pairs - uniform_pairs
    expected[0] -= np.outer(excess, nuniform) + np.outer(nuniform, excess)
    expected /= np.outer(nuniform, nuniform)

    direct = compute_box_particle3_correlation(Particles(candidates.positions, probabilities), edges, candidates.boxsize, ells=ells, grid_size=grid_size)
    np.testing.assert_allclose(direct, expected, atol=1e-10 * np.abs(expected).max())
    # The masses are on the nodes: the table is exact
    table = compute_count3_table(candidates, edges, [12., 12.5, 13., 13.5], [12., 13., 13.5], np.arange(11.95, 13.7, 0.1), ells=ells, grid_size=grid_size)
    table.write(tmp_path / 'table.h5')
    prediction = compute_correlation3(Count3Table.read(tmp_path / 'table.h5'), params, occupy_lrg)
    np.testing.assert_allclose(prediction, expected, atol=1e-10 * np.abs(expected).max())


def test_effective_density():
    """The effective density of galaxies with independent weights is sum(w)^2 / sum(w^2) / V, without a volume in input."""
    pytest.importorskip('jaxpower')
    rng, boxsize = np.random.default_rng(42), 1000.
    positions = [rng.uniform(0., boxsize, (size, 3)) + [0., 0., 2000.] for size in [50000, 500000]]
    weights = 1. / rng.choice([0.4, 0.9], size=50000)
    density = compute_effective_density({'data': Particles(positions[0], weights), 'randoms': Particles(positions[1])})
    # The cells at the edges are partly outside of the box
    assert np.allclose(density, weights.sum()**2 / np.sum(weights**2) / boxsize**3, rtol=0.03)
