"""
Correlation functions of two tracers in a survey, and their covariance matrix for a HOD fit.

The data vector is the projected correlation function and the multipoles of each tracer, and the projected cross-correlation function. Its covariance matrix has three pieces:

- the errors of the data come from the jackknife regions of the survey. They include all the properties of the data, but there are too few regions for a covariance matrix;
- the correlations between the elements come from galaxies drawn in many small simulation boxes, with all the tracers in the same halos, at the effective density of the observed galaxies;
- the noise of the predictions, which come from one simulation of finite volume, is the covariance of the predictions in the small boxes, divided by the ratio of the volumes.

The survey, the simulation and the small boxes are toy ones, made of random halos (toy.py). For real ones, replace the survey by its catalogues of galaxies and random points, and the simulation by
the output of hodax.read_abacushod_candidates. draw_small_boxes.py does the part of the small boxes. They need parameters close to those of the data: fit each tracer alone first.

Usage:
    python compute_covariance.py --output covariance.h5
"""

import argparse

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

import lsstypes
from cucount.numpy import Particles

from draw_small_boxes import measure_box
from hodax import compute_correlation2, compute_count2_table, compute_effective_density, compute_particle2_correlation, draw_galaxies, high_mass_quenched, zheng07
from toy import get_toy_candidates

occupation = {'LRG': zheng07, 'ELG': high_mass_quenched}
params = {'LRG': {'logM_cut': 12.7, 'logM1': 13.7, 'sigma': 0.3, 'alpha': 1., 'kappa': 0.5},
          'ELG': {'logM_cut': 12., 'logM1': 13.5, 'sigma': 0.4, 'alpha': 0.8, 'kappa': 0.5, 'gamma': 3., 'p_max': 0.3, 'Q': 100.}}
fields = [('LRG', 'LRG'), ('ELG', 'ELG'), ('LRG', 'ELG')]
# Options of each statistic: projected correlation function and multipoles
statistics = {'wp': dict(edges=np.geomspace(0.3, 20., 6), pimax=40.), 'poles': dict(edges=np.geomspace(0.5, 20., 6), ells=(0, 2))}
# Correlation functions of the data vector, in this order
elements = [(names, statistic) for names in fields for statistic in statistics if names[0] == names[1] or statistic == 'wp']


def get_toy_survey(boxsize=400., distance=2000., nrandoms=600000, seed=1):
    """
    Galaxies and random points of a toy survey, which is a box seen from a distance.

    One half of the survey has few of the galaxies, 40%, and the other half 90%. The weights are the inverse of these fractions.

    Parameters
    ----------
    boxsize : float, default=400.
        Side of the box, in Mpc/h.
    distance : float, default=2000.
        Distance of the observer to the centre of the box, in Mpc/h.
    nrandoms : int, default=600000
        Number of random points. There are about 100 random pairs in each bin of mu at the smallest separations, which keeps the bias of the estimator at 1%.
    seed : int, default=1
        Seed of the random numbers.

    Returns
    -------
    survey : dict
        'data' and 'randoms' of each tracer.
    """
    # With the random numbers of the halos, some of the random points would be at their centres
    rng = np.random.default_rng([seed, 1])
    galaxies = draw_galaxies(get_toy_candidates(nhalos=int(2.5e-3 * boxsize**3), boxsize=boxsize, seed=seed), params, occupation, seed=rng)
    origin, survey = np.array([boxsize / 2., boxsize / 2., boxsize / 2. - distance]), {}
    randoms = Particles(rng.uniform(0., boxsize, (nrandoms, 3)) - origin)
    for tracer, sample in galaxies.items():
        # The velocities of the satellites move them along the line of sight of the observer, instead of the axis of the box
        displacements = sample.velocity_displacements * sample.is_satellite
        positions = sample.positions - displacements[:, None] * np.array([0., 0., 1.]) - origin
        positions += displacements[:, None] * positions / np.sqrt(np.sum(positions**2, axis=-1, keepdims=True))
        completeness = np.where(positions[:, 0] < 0., 0.4, 0.9)
        observed = rng.uniform(size=len(positions)) < completeness
        survey[tracer] = {'data': Particles(positions[observed], 1. / completeness[observed]), 'randoms': randoms}
    return survey


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', default=None, help='file of the data vector and of its covariance matrix')
    parser.add_argument('--nregions', type=int, default=60, help='number of jackknife regions')
    parser.add_argument('--nboxes', type=int, default=120, help='number of small boxes with drawn galaxies, larger than the number of elements of the data vector')
    parser.add_argument('--nboxes-noise', type=int, default=40, help='number of small boxes for the noise of the predictions, which is a small part of the covariance matrix')
    parser.add_argument('--nthreads', type=int, default=None, help='number of threads (default: all)')
    args = parser.parse_args()

    # Data vector, and its jackknife errors
    survey_boxsize = 400.
    survey, projected, jackknife = get_toy_survey(boxsize=survey_boxsize), [], []
    for names, statistic in elements:
        kwargs = dict(statistics[statistic])
        ells = kwargs.pop('ells', None)
        correlation = compute_particle2_correlation(*[survey[name] for name in dict.fromkeys(names)], **({'pimax': None} | kwargs), jackknife={'nsplits': args.nregions}, nthreads=args.nthreads)
        value, covariance = correlation.project(**(dict(mode='wp') if ells is None else dict(mode='poles', ells=ells)), kw_covariance={})
        projected.append(value)
        jackknife.append(covariance)
    data = lsstypes.ObservableTree(projected, fields=['x'.join(names) for names, _ in elements], statistics=[statistic for _, statistic in elements])
    errors = np.concatenate([covariance.std() for covariance in jackknife])
    # The survey misses galaxies: this density gives its noise to the small boxes
    density = {tracer: compute_effective_density(sample) for tracer, sample in survey.items()}

    # Drawn galaxies, and expected correlation functions, in small boxes
    drawn, expected, boxsize = [], [], 200.
    for seed in range(args.nboxes):
        candidates = get_toy_candidates(boxsize=boxsize, seed=100 + seed)
        galaxies = draw_galaxies(candidates, params, occupation, density=density, seed=seed)
        drawn.append(measure_box({name: Particles(sample.positions) for name, sample in galaxies.items()}, statistics, boxsize, nthreads=args.nthreads))
        if seed >= args.nboxes_noise: continue
        particles, uniform, min_probability = {}, np.random.default_rng(seed).uniform(size=candidates.size), 0.1
        for name in occupation:
            ncen, nsat = occupation[name](params[name], candidates.logmass)[:2]
            probabilities = np.asarray(candidates.weights * np.where(candidates.is_satellite, nsat, ncen))
            # Most candidates are improbable: a part of them, with larger weights, has the same expected pairs and is much faster
            kept = uniform * min_probability < probabilities
            particles[name] = Particles(candidates.positions[kept], np.maximum(probabilities[kept], min_probability))
        expected.append(measure_box(particles, statistics, boxsize, nthreads=args.nthreads))
    drawn, expected = lsstypes.cov(drawn), lsstypes.cov(expected)

    # Simulation of the predictions, and its pair counts
    simulation_boxsize = 400.
    simulation = get_toy_candidates(nhalos=int(2.5e-3 * simulation_boxsize**3), boxsize=simulation_boxsize, seed=2)
    tables = {statistic: compute_count2_table(simulation, label_edges={'logmass': np.arange(12., 17., 0.1)}, cell_edges={'logmass': np.arange(12., 17., 0.01)}, nthreads=args.nthreads, **kwargs)
              for statistic, kwargs in statistics.items()}

    covariance = lsstypes.CovarianceMatrix(value=drawn.corrcoef() * np.outer(errors, errors) + expected.value() * (boxsize / simulation_boxsize)**3, observable=data, attrs={'nboxes': args.nboxes})
    if args.output is not None: covariance.write(args.output)
    # The inverse of a noisy covariance matrix is too large on average (Hartlap et al. 2007, https://arxiv.org/abs/astro-ph/0608064)
    precision = (args.nboxes - data.size - 2.) / (args.nboxes - 1.) * covariance.inv()

    prediction = np.concatenate([np.ravel(compute_correlation2(tables[statistic], params, occupation, fields=[names])[names]) for names, statistic in elements])
    difference = data.value() - prediction
    print(f'errors of the jackknife / errors of the small boxes scaled to the volume of the survey: {np.mean(errors / drawn.std()) * (survey_boxsize / boxsize)**1.5:.2f} on average')
    print(f'chi2 = {difference @ precision @ difference:.1f} for {data.size} elements, at the parameters of the toy survey')
