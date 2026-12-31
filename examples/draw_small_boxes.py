"""
Covariance matrix of the correlation functions of several tracers, from galaxies drawn in many small simulation boxes.

All the tracers are drawn in the same halos, with the parameters of a first fit of each of them. Their densities must be the effective ones of the observed galaxies, which
hodax.compute_effective_density calculates from the catalogues. The number of pairs, thus their noise, is otherwise too large: it includes the galaxies that are not observed.

The boxes are subsamples prepared for AbacusHOD, such as those of the small boxes of AbacusSummit. The settings are in a JSON file:

    {"boxsize": 500., "particle_mass": 2.1e9, "velocity_to_distance": 0.0129,
     "statistics": {"wp": {"edges": [0.1, 0.3, 1., 3., 10., 30.], "pimax": 40.}, "poles": {"edges": [0.5, 1., 3., 10., 30.], "ells": [0, 2]}},
     "tracers": {"LRG": {"density": 3e-4, "occupation": "zheng07", "params": {"logM_cut": 12.8, "logM1": 13.9, "sigma": 0.3, "alpha": 1., "kappa": 0.5}},
                 "QSO": {"density": 3e-5, "occupation": "zheng07", "params": {"logM_cut": 12.3, "logM1": 14.5, "sigma": 0.3, "alpha": 1., "kappa": 0.5}}},
     "priority": ["QSO", "LRG"]}

- "boxsize", "particle_mass" and "velocity_to_distance" are those of hodax.read_abacushod_candidates, in Mpc/h, Msun/h and Mpc/h / (km/s);
- "statistics" are the options of hodax.compute_box_particle2_correlation. The cross-correlations only have wp;
- "density" is in (h/Mpc)^3, and "occupation" is the name of a function of hodax, whose additional arguments are in "options";
- "priority" lists the tracers whose central galaxies take the place of the others in the halos where the sum of the probabilities exceeds 1. The default is the order of the tracers;
- the other options of a tracer are "min_logmass", the lowest mass of its halos, "outer_satellites", the fraction of its satellites around the halos (Candidates.add_outer_satellites), and
  "velocity_errors", a text file with the errors of the redshifts, in km/s, and their cumulative probability.

Each box is saved when it is done, and skipped when it exists. The output covariance.h5 is a CovarianceMatrix of lsstypes, whose observable is the mean of the boxes. It is the covariance of the
volume of one box: a fit takes its correlation matrix, and the errors of the data (compute_covariance.py).

Usage, on a compute node:
    python draw_small_boxes.py --settings settings.json --subsamples "small_boxes/AbacusSummit_small_c000_ph*/z0.800" --output-dir small_boxes_z0.800 --nprocesses 32 --nthreads 8
"""

import argparse
import functools
import glob
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

import lsstypes
from cucount.numpy import Particles
from lsstypes.types import Count2CorrelationPole, Count2CorrelationPoles, Count2CorrelationWp

import hodax


def measure_box(particles, statistics, boxsize, nthreads=None):
    """
    Correlation functions of each tracer in a box, then projected cross-correlation functions.

    Parameters
    ----------
    particles : dict
        Galaxies of each tracer, or candidates weighted by their probability to host one, as :class:`cucount.numpy.Particles`.
    statistics : dict
        Options of :func:`hodax.compute_box_particle2_correlation` for 'wp', the projected correlation function, and 'poles', the multipoles.
    boxsize : float
        Side of the box, in Mpc/h.
    nthreads : int, optional
        Number of threads.

    Returns
    -------
    observable : lsstypes.ObservableTree
        Correlation functions, with labels 'fields', e.g. 'LRGxLRG', and 'statistics'.
    """
    correlations, fields, labels = [], [], []
    for names in [(name, name) for name in particles] + list(itertools.combinations(particles, 2)):
        for statistic, options in statistics.items():
            if names[0] != names[1] and statistic != 'wp': continue
            values = hodax.compute_box_particle2_correlation(*[particles[name] for name in dict.fromkeys(names)], boxsize=boxsize, nthreads=nthreads, **options)
            edges = np.column_stack([options['edges'][:-1], options['edges'][1:]])
            centres = np.sqrt(edges.prod(axis=-1))
            if statistic == 'wp': correlation = Count2CorrelationWp(rp=centres, rp_edges=edges, value=values)
            else: correlation = Count2CorrelationPoles([Count2CorrelationPole(s=centres, s_edges=edges, value=value, ell=ell) for ell, value in zip(options['ells'], values)])
            correlations.append(correlation)
            fields.append('x'.join(names))
            labels.append(statistic)
    return lsstypes.ObservableTree(correlations, fields=fields, statistics=labels)


def save_box(directory, output_dir, settings, nthreads=None):
    """
    Draw the galaxies of a box, measure their correlation functions and save them, if this is not already done.

    Parameters
    ----------
    directory : str, Path
        Directory of the subsamples of the box.
    output_dir : Path
        Output directory.
    settings : dict
        Settings of the script.
    nthreads : int, optional
        Number of threads.

    Returns
    -------
    filename : Path
    """
    # Name of the box and of its redshift
    name, units, tracers = '_'.join(Path(directory).parts[-2:]), {key: settings[key] for key in ['boxsize', 'particle_mass', 'velocity_to_distance']}, settings['tracers']
    filename = output_dir / f'{name}.h5'
    if filename.exists(): return filename
    # Random numbers that depend on the name of the box only
    everything, candidates, rng = hodax.read_abacushod_candidates(directory, **units), {}, np.random.default_rng(list(name.encode()))
    for tracer, options in tracers.items():
        candidates[tracer] = everything[everything.logmass > options.get('min_logmass', 0.)]
        if 'outer_satellites' in options: candidates[tracer] = candidates[tracer].add_outer_satellites(options['outer_satellites'], seed=rng)
    occupation = {tracer: functools.partial(getattr(hodax, tracers[tracer]['occupation']), **tracers[tracer].get('options', {})) for tracer in settings.get('priority', tracers)}
    galaxies = hodax.draw_galaxies(candidates, {tracer: options['params'] for tracer, options in tracers.items()}, occupation,
                                   density={tracer: options['density'] for tracer, options in tracers.items()}, seed=rng)
    for tracer, options in tracers.items():
        if 'velocity_errors' in options:
            velocities, probabilities = np.loadtxt(options['velocity_errors'], unpack=True)
            galaxies[tracer] = galaxies[tracer].displace(np.interp(rng.uniform(size=galaxies[tracer].size), probabilities, velocities) * units['velocity_to_distance'])
    observable = measure_box({tracer: Particles(galaxies[tracer].positions) for tracer in tracers}, settings['statistics'], units['boxsize'], nthreads=nthreads)
    observable = observable.clone(attrs={'tracers': list(tracers), 'density': [galaxies[tracer].size / units['boxsize']**3 for tracer in tracers]})
    # An interrupted run does not leave an incomplete file
    temporary = filename.with_name(f'{name}.tmp.h5')
    observable.write(temporary)
    return temporary.rename(filename)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True, help='JSON file')
    parser.add_argument('--subsamples', required=True, help='pattern of the directories of the subsamples, one for each box')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--nboxes', type=int, default=None, help='maximum number of boxes (default: all)')
    parser.add_argument('--nprocesses', type=int, default=1, help='number of boxes at the same time')
    parser.add_argument('--nthreads', type=int, default=None, help='number of threads of each process (default: all)')
    args = parser.parse_args()

    settings, start = json.loads(args.settings.read_text()), time.time()
    # Some boxes may not have been prepared
    directories = [directory for directory in sorted(glob.glob(args.subsamples)) if any(Path(directory).glob('halos_*')) and any(Path(directory).glob('particles_*'))][:args.nboxes]
    (args.output_dir / 'boxes').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.nprocesses, mp_context=get_context('spawn')) as executor:
        filenames = list(executor.map(functools.partial(save_box, output_dir=args.output_dir / 'boxes', settings=settings, nthreads=args.nthreads), directories))

    observables = [lsstypes.read(filename) for filename in filenames]
    tracers, density = list(settings['tracers']), np.mean([observable.attrs['density'] for observable in observables], axis=0)
    covariance = lsstypes.cov(observables).clone(attrs={'nboxes': len(observables), 'boxsize': settings['boxsize'], 'tracers': tracers, 'density': density})
    covariance.write(args.output_dir / 'covariance.h5')
    print(f'{len(observables)} boxes, {covariance.shape[0]} elements, {time.time() - start:.0f} s')
    for tracer, value in zip(tracers, density): print(f'{tracer}: density of {value:.3e} (h/Mpc)^3, and {settings["tracers"][tracer]["density"]:.3e} in the settings')
