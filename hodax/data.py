"""Correlation functions of the galaxies of a survey, to be compared with the predictions."""

import numpy as np
from lsstypes import Count2Correlation, Count2JackknifeCorrelation


def compute_particle2_correlation(*data_randoms, edges, pimax=40., jackknife=None, wattrs=None, backend='cpu', nthreads=None):
    """
    Correlation function of galaxies in a survey, with the estimator of Landy and Szalay 1993.

    Parameters
    ----------
    data_randoms : dict
        'data' and 'randoms' of one tracer, or of two for their cross-correlation. They are :class:`cucount.numpy.Particles`, with Cartesian positions in Mpc/h around the observer,
        and weights. The line of sight is the direction of the midpoint of each pair. The random points must be numerous (see the notes).
    edges : array
        Edges of the bins in rp, or in s for the multipoles, in Mpc/h.
    pimax : float, default=40.
        Maximum line-of-sight separation of the projected correlation function, in Mpc/h. None for the multipoles.
    jackknife : dict, optional
        Options of :class:`cucount.utils.KMeansSubsampler`, which divides the survey in regions for the jackknife errors, e.g. ``{'nsplits': 100}`` for 100 regions of the sky.
        The default is without errors.
    wattrs : cucount.numpy.WeightAttrs, optional
        Weights of the pairs of galaxies, e.g. from their bitwise weights or their angular separation, against fibre collisions.
    backend : str, default='cpu'
        'cuda' to count the pairs on a GPU.
    nthreads : int, optional
        Number of threads on the CPU (default: all).

    Returns
    -------
    correlation : lsstypes.Count2Correlation, lsstypes.Count2JackknifeCorrelation
        Pair counts, in bins of rp and pi of 1 Mpc/h, or of s and 200 bins of mu, the cosine angle to the line of sight.

    Notes
    -----
    The estimator is too large by the inverse of the number of random pairs in each bin of pi or mu. The smallest separations therefore need many random points: 100 pairs per bin are enough
    for 1%. This number, which grows as the square of the number of random points, is in ``correlation.get('RR').values('counts')`` when the weights are 1.

    The methods of the output give the statistics that hodax predicts:

    - ``correlation.project(mode='wp')`` is the projected correlation function;
    - ``correlation.project(mode='poles', ells=(0, 2))`` are the multipoles, for ``pimax=None``;
    - with ``kw_covariance={}``, these also return their jackknife covariance matrix;
    - ``lsstypes.sum([correlation1, correlation2])`` combines parts of a survey that are far from each other;
    - ``correlation.write(filename)`` saves the counts, and :func:`lsstypes.read` reads them.
    """
    from cucount.numpy import BinAttrs, Particles, SplitAttrs, WeightAttrs
    from cucount.types import count2
    edges = np.asarray(edges)
    if pimax is None: battrs = BinAttrs(s=edges, mu=(np.linspace(-1., 1., 201), 'midpoint'))
    else: battrs = BinAttrs(rp=(edges, 'midpoint'), pi=(np.linspace(-pimax, pimax, 2 * int(np.ceil(pimax)) + 1), 'midpoint'))
    if wattrs is None: wattrs = WeightAttrs()
    kwargs = dict(battrs=battrs, backend=backend, tuning={} if nthreads is None else {'nthreads': nthreads})
    data, randoms = [[particles[name] for particles in data_randoms] for name in ['data', 'randoms']]
    if jackknife is not None:
        from cucount.utils import KMeansSubsampler
        # The regions have similar numbers of galaxies, of all the tracers together
        subsampler = KMeansSubsampler(Particles.concatenate(data), wattrs=wattrs, **({'mode': 'angular', 'nside': 512, 'random_state': 42} | jackknife))
        kwargs['spattrs'] = SplitAttrs(mode='jackknife', nsplits=subsampler.nsplits)
        data, randoms = [[particles.clone(splits=subsampler.label(particles)) for particles in sample] for sample in [data, randoms]]

    counts = {'DD': count2(*data, wattrs=wattrs, **kwargs)['weight']}
    # Outside of the pairs of galaxies, each galaxy has its own weight
    data = [particles.clone(weights=wattrs(particles)) for particles in data]
    counts |= {name: count2(*particles, **kwargs)['weight'] for name, particles in {'DR': (data[0], randoms[-1]), 'RD': (randoms[0], data[-1]), 'RR': randoms}.items()}
    return (Count2Correlation if jackknife is None else Count2JackknifeCorrelation)(estimator='landyszalay', **counts)
