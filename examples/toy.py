"""Toy simulation box of the examples."""

import numpy as np

from hodax import Candidates


def get_toy_candidates(nhalos=20000, boxsize=200., seed=42):
    """
    Centres of random halos, and their particles.

    Parameters
    ----------
    nhalos : int, default=20000
        Number of halos.
    boxsize : float, default=200.
        Side of the box, in Mpc/h.
    seed : int, default=42
        Seed of the random numbers.

    Returns
    -------
    candidates : Candidates
    """
    rng = np.random.default_rng(seed)
    # Between 12 and 14.5, with few massive halos
    logmass = 12. + 2.5 * rng.beta(1., 6., nhalos)
    nparticles = rng.poisson(5. * 10**(0.5 * (logmass - 12.)))
    # The centres come first, then the particles of each halo
    halo = np.concatenate([np.arange(nhalos), np.repeat(np.arange(nhalos), nparticles)])
    is_satellite = np.arange(len(halo)) >= nhalos
    positions = rng.uniform(0., boxsize, (nhalos, 3))[halo] + is_satellite[:, None] * rng.normal(0., 0.3, (len(halo), 3))
    # All the halos and one velocity dispersion of 3 Mpc/h along the line of sight
    velocity_displacements = rng.normal(0., 3., len(halo))
    positions[:, 2] += is_satellite * velocity_displacements
    return Candidates(positions=positions % boxsize, velocity_displacements=velocity_displacements, is_satellite=is_satellite,
                      weights=np.where(is_satellite, 1. / np.maximum(nparticles[halo], 1), 1.), logmass=logmass[halo], properties={},
                      halo_id=halo, halo_weights=np.ones(len(halo)), boxsize=boxsize)
