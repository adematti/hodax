"""
Three-point correlation function expected from a HOD, without drawing galaxies.

The candidates are populated independently of each other. The mean number of galaxy triplets is then the number of candidate triplets
weighted by the product of their three probabilities, counted once for each triplet of labels.

References
----------
- Slepian and Eisenstein 2015, https://arxiv.org/abs/1506.02040
"""

from functools import partial, reduce
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from lsstypes import Count2, Count3, ObservableLeaf, ObservableTree, read


class Count3Table(NamedTuple):
    """
    Triplet counts of the candidates, for each triplet of labels.

    A label is a node in halo mass, for the halo centres or for the halo particles. The mean number of galaxies per candidate is
    linear between the nodes. Particles 2 and 3 of a triplet are at separations s12 and s13 from particle 1, and the triplet is weighted
    by (2 ell + 1) times the Legendre polynomial of the cosine of the angle between them.

    Parameters
    ----------
    count2 : array of shape (nlabels, nlabels, nbins)
        Pairs of candidates, weighted by the product of the candidate weights.
    count3 : array of shape (nlabels, nlabels, nlabels, nbins, nbins, nells)
        Triplets of three different candidates, weighted by the product of the candidate weights.
    uniform_count2 : array of shape (nlabels, nbins)
        Mean over uniform positions of the number of candidates around them.
    uniform_count3 : array of shape (nlabels, nlabels, nbins, nbins, nells)
        Mean over uniform positions, as particle 1, of the number of triplets with two different candidates.
    label_weight : array of shape (nlabels,)
        Sum of the candidate weights in each label.
    projection : array of shape (nlabels, ncells)
        Matrix from the mean number of galaxies in the cells to the one at the nodes, a weighted least-squares fit.
    cell_is_satellite : bool array of shape (ncells,)
        True for a cell of halo particles, False for a cell of halo centres.
    cell_logmass : array of shape (ncells,)
        Mean logarithm (base 10) of the halo mass in each cell.
    edges : array of shape (nbins + 1,)
        Edges of the bins in s12 and s13, in Mpc/h.
    ells : integer array of shape (nells,)
        Orders of the multipoles.
    boxsize : float
        Side of the periodic box, in Mpc/h.
    """
    count2: jax.Array
    count3: jax.Array
    uniform_count2: jax.Array
    uniform_count3: jax.Array
    label_weight: jax.Array
    projection: jax.Array
    cell_is_satellite: jax.Array
    cell_logmass: jax.Array
    edges: jax.Array
    ells: jax.Array
    boxsize: float

    def write(self, filename):
        """
        Write the table. :func:`lsstypes.read` also reads the file.

        Parameters
        ----------
        filename : str, Path

        Notes
        -----
        The file is an :class:`lsstypes.ObservableTree`. Its branches, returned by ``tree.get(name)``, are:

        - 'count2': :class:`lsstypes.Count2` with axes 'label1', 'label2' and 's';
        - 'count3': one :class:`lsstypes.Count3` for each order 'ells' of the Legendre polynomials, with axes 'label1', 'label2', 'label3', 's12'
          and 's13';
        - 'uniform_count2' and 'uniform_count3': the same around uniform positions, which replace 'label1';
        - 'labels' and 'cells': weight of each label, type and mass of each cell;
        - 'projection': matrix from the mean number of galaxies in the cells to the one of the labels.

        The counts are normalized by the product of the weights of their labels.
        """
        label, cell, bins = np.arange(len(self.label_weight)), np.arange(len(self.cell_logmass)), np.column_stack([self.edges[:-1], self.edges[1:]])
        # An empty label has no count, whatever its normalization
        label_weight = np.where(self.label_weight == 0., 1., self.label_weight)

        def get_counts(cls, counts, labels, separations):
            norm = reduce(np.multiply.outer, [label_weight] * len(labels))[(Ellipsis,) + (None,) * len(separations)]
            coords = dict.fromkeys(labels, label) | dict.fromkeys(separations, bins.mean(axis=-1))
            return cls(counts=counts, norm=norm, coords=list(coords), **coords, **{f'{name}_edges': bins for name in separations})

        def get_multipoles(counts, labels):
            return ObservableTree([get_counts(Count3, counts[..., ill], labels, ['s12', 's13']) for ill in range(len(self.ells))], ells=[int(ell) for ell in self.ells])

        branches = {'count2': get_counts(Count2, self.count2, ['label1', 'label2'], ['s']),
                    'uniform_count2': get_counts(Count2, self.uniform_count2, ['label2'], ['s']),
                    'count3': get_multipoles(self.count3, ['label1', 'label2', 'label3']),
                    'uniform_count3': get_multipoles(self.uniform_count3, ['label2', 'label3']),
                    'labels': ObservableLeaf(label=label, weight=self.label_weight, coords=['label']),
                    'cells': ObservableLeaf(cell=cell, logmass=self.cell_logmass, is_satellite=self.cell_is_satellite, coords=['cell']),
                    'projection': ObservableLeaf(label=label, cell=cell, projection=self.projection, coords=['label', 'cell'])}
        ObservableTree(list(branches.values()), observables=list(branches), attrs={'boxsize': self.boxsize}).write(filename)

    @classmethod
    def read(cls, filename):
        """
        Read a table.

        Parameters
        ----------
        filename : str, Path

        Returns
        -------
        table : Count3Table
        """
        tree = read(filename)
        pairs, cells, ells = tree.get('count2'), tree.get('cells'), np.array(tree.get('count3').ells)
        bins = pairs.edges('s')

        def get_multipoles(name):
            return np.stack([tree.get(name).get(ell).values('counts') for ell in ells], axis=-1)

        return cls(count2=pairs.values('counts'), count3=get_multipoles('count3'), uniform_count2=tree.get('uniform_count2').values('counts'),
                   uniform_count3=get_multipoles('uniform_count3'), label_weight=tree.get('labels').values('weight'),
                   projection=tree.get('projection').values('projection'), cell_is_satellite=cells.values('is_satellite'),
                   cell_logmass=cells.values('logmass'), edges=np.append(bins[:, 0], bins[-1, 1]), ells=ells, boxsize=tree.attrs['boxsize'])


def _count3_to_correlation(ngalaxies, pairs, triplets, uniform_pairs, uniform_triplets, edges, ells, boxsize):
    # Connected three-point function, of shape (nells, nbins, nbins), for triplets of shape (nbins, nbins, nells).
    # nuniform is the mean number of galaxies in each bin around a position, without clustering
    nuniform = ngalaxies * 4. / 3. * jnp.pi * (edges[1:]**3 - edges[:-1]**3) / boxsize**3
    is_monopole = jnp.asarray(ells) == 0

    def subtract_mean(pairs, triplets):
        # Triplets of the fluctuations of particles 2 and 3 around the mean density, for each particle 1
        disconnected = pairs[:, None] * nuniform + nuniform[:, None] * pairs - nuniform[:, None] * nuniform
        return triplets - disconnected[..., None] * is_monopole

    triplets = subtract_mean(pairs / ngalaxies, triplets / ngalaxies) - subtract_mean(uniform_pairs, uniform_triplets)
    return jnp.moveaxis(triplets, -1, 0) / (nuniform[:, None] * nuniform)


def _compute_count3(positions, weights, edges, ells, boxsize, labels=None, nlabels=1, grid_size=64, nthreads=None):
    # Weighted pairs and triplets of different particles, for each pair and triplet of labels.
    # The last label of particle 1 is a grid of grid_size**3 uniform positions, which the counts are averaged over
    from cucount.numpy import BinAttrs, MeshAttrs, Particles, SplitAttrs, count2, count3
    if labels is None: labels = np.zeros(len(positions), dtype='i8')
    # The periodic box is centred on 0
    positions = positions - boxsize / 2.
    axis = (np.arange(grid_size) + 0.5) * boxsize / grid_size - boxsize / 2.
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
    first = Particles(np.concatenate([positions, grid]), weights=[np.concatenate([weights, np.full(len(grid), 1. / len(grid))])],
                      splits=np.concatenate([labels, np.full(len(grid), nlabels)]))
    second = Particles(positions, weights=[weights], splits=labels)
    spattrs = SplitAttrs(mode='matrix', nsplits=nlabels + 1)
    tuning = {} if nthreads is None else {'nthreads': nthreads}

    battrs = BinAttrs(s=edges)
    mattrs = MeshAttrs(second, boxsize=boxsize, periodic=True, battrs=battrs, backend='cpu')
    kwargs = dict(battrs=battrs, mattrs=mattrs, spattrs=spattrs, backend='cpu', tuning=tuning)
    pairs = count2(first, second, **kwargs)['weight'][:, :nlabels]
    self_pairs = count2(first, Particles(positions, weights=[weights**2], splits=labels), **kwargs)['weight'][:, :nlabels]

    # The Legendre polynomials are the sums over m of the products of spherical harmonics
    projections = [(ell, ell, m) for ell in ells for m in range(ell + 1)]
    battrs = BinAttrs(s=edges, pole=(np.asarray(ells), 'z'))
    counts = count3(first, second, second, battrs12=battrs, battrs13=battrs, mattrs1=mattrs, mattrs2=mattrs, mattrs3=mattrs,
                    ells=projections, spattrs=spattrs, backend='cpu', tuning=tuning)['weight'][:, :nlabels, :nlabels]
    triplets = np.zeros(counts.shape[:-1] + (len(ells),))
    for iprojection, (ell, _, m) in enumerate(projections):
        triplets[..., list(ells).index(ell)] += (1 if m == 0 else 2) * counts[..., iprojection]
    # Remove the triplets in which particles 2 and 3 are the same
    ilabel, ibin = np.ogrid[:nlabels, :len(edges) - 1]
    for ill, ell in enumerate(ells):
        triplets[:, ilabel, ilabel, ibin, ibin, ill] -= (2 * ell + 1) * self_pairs
    return pairs, triplets


def compute_box_particle3_correlation(particles, edges, boxsize, ells=(0, 1, 2, 3, 4), grid_size=64, nthreads=None):
    """
    Three-point correlation function of particles in a periodic box, from one count of their triplets.

    The particles are galaxies, or candidates weighted by their probability to host a galaxy. The latter give the expected three-point correlation function
    if all the candidates are independent, also within a halo, which excludes conformity.

    Parameters
    ----------
    particles : cucount.numpy.Particles
        Positions in [0, boxsize), in Mpc/h, and weights.
    edges : array
        Edges of the bins in s12 and s13, in Mpc/h. They exclude 0.
    boxsize : float
        Side of the box, in Mpc/h.
    ells : list of int, default=(0, 1, 2, 3, 4)
        Orders of the multipoles.
    grid_size : int, default=64
        Number of uniform positions along each side of the box, over which the uncorrelated triplets are averaged.
    nthreads : int, optional
        Number of threads.

    Returns
    -------
    zeta : array of shape (nells, nbins, nbins)
        Coefficients of the connected three-point function on the Legendre polynomials of the angle between s12 and s13.
    """
    from cucount.numpy import WeightAttrs
    edges, weights = np.asarray(edges), WeightAttrs()(particles)
    # Many candidates have a null probability
    selected = weights != 0.
    pairs, triplets = _compute_count3(particles.positions[selected], weights[selected], edges, ells, boxsize, grid_size=grid_size, nthreads=nthreads)
    return np.asarray(_count3_to_correlation(weights.sum(), pairs[0, 0], triplets[0, 0, 0], pairs[1, 0], triplets[1, 0, 0], edges, ells, boxsize))


def compute_count3_table(candidates, edges, central_nodes, satellite_nodes, cell_edges, ells=(0, 1, 2, 3, 4), grid_size=64, seed=42, nthreads=None):
    """
    Count the triplets of candidates for each triplet of labels.

    Each candidate is randomly given the label of one of its two neighbouring nodes, with probabilities linear in its logarithmic halo
    mass. The mean over the labels is then exact for an occupation that is linear between the nodes, also for the triplets of a same halo.

    Parameters
    ----------
    candidates : Candidates
        The halos must be completely sampled, which excludes the lowest masses of the AbacusHOD subsamples.
    edges : array
        Edges of the bins in s12 and s13, in Mpc/h. They exclude 0.
    central_nodes, satellite_nodes : array
        Nodes in 'logmass' of the labels, for the halo centres and for the halo particles. The occupation is constant beyond them.
    cell_edges : array
        Edges in 'logmass' of the finer cells, on which the occupation is computed.
    ells : list of int, default=(0, 1, 2, 3, 4)
        Orders of the multipoles.
    grid_size : int, default=64
        Number of uniform positions along each side of the box, over which the uncorrelated triplets are averaged.
    seed : int, default=42
        Seed of the random labels.
    nthreads : int, optional
        Number of threads.

    Returns
    -------
    table : Count3Table
    """
    edges = np.asarray(edges)
    if edges[0] <= 0.: raise ValueError('edges must exclude 0: the table does not separate the pairs of a candidate with itself')
    if candidates.halo_weights.max() > 1.01:
        raise NotImplementedError('the halos are not completely sampled: select higher masses')

    rng = np.random.default_rng(seed)
    labels = np.empty(candidates.size, dtype='i8')
    projections, cell_logmass, cell_is_satellite = [], [], []
    for is_satellite, nodes, offset in [(False, np.asarray(central_nodes), 0), (True, np.asarray(satellite_nodes), len(central_nodes))]:

        def interpolate(logmass):
            # Index of the node below, and weight of the node above
            index = np.clip(np.searchsorted(nodes, logmass, side='right') - 1, 0, len(nodes) - 2)
            return index, np.clip((logmass - nodes[index]) / (nodes[index + 1] - nodes[index]), 0., 1.)

        selected = candidates.is_satellite == is_satellite
        logmass, weights = candidates.logmass[selected], candidates.weights[selected]
        index, fraction = interpolate(logmass)
        labels[selected] = offset + index + (rng.uniform(size=len(index)) < fraction)

        # Mean mass and weight of the cells, and the fit of the nodes to them
        cells = np.unique(np.searchsorted(cell_edges, logmass, side='right'), return_inverse=True)[1]
        cell_weight = np.bincount(cells, weights=weights)
        logmass = np.bincount(cells, weights=weights * logmass) / cell_weight
        index, fraction = interpolate(logmass)
        design = np.zeros((len(logmass), len(nodes)))
        design[np.arange(len(logmass)), index] = 1. - fraction
        design[np.arange(len(logmass)), index + 1] += fraction
        projections.append(np.linalg.pinv(design * cell_weight[:, None]**0.5) * cell_weight**0.5)
        cell_logmass.append(logmass)
        cell_is_satellite.append(np.full(len(logmass), is_satellite))

    nlabels, cell_is_satellite = len(central_nodes) + len(satellite_nodes), np.concatenate(cell_is_satellite)
    projection = np.zeros((nlabels, len(cell_is_satellite)))
    projection[:len(central_nodes), ~cell_is_satellite], projection[len(central_nodes):, cell_is_satellite] = projections
    pairs, triplets = _compute_count3(candidates.positions, candidates.weights, edges, ells, candidates.boxsize, labels=labels, nlabels=nlabels,
                                      grid_size=grid_size, nthreads=nthreads)
    return Count3Table(count2=pairs[:-1], count3=triplets[:-1], uniform_count2=pairs[-1], uniform_count3=triplets[-1],
                       label_weight=np.bincount(labels, weights=candidates.weights, minlength=nlabels), projection=projection,
                       cell_is_satellite=cell_is_satellite, cell_logmass=np.concatenate(cell_logmass), edges=edges, ells=np.asarray(ells),
                       boxsize=candidates.boxsize)


@partial(jax.jit, static_argnames='occupation')
def compute_correlation3(table, params, occupation):
    """
    Expected three-point correlation function, from the table of triplet counts.

    Conformity, velocity bias and assembly bias are not supported.

    Parameters
    ----------
    table : Count3Table
    params : dict
        HOD parameters.
    occupation : callable
        Function of (params, logmass, properties) returning an :class:`Occupation`. There are no secondary properties.

    Returns
    -------
    zeta : array of shape (nells, nbins, nbins)
        Coefficients of the connected three-point function on the Legendre polynomials of the angle between s12 and s13.
    """
    if 'alpha_c' in params or 'alpha_s' in params:
        raise NotImplementedError('the three-point function with velocity bias is not implemented')
    ncen, nsat, nsat_conformity, _ = occupation(params, table.cell_logmass, {})
    if nsat_conformity is not None:
        raise NotImplementedError('the three-point function with conformity is not implemented')
    # Mean number of galaxies per unit weight of the candidates of each label
    mean = table.projection @ jnp.where(table.cell_is_satellite, nsat, ncen)
    pairs = jnp.einsum('a,abr,b->r', mean, table.count2, mean)
    triplets = jnp.einsum('a,abcrsl,b,c->rsl', mean, table.count3, mean, mean)
    uniform_pairs = jnp.einsum('br,b->r', table.uniform_count2, mean)
    uniform_triplets = jnp.einsum('bcrsl,b,c->rsl', table.uniform_count3, mean, mean)
    return _count3_to_correlation(mean @ table.label_weight, pairs, triplets, uniform_pairs, uniform_triplets, table.edges, table.ells, table.boxsize)
