"""
Correlation functions expected from a HOD, without drawing galaxies.

Halos are populated independently of each other. The mean number of galaxy pairs in different halos is then the number of candidate
pairs weighted by the product of their probabilities. The pairs of a same halo are counted apart, because conformity between the
central and the satellites correlates them. The prediction is a smooth function of the HOD parameters.

References
----------
- Zheng and Guo 2016, https://arxiv.org/abs/1506.07523
"""

import dataclasses
import itertools
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from lsstypes import Count2, Count2Pole, Count2Poles, ObservableLeaf, ObservableTree, read
from scipy import sparse, special


class Count2Table(NamedTuple):
    """
    Pair counts of the candidates, for each pair of labels.

    Candidates of the same label share their clustering. Their occupation is averaged over the finer cells of the label.
    The pairs are counted either in the transverse separation rp, up to a line-of-sight separation ``pimax``, for the projected
    correlation function, or in the separation s, for the multipoles ``ells``. In the latter case, each pair is weighted by
    (2 ell + 1) times the Legendre polynomial of its cosine angle to the line of sight.

    Parameters
    ----------
    alpha_c : array of shape (nalpha_c,)
        Central velocity biases at which the pairs are counted.
    alpha_s : array of shape (nalpha_s,)
        Satellite velocity biases at which the pairs are counted.
    central_counts : array of shape (nalpha_c, ncentral_labels, ncentral_labels, nbins, nells)
        Pairs of centres, weighted by the product of the candidate weights. The size of the last axis is 1 for the projected correlation
        function.
    central_satellite_counts : array of shape (nalpha_c, nalpha_s, ncentral_labels, nsatellite_labels, nbins, nells)
        Pairs of a centre and a particle of different halos, in both orders.
    satellite_counts : array of shape (nalpha_s, nsatellite_labels, nsatellite_labels, nbins, nells)
        Pairs of particles of different halos.
    same_halo_central_satellite_counts : array of shape (nalpha_c, nalpha_s, ncells, nbins, nells)
        Pairs of the centre and a particle of a same halo, for the cell of the particle. The sampling of the halo is weighted once.
    same_halo_satellite_counts : array of shape (nalpha_s, ncells, nbins, nells)
        Pairs of particles of a same halo, for the cell of the particles. The sampling of the halo is weighted once.
    label_weight : array of shape (nlabels,)
        Sum of the candidate weights in each label. The labels of centres come first.
    cell_label : integer array of shape (ncells,)
        Label of each cell.
    cell_is_satellite : bool array of shape (ncells,)
        True for a cell of halo particles, False for a cell of halo centres.
    cell_weight : array of shape (ncells,)
        Sum of the candidate weights in each cell.
    cell_logmass : array of shape (ncells,)
        Mean logarithm (base 10) of the halo mass in each cell.
    cell_properties : dict
        Mean secondary properties of the halos in each cell, each an array of shape (ncells,).
    edges : array of shape (nbins + 1,)
        Edges of the bins in rp, or in s for the multipoles, in Mpc/h.
    pimax : float, None
        Maximum line-of-sight separation, in Mpc/h. None for the multipoles.
    ells : integer array of shape (nells,), None
        Orders of the multipoles. None for the projected correlation function.
    boxsize : float
        Side of the periodic box, in Mpc/h.
    """
    alpha_c: jax.Array
    alpha_s: jax.Array
    central_counts: jax.Array
    central_satellite_counts: jax.Array
    satellite_counts: jax.Array
    same_halo_central_satellite_counts: jax.Array
    same_halo_satellite_counts: jax.Array
    label_weight: jax.Array
    cell_label: jax.Array
    cell_is_satellite: jax.Array
    cell_weight: jax.Array
    cell_logmass: jax.Array
    cell_properties: dict
    edges: jax.Array
    pimax: float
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

        - 'central_central', 'central_satellite' and 'satellite_satellite': pairs of candidates of different halos, with axes 'alpha_c' and 'alpha_s',
          the velocity biases of the centrals and satellites, if they matter for the pair, 'label1', 'label2' and 'rp'. They are normalized by the
          product of the weights of the two labels;
        - 'same_halo_central_satellite' and 'same_halo_satellite_satellite': pairs of a same halo, with axes 'alpha_c' and 'alpha_s', 'cell' and 'rp';
        - 'cells': weight, label, type, mass and secondary properties of each cell.

        The counts are :class:`lsstypes.Count2`. For the multipoles, they are :class:`lsstypes.Count2Poles`, and the separation is 's'.
        """
        is_projected = self.ells is None
        separation, bins = 'rp' if is_projected else 's', np.column_stack([self.edges[:-1], self.edges[1:]])

        def get_counts(counts, names, norm=None, **coords):
            coords = {name: np.asarray(getattr(self, name)) for name in names} | coords | {separation: bins.mean(axis=-1)}
            kwargs = dict(norm=norm, coords=list(coords)) | coords | {f'{separation}_edges': bins}
            if is_projected: return Count2(counts=counts[..., 0], **kwargs)
            return Count2Poles([Count2Pole(counts=counts[..., ill], ell=ell, **kwargs) for ill, ell in enumerate(self.ells)])

        label, cell, ncentral = np.arange(len(self.label_weight)), np.arange(len(self.cell_label)), self.central_counts.shape[1]
        # An empty label has no count, whatever its normalization
        label_weight = np.where(self.label_weight == 0., 1., self.label_weight)
        norm = np.multiply.outer(label_weight, label_weight)[..., None]
        central, satellite = slice(0, ncentral), slice(ncentral, None)
        branches = {name: get_counts(counts, names, norm=norm[label1, label2], label1=label[label1], label2=label[label2])
                    for name, counts, names, label1, label2 in [('central_central', self.central_counts, ['alpha_c'], central, central),
                                                                ('central_satellite', self.central_satellite_counts, ['alpha_c', 'alpha_s'], central, satellite),
                                                                ('satellite_satellite', self.satellite_counts, ['alpha_s'], satellite, satellite)]}
        branches |= {'same_halo_central_satellite': get_counts(self.same_halo_central_satellite_counts, ['alpha_c', 'alpha_s'], cell=cell),
                     'same_halo_satellite_satellite': get_counts(self.same_halo_satellite_counts, ['alpha_s'], cell=cell),
                     'cells': ObservableLeaf(cell=cell, weight=self.cell_weight, label=self.cell_label, is_satellite=self.cell_is_satellite,
                                             logmass=self.cell_logmass, **self.cell_properties, coords=['cell'])}
        attrs = {'boxsize': self.boxsize} | ({'pimax': self.pimax} if is_projected else {})
        ObservableTree(list(branches.values()), observables=list(branches), attrs=attrs).write(filename)

    @classmethod
    def read(cls, filename):
        """
        Read a table.

        Parameters
        ----------
        filename : str, Path

        Returns
        -------
        table : Count2Table
        """
        tree = read(filename)
        central_satellite, cells = tree.get('central_satellite'), tree.get('cells')
        is_projected = isinstance(central_satellite, Count2)
        ells = None if is_projected else np.array(central_satellite.ells)

        def get_counts(name):
            poles = [tree.get(name)] if is_projected else [tree.get(name).get(ell) for ell in ells]
            return np.stack([pole.values('counts') for pole in poles], axis=-1)

        pole = central_satellite if is_projected else central_satellite.get(ells[0])
        bins = pole.edges('rp' if is_projected else 's')
        cell = {name: cells.values(name) for name in cells._values_names}
        label_weight = np.bincount(cell['label'], weights=cell['weight'])
        return cls(alpha_c=pole.coords('alpha_c'), alpha_s=pole.coords('alpha_s'), central_counts=get_counts('central_central'),
                   central_satellite_counts=get_counts('central_satellite'), satellite_counts=get_counts('satellite_satellite'),
                   same_halo_central_satellite_counts=get_counts('same_halo_central_satellite'),
                   same_halo_satellite_counts=get_counts('same_halo_satellite_satellite'), label_weight=label_weight, cell_label=cell.pop('label'),
                   cell_is_satellite=cell.pop('is_satellite'), cell_weight=cell.pop('weight'), cell_logmass=cell.pop('logmass'), cell_properties=cell,
                   edges=np.append(bins[:, 0], bins[-1, 1]), pimax=tree.attrs.get('pimax', None), ells=ells, boxsize=tree.attrs['boxsize'])


def _count2_to_correlation(npairs, ngalaxies1, ngalaxies2, edges, pimax, ells, boxsize):
    # Projected correlation function, of shape (nbins,), or multipoles, of shape (nells, nbins), for pair counts of shape (nbins, nells)
    if ells is None:
        # Integral of xi(rp, pi) over -pimax < pi < pimax
        area = jnp.pi * (edges[1:]**2 - edges[:-1]**2)
        return npairs[:, 0] * boxsize**3 / (ngalaxies1 * ngalaxies2 * area) - 2. * pimax
    volume = 4. / 3. * jnp.pi * (edges[1:]**3 - edges[:-1]**3)
    return npairs.T * boxsize**3 / (ngalaxies1 * ngalaxies2 * volume) - (jnp.asarray(ells) == 0)[:, None]


def _compute_count2(*particles, edges, pimax, ells, boxsize, nlabels=0, nthreads=None):
    # Weighted pairs within a sample of particles, or between two, of shape (nbins, nells), for each pair of labels if any, which are the splits of the particles
    from cucount.numpy import BinAttrs, MeshAttrs, SplitAttrs, count2
    if ells is None:
        battrs = BinAttrs(rp=(edges, 'z'), pi=(np.array([-pimax, pimax]), 'z'))
    else:
        battrs = BinAttrs(s=edges, pole=(ells, 'z'))
    kwargs = {}
    if nlabels:
        kwargs['spattrs'] = SplitAttrs(mode='matrix', nsplits=nlabels)
    # The periodic box is centred on 0
    particles = [particle.clone(positions=particle.positions - boxsize / 2.) for particle in particles]
    mattrs = MeshAttrs(*particles, boxsize=boxsize, periodic=True, battrs=battrs, backend='cpu')
    tuning = {} if nthreads is None else {'nthreads': nthreads}
    return count2(particles[0], particles[-1], battrs=battrs, mattrs=mattrs, backend='cpu', tuning=tuning, **kwargs)['weight']


def compute_box_particle2_correlation(*particles, edges, boxsize, pimax=40., ells=None, nthreads=None):
    """
    Correlation function of particles in a periodic box, from one count of their pairs.

    The particles are galaxies, e.g. those of :func:`draw_galaxies`, or candidates weighted by their probability to host a galaxy. The latter give the expected
    correlation function if all the candidates are independent, also within a halo, which excludes conformity.

    Parameters
    ----------
    particles : cucount.numpy.Particles
        Positions in [0, boxsize), in Mpc/h, and weights, of one sample, or of two for their cross-correlation. The line of sight is z.
    edges : array
        Edges of the bins in rp, or in s for the multipoles, in Mpc/h. They exclude 0.
    boxsize : float
        Side of the box, in Mpc/h.
    pimax : float, default=40.
        Maximum line-of-sight separation of the projected correlation function, in Mpc/h.
    ells : list of int, optional
        Orders of the multipoles. The default is the projected correlation function.
    nthreads : int, optional
        Number of threads.

    Returns
    -------
    correlation : array
        Projected correlation function, of shape (nbins,), or multipoles, of shape (nells, nbins).
    """
    from cucount.numpy import WeightAttrs
    edges, wattrs = np.asarray(edges), WeightAttrs()
    if ells is not None: pimax, ells = None, np.asarray(ells)
    # Many candidates have a null probability
    particles = [particle[wattrs(particle) != 0.] for particle in particles]
    npairs = _compute_count2(*particles, edges=edges, pimax=pimax, ells=ells, boxsize=boxsize, nthreads=nthreads)
    ngalaxies = [wattrs(particle).sum() for particle in particles]
    return np.asarray(_count2_to_correlation(npairs, ngalaxies[0], ngalaxies[-1], edges, pimax, ells, boxsize))


def compute_count2_table(candidates, edges, label_edges, cell_edges, nodes=None, pimax=40., ells=None, alpha_c=(0.,), alpha_s=(1.,), known_counts=None, seed=42, nthreads=None):
    """
    Count the pairs of candidates for each pair of labels.

    Parameters
    ----------
    candidates : Candidates
    edges : array
        Edges of the bins in rp, or in s for the multipoles, in Mpc/h. They exclude 0.
    label_edges : dict
        Edges of the labels in 'logmass' and in the secondary properties, on which the clustering is resolved.
        Centres and particles have separate labels. Candidates beyond the edges are in the first or last label.
    cell_edges : dict
        Edges of the cells in the same variables or others, on which the occupation is resolved.
        A cell is split between the labels it overlaps.
    nodes : dict, optional
        Evenly spaced values, at least 3, of the secondary properties between which the occupation is interpolated linearly, instead of label
        and cell edges. The mean error of this interpolation is corrected, if all the nodes have candidates in a cell.
        This suits the properties on which the clustering depends strongly and the occupation smoothly, such as those of assembly bias.
        Each candidate is randomly given one of its two neighbouring nodes, once for all, which leaves a small noise in the table.
    pimax : float, default=40.
        Maximum line-of-sight separation of the projected correlation function, in Mpc/h.
    ells : list of int, optional
        Orders of the multipoles. The default is the projected correlation function.
    alpha_c : array, default=(0.,)
        Central velocity biases at which the pairs are counted. The velocity of a central relative to its halo is a Gaussian random variable,
        of dispersion this bias times the one of the halo. Predictions interpolate between these values with polynomials of ``alpha_c**2``.
    alpha_s : array, default=(1.,)
        Satellite velocity biases at which the pairs are counted. The velocity of a satellite relative to its halo is the one of its
        particle times this bias. Predictions interpolate between these positive values, best evenly spaced in logarithm.
    known_counts : dict, optional
        Counts of the table that are known already, and hence not counted: 'central_counts', both 'satellite_counts' and 'same_halo_satellite_counts',
        or both 'central_satellite_counts' and 'same_halo_central_satellite_counts'. They come from tables of the same candidates, with other weights of the particles:
        the counts of the centres are then the same, and those of a centre and a particle are linear in these weights.
    seed : int, default=42
        Seed of the random nodes.
    nthreads : int, optional
        Number of threads.

    Returns
    -------
    table : Count2Table
    """
    from cucount.numpy import Particles
    edges = np.asarray(edges)
    if ells is not None: pimax, ells = None, np.asarray(ells)
    if edges[0] <= 0.: raise ValueError('edges must exclude 0: the table does not separate the pairs of a candidate with itself')

    label_edges, cell_edges, properties, nodes = dict(label_edges), dict(cell_edges), dict(candidates.properties), nodes or {}
    sizes = [len(values) for values in nodes.values()]
    nnodes = int(np.prod(sizes))
    rng = np.random.default_rng(seed)
    for name, values in nodes.items():
        values = np.asarray(values, dtype='f8')
        if len(values) < 3 or not np.allclose(np.diff(values), values[1] - values[0]): raise ValueError(f'{name} needs at least 3 evenly spaced nodes')
        index = np.clip(np.searchsorted(values, properties[name], side='right') - 1, 0, len(values) - 2)
        fraction = (properties[name] - values[index]) / np.diff(values)[index]
        # The nodes are the last variables of the grids of labels and cells
        if name in label_edges or name in cell_edges: raise ValueError(f'{name} has nodes, and hence no edges')
        properties[name] = values[index + (rng.uniform(size=candidates.size) < fraction)]
        label_edges[name] = cell_edges[name] = np.concatenate([[values[0] - 1.], (values[1:] + values[:-1]) / 2., [values[-1] + 1.]])
    candidates = dataclasses.replace(candidates, properties=properties)

    def digitize(grid_edges):
        # Index of each candidate in the grid of edges, times two for centres and particles
        index = candidates.is_satellite.astype('i8')
        for name, array in grid_edges.items():
            value = candidates.logmass if name == 'logmass' else candidates.properties[name]
            size = len(array) - 1
            index = index * size + np.clip(np.searchsorted(array, value, side='right') - 1, 0, size - 1)
        return index

    # Only the labels and cells which have candidates are kept
    grid_label = digitize(label_edges)
    unique_labels, labels = np.unique(grid_label, return_inverse=True)
    grid_cell = digitize(cell_edges)
    # A multiple of the number of nodes
    grid_size = (grid_cell.max() // nnodes + 1) * nnodes
    unique_cells, cells = np.unique(labels * grid_size + grid_cell, return_inverse=True)
    nlabels = len(unique_labels)
    cell_weight = np.bincount(cells, weights=candidates.weights)

    def average(value):
        return np.bincount(cells, weights=candidates.weights * value) / cell_weight

    is_satellite, logmass = average(candidates.is_satellite) > 0.5, average(candidates.logmass)
    nbins, nells, ncells = len(edges) - 1, 1 if ells is None else len(ells), len(unique_cells)
    alpha_c, alpha_s = np.atleast_1d(alpha_c).astype('f8'), np.atleast_1d(alpha_s).astype('f8')

    # Centres, then particles, each sorted by halo. The labels of the centres come first.
    indices = [np.flatnonzero(candidates.is_satellite == is_particle) for is_particle in [False, True]]
    indices = [index[np.argsort(candidates.halo_id[index], kind='stable')] for index in indices]
    ncentral = labels[indices[0]].max() + 1
    label_sizes, kind_labels, kind_cells = [ncentral, nlabels - ncentral], [labels[index] - first for index, first in zip(indices, [0, ncentral])], [cells[index] for index in indices]
    kinds_candidates = centres, particles = [candidates[index] for index in indices]

    def get_same_halo_pairs(kind1, kind2):
        # Rows of the pairs of candidates of a same halo, each pair once
        if kind1 != kind2:
            row = np.minimum(np.searchsorted(centres.halo_id, particles.halo_id), centres.size - 1)
            second = np.flatnonzero(centres.halo_id[row] == particles.halo_id)
            yield row[second], second
        elif kind1 == 1:
            # The particles of a halo follow each other
            first, lag = np.arange(particles.size), 0
            while True:
                lag += 1
                first = first[first + lag < particles.size]
                first = first[particles.halo_id[first + lag] == particles.halo_id[first]]
                if not first.size: break
                yield first, first + lag

    known_counts = known_counts or {}
    # The rows of these pairs do not depend on the velocity biases: they are kept, in blocks of similar sizes
    same_halo_blocks, block_size = {}, 2**22
    for kinds, name in {(0, 1): 'central_satellite_counts', (1, 1): 'satellite_counts'}.items():
        if name in known_counts: continue
        blocks, pending = [], []
        for pairs in itertools.chain(get_same_halo_pairs(*kinds), [None]):
            if pairs is not None: pending.append(np.stack(pairs).astype('u4'))
            npending = sum(rows.shape[1] for rows in pending)
            if npending >= block_size or (pairs is None and npending):
                blocks += np.array_split(np.concatenate(pending, axis=1), int(np.ceil(npending / block_size)), axis=1)
                pending = []
        same_halo_blocks[kinds] = blocks

    def count(kinds, positions):
        # Pairs of different halos for each pair of labels, and pairs of a same halo for each cell of the second candidate
        particles = [Particles(position, weights=kinds_candidates[kind].weights, splits=kind_labels[kind]) for position, kind in zip(positions, kinds)]
        kind1, kind2, shape = kinds[0], kinds[-1], (label_sizes[kinds[0]], label_sizes[kinds[-1]], nbins, nells)
        counts = _compute_count2(*particles, edges=edges, pimax=pimax, ells=ells, boxsize=candidates.boxsize, nlabels=max(label_sizes), nthreads=nthreads)
        # The pairs of a centre and a particle are counted in both orders, as the others
        counts = counts[:shape[0], :shape[1]].reshape(shape) * len(kinds)
        same_halo_counts, removed, lock = np.zeros((ncells * nbins, nells)), np.zeros((np.prod(shape[:3]), nells)), threading.Lock()

        def add_same_halo_pairs(block):
            first, second = block
            separation = np.abs(positions[-1][second] - positions[0][first])
            separation = np.minimum(separation, candidates.boxsize - separation)
            if ells is None:
                distance = np.hypot(separation[:, 0], separation[:, 1])
                selected = separation[:, 2] < pimax
                legendre = np.ones((first.size, 1))
            else:
                distance = np.sqrt(np.sum(separation**2, axis=-1))
                selected = distance > 0.
                mu = separation[:, 2] / np.where(selected, distance, 1.)
                legendre = np.column_stack([(2 * ell + 1) * special.eval_legendre(ell, mu) for ell in ells])
            ibin = np.searchsorted(edges, distance, side='right') - 1
            selected &= (ibin >= 0) & (ibin < nbins)
            first, second, ibin = first[selected], second[selected], ibin[selected]
            pair_weights = 2. * kinds_candidates[kind1].weights[first] * kinds_candidates[kind2].weights[second]
            pair_labels = (kind_labels[kind1][first] * shape[1] + kind_labels[kind2][second]) * nbins + ibin
            # Both weights include the sampling of the halo, which applies once to the pair
            pair_cells, halo_weights = kind_cells[kind2][second] * nbins + ibin, kinds_candidates[kind2].halo_weights[second]
            for ill in range(nells):
                value = pair_weights * legendre[selected, ill]
                block_removed = np.bincount(pair_labels, weights=value, minlength=len(removed))
                block_counts = np.bincount(pair_cells, weights=value / halo_weights, minlength=len(same_halo_counts))
                with lock:
                    removed[:, ill] += block_removed
                    same_halo_counts[:, ill] += block_counts

        if kinds != (0,):
            with ThreadPoolExecutor(min(nthreads or os.cpu_count(), 32)) as executor: list(executor.map(add_same_halo_pairs, same_halo_blocks[kind1, kind2]))
        removed = removed.reshape(shape)
        if kind1 == kind2: removed = (removed + removed.swapaxes(0, 1)) / 2.
        return counts - removed, same_halo_counts.reshape(ncells, nbins, nells)

    central_positions, satellite_positions = [centres.get_positions(alpha_c=alpha) for alpha in alpha_c], [particles.get_positions(alpha_s=alpha) for alpha in alpha_s]
    counts = {}
    if 'central_counts' not in known_counts: counts['central_counts'] = np.stack([count((0,), [positions])[0] for positions in central_positions])
    if 'satellite_counts' not in known_counts:
        counts['satellite_counts'], counts['same_halo_satellite_counts'] = [np.stack(arrays) for arrays in zip(*[count((1,), [positions]) for positions in satellite_positions])]
    if 'central_satellite_counts' not in known_counts:
        arrays_of_pairs = zip(*[count((0, 1), positions) for positions in itertools.product(central_positions, satellite_positions)])
        counts['central_satellite_counts'], counts['same_halo_central_satellite_counts'] = [np.stack(arrays).reshape((len(alpha_c), len(alpha_s)) + arrays[0].shape) for arrays in arrays_of_pairs]
    label_weight, cell_label, grid_cell = np.bincount(labels, weights=candidates.weights), unique_cells // grid_size, unique_cells % grid_size

    properties = {name: average(value) for name, value in candidates.properties.items()}

    if nodes:
        # The linear interpolation of a function f between nodes exceeds it on average by the square of their spacing times f'' / 12.
        # This matrix removes the excess, on the flattened grid of the nodes
        correction = np.ones((1, 1))
        for size in sizes:
            second_difference = np.zeros((size, size))
            for node in range(size):
                centre = np.clip(node, 1, size - 2)
                second_difference[node, centre - 1:centre + 2] = [1., -2., 1.]
            correction = np.kron(correction, np.eye(size) - second_difference / 12.)

        def correct(array, axis, index):
            # The correction of the occupation is moved to the counts. ``index`` is the position of each element of the axis in grids of nodes that follow each other
            order = np.argsort(index)
            _, first, grid_sizes = np.unique(index[order] // nnodes, return_index=True, return_counts=True)
            # Grids with missing nodes are not corrected
            complete = order[first[grid_sizes == nnodes][:, None] + np.arange(nnodes)]
            others = np.setdiff1d(np.arange(len(index)), complete)
            rows, columns = np.repeat(complete, nnodes, axis=1), np.tile(complete, (1, nnodes))
            matrix = sparse.csr_matrix((np.append(np.tile(correction.ravel(), len(complete)), np.ones(len(others))), (np.append(rows, others), np.append(columns, others))),
                                       shape=(len(index),) * 2)
            array = np.moveaxis(array, axis, 0)
            corrected = matrix.T @ array.reshape(len(array), -1)
            return np.moveaxis(corrected.reshape(array.shape), 0, axis)

        central_labels, satellite_labels = unique_labels[:ncentral], unique_labels[ncentral:]
        corrected_weight = correct(label_weight, 0, unique_labels)
        cell_weight, label_weight = cell_weight * (corrected_weight / label_weight)[cell_label], corrected_weight
        cell_index = (unique_labels[cell_label] // nnodes) * grid_size + grid_cell
        corrections = {'central_counts': [(1, central_labels), (2, central_labels)], 'satellite_counts': [(1, satellite_labels), (2, satellite_labels)],
                       'central_satellite_counts': [(2, central_labels), (3, satellite_labels)],
                       'same_halo_central_satellite_counts': [(2, cell_index)], 'same_halo_satellite_counts': [(1, cell_index)]}
        for name in counts:
            for axis, index in corrections[name]: counts[name] = correct(counts[name], axis, index)

    return Count2Table(alpha_c=alpha_c, alpha_s=alpha_s, **counts, **known_counts, label_weight=label_weight, cell_label=cell_label,
                       cell_is_satellite=is_satellite, cell_weight=cell_weight, cell_logmass=logmass, cell_properties=properties,
                       edges=edges, pimax=pimax, ells=ells, boxsize=candidates.boxsize)


def _interpolate(nodes, value):
    # Lagrange polynomials, equal to 1 at one of the nodes and to 0 at the others
    identity = jnp.eye(nodes.shape[0], dtype=bool)
    return jnp.where(identity, 1., value - nodes).prod(axis=1) / jnp.where(identity, 1., nodes[:, None] - nodes).prod(axis=1)


def _compute_ngalaxies(table, params, occupations):
    # Probability of each state of a halo, mean number of satellites of each tracer in each state, and mean number of galaxies of each tracer in each label.
    # ``occupations`` is a tuple of the name and the function of each tracer
    results = {name: occupation(params[name], table.cell_logmass, table.cell_properties) for name, occupation in occupations}
    # The state is given by the tracer of the central galaxy
    probabilities = {name: result.ncen for name, result in results.items()}
    # The number of satellites in the last state is the one without conformity. The other states only add what conformity changes, whatever the sum of their probabilities.
    probabilities[None] = 1. - sum(probabilities.values())
    satellites, ngalaxies = {}, {}
    for name, result in results.items():
        satellites[name] = {state: (result.nsat_others or {}).get(state, result.nsat) for state in probabilities}
        if result.nsat_conformity is not None: satellites[name][name] = result.nsat_conformity
        nsat = sum(probability * satellites[name][state] for state, probability in probabilities.items())
        ngalaxies[name] = jax.ops.segment_sum(table.cell_weight * jnp.where(table.cell_is_satellite, nsat, result.ncen), table.cell_label, num_segments=table.label_weight.shape[0])
    return probabilities, satellites, ngalaxies


def compute_density(table, params, occupation):
    """
    Expected number density of galaxies, in (h/Mpc)^3.

    Parameters
    ----------
    table : Count2Table
    params : dict
        HOD parameters. With several tracers in the same halos, dictionary of the parameters of each of them.
    occupation : callable, dict
        Function of (params, logmass, properties) returning an :class:`Occupation`. With several tracers, dictionary of the function of each of them.
        The satellites of a tracer may then depend on the tracer of the central galaxy.

    Returns
    -------
    density : float, dict
        With several tracers, dictionary of the density of each of them.
    """
    if not isinstance(occupation, dict):
        return _compute_density(table, {'galaxies': params}, (('galaxies', occupation),))[0]
    return dict(zip(occupation, _compute_density(table, {name: params[name] for name in occupation}, tuple(occupation.items()))))


@partial(jax.jit, static_argnames='occupations')
def _compute_density(table, params, occupations):
    # List of the densities of the tracers
    return [ngalaxies.sum() / table.boxsize**3 for ngalaxies in _compute_ngalaxies(table, params, occupations)[-1].values()]


def compute_correlation2(table, params, occupation, fields=None):
    """
    Expected two-point correlation function, from the table of pair counts. With several tracers in the same halos, these are their auto- and cross-correlations.

    A halo has one central galaxy at most. The satellites of a tracer may depend on the tracer of the central galaxy (conformity).
    For tracers whose galaxies are partly missed, the sum of the numbers of centrals may exceed 1: without conformity, this has no consequence.

    Parameters
    ----------
    table : Count2Table
        For cross-correlations, the pairs must be counted for one value of the velocity biases.
    params : dict
        HOD parameters. With several tracers, dictionary of the parameters of each of them.
        If the pairs are counted for several velocity biases of the centrals or satellites, 'alpha_c' (default: 0) or
        'alpha_s' (default: 1) is interpolated between them, and should not be extrapolated.
    occupation : callable, dict
        Function of (params, logmass, properties) returning an :class:`Occupation`. With several tracers, dictionary of the function of each of them.
    fields : list of (str, str), optional
        With several tracers, names of the two tracers of each correlation function. The default is all the pairs.

    Returns
    -------
    correlation : array, dict
        Projected correlation function, of shape (nbins,), or multipoles, of shape (nells, nbins), depending on the table.
        With several tracers, dictionary of these arrays for each pair of names of ``fields``.
    """
    if not isinstance(occupation, dict):
        if fields is not None: raise ValueError('fields is for several tracers: give the parameters and the occupation of each of them in dictionaries')
        return _compute_correlation2(table, {'galaxies': params}, (('galaxies', occupation),), (('galaxies', 'galaxies'),))[0]
    if fields is None: fields = itertools.combinations_with_replacement(occupation, 2)
    fields = tuple(tuple(names) for names in fields)
    return dict(zip(fields, _compute_correlation2(table, {name: params[name] for name in occupation}, tuple(occupation.items()), fields)))


@partial(jax.jit, static_argnames=('occupations', 'fields'))
def _compute_correlation2(table, params, occupations, fields):
    # List of the correlation functions of the pairs of tracers in ``fields``. ``occupations`` is a tuple of the name and the function of each tracer
    interpolations = {}
    for tracer, values in params.items():
        for name, nodes in {'alpha_c': table.alpha_c, 'alpha_s': table.alpha_s}.items():
            if nodes.shape[0] == 1 and name in values:
                raise ValueError(f'{name} is a parameter, but the pairs are counted for one value only')
        # The velocity bias of the centrals has a symmetric effect, that of the satellites is resolved in logarithm
        interpolations[tracer] = _interpolate(table.alpha_c**2, values.get('alpha_c', 0.)**2), _interpolate(jnp.log(table.alpha_s), jnp.log(values.get('alpha_s', 1.)))

    probabilities, satellites, ngalaxies = _compute_ngalaxies(table, params, occupations)
    correlations, ncentral = [], table.central_counts.shape[1]
    for name1, name2 in fields:
        if name1 != name2 and (table.alpha_c.shape[0] > 1 or table.alpha_s.shape[0] > 1):
            raise NotImplementedError('for cross-correlations, the pairs must be counted for one value of the velocity biases')
        central_interpolation, satellite_interpolation = interpolations[name1]
        # Mean products of the numbers of centrals and satellites of a same halo in each cell
        central_satellite = (probabilities[name1] * satellites[name2][name1] + probabilities[name2] * satellites[name1][name2]) / 2.
        satellite_satellite = sum(probability * satellites[name1][state] * satellites[name2][state] for state, probability in probabilities.items())
        # The candidates of a label have the same mean probability
        (central1, satellite1), (central2, satellite2) = [jnp.split(ngalaxies[name] / table.label_weight, [ncentral]) for name in [name1, name2]]
        npairs = jnp.einsum('a,i,aijbl,j->bl', central_interpolation, central1, table.central_counts, central2)
        npairs += jnp.einsum('a,i,aijbl,j->bl', satellite_interpolation, satellite1, table.satellite_counts, satellite2)
        npairs += jnp.einsum('a,c,acbl->bl', satellite_interpolation, satellite_satellite, table.same_halo_satellite_counts)
        interpolation = jnp.outer(central_interpolation, satellite_interpolation)
        for central, satellite in [(central1, satellite2), (central2, satellite1)]:
            npairs += jnp.einsum('ac,i,acijbl,j->bl', interpolation, central, table.central_satellite_counts, satellite) / 2.
        npairs += jnp.einsum('ac,d,acdbl->bl', interpolation, central_satellite, table.same_halo_central_satellite_counts)
        correlations.append(_count2_to_correlation(npairs, ngalaxies[name1].sum(), ngalaxies[name2].sum(), table.edges, table.pimax, table.ells, table.boxsize))
    return correlations
