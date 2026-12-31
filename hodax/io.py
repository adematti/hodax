"""Tables of counts on disk, as lsstypes objects."""

import numpy as np
from lsstypes import Count2, Count2Pole, Count2Poles, Count3, ObservableLeaf, ObservableTree, read

from .correlation2 import Count2Table
from .correlation3 import Count3Table


def _get_separation(name, edges):
    # Coordinate and edges of the separation axis ``name``
    return {name: (edges[1:] + edges[:-1]) / 2., f'{name}_edges': np.column_stack([edges[:-1], edges[1:]])}


def _get_norm(label_weight, nlabels):
    # Product of the weights of ``nlabels`` labels. An empty label has no count, whatever its normalization
    norm, label_weight = np.ones(()), np.where(label_weight == 0., 1., label_weight)
    for _ in range(nlabels): norm = np.multiply.outer(norm, label_weight)
    return norm


def _get_edges(counts, name):
    bins = counts.edges(name)
    return np.append(bins[:, 0], bins[-1, 1])


def count2_table_to_lsstypes(table):
    """
    Convert a :class:`Count2Table` to lsstypes.

    The branches of the tree, returned by ``tree.get(name)``, are:

    - 'central_central', 'central_satellite' and 'satellite_satellite': pairs of candidates of different halos, with axes 'alpha_c' and 'alpha_s',
      the velocity biases of the centrals and satellites, if they matter for the pair, 'label1', 'label2' and 'rp'. They are normalized by the
      product of the weights of the two labels;
    - 'same_halo_central_satellite' and 'same_halo_satellite_satellite': pairs of a same halo, with axes 'alpha_c' and 'alpha_s', 'cell' and 'rp';
    - 'cells': weight, label, type, mass and secondary properties of each cell.

    The counts are :class:`lsstypes.Count2`. For the multipoles, they are :class:`lsstypes.Count2Poles`, and the separation is 's'.

    Parameters
    ----------
    table : Count2Table

    Returns
    -------
    tree : ObservableTree
    """
    is_projected = table.ells is None
    separation = _get_separation('rp' if is_projected else 's', np.asarray(table.edges))

    def get_counts(counts, names, norm=None, **coords):
        coords = {name: np.asarray(getattr(table, name)) for name in names} | coords | separation
        kwargs = dict(norm=norm, coords=[name for name in coords if not name.endswith('_edges')]) | coords
        if is_projected: return Count2(counts=counts[..., 0], **kwargs)
        return Count2Poles([Count2Pole(counts=counts[..., ill], ell=ell, **kwargs) for ill, ell in enumerate(table.ells)])

    label, cell, ncentral = np.arange(len(table.label_weight)), np.arange(len(table.cell_label)), table.central_counts.shape[1]
    norm = _get_norm(table.label_weight, 2)[..., None]
    central, satellite = slice(0, ncentral), slice(ncentral, None)
    branches = {name: get_counts(counts, names, norm=norm[label1, label2], label1=label[label1], label2=label[label2])
                for name, counts, names, label1, label2 in [('central_central', table.central_counts, ['alpha_c'], central, central),
                                                            ('central_satellite', table.central_satellite_counts, ['alpha_c', 'alpha_s'], central, satellite),
                                                            ('satellite_satellite', table.satellite_counts, ['alpha_s'], satellite, satellite)]}
    branches |= {'same_halo_central_satellite': get_counts(table.same_halo_central_satellite_counts, ['alpha_c', 'alpha_s'], cell=cell),
                 'same_halo_satellite_satellite': get_counts(table.same_halo_satellite_counts, ['alpha_s'], cell=cell),
                 'cells': ObservableLeaf(cell=cell, weight=table.cell_weight, label=table.cell_label, is_satellite=table.cell_is_satellite,
                                         logmass=table.cell_logmass, **table.cell_properties, coords=['cell'])}
    attrs = {'boxsize': table.boxsize} | ({'pimax': table.pimax} if is_projected else {})
    return ObservableTree(list(branches.values()), observables=list(branches), attrs=attrs)


def count2_table_from_lsstypes(tree):
    """
    Convert the output of :func:`count2_table_to_lsstypes` back to a :class:`Count2Table`.

    Parameters
    ----------
    tree : ObservableTree

    Returns
    -------
    table : Count2Table
    """
    central_satellite, cells = tree.get('central_satellite'), tree.get('cells')
    is_projected = isinstance(central_satellite, Count2)
    ells = None if is_projected else np.array(central_satellite.ells)

    def get_counts(name):
        poles = [tree.get(name)] if is_projected else [tree.get(name).get(ell) for ell in ells]
        return np.stack([pole.values('counts') for pole in poles], axis=-1)

    pole = central_satellite if is_projected else central_satellite.get(ells[0])
    cell = {name: cells.values(name) for name in cells._values_names}
    label_weight = np.bincount(cell['label'], weights=cell['weight'])
    return Count2Table(alpha_c=pole.coords('alpha_c'), alpha_s=pole.coords('alpha_s'), central_counts=get_counts('central_central'),
                       central_satellite_counts=get_counts('central_satellite'), satellite_counts=get_counts('satellite_satellite'),
                       same_halo_central_satellite_counts=get_counts('same_halo_central_satellite'),
                       same_halo_satellite_counts=get_counts('same_halo_satellite_satellite'), label_weight=label_weight, cell_label=cell.pop('label'),
                       cell_is_satellite=cell.pop('is_satellite'), cell_weight=cell.pop('weight'), cell_logmass=cell.pop('logmass'), cell_properties=cell,
                       edges=_get_edges(pole, 'rp' if is_projected else 's'), pimax=tree.attrs.get('pimax', None), ells=ells, boxsize=tree.attrs['boxsize'])


def count3_table_to_lsstypes(table):
    """
    Convert a :class:`Count3Table` to lsstypes.

    The branches of the tree, returned by ``tree.get(name)``, are:

    - 'count2': :class:`lsstypes.Count2` with axes 'label1', 'label2' and 's';
    - 'count3': one :class:`lsstypes.Count3` for each order 'ells' of the Legendre polynomials, with axes 'label1', 'label2', 'label3', 's12'
      and 's13';
    - 'uniform_count2' and 'uniform_count3': the same around uniform positions, which replace 'label1';
    - 'labels' and 'cells': weight of each label, type and mass of each cell;
    - 'projection': matrix from the mean number of galaxies in the cells to the one of the labels.

    The counts are normalized by the product of the weights of their labels.

    Parameters
    ----------
    table : Count3Table

    Returns
    -------
    tree : ObservableTree
    """
    label, cell = np.arange(len(table.label_weight)), np.arange(len(table.cell_logmass))

    def get_counts(cls, counts, labels, separations):
        norm = _get_norm(table.label_weight, len(labels))[(Ellipsis,) + (None,) * len(separations)]
        coords = dict.fromkeys(labels, label)
        for name in separations: coords |= _get_separation(name, np.asarray(table.edges))
        return cls(counts=counts, norm=norm, coords=labels + separations, **coords)

    def get_multipoles(counts, labels):
        return ObservableTree([get_counts(Count3, counts[..., ill], labels, ['s12', 's13']) for ill in range(len(table.ells))], ells=[int(ell) for ell in table.ells])

    branches = {'count2': get_counts(Count2, table.count2, ['label1', 'label2'], ['s']),
                'uniform_count2': get_counts(Count2, table.uniform_count2, ['label2'], ['s']),
                'count3': get_multipoles(table.count3, ['label1', 'label2', 'label3']),
                'uniform_count3': get_multipoles(table.uniform_count3, ['label2', 'label3']),
                'labels': ObservableLeaf(label=label, weight=table.label_weight, coords=['label']),
                'cells': ObservableLeaf(cell=cell, logmass=table.cell_logmass, is_satellite=table.cell_is_satellite, coords=['cell']),
                'projection': ObservableLeaf(label=label, cell=cell, projection=table.projection, coords=['label', 'cell'])}
    return ObservableTree(list(branches.values()), observables=list(branches), attrs={'boxsize': table.boxsize})


def count3_table_from_lsstypes(tree):
    """
    Convert the output of :func:`count3_table_to_lsstypes` back to a :class:`Count3Table`.

    Parameters
    ----------
    tree : ObservableTree

    Returns
    -------
    table : Count3Table
    """
    pairs, cells = tree.get('count2'), tree.get('cells')
    ells = np.array(tree.get('count3').ells)

    def get_multipoles(name):
        return np.stack([tree.get(name).get(ell).values('counts') for ell in ells], axis=-1)

    return Count3Table(count2=pairs.values('counts'), count3=get_multipoles('count3'), uniform_count2=tree.get('uniform_count2').values('counts'),
                       uniform_count3=get_multipoles('uniform_count3'), label_weight=tree.get('labels').values('weight'),
                       projection=tree.get('projection').values('projection'), cell_is_satellite=cells.values('is_satellite'),
                       cell_logmass=cells.values('logmass'), edges=_get_edges(pairs, 's'), ells=ells, boxsize=tree.attrs['boxsize'])


def write_table(filename, table):
    """
    Write a table. :func:`lsstypes.read` also reads the file.

    Parameters
    ----------
    filename : str, Path
    table : Count2Table, Count3Table
    """
    {Count2Table: count2_table_to_lsstypes, Count3Table: count3_table_to_lsstypes}[type(table)](table).write(filename)


def read_table(filename):
    """
    Read a table.

    Parameters
    ----------
    filename : str, Path

    Returns
    -------
    table : Count2Table, Count3Table
    """
    tree = read(filename)
    return (count3_table_from_lsstypes if 'count3' in tree.observables else count2_table_from_lsstypes)(tree)
