# hodax

Galaxy clustering from halo occupation distributions (HOD), in JAX. From a simulation box and HOD parameters, it calculates the projected correlation function, the multipoles, the three-point function and the density of galaxies.

- **No sampling noise.** hodax draws no galaxy. It calculates the mean over all the galaxy catalogues that the HOD allows.
- **Fast.** The halos and their particles are counted once, with [cucount](https://github.com/adematti/cucount). A prediction is then a sum over a table, and takes 1 to 10 ms.
- **Differentiable.** Predictions are smooth functions of all the parameters, velocity and assembly biases included.
- **Several tracers.** LRGs, ELGs and QSOs share the halos of one table, which gives their cross-correlations too. The satellites of a halo may depend on its central galaxy (conformity).

hodax is the model only. The priors, the likelihood and the samplers are those of the inference code of your choice, for example [desilike](https://github.com/cosmodesi/desilike/tree/refactor-jax) (see [below](#fits)).

## Installation

```bash
pip install git+https://github.com/adematti/hodax
```

This also installs [cucount](https://github.com/adematti/cucount), which needs a C++ compiler, and [lsstypes](https://github.com/adematti/lsstypes). Counts run on the CPU, and predictions on the CPU or the GPU.

## Quick start

First count the pairs of a simulation box, once. This example reads the halo and particle subsamples that [AbacusHOD](https://abacusutils.readthedocs.io/en/latest/hod.html) prepares:

```python
import numpy as np
from hodax import read_abacushod_candidates, compute_count2_table, write_table

zsnap, Omega_m = 0.8, 0.315
efunc = np.sqrt(Omega_m * (1. + zsnap)**3 + 1. - Omega_m)
candidates = read_abacushod_candidates(directory, boxsize=2000., particle_mass=2.11e9,  # in Mpc/h and Msun/h
                                       velocity_to_distance=(1. + zsnap) / (100. * efunc))  # in Mpc/h / (km/s)

table = compute_count2_table(candidates, edges=np.geomspace(0.1, 30., 13), pimax=40.,  # projected correlation function
                             label_edges={'logmass': np.arange(11., 15.6, 0.05)},  # masses at which the clustering is resolved
                             cell_edges={'logmass': np.arange(11., 15.6, 0.005)})  # finer masses, for the occupation
write_table('table.h5', table)
```

Then predict the clustering of any HOD:

```python
import jax
jax.config.update('jax_enable_x64', True)
from hodax import read_table, compute_correlation2, compute_density, zheng07

table = jax.device_put(read_table('table.h5'))
params = {'logM_cut': 12.75, 'logM1': 13.9, 'sigma': 0.16, 'alpha': 1.17, 'kappa': 0.12}
wp = compute_correlation2(table, params, zheng07)
density = compute_density(table, params, zheng07)  # in (h/Mpc)^3
derivatives = jax.jacfwd(compute_correlation2, argnums=1)(table, params, zheng07)  # one array for each parameter
```

With `ells=(0, 2)` instead of `pimax`, the table is for the multipoles, `edges` are in the separation s, and predictions have shape `(nells, ns)`.

For another simulation, build the [`Candidates`](hodax/candidates.py) from the positions, velocities and masses of its halos and particles. [examples/fit_desilike.py](examples/fit_desilike.py) does it for a toy box.

## Occupations

| Function | Galaxies | Parameters |
|---|---|---|
| `zheng07` | LRGs, QSOs, magnitude-limited samples ([Zheng et al. 2007](https://arxiv.org/abs/astro-ph/0703457)) | `logM_cut`, `sigma`, `logM1`, `alpha`, `kappa` |
| `high_mass_quenched` | ELGs ([Alam et al. 2020](https://arxiv.org/abs/1910.05095)) | the same, and `gamma`, `p_max`, `Q`, `A_s`; `logM1_EE`, `alpha_EE`, `logM1_EL`, `logM1_EQ` for conformity |

An occupation is any JAX function of `(params, logmass, properties)` that returns an `Occupation`. For example, for a power law without threshold:

```python
import jax.numpy as jnp
from hodax import Occupation

def power_law(params, logmass, properties):
    return Occupation(ncen=jnp.minimum(10**(logmass - params['logM_cut']), 1.), nsat=10**(params['alpha'] * (logmass - params['logM1'])))
```

Two extensions are parameters of the predictions, if the table resolves them:

- **Assembly bias.** `Acent` and `Asat` depend on the concentration of the halos, `Bcent` and `Bsat` on their environment. Count the pairs with `nodes={'deltac': np.linspace(-0.5, 0.5, 5), 'fenv': np.linspace(-0.5, 0.5, 5)}`.
- **Velocity bias.** `alpha_c` is for the centrals and `alpha_s` for the satellites. Count the pairs with e.g. `alpha_c=[0., 0.2, 0.4, 0.6], alpha_s=np.geomspace(0.6, 1.5, 4)`. Predictions interpolate between these values.

Others are changes of the candidates before the counts, with one table for each value: redshift errors, growth rate, satellites outside of the halos, profile and velocities of the satellites. They are described in [doc/method.md](doc/method.md#changes-of-the-candidates).

## Several tracers

```python
from hodax import high_mass_quenched

correlations = compute_correlation2(table, {'LRG': params_lrg, 'ELG': params_elg}, {'LRG': zheng07, 'ELG': high_mass_quenched})
correlations['LRG', 'ELG']  # cross-correlation function
```

By default, these are all the auto- and cross-correlations. `fields=[('LRG', 'ELG')]` selects some of them. `compute_density` takes the same dictionaries, and returns the density of each tracer. Give it all the tracers if the satellites of one depend on the central galaxies of another.

## Three-point function

`compute_correlation3` returns the multipoles of the connected three-point function ([Slepian and Eisenstein 2015](https://arxiv.org/abs/1506.02040)), in bins of the separations s12 and s13:

```python
from hodax import compute_count3_table, compute_correlation3

table = compute_count3_table(candidates[candidates.logmass > 12.], edges=np.geomspace(1., 40., 9), ells=(0, 1, 2, 3, 4),
                             central_nodes=np.append(np.arange(12., 13.45, 0.1), [13.7, 14.2, 15.2]), satellite_nodes=np.arange(12., 15.3, 0.2),
                             cell_edges=np.arange(12., 15.6, 0.005))
zeta = compute_correlation3(table, params, zheng07)  # of shape (nells, nbins, nbins)
```

## Fits

[examples/fit_desilike.py](examples/fit_desilike.py) fits an HOD with desilike (branch `refactor-jax`), in two short classes: a calculator, which calls hodax, and a Gaussian likelihood of the correlation function and the density. It needs no data, and takes about a minute on 4 CPU cores.

```bash
pip install "hodax[examples] @ git+https://github.com/adematti/hodax"
python examples/fit_desilike.py
```

Two points matter for any sampler:

- Give the width of the cells as a fixed parameter, `'width': 0.005`. The number of satellites is otherwise a staircase in `kappa` and `logM_cut` when `alpha` is small.
- `logM_cut` and `sigma` are strongly correlated, and so are `logM1` and `alpha`. A first short run gives the covariance that the sampler needs.

## Accuracy

The predictions were compared with the mean of 200 AbacusHOD catalogues, in a box of 500 Mpc/h. Pairs and triplets of candidates counted directly, with their probabilities as weights, agree with it within its error. Tables then add at most:

| Statistic | Error of the table | Labels |
|---|---|---|
| Projected correlation function | 0.2% | 0.05 dex in mass |
| The same with assembly bias | 0.6%, or 1.4% for a sharp mass threshold | 5 x 5 nodes in concentration and environment |
| Monopole of the three-point function | 1.1% below 25 Mpc/h | nodes above |

## Limitations

- Cross-correlations need a table with one value of each velocity bias, common to all the tracers.
- The three-point function has no conformity, no velocity bias, no assembly bias and no dependence on the line of sight. It needs halos that are completely sampled.

## Documentation

- [doc/method.md](doc/method.md) explains the calculation, the choice of the bins, the changes of the candidates, the format of the tables and the computing time.
- The docstrings describe all the arguments.

Names follow those of [desi-clustering](https://github.com/cosmodesi/desi-clustering) and cucount. The number is the order of the statistic: `count2` are pairs and `count3` triplets, `correlation2` and `correlation3` are the two- and three-point functions. `compute_particle2_correlation` counts weighted particles directly, and `compute_correlation2` uses a table.

## Credits

The tabulation follows [Zheng and Guo 2016](https://arxiv.org/abs/1506.07523). The HOD models and the subsamples are those of AbacusHOD ([Yuan et al. 2022](https://arxiv.org/abs/2110.11412)), and the satellites of ELGs those of [Rocher et al. 2023](https://arxiv.org/abs/2306.06319).

## License

hodax is distributed under the [BSD 3-Clause license](LICENSE).
