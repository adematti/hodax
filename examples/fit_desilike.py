"""
Fit of a halo occupation distribution with desilike, on mock data in a toy simulation box.

hodax predicts the projected correlation function and the density of the galaxies. desilike has the priors, the likelihood and the sampler.
The halos of the toy box are random points, with particles around them (toy.py). For a simulation, replace them by the output of hodax.read_abacushod_candidates.
For the measurements of a survey and their covariance matrix, see compute_covariance.py.

Usage:
    python fit_desilike.py
"""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

from desilike import Parameter, Posterior, Variable, build
from desilike.base import Calculator, GaussianLikelihood
from desilike.samplers import Emcee, Sampler

from hodax import compute_count2_table, compute_correlation2, compute_density, zheng07
from toy import get_toy_candidates


class HODTracerCorrelation2(Calculator):
    """
    Correlation function and density of galaxies that follow a halo occupation distribution.

    Parameters
    ----------
    predict : callable
        Function of the parameters that returns the correlation function and the density.
    priors : dict
        Prior of each parameter that varies.
    namespace : str, optional
        Name of the tracer, prepended to those of the parameters.
    """

    def __init__(self, predict, priors, namespace=None):
        self.params = {name: Parameter(name, prior=prior, namespace=namespace) for name, prior in priors.items()}

    def __post_init__(self, predict, priors, namespace=None):
        self._predict = predict

    def __call__(self):
        self.correlation, self.density = self._predict({name: param.value for name, param in self.params.items()})
        return self.correlation

    def tree_flatten(self):
        return [self.correlation, self.density], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        theory = object.__new__(cls)
        theory.correlation, theory.density = children
        return theory


class HODLikelihood(GaussianLikelihood):
    """
    Gaussian likelihood of the projected correlation function and of the density.

    Parameters
    ----------
    theory : HODTracerCorrelation2
    data : array
        Projected correlation function, then density.
    covariance : array
    """

    def __init__(self, theory, data, covariance):
        self.theory = theory
        self.flatdata = Variable('hod.flatdata', value=jnp.asarray(data))
        self.precision = jnp.linalg.inv(covariance)

    def __call__(self):
        self.flattheory = jnp.append(self.theory.correlation, self.theory.density)
        return super().__call__()


if __name__ == '__main__':

    # Pair counts of the candidates, once for all the parameters
    candidates = get_toy_candidates()
    table = compute_count2_table(candidates, edges=np.geomspace(0.1, 20., 11), pimax=40., label_edges={'logmass': np.arange(12., 17., 0.1)}, cell_edges={'logmass': np.arange(12., 17., 0.01)})

    table = jax.device_put(table)

    def predict(params):
        # The width of the cells makes the number of satellites a smooth function of the parameters
        params = params | {'sigma': 0.3, 'kappa': 0.5, 'width': 0.01}
        return compute_correlation2(table, params, zheng07), compute_density(table, params, zheng07)

    # Mock data, with errors of 5% and a floor
    truth = {'logM_cut': 12.6, 'logM1': 13.3, 'alpha': 1.}
    correlation, density = predict(truth)
    errors = np.append(0.05 * np.abs(correlation) + 1., 0.05 * density)
    data = np.append(correlation, density) + errors * np.random.default_rng(42).normal(size=len(errors))

    priors = {'logM_cut': dict(limits=[12., 14.]), 'logM1': dict(limits=[12.5, 15.]), 'alpha': dict(limits=[0.3, 2.])}
    theory = HODTracerCorrelation2(predict=predict, priors=priors, namespace='LRG')
    posterior = build(Posterior(HODLikelihood(theory=theory, data=data, covariance=np.diag(errors**2))))
    chain = Sampler(posterior, kernel=Emcee(nwalkers=64), rng=42).run(max_steps=1000)
    for name, value in truth.items():
        print(f'{name}: {float(chain.mean(f"LRG.{name}")):.3f} +- {float(chain.std(f"LRG.{name}")):.3f}, truth {value:.3f}')
