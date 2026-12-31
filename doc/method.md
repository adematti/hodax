# Method

## Candidates

A galaxy can only be at the centre of a halo or on one of its particles. These positions are the candidates. A centre hosts a galaxy with probability N_cen, the mean number of centrals of its halo. Each of the n particles of a halo hosts one with probability N_sat / n, with N_sat its mean number of satellites.

A catalogue of galaxies is a random draw with these probabilities. The clustering of one catalogue is noisy, and is not a smooth function of the HOD parameters. hodax calculates the mean number of pairs over all the draws instead:

- Candidates of different halos are drawn independently. The mean number of pairs is the product of their probabilities.
- Candidates of the same halo are correlated if the satellites depend on the central galaxy (conformity). The mean is then taken over the states of the halo, which are no central galaxy, or a central galaxy of one of the tracers. The numbers of central-satellite and satellite-satellite pairs of each state are weighted by its probability.

The correlation function is the ratio of this mean number of pairs to the one of a uniform distribution, for the mean number of galaxies.

### Halos that are not all sampled

The subsamples of AbacusHOD contain a fraction r of the halos of low mass, and each candidate has a weight 1/r. A pair of different halos is in the subsample with probability r1 r2, so its weight is 1 / (r1 r2). A pair of the same halo is there with probability r, so its weight is 1/r. AbacusHOD draws galaxies from the weighted candidates, which gives 1/r² to the pairs of the same halo and a one-halo term that is too high at these masses. hodax gives them 1/r.

## Tables

The probabilities depend on the mass of the halo, and possibly on other properties. The pairs of candidates are counted once, separately for each pair of labels. A label is a bin of these properties, for the centres or for the particles. The prediction is the sum of the counts, each multiplied by the mean probabilities of its two labels ([Zheng and Guo 2016](https://arxiv.org/abs/1506.07523)).

The resolutions of the clustering and of the occupation are separate:

- `label_edges` are the bins of the clustering, which varies slowly with mass. Bins of 0.05 dex are enough for an error of 0.2%. Candidates beyond the edges are in the first or last bin, so select the masses of the candidates to exclude some.
- `cell_edges` are much finer bins, over which the occupation is averaged. Their number has almost no effect on the computing time. They should be narrower than the smallest `sigma` of the prior, or the density becomes a staircase in `logM_cut`, with a wrong gradient.

The threshold of the satellites, `kappa` times 10^`logM_cut`, is sharp for any `sigma`. If `alpha` is small, it makes the same staircase. The parameter `width`, equal to the width of the cells in dex, averages the number of satellites over each cell and removes it.

Pairs of the same halo are counted by cell, as their two candidates have the same mass and properties.

### Assembly bias

Halos of the same mass have a clustering that depends strongly on their environment and concentration. Bins would have to be very narrow. `nodes` are more accurate than as many bins. Each candidate is randomly given one of its two neighbouring nodes, with probabilities linear in its property. The mean over these choices is exact for an occupation that is linear between the nodes, and the curvature of the occupation is corrected at first order.

| Labels, for the same box | Largest error of the projected correlation function |
|---|---|
| Mass only | 5 to 22% |
| 4 and 5 bins of the two properties | 2.7% |
| 5 and 5 nodes | 0.6%, or 1.4% with `sigma` = 0.03 |

The choice of the nodes is random, and is made once. The noise that it leaves is the same for all the HODs, and decreases with the volume of the box.

### Velocity biases

The pairs are counted at a few values of `alpha_c` and `alpha_s`. The predictions interpolate between them, with polynomials in `alpha_c`² and in the logarithm of `alpha_s`:

- `alpha_s` multiplies the velocity of the satellites relative to their halo.
- `alpha_c` is the dispersion of the velocity of the centrals relative to their halo, in units of the velocity dispersion of the halo. The velocity is a Gaussian random number, the one of the subsamples for AbacusHOD.

Do not extrapolate. The prior should not exceed the range of the table. The projected correlation function depends little on the velocities when `pimax` is large, and the multipoles constrain them.

### Three-point function

There is one entry per triplet of labels, so there must be few of them. The labels are nodes in halo mass, with the same random choice as above. The multipoles are counted from the spherical harmonics of the neighbours of each candidate, without a loop over triplets. The random positions of the usual estimator are replaced by a uniform grid, whose size is `grid_size`.

`compute_box_particle3_correlation` measures the three-point function of a catalogue of galaxies in a box in the same way.

## Changes of the candidates

These methods of `Candidates` return new candidates, to be counted in another table:

| Method | Effect |
|---|---|
| `displace(displacements)` | Moves each candidate along the line of sight, for example by a redshift error times `velocity_to_distance` |
| `scale_halo_velocities(factor)` | Multiplies the velocities of the halos, as for another growth rate |
| `scale_satellite_velocities(slope)` | Multiplies the velocities of the satellites relative to their halo by a power law of their radius |
| `stretch_satellite_velocities(tail)` | Gives longer tails to these velocities, with the same variance: a Gaussian distribution becomes an exponential one for `tail = 1` |
| `tilt_satellite_profile(tilt)` | Moves the satellites inwards or outwards, as the parameter `s` of AbacusHOD |
| `add_outer_satellites(fraction)` | Moves a fraction of the satellites around the halos, with an exponential distribution of the distance to the centre, as for ELGs |
| `subsample(max_size)` | Keeps at most this number of centres and of particles in each 0.1 dex of mass, and increases their weights |

The numbers of pairs are quadratic in `tilt` and in `fraction`. Predictions from three tables, e.g. at 0, 0.5 and 1 for `fraction`, therefore give the pairs at any other value exactly. The pairs of centres do not depend on them. They can be given to the next tables with `known_counts`, instead of being counted again.

ELGs live in halos of low mass, which are numerous. `subsample` keeps the time and the memory reasonable. With 40,000 centres and 20,000 particles per 0.1 dex in a box of 500 Mpc/h, the noise is about 1% for the projected correlation function and the monopole, and 3% for the quadrupole. Add the outer satellites first, then subsample, then add the redshift errors.

## Measurements of a survey

`compute_particle2_correlation` uses the estimator of [Landy and Szalay 1993](https://ui.adsabs.harvard.edu/abs/1993ApJ...412...64L), (DD - DR - RD + RR) / RR, in bins of rp and pi, or of s and mu. The bins are then summed over pi for the projected correlation function, or projected on Legendre polynomials.

At small separations, the bins of pi or mu contain few random pairs. The mean of 1 / RR is larger than the inverse of the mean of RR, by the inverse of the number of pairs in the bin, so the correlation function is too large. With 13 pairs per bin, the monopole of a toy survey was 7% too large. The remedy is to use more random points: the number of pairs grows as their square, and 100 pairs per bin reduce the bias to 1%.

The regions of the jackknife are groups of galaxies on the sky, of similar sizes. The pairs between two regions are weighted as in [Mohammad and Percival 2022](https://arxiv.org/abs/2109.07071).

## Covariance matrix

A joint fit has many elements: several statistics of several tracers and their cross-correlations. The covariance matrix that [examples/compute_covariance.py](../examples/compute_covariance.py) calculates has three pieces, C_ij = R_ij e_i e_j + N_ij:

- The errors e are those of the jackknife. They include the properties of the data, but the number of regions is too small for the whole matrix.
- The correlations R are those of the measurements in many small boxes. `draw_galaxies` populates all the tracers in the same halos, with one central galaxy at most per halo.
- The noise of the simulation N comes from its finite volume. It is the covariance of the expected correlation functions of the small boxes, divided by the ratio of the volumes.

The galaxies of the boxes must have the noise of the data. A survey misses galaxies, and the weights of the observed ones replace them in the mean, but not in the noise. The boxes have the noise of the data at the effective density, the inverse of the shot noise of the power spectrum:

    n_eff = A / sum(w^2)

where w are the weights of the galaxies, and A is the normalization of the power spectrum, the integral of the squared weighted density. `compute_effective_density` calculates A from the galaxies and the random points in cells of 10 Mpc/h, with [jaxpower](https://github.com/adematti/jax-power). It needs no volume, which is difficult to define: the volume between the small holes of the mask is lower than the one that includes them. For equal weights, n_eff is the density of the observed galaxies.

At the density corrected for incompleteness instead, the boxes have too little noise, and their elements are too strongly correlated. For a check, compare the errors of the jackknife with those of the boxes at the smallest separations, scaled to the volume of the survey, (sum(w))^2 / A.

The inverse is multiplied by (n - p - 2) / (n - 1), for n boxes and p elements ([Hartlap et al. 2007](https://arxiv.org/abs/astro-ph/0608064)).

This assumes that everything in the errors of the data has the correlations of the boxes. If a survey has a noise that they do not have, for example because its completeness varies on the sky, its share of the errors has other correlations. Compare the correlations of the jackknife with R before the fit.

The small boxes need parameters close to those of the data. Fit each tracer alone first, with its jackknife covariance matrix.

## Format of the tables

`table.write(filename)` saves a table as an [lsstypes](https://github.com/adematti/lsstypes) tree, in HDF5. `Count2Table.read(filename)` and `Count3Table.read(filename)` read it back. The counts can also be read without hodax:

```python
import lsstypes

tree = lsstypes.read('table.h5')
tree.labels(level=None)                              # {'observables': 'central_central'}, ...
counts = tree.get(observables='central_satellite')   # with axes alpha_c, alpha_s, label1, label2, rp
counts.select(rp=(1., 10.))
```

## Computing time

These times are for a box of 2 Gpc/h with 225 million candidates of LRGs, down to separations of 0.1 Mpc/h. Predictions are measured on an A100 GPU.

| Table | Counts | Prediction | With its gradient |
|---|---|---|---|
| Projected correlation function | 7 minutes on 96 threads | | |
| The same with assembly bias (1739 labels) | 6 minutes on 104 threads | 0.5 ms | 0.9 ms |
| Multipoles, with assembly bias and 4 x 4 velocity biases (3 GB) | 32 minutes on 128 threads | 5 ms | 10 ms |

Many HODs can be calculated together with `jax.vmap`. On a GPU, this is much faster than one after the other.

A function compiled by JAX copies the arrays that it captures. Give a large table as an argument of the compiled functions, or the memory and the compilation time increase.
