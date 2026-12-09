# Recorded results

This directory contains the outputs of the original runs (October 2026). Nothing
here was regenerated when the repository was assembled.

## Raw logs

| File | Produced by | Content |
|---|---|---|
| `falsify_core.log` | `validation/falsify_core.py` | Complete output of checks [1]-[10] |
| `domains_search.log` | `optimization/device_search_domains.py` | Complete output: one-event-plus-all-ones domain at `T = 3, 4, 5`; window domains `(T, w)` = (4,2), (6,2), (6,3) |

Columns of `domains_search.log`: domain; `T`; outcomes per step `A`; best feasible
`chi^2` found; the corresponding energy (`T^2 chi^2`); `chi^2` of the sampling
device; the comparison mechanism (for window domains, `chi^2` of the strided device
at level `eps/2`); and a bound printed by the script. For the one-event-plus-all-ones
rows the bound is `e^{2 eps} (e^eps - 1)^2`; for the window rows it is
`ceil(T/w) (e^{2 eps} - 1)^2`, as coded in the script.

## Results recorded without a raw log

The console output of the following two scripts was not retained. The numbers below
were written down from the original runs.

### `optimization/device_search_sparse.py` (`eps = 1`)

| `T` | `s` | `A` | best `chi^2` found | sampling | per-step | ratio to best known |
|---|---|---|---|---|---|---|
| 2 | 1, 2 | 2, 3 | 0.27154 | 0.27154 | 0.12763 | 1.000 |
| 3 | 1 | 2 | 0.12069 | 0.12069 | 0.08508 | 1.000 |
| 3 | 1 | 3 | 0.13009 | 0.12069 | 0.08508 | 1.078 |
| 3 | 2, 3 | 2, 3 | 0.12069 | 0.12069 | 0.03738 | 1.000 |
| 4 | 1 | 2 | 0.06789 | 0.06789 | 0.06381 | 1.000 |
| 4 | 3 | 2 | 0.06789 | 0.06789 | 0.01571 | 1.000 |
| 4 | 2 | 2, 3 | no feasible endpoint from any start | 0.06789 | 0.01571 | n/a |

The single improvement over both mechanisms (`T = 3`, `s = 1`, three outcomes per
step, about 8% in `chi^2`) is an adaptive, asymmetric device. It is a constant-factor
effect on the one-event domain. No results are recorded for the remaining
configurations listed in the script (`T = 4` with `A = 3` and `s` in {1, 3};
`T = 5`; `T = 6`).

### `validation/geom_checks.py`

- Check 1 (top-`s` formula against brute force, `T <= 6`): maximal discrepancy
  `3.6e-15`.
- Check 2 (exact parameter of per-step randomized response, `T <= 7`): exact.
- Check 3 (pathwise energy bound on random boundary points, `T <= 12`, `s <= 4`,
  `eps` in {0.3, 1}): 0 violations; maximal energy-to-bound ratio 0.88.

The mechanism-comparison table printed at the end of this script was not recorded.
