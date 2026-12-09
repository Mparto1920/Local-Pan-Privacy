# Local Pan-Privacy: Geometry, Dynamics, and Capacity

Numerical validation and diagnostic code accompanying the manuscript
**"Local Pan-Privacy: Geometry, Dynamics, and Capacity"**.

Preprint: <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7695539>

## Overview

The manuscript studies local pan-privacy for federated counting over a stream of
length `T`: the whole sequence of on-device states must be differentially private
with respect to the input stream. It shows how the *privacy domain* (the set of
streams against which privacy must hold) determines the minimax error through a
static geometric constraint on the vector of per-step privacy losses, a dynamic
constraint on likelihood-ratio martingales, and the resulting energy capacity.

All results of the manuscript are proved analytically. The code in this repository
was used only to search for errors in the statements before and while the proofs
were written (Appendix D, numerical methodology). No theorem depends on it.

## Repository structure

```text
Local-Pan-Privacy/
├── README.md
├── requirements.txt
├── .gitignore
├── validation/
│   ├── falsify_core.py            # checks [1]-[10]: functionals, exact parameters, pathwise bounds, constants
│   └── geom_checks.py             # earlier sparse-domain checks and mechanism comparison
├── optimization/
│   ├── device_search_sparse.py    # adaptive-device search, sparse privacy domains
│   └── device_search_domains.py   # adaptive-device search, one-event-plus-all-ones and window domains
├── figures/
│   └── figures.tex                # TikZ/pgfplots sources of the manuscript figures
└── results/
    ├── README.md                  # provenance of every recorded result
    ├── falsify_core.log           # original output of validation/falsify_core.py
    └── domains_search.log         # original output of optimization/device_search_domains.py
```

The scripts and logs are the original files, unmodified. The header comment of
`validation/falsify_core.py` still carries the working title of the manuscript.

## Installation

Python 3 with NumPy and SciPy is sufficient.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the scripts

Every script is self-contained, takes its settings from constants in the source
file, and prints to standard output.

```bash
python validation/falsify_core.py            > falsify_core.out
python validation/geom_checks.py             > geom_checks.out
python optimization/device_search_domains.py > domains_search.out
python optimization/device_search_sparse.py  > device_search_sparse.out   # optional argument: epsilon (default 1.0)
```

The outputs of the first and third commands can be compared with
`results/falsify_core.log` and `results/domains_search.log`.

## Numerical experiments

Notation: `a` is the vector of per-step privacy losses of a trajectory, `G_X(a)` is
the domain functional `sup_{x,x' in X} |<x - x', a>|`, and the energy of `a` is
`sum_t (exp(a_t) - 1)^2`.

### Validation checks (`validation/falsify_core.py`)

| Check | Content | Appendix D item |
|---|---|---|
| [1] | Top-`s` formula for the sparse-domain functional against brute force over all stream pairs (`T <= 6`, all `s`) | (i) |
| [2] | Exact privacy parameter of per-step randomized response over the sparse domain, `eta * min(2s, T)`, by enumeration of all sign patterns (`T <= 7`) | (ii) |
| [3] | Pathwise energy bound for sparse domains, `(e^eps - 1)^2 + T (e^{eps/s} - 1)^2`, on random points of the polar-body boundary | (iii) |
| [4] | Window-domain functional formula against brute force (`T <= 6`, all `w`) | (i) |
| [5] | Strided mechanism: exactly one active time per window, and its exact privacy parameter by enumeration (`T <= 8`) | (ii) |
| [6] | Pathwise energy bound for weight-based domains (one-event streams plus all streams of weight `m`, `2m <= T`) | (iii) |
| [7] | Numerical constants used in the minimax lower bound | diagnostic |
| [8] | Pathwise energy bound for window domains, `ceil(T/w) (e^eps - 1)^2` | (iii) |
| [9] | Admissibility of the alternating loss vector for the weight set `{0, 1, T-1}` (brute force) and its energy | diagnostic |
| [10] | Euclidean outradius of the sparse polar body: random-search lower bound against the analytic candidate and upper bound | diagnostic |

Random loss vectors are drawn by the function `rand_a` (mixed scales, random zeros,
one-signed vectors, random sparsity, ties) from a single generator,
`numpy.random.default_rng(2026)`, consumed in the order of the checks.

`validation/geom_checks.py` is an earlier, smaller version of checks [1]-[3] for
sparse domains (generator seed `7`), followed by a table of the ratio between the
chi-square divergences of per-step randomized response and of the sampling device,
which locates the crossover of the two mechanisms.

### Adaptive-device searches (`optimization/`, Appendix D item (iv))

Both scripts maximize the chi-square divergence `chi^2(Q_1 || Q_0)` between the
one-event mixture and the null trajectory law over adaptive devices represented as
depth-`T` trees with `A` outcomes per step, subject to the exact per-trajectory
constraint `G_X(a) <= eps` on every leaf. Optimization uses SLSQP
(`scipy.optimize.minimize`) on softmax-parameterized transition probabilities
(probabilities floored at `1e-9`), started from the known mechanisms, perturbed
copies of them, and random points; a candidate is accepted only if
`max G <= eps (1 + 1e-6)`.

| Setting | `device_search_sparse.py` | `device_search_domains.py` |
|---|---|---|
| Privacy domains | sparse, `s = 1, ..., min(T, 3)` | one-event plus all-ones; window |
| `eps` | 1.0 (command-line argument) | 1.0 |
| Configurations | `(T, A, random starts)` = (2,2,30), (2,3,30), (3,2,30), (3,3,20), (4,2,20), (4,3,6), (5,2,10), (6,2,6) | one-event plus all-ones: `T = 3, 4` (`A = 3`, 12 random starts), `T = 5` (`A = 2`, 6); window `(T, w)` = (4,2), (6,2), (6,3) (`A = 2`, 6) |
| Seeded starts | sampling seed, per-step seed at `eps / min(2s, T)`, 3 perturbed copies of each (Gaussian, scale 0.3) | last-step seed at `eps`, per-step seeds at two levels, 2 perturbed copies of each (Gaussian, scale 0.3) |
| Random starts | Gaussian, scale 1.0 | Gaussian, scale 1.0 |
| Generator seed | `100 T + 10 A + s` | `T` (one-event plus all-ones); `10 T + w` (window) |
| SLSQP | `maxiter = 400`, `ftol = 1e-12` | `maxiter = 300`, `ftol = 1e-12` |

### Figures

`figures/figures.tex` defines the macros `\FigPipeline`, `\FigTransition` and
`\FigAllocation`, which are input by the manuscript source. The figures are
schematic or plot closed-form expressions; none is produced from numerical data.
They require `tikz` (libraries `arrows.meta`, `positioning`) and `pgfplots`
(`compat = 1.18`), and they contain `\ref` cross-references to labels defined in the
manuscript.

## Recorded results

`results/` holds the original outputs that were retained, and `results/README.md`
states the provenance of each recorded number, including those for which no raw
log file was kept.

## Computational requirements and known limitations

- The validation scripts run on a laptop; brute-force comparisons are limited to
  `T <= 6` and enumerations to `T <= 8`.
- The device searches use a local optimizer from a finite set of starting points on
  small trees (`T <= 6`, two or three outcomes per step). They can refute a
  conjectured bound but cannot certify one.
- For the sparse domain with `(T, s) = (4, 2)` the optimizer returned no feasible
  point from any start; this is a limitation of the tooling, not evidence about the
  domain.
- The configurations `T = 5` and `T = 6` of `device_search_sparse.py` did not
  complete in the original runs, and no results are recorded for them.
- The package versions of the original runs were not recorded; see
  `requirements.txt`.

## Citation

```bibtex
@misc{partohaghighi2026localpanprivacy,
  title  = {Local Pan-Privacy: Geometry, Dynamics, and Capacity},
  author = {Partohaghighi, Mohammad},
  year   = {2026},
  note   = {SSRN preprint},
  url    = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7695539}
}
```
