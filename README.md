# LinearizedNeuralNetworkPaper

Code for [Solving High-Dimensional PDEs Using Linearized Neural Networks](https://arxiv.org/abs/2601.11771).

Numerical experiments for **linearized / random-feature** shallow networks: inner weights are fixed (random or predetermined), and the outer layer is obtained by a linear solve (variational assembly or collocation least squares).

## Setup

Typical stack: **PyTorch**, NumPy, SciPy, Matplotlib (double precision). The ReLU scripts also use **SymPy**. GPU is used if `torch.cuda.is_available()`.

Activate the torch environment used for the paper, then run scripts from the directory that contains them (relative data paths). Shared helpers live in `code/utils_quad_init.py`; the tanh Python scripts add `code/` to `sys.path` automatically.

```bash
# example
conda activate pytorch   # or your torch env
cd code/L2Fitting/tanh
python L2minimizationVariational1d2dRFM.py
```

To replot from saved `.npz` files without rerunning experiments, pass `--plot-only` where that flag exists (tanh L2 scripts and `tanh_ellipticProblem1d2d_sphere.py`).

Paper numbering used below matches `reluk_numerical_paper/main.tex` §4:

- **§4.1** ReLU\(^k\) networks (L², collocation, condition numbers, Neumann PDE, QMC)
- **§4.2** tanh networks (L², collocation, deterministic Petrushev / sphere schemes, elliptic collocation)

---

## Repository layout

### Experiment-to-directory mapping

| Paper results | Directory |
|---|---|
| Figures 1–5 | [`code/L2Fitting/reluk/`](code/L2Fitting/reluk/) |
| Tables 1–5 | [`code/H1Fitting/`](code/H1Fitting/) |
| Figure 6 | [`code/H1Fitting/`](code/H1Fitting/) |
| Tables 6–7 and Figures 7–8 | [`code/H1Fitting/`](code/H1Fitting/) |
| Figures 9–16 | [`code/L2Fitting/tanh/`](code/L2Fitting/tanh/) |
| Tables 8–9 | [`code/L2Fitting/tanh/`](code/L2Fitting/tanh/) |
| Figures 17–18 | [`code/H1Fitting/`](code/H1Fitting/) |
| Figures 19–20 | [`code/L2Fitting/reluk/`](code/L2Fitting/reluk/) |
| Figure 21 | [`code/L2Fitting/tanh/`](code/L2Fitting/tanh/) |

### Repository structure

Use the standalone Python scripts to rerun the experiments. The Jupyter notebooks contain the original research code, intermediate runs and parameter studies. The tree shows the main scripts and folders and omits most individual data files.

```text
LinearizedNeuralNetworkPaper/
├── README.md                                   # Reproduction instructions
├── .gitignore
├── code/
│   ├── README.md                               # Numerical experiments
│   ├── utils_quad_init.py                      # Shared quadrature and initialization
│   ├── L2Fitting/
│   │   ├── reluk/                              # ReLU^k experiments
│   │   │   ├── L2minimization-nd.py            # Figures 1 and 19
│   │   │   ├── l2regression-nd.py              # Figures 2 and 20
│   │   │   ├── L2minimization_condition.py     # Figures 3–4
│   │   │   ├── plot_L2_condition_numbers.py
│   │   │   ├── run_figure5_original.py         # Figure 5
│   │   │   ├── condition_number_relu/          # Figures 3–4 results
│   │   │   ├── results_relu_L2/                # Figures 1–2 and 19–20 results and plots
│   │   │   │   └── figure1/                    # Verified 1D and 2D reruns for Figure 1
│   │   │   ├── results_relu_variational_ls/    # Figure 5 results
│   │   │   └── *.ipynb
│   │   └── tanh/                               # Tanh experiments
│   │       ├── L2minimizationVariational1d2dRFM.py  # Figures 9–10
│   │       ├── L2minimization_condition.py     # Tables 8–9
│   │       ├── l2regression1d2dRFM.py          # Figures 11–12
│   │       ├── l2regression1d2dPetrushev.py    # Figures 13–14
│   │       ├── l2regression1d2dSphere.py       # Figures 15–16
│   │       ├── run_figure21.py                 # Figure 21
│   │       ├── data/                           # Saved results
│   │       │   ├── backup_figure12_Nx50/       # Original Figure 12 results
│   │       │   ├── condition_numbers/          # Tables 8–9 results
│   │       │   └── figure21/
│   │       └── *.ipynb
│   └── H1Fitting/                              # PDE experiments
│       ├── neumannProblem_relu_tables.py       # Tables 1–5
│       ├── neumannProblem_relu_condition.py    # Figure 6
│       ├── neumannProblem3d_QMC_compare.py     # Table 6 and Figure 7
│       ├── neumannProblem5d_QMC_compare.py     # Table 7 and Figure 8
│       ├── tanh_ellipticProblem1d2d_sphere.py  # Figures 17–18
│       ├── plot_neumann_condition_numbers.py
│       ├── plot_qmc_compare.py
│       ├── condition_number_neumann/           # Figure 6 results
│       ├── results_relu/
│       ├── results_relu_qmc_compare/           # Tables 6–7 and Figures 7–8 results
│       ├── data/                               # Figures 17–18 results
│       └── *.ipynb
└── reluk_numerical_paper/                      # Manuscript
    ├── main.tex
    ├── main.bbl
    ├── reference.bib
    └── figure/                                 # Paper figures
```

---

## `code/L2Fitting/tanh/` — tanh L² minimization (§4.2)

In a working torch environment these scripts run as-is (1D and 2D). Results and figures are written to `data/`.

| File | Role |
|------|------|
| `L2minimizationVariational1d2dRFM.py` | Figures 9 and 10, variational formulation with uniformly sampled weights and biases |
| [`L2minimization_condition.py`](code/L2Fitting/tanh/L2minimization_condition.py) | Tables 8 and 9, mass matrix condition numbers |
| `l2regression1d2dRFM.py` | Figures 11 and 12, collocation with uniformly sampled weights and biases |
| `l2regression1d2dPetrushev.py` | Figures 13 and 14, collocation with Petrushev’s scheme |
| `l2regression1d2dSphere.py` | Figures 15 and 16, collocation with the sphere scheme |
| `run_figure21.py` | Figure 21, seeded rerun of the weighted singular value spectrum |

### Figures 9 and 10 — Variational L² minimization with tanh (§4.2.1)

[`L2minimizationVariational1d2dRFM.py`](code/L2Fitting/tanh/L2minimizationVariational1d2dRFM.py) fits the targets below for $m \in \{1,2,4\}$. For each $R \in \{1,2,4,8\}$, the script samples the hidden weights and biases independently and uniformly from $[-R,R]^{d+1}$. It fixes these tanh features and solves the mass-matrix system for the output weights using `torch.linalg.solve` in double precision. Each experiment uses the same quadrature for assembly and continuous $L^2$ error evaluation.

| Figure | Target and domain | Neuron counts $n$ | Piecewise Gauss quadrature | Trials per $(R,n,m)$ |
|---|---|---|---|---|
| 9 (1D) | $\sin(m\pi x)$ on $[-1,1]$ | 4, 8, 16, 32, 64, 128, 256 | 1,024 intervals, 5 points per interval | 5 |
| 10 (2D) | $\sin(m\pi x_1)\sin(m\pi x_2)$ on $[-1,1]^2$ | 8, 16, 32, 64, 128, 256, 512, 1024 | $100^2$ cells, 3 points per axis per cell | 5 |

**Random seeds.** For each figure and each frequency $m$, the seed counter starts at 0. The script visits $R=1,2,4,8$ in order. For each $R$, it processes widths $n$ in ascending order and assigns five consecutive seeds to each width. Each seed initializes both NumPy and PyTorch. The full range per $m$ is 0–139 for Figure 9 and 0–159 for Figure 10. Each plotted point is the arithmetic mean of the five $L^2$ errors for that $(R,n,m)$.

**Figure 10 quadrature.** Section 4.2.1 of the revised manuscript, the script, the [original notebook](code/L2Fitting/tanh/L2FittingRFMVariational.ipynb) and all three saved 2D archives use three Gauss points per axis in each of $100^2$ cells.

**Saved results.** [`code/L2Fitting/tanh/data/`](code/L2Fitting/tanh/data/) contains one archive per dimension and frequency. Replace `{m}` with `1`, `2` or `4`. Each archive includes the configuration, trial seeds (`seed_arr`) and mean errors (`mean_err_l2`).

| Figure | Numerical results | Plot |
|---|---|---|
| 9 | `ELM_1d_sin_m_{m}_variational.npz` | [`ELM_1d_L2min.png`](code/L2Fitting/tanh/data/ELM_1d_L2min.png) |
| 10 | `elm_2d_sin_m_{m}_variational.npz` | [`ELM_2d_L2min.png`](code/L2Fitting/tanh/data/ELM_2d_L2min.png) |

**Rerun or redraw both figures.** The script writes to `data/` beside the script and replaces files with matching names. From the repository root, first copy the script and [quadrature and initialization helpers](code/utils_quad_init.py) into a new directory to preserve the supplied results.

```bash
src=code/L2Fitting/tanh
run=$(mktemp -d ./figures9_10_XXXXXX)
mkdir "$run/data"
cp "$src/L2minimizationVariational1d2dRFM.py" code/utils_quad_init.py "$run/"
```

Choose one of the following options in the same shell. Both write the PNGs to `$run/data/`.

```bash
# Redraw both figures from the six saved archives without running the experiments.
cp "$src"/data/*_variational.npz "$run/data/"
python "$run/L2minimizationVariational1d2dRFM.py" --plot-only
```

```bash
# Recompute both experiments, save all six archives and draw both figures.
python "$run/L2minimizationVariational1d2dRFM.py"
```

### Figures 11 and 12 — Tanh collocation (§4.2.2)

[`l2regression1d2dRFM.py`](code/L2Fitting/tanh/l2regression1d2dRFM.py) fits the same sinusoidal targets as Figures 9 and 10 for $m\in\{1,2,4\}$ and $R\in\{1,2,4,8\}$. The hidden weights and biases are sampled independently and uniformly from $[-R,R]^{d+1}$. The script rescales each design-matrix row to a maximum absolute entry of 100, applies the same factor to the corresponding target value and solves for the output weights with `scipy.linalg.lstsq` in double precision.

| Figure | Target | Uniform collocation grid | Gauss quadrature for $L^2$ error | Widths $n$ (doubling) | Trials per $(R,n,m)$ |
|---|---|---|---|---|---|
| 11 (1D) | $\sin(m\pi x)$ | 1,024 points on $[-1,1]$ | 1,024 intervals, 5 points per interval | 4–1,024 | 5 |
| 12 (2D) | $\sin(m\pi x_1)\sin(m\pi x_2)$ | $50\times50$ points on $[-1,1]^2$ | $100^2$ cells, 3 points per axis per cell | 4–2,048 | 5 |

**Random seeds.** For each figure and each frequency $m$, the seed counter starts at 0. The script visits $R=1,2,4,8$ in order. For each $R$, it processes widths $n$ in ascending order and assigns five consecutive seeds to each width. Each seed initializes both NumPy and PyTorch. The full range per $m$ is 0–179 for Figure 11 and 0–199 for Figure 12. Each plotted point is the arithmetic mean of the five $L^2$ errors for that $(R,n,m)$.

Both collocation grids include the boundary. Figure 12 keeps all 2,500 fitting points and evaluates the error at 90,000 Gauss points (`Nx=100`, `order=3`), as specified in §4.2.2. The [manuscript plot](reluk_numerical_paper/figure/ELM_2d_l2reg.png) uses this updated evaluation. The [original Figure 12 results](code/L2Fitting/tanh/data/backup_figure12_Nx50/) used $50^2$ cells for error evaluation. The backup contains the three original arrays and both copies of the original PNG.

**Saved results.** [`code/L2Fitting/tanh/data/`](code/L2Fitting/tanh/data/) contains one archive per dimension and frequency. Replace `{m}` with `1`, `2` or `4`. Both figures include the configuration, seeds (`seed_arr`) and mean errors (`mean_err_l2`). Figure 12 also stores individual errors in `trial_err_l2`, indexed by $R$, width and trial.

| Figure | Numerical results | Plot |
|---|---|---|
| 11 | `elm_1d_sin_m_{m}_collocation.npz` | [`ELM_1d_l2reg.png`](code/L2Fitting/tanh/data/ELM_1d_l2reg.png) |
| 12 | `elm_2d_sin_m_{m}_collocation.npz` | [`ELM_2d_l2reg.png`](code/L2Fitting/tanh/data/ELM_2d_l2reg.png) |

**Rerun or redraw both figures.** The script writes to `data/` beside the script. From the repository root, copy it and [`utils_quad_init.py`](code/utils_quad_init.py) into a fresh directory to preserve the supplied results. The commands use the CPU for compatibility with SciPy.

```bash
src=code/L2Fitting/tanh
run=$(mktemp -d ./figures11_12_XXXXXX)
mkdir "$run/data"
cp "$src/l2regression1d2dRFM.py" code/utils_quad_init.py "$run/"
```

Choose one option in the same shell. Both write the two PNGs to `$run/data/`.

```bash
# Redraw from the six saved archives without fitting the networks.
cp "$src"/data/elm_*_collocation.npz "$run/data/"
CUDA_VISIBLE_DEVICES="" python "$run/l2regression1d2dRFM.py" --plot-only
```

```bash
# Refit both experiments, save all six archives and draw both figures.
CUDA_VISIBLE_DEVICES="" python "$run/l2regression1d2dRFM.py"
```

### Tables 8 and 9 — Condition numbers of tanh mass matrices (§4.2.3)

[`L2minimization_condition.py`](code/L2Fitting/tanh/L2minimization_condition.py) computes the condition numbers for Tables 8 and 9. Both tables use **uniform random initialization with $R=4$**. For each width $n\in\{4,8,16,32\}$, sample the hidden weights and biases independently from $[-4,4]^{d+1}$. The quadrature rules match Figures 9 and 10.

| Table | Domain | Piecewise Gauss quadrature |
|---|---|---|
| 8 (1D) | $[-1,1]$ | 1,024 intervals, 5 points per interval |
| 9 (2D) | $[-1,1]^2$ | $100^2$ cells, 3 points per axis per cell |

For every dimension and width, the script resets the NumPy and PyTorch seeds to 0, 1, 2, 3 and 4 in turn before constructing each network. It assembles the mass matrix $M=\Phi^\top W\Phi$ in double precision on the CPU, where $\Phi$ contains the tanh feature values and $W$ contains the quadrature weights. Each entry below is the **arithmetic mean of five condition numbers**, each computed with `numpy.linalg.cond(M)` in the 2-norm.

**Reproducing the revised tables.** Select `R=4` in [`comparison.csv`](code/L2Fitting/tanh/data/condition_numbers/comparison.csv) and round the `mean` column to two significant figures. All eight entries match the revised manuscript. The `paper` column contains the earlier manuscript values. The largest condition numbers are sensitive to floating-point roundoff and may vary across numerical libraries.

| Neurons $n$ | Table 8 (1D) | Table 9 (2D) |
|---:|---:|---:|
| 4 | 7.4e+06 | 7.6e+01 |
| 8 | 1.4e+13 | 2.2e+05 |
| 16 | 2.0e+16 | 2.9e+07 |
| 32 | 8.1e+17 | 4.4e+08 |

**Rerun from the repository root.** The script evaluates $R\in\{1,2,4,8\}$ using the [mass matrix assembly routine](code/L2Fitting/tanh/L2minimizationVariational1d2dRFM.py) and [quadrature and initialization helpers](code/utils_quad_init.py).

```bash
python code/L2Fitting/tanh/L2minimization_condition.py
```

**Saved results.** The supplied files are in [`data/condition_numbers/`](code/L2Fitting/tanh/data/condition_numbers/). Each rerun creates a new `run_*/` subdirectory there and prints its path. The supplied files remain unchanged.

- [`comparison.csv`](code/L2Fitting/tanh/data/condition_numbers/comparison.csv) summarizes the five trials for each dimension, radius and width.
- [`trials.csv`](code/L2Fitting/tanh/data/condition_numbers/trials.csv) contains each seed's `cond_mass`.
- [`matrices_and_features.npz`](code/L2Fitting/tanh/data/condition_numbers/matrices_and_features.npz) stores the matrices, hidden weights and biases.
- [`scores.csv`](code/L2Fitting/tanh/data/condition_numbers/scores.csv) compares the mean and median at each radius with the earlier manuscript values.

### Figures 13–16 — Deterministic tanh collocation (§4.2.4)

[Figures 13 and 14](code/L2Fitting/tanh/l2regression1d2dPetrushev.py) use Petrushev’s scheme. [Figures 15 and 16](code/L2Fitting/tanh/l2regression1d2dSphere.py) use the sphere scheme. Both scripts fit the following targets for $m \in \{1,2,4\}$. The uniform collocation grids include both endpoints on each axis. The continuous $L^2$ errors are evaluated separately by piecewise Gauss–Legendre quadrature.

| Figures | Target | Collocation grid | Plotted widths $n$ (doubling) | Error quadrature |
|---|---|---|---|---|
| 13 and 15 (1D) | $\sin(m\pi x)$ | 1,024 points on $[-1,1]$ | 4–1,024 | 1,024 intervals, 5 points per interval |
| 14 and 16 (2D) | $\sin(m\pi x_1)\sin(m\pi x_2)$ | $50\times50$ points on $[-1,1]^2$ | 4–2,048 | $50^2$ cells, 3 points per axis per cell |

Figures 14 and 16 use order 3 on $50^2$ cells, as specified in §4.2.4. Figures 10 and 12 use the same order on a finer grid of $100^2$ cells.

**Hidden parameters.** The [initialization routines](code/utils_quad_init.py) set all weights and biases deterministically.

- **Figure 13.** All weights equal $r_1=4$. Each curve uses $n$ equally spaced biases from $-r_2+0.01$ to $r_2$, including both endpoints, for $r_2\in\{1,2,4,8\}$.
- **Figure 14.** Set $r_1=2.5$ and use the same bias ranges as Figure 13. For each plotted budget $n$, let $k=\lceil\sqrt{n}\rceil$. The tensor product of $k$ equally spaced directions on the semicircle $[0,\pi)$ and $k$ equally spaced biases gives $k^2$ neurons.
- **Figures 15 and 16.** The legend uses $R$ for the sphere radius $r\in\{1,2,4,8\}$. In 1D, $(\omega,b)=r(\cos\theta,\sin\theta)$ with $\theta=j\pi/n$ for $j=0,\ldots,n-1$. The semicircle avoids redundant antipodal features because $\tanh$ is odd. In 2D, $(\omega_1,\omega_2,b)$ lies on a Fibonacci grid of $n$ points on the sphere of radius $r$.

**Solver.** Both scripts rescale each collocation row to a maximum absolute entry of 100 and apply the same factor to the corresponding target. They solve for the output weights on the CPU in double precision using `torch.linalg.lstsq(D, b_rhs, driver='gelsd')` with the default `rcond`. The rank cutoff can substantially affect these ill-conditioned systems. The verification runs used PyTorch 2.9.0 on the CPU.

**Repetitions and seeds.** Each plotted error is the mean of five repetitions of the same deterministic fit. For each scheme, dimension and $m$, the scripts assign consecutive NumPy and PyTorch seeds in order of increasing radius ($r_2$ or $r$), then width, then repetition. Seeds run from 0 through 179 in 1D and 0 through 199 in 2D.

**Saved results.** In [`data/`](code/L2Fitting/tanh/data/), replace `{m}` with `1`, `2` or `4`. Each archive contains the configuration, `seed_arr` and `mean_err_l2`. Rows of `mean_err_l2` follow `R_m_arr` and columns follow `neuron_num_arr`.

| Figure | Numerical results | Plot |
|---|---|---|
| 13 | `petrushev_1d_sin_m_{m}_collocation.npz` | [`Petrushev_1d_l2reg.png`](code/L2Fitting/tanh/data/Petrushev_1d_l2reg.png) |
| 14 | `petrushev_2d_sin_m_{m}_collocation.npz` | [`Petrushev_2d_l2reg.png`](code/L2Fitting/tanh/data/Petrushev_2d_l2reg.png) |
| 15 | `sphere_1d_sin_m_{m}_collocation.npz` | [`Sphere_1d_l2reg.png`](code/L2Fitting/tanh/data/Sphere_1d_l2reg.png) |
| 16 | `sphere_2d_sin_m_{m}_collocation.npz` | [`Sphere_2d_l2reg.png`](code/L2Fitting/tanh/data/Sphere_2d_l2reg.png) |

**Rerun or redraw.** The scripts write to `data/` beside the script. From the repository root, use a fresh directory for each run to preserve the supplied files.

```bash
src=code/L2Fitting/tanh
run=$(mktemp -d ./figures13_16_XXXXXX)
mkdir "$run/data"
cp "$src/l2regression1d2dPetrushev.py" "$src/l2regression1d2dSphere.py" code/utils_quad_init.py "$run/"
echo "Output directory: $run/data"
```

Choose one option in the same shell.

```bash
# Redraw all four figures from the 12 saved archives.
cp "$src"/data/petrushev_*_collocation.npz "$src"/data/sphere_*_collocation.npz "$run/data/"
python "$run/l2regression1d2dPetrushev.py" --plot-only
python "$run/l2regression1d2dSphere.py" --plot-only
```

```bash
# Refit the networks on the CPU and save all 12 archives and four plots.
CUDA_VISIBLE_DEVICES="" python "$run/l2regression1d2dPetrushev.py"
CUDA_VISIBLE_DEVICES="" python "$run/l2regression1d2dSphere.py"
```

The [original notebook](code/L2Fitting/tanh/l2regression-nd-tanh-petrushev.ipynb) contains earlier experiments with different settings. Use the scripts above to reproduce the figures.

### Figure 21 — Singular values of the weighted least-squares matrix

[`run_figure21.py`](code/L2Fitting/tanh/run_figure21.py) runs independently with NumPy, PyTorch and Matplotlib. It computes the 128 singular values of $A=W^{1/2}\Phi$, where $\Phi_{ij}=\tanh(\omega_j x_i+b_j)$. The diagonal of $W$ contains the Gauss–Legendre weights for 1,024 equal intervals on $[0,1]$ with three points each. The resulting matrix has 3,072 rows and 128 columns.

**Initialization.** The revised caption and the [original notebook](code/L2Fitting/tanh/L2FittingRFMVariational.ipynb) (`compute_singular_values`) specify independent uniform draws of the hidden weights and biases on $[-8,8]$. The [manuscript PNG](reluk_numerical_paper/figure/l2-tanh1d-PetrushevR8-svd-n128.png) retains its historical filename containing `Petrushev`. The original seed was not recorded.

**Seeded rerun.** The [seed-0 plot](code/L2Fitting/tanh/data/figure21/figure21_uniform.png) illustrates the same sampling scheme with a reproducible draw. The script takes two draws at each width (4, 8, 16, 32, 64 and 128) and plots the unnormalized singular values for the second draw at width 128. Individual singular values can differ from the manuscript figure.

The [rerun archive](code/L2Fitting/tanh/data/figure21/figure21_uniform.npz) stores the spectrum, sampled weights and biases, quadrature points and weights, seed and configuration. From the repository root, either command creates a fresh `figure21_*` directory in the current working directory.

```bash
# Recompute the seed-0 spectrum and save both the archive and the plot.
python code/L2Fitting/tanh/run_figure21.py

# Redraw the plot directly from the supplied rerun archive.
python code/L2Fitting/tanh/run_figure21.py --plot-only code/L2Fitting/tanh/data/figure21/figure21_uniform.npz
```

---

## `code/L2Fitting/reluk/` — ReLU\(^k\) L² minimization (§4.1)

| File | Role |
|------|------|
| `L2minimization-nd.py` | Variational L² minimization, \(d = 1,\ldots,6\) |
| `l2regression-nd.py` | Collocation L² minimization, \(d = 1,\ldots,6\) |
| `L2minimization_condition.py` | Condition number of the mass matrix (variational form), \(d = 1,\ldots,6\) |

**How to set \(k\).** In `L2minimization-nd.py` and `l2regression-nd.py`, set every `relu_k = ...` assignment to `1` or `2` (the default in the file is `2`). Each script then runs **all dimensions \(d=1\)–\(6\) sequentially** in one process.

`L2minimization_condition.py` already loops `relu_k in (1, 2)` and `d = 1..6`; you do not need to edit \(k\) there.

```bash
cd code/L2Fitting/reluk
python L2minimization-nd.py          # after setting relu_k
# For collocation, use the Figure 2 command below.
python L2minimization_condition.py   # k=1 and k=2, all d
```

The first two scripts write `.npz` files to `results_relu/`. The plotting scripts read the supplied data in `results_relu_L2/` separately.

### Figure 1 — Variational L² minimization with ReLU² (§4.1.1)

[`L2minimization-nd.py`](code/L2Fitting/reluk/L2minimization-nd.py) approximates $u(x)=\prod_{i=1}^d \sin(\pi x_i/2)$ on $(-1,1)^d$ with fixed hidden parameters and solves for the output weights. **Each point is a single solve.** The horizontal axis gives the number of neurons retained after pruning. The array `mean_err_l2_arr_2` stores one L² error per width despite its name.

| Dimension | Initial widths (doubling) | Hidden parameters | Quadrature for assembly and L² error | Total points |
|---|---:|---|---|---:|
| 1D | 8–64 | Uniform angular grid on the upper semicircle | 1,024 intervals, 3 Gauss points each | 3,072 |
| 2D | 8–2,048 | Deterministic spiral on $S^2$ | $200^2$ cells, 5 Gauss points per coordinate | 1,000,000 |
| 3D | 8–2,048 | Uniform random samples on $S^3$ | $50^3$ cells, 3 Gauss points per coordinate | 3,375,000 |
| 4D | 64–2,048 | Uniform random samples on $S^4$ | Unscrambled Sobol | 800,000 |
| 5D | 64–2,048 | Uniform random samples on $S^5$ | Unscrambled Sobol | 800,000 |
| 6D | 64–4,096 | Uniform random samples on $S^6$ | Unscrambled Sobol | 2,000,000 |

The code assembles the mass matrix in double precision. It uses `torch.linalg.solve` in 1D–5D and `torch.linalg.lstsq` with the SVD driver `gelsd` on the assembled system in 6D.

**Which data reproduce Figure 1?** The [manuscript figure](reluk_numerical_paper/figure/L2_convergence_vs_neurons_relu2.png) uses the six original `L2minimization-{d}d-relu2.npz` files in [`results_relu_L2/`](code/L2Fitting/reluk/results_relu_L2/). The [plotting script](code/L2Fitting/reluk/results_relu_L2/plot_variational_convergence_relu_k.py) defaults to the verified reruns in [`figure1/`](code/L2Fitting/reluk/results_relu_L2/figure1/) for 1D and 2D. Both versions use the same 3D–6D arrays.

| Selected point | Manuscript $L^2$ error | Verified rerun $L^2$ error |
|---|---:|---:|
| 1D, $n=34$ | 4.602e−06 | 7.579e−06 |
| 2D, $n=402$ | 1.666e−04 | 1.574e−04 |

**Redraw both versions from saved data.** Run this block from the repository root with NumPy and Matplotlib. The script reads the 1D and 2D ReLU² arrays from a `figure1/` subfolder and writes both ReLU and ReLU² plots beside the script. These commands prepare separate copies so the supplied plots and arrays stay unchanged.

```bash
src=code/L2Fitting/reluk/results_relu_L2
plots=$(mktemp -d ./figure1_plots_XXXXXX)
for version in manuscript rerun; do
    dest="$plots/$version"
    mkdir -p "$dest/figure1"
    cp "$src/plot_variational_convergence_relu_k.py" "$src"/L2minimization-*d-relu[12].npz "$dest/"
    inputs="$src"
    if [ "$version" = rerun ]; then
        inputs="$src/figure1"
    fi
    cp "$inputs"/L2minimization-[12]d-relu2.npz "$dest/figure1/"
    MPLBACKEND=Agg python "$dest/plot_variational_convergence_relu_k.py"
done
echo "$plots"
```

Compare `L2_convergence_vs_neurons_relu2.png` in `$plots/manuscript/` and `$plots/rerun/`. The first uses the original data in all six panels. The second uses the plotting script’s default data selection.

**To recompute the errors**, run `python L2minimization-nd.py` as shown above with the default `relu_k = 2`. Only 1D and 2D were rerun for verification. Ill-conditioned matrices can make the errors sensitive to floating-point summation order. The 3D–6D runs have no recorded random seeds, so fresh draws will generally produce different errors.

### Figure 2 — Discrete ℓ² regression with ReLU² (§4.1.2)

**Saved results.** The six files `collocation-l2regression-{d}d-relu2.npz` in [`results_relu_L2/`](code/L2Fitting/reluk/results_relu_L2/) hold the data for dimensions 1–6. Each file contains the retained neuron counts (`actual_neuron_arr`) and L² errors (`mean_err_l2_arr_2`). Each point represents one trial.

**Redraw Figure 2 from the saved results.** From the repository root, run

```bash
python code/L2Fitting/reluk/results_relu_L2/plot_collocation_convergence_relu_k.py
```

The script plots both ReLU powers. Figure 2 is [`l2regression_convergence_vs_neurons_relu2.png`](code/L2Fitting/reluk/results_relu_L2/l2regression_convergence_vs_neurons_relu2.png).

**Rerun the experiment.** [`l2regression-nd.py`](code/L2Fitting/reluk/l2regression-nd.py) defaults to `relu_k = 2` and runs all six dimensions sequentially. From the repository root, run

```bash
cd code/L2Fitting/reluk
python l2regression-nd.py
```

New arrays go to `results_relu/`. The plotting command above continues to read the supplied arrays in `results_relu_L2/`.

| Dimension | Collocation points | L² error evaluation |
|---|---|---|
| 1D | 2,048 uniform points | 1,024 intervals, 3 Gauss points each |
| 2D | $100^2$ uniform grid | $200^2$ cells, 5 Gauss points per coordinate |
| 3D | $100^3$ uniform grid | $50^3$ cells, 3 Gauss points per coordinate |
| 4D and 5D | 800,000 Sobol points in each experiment | Same points as in the fit |
| 6D | 2,000,000 Sobol points | Same points as in the fit |

The script rescales each collocation equation so the largest absolute coefficient is 100, then solves with `scipy.linalg.lstsq`. The table describes the current script. The saved results predate the parameter updates and contain no grid settings or random seeds. Exact agreement with a fresh run has not been verified. Neuron parameters are sampled randomly in 3D–6D.

### Figures 3 and 4 — L² mass matrix condition numbers (§4.1.3)

[Figure 3](code/L2Fitting/reluk/condition_number_relu/L2_condition_number_vs_neurons_relu1.png) uses ReLU and [Figure 4](code/L2Fitting/reluk/condition_number_relu/L2_condition_number_vs_neurons_relu2.png) uses ReLU². [`L2minimization_condition.py`](code/L2Fitting/reluk/L2minimization_condition.py) runs both activations on $[-1,1]^d$ for initial widths $N=4,8,16,32,64,128,256,512$.

| Dimension | Hidden parameters | Mass matrix quadrature | Trials per width |
|---|---|---|---:|
| 1D | Uniform angular grid, $\theta_j=j(\pi-0.001)/N$, $j=0,\ldots,N-1$ | 1,024 intervals, 3 Gauss points each | 1 |
| 2D | Deterministic spiral on $S^2$ | $200^2$ cells, 5 Gauss points per coordinate | 1 |
| 3D | Uniform random samples on $S^3$ | $50^3$ cells, 3 Gauss points per coordinate | 5 |
| 4D and 5D | Uniform random samples on $S^d$ | 800,000 unscrambled Sobol points per experiment | 5 |
| 6D | Uniform random samples on $S^6$ | 1,000,000 unscrambled Sobol points | 5 |

The vertex test uses a 1% margin at each end of the activation range to identify inactive and fully active neurons. After assembling the mass matrix $A$ in double precision, the script removes rows and columns with $A_{ii}<10^{-6}\max_j A_{jj}$. It computes the 2-norm condition number of the remaining matrix with `numpy.linalg.cond`.

In 3D–6D, each trial starts with a PyTorch seed from 0 through 4. At each initial width, the plot uses the arithmetic means of the retained neuron count and the condition number across the five trials. The curves and log-log least-squares fits omit $N=4$, leaving seven points per panel.

**Saved results.** [`condition_number_relu/`](code/L2Fitting/reluk/condition_number_relu/) contains 12 files named `L2minimization-condition-{d}d-relu{k}.npz`, one per dimension and activation. Each stores the requested widths, seeds, per-trial retained counts and condition numbers, their means and standard deviations, and the counts removed by diagonal pruning.

**Redraw both figures from the supplied arrays.** From the repository root, run

```bash
python code/L2Fitting/reluk/plot_L2_condition_numbers.py
```

This regenerates `L2_condition_number_vs_neurons_relu1.png` and `L2_condition_number_vs_neurons_relu2.png` in `condition_number_relu/`.

**Rerun both experiments and plot the new results.** The simulator writes to `condition_number_results/` in the working directory. The [plotting script](code/L2Fitting/reluk/plot_L2_condition_numbers.py) reads `condition_number_relu/` beside the script. From the repository root, use a fresh directory and a symbolic link to keep the new arrays and figures separate from the supplied files.

```bash
cd code/L2Fitting/reluk
mkdir figures_3_4_run
cd figures_3_4_run
python ../L2minimization_condition.py
cp ../plot_L2_condition_numbers.py .
ln -s condition_number_results condition_number_relu
python plot_L2_condition_numbers.py
```

The new arrays, progress log and both PNGs are in `figures_3_4_run/condition_number_results/`.

### Figure 5 — Numerical instability and weighted least squares (§4.1.3)

[`run_figure5_original.py`](code/L2Fitting/reluk/run_figure5_original.py) draws both panels in one PNG. Panel (a) shows the mass-matrix error and an $n^{-3}$ reference line. Panel (b) compares the same errors with weighted least squares. The original arrays are in [`results_relu_variational_ls/`](code/L2Fitting/reluk/results_relu_variational_ls/).

From the repository root, choose either command.

```bash
# Redraw both panels from the saved results.
python code/L2Fitting/reluk/run_figure5_original.py

# Also recompute both methods on CPU and plot the new results.
python code/L2Fitting/reluk/run_figure5_original.py --recompute
```

Each invocation creates a new `figure5_*` directory in the working directory. It contains `figure5_saved_data.png`. With `--recompute`, it also contains `figure5_rerun.png`, the two new `.npz` files, `metadata.json` and `original_solver_log.txt`. The supplied results remain untouched.

**Configuration.** Both methods fit $u(x)=\sin(\pi x/2)$ on $[-1,1]$ using the same deterministic ReLU² features. Initial widths double from 8 to 1,024, leaving 6, 10, 18, 34, 66, 130, 256 and 508 neurons after pruning. Both fitting and error evaluation use three Gauss points on each of 1,024 uniform subintervals.

The runner uses the solvers in [`L2VariationalLeastSquares.ipynb`](code/L2Fitting/reluk/L2VariationalLeastSquares.ipynb) with the angular grid $\theta_j=j(\pi-0.001)/N$, $j=0,\ldots,N-1$, from [`L2minimization-nd.py`](code/L2Fitting/reluk/L2minimization-nd.py). This is the default `--initializer script` setting. The optional `--initializer notebook` uses $j\pi/N$ and produces different errors.

The direct method solves the assembled mass system with `torch.linalg.solve`. Weighted least squares uses `scipy.linalg.lstsq` with a relative singular value cutoff of $10^{-10}$. Both use double precision. Ill-conditioning can make the errors sensitive to the numerical libraries and hardware.

Related notebooks: `L2MinimizationPredeterminedFeature-nd.ipynb`, `L2VariationalLeastSquares.ipynb`, `l2regression2d-reluk.ipynb`.

### Figures 19 and 20 — ReLU error decay in 1D–6D (Appendix A)

These experiments use ordinary ReLU (`relu_k = 1`) for the same target $u(x)=\prod_{i=1}^d\sin(\pi x_i/2)$ on $(-1,1)^d$ as Figures 1 and 2. Each panel shows the $L^2$ error against the retained neuron count after pruning. The reference slope is $-(1/2+3/(2d))$.

| Figure | Experiment | Saved arrays in [`results_relu_L2/`](code/L2Fitting/reluk/results_relu_L2/) | Plot |
|---|---|---|---|
| 19 | [Variational minimization](code/L2Fitting/reluk/L2minimization-nd.py) | `L2minimization-{d}d-relu1.npz` | [`L2_convergence_vs_neurons_relu1.png`](code/L2Fitting/reluk/results_relu_L2/L2_convergence_vs_neurons_relu1.png) |
| 20 | [Collocation regression](code/L2Fitting/reluk/l2regression-nd.py) | `collocation-l2regression-{d}d-relu1.npz` | [`l2regression_convergence_vs_neurons_relu1.png`](code/L2Fitting/reluk/results_relu_L2/l2regression_convergence_vs_neurons_relu1.png) |

Each filename uses `d` from 1 through 6. The plotting scripts read `actual_neuron_arr` and `mean_err_l2_arr_2` from each archive. Figure 19 uses the six `relu1` files directly in `results_relu_L2/`. The `figure1/` subfolder is only for ReLU².

**Redraw from the saved arrays.** Run this block from the repository root with NumPy and Matplotlib. It copies the 12 archives to a new directory and limits the two plotting scripts to ReLU so they need no ReLU² files.

```bash
src=code/L2Fitting/reluk/results_relu_L2
data="$src"
plots=$(mktemp -d ./figures19_20_plots_XXXXXX)
cp "$data"/*-relu1.npz "$plots/"
for method in variational collocation; do
    script="plot_${method}_convergence_relu_k.py"
    sed 's/^for relu_k in (1, 2):/for relu_k in (1,):/' "$src/$script" > "$plots/$script"
    MPLBACKEND=Agg python "$plots/$script"
done
echo "$plots"
```

The two PNGs are in `$plots/`. The original archives, plots and scripts stay unchanged. In the verification run, both redrawn images matched the manuscript PNGs pixel for pixel. Other Matplotlib versions or fonts may change the rendering.

**Recompute both experiments.** The current scripts use the widths, hidden parameter selection and error quadrature listed under Figure 1. Figure 19 uses the variational solver described there. Figure 20 uses the collocation grids and least-squares solver listed under Figure 2. Each script runs one solve per width. The 1D and 2D features are deterministic. In 3D–6D the scripts draw random features without fixed seeds. The saved arrays contain no seeds or grid settings, so a fresh run can differ from the supplied curves.

From the repository root, create working copies with `relu_k = 1` in all six dimension blocks. The full runs can require substantial memory, especially for the 6D collocation matrix with 2 million rows and up to 4,096 columns.

```bash
src=code/L2Fitting/reluk
run=$(mktemp -d ./figures19_20_run_XXXXXX)
for script in L2minimization-nd.py l2regression-nd.py; do
    sed 's/^relu_k = 2/relu_k = 1/' "$src/$script" > "$run/$script"
done
(
    cd "$run" || exit 1
    python L2minimization-nd.py &&
    python l2regression-nd.py
)
```

The new arrays are in `$run/results_relu/`. To plot them, repeat the redraw block in the same shell with `data="$run/results_relu"` in place of `data="$src"`.

---

## `code/H1Fitting/` — PDEs

### Tables 1–5 — Variational Neumann problem (§4.1.4)

Use [`neumannProblem_relu_tables.py`](code/H1Fitting/neumannProblem_relu_tables.py) to rerun Tables 1–5. It requires only NumPy and PyTorch. The repository also contains some of the original experiment code and saved cell outputs in [`neumannProblemPredeterminedFeature_relu.ipynb`](code/H1Fitting/neumannProblemPredeterminedFeature_relu.ipynb). The standalone script runs independently of the notebook and any saved data.

**Rerun from the repository root.** Pass one or more table numbers to `--tables`. The default is Table 1.

```bash
# Run Table 1 with the script defaults.
python code/H1Fitting/neumannProblem_relu_tables.py --tables 1

# Run all five full experiments. Table 5 uses 50 million integration points.
python code/H1Fitting/neumannProblem_relu_tables.py --tables 1 2 3 4 5

# Check all five experiments with reduced quadrature and widths 100 and 200.
python code/H1Fitting/neumannProblem_relu_tables.py --tables 1 2 3 4 5 --quick
```

**Saved results.** Each invocation prints the path to a new `neumann_tables_<suffix>/` directory in the current working directory. With the commands above, this directory is at the repository root. Earlier runs are preserved. For each selected table number `N`, the script writes three files.

| File | Contents |
|---|---|
| `tableN.txt` | Run configuration, retained neuron counts, $L^2$ errors, $H^1$ seminorm errors and convergence orders |
| `tableN.tex` | LaTeX rows for the table, with the configuration in a comment |
| `tableN.npz` | Configuration, initial widths, per-trial neuron counts and errors, and their averages across trials |

**Default configurations.** All five experiments solve $-\Delta u + u = f$ on $(-1,1)^d$ with homogeneous Neumann boundary conditions and exact solution $u(x)=\prod_{i=1}^d \sin(\pi x_i/2)$. The script fixes the hidden ReLU³ features and solves the variational system for the output weights.

| Table | Dimension | Integration rule | Trials per width | Solver |
|---|---|---|---:|---|
| 1 | 2D | $400^2$ uniform cells, 3 Gauss points per axis per cell | 1 | Direct |
| 2 | 3D | $50^3$ uniform cells, 3 Gauss points per axis per cell | 5 | Direct |
| 3 | 4D | 1,000,000 unscrambled Sobol points | 1 | Direct |
| 4 | 5D | 6,000,000 unscrambled Sobol points | 1 | Direct |
| 5 | 6D | 50,000,000 unscrambled Sobol points | 1 | Least squares (`gelsd` on CPU) |

Full runs double the initial width from 25 through 1,600 for Tables 1–3 and through 3,200 for Tables 4–5. The archive includes all widths. The text and LaTeX tables start at width 100, as in the paper. The reported $n$ counts neurons remaining after pruning. For multiple trials, the script averages each error and truncates the mean neuron count to an integer before computing convergence orders.

**Reproducibility notes**

- **Table 1** uses a deterministic grid on $S^2$. The paper specifies $100^2$ cells (`--nx2d 100`) and the repository notebook uses $200^2$ (`--nx2d 200`). Of the three grids tested, $400^2$ gave the closest agreement with the published errors. This is the script default. The original grid remains unconfirmed.
- **Tables 2–5** sample the hidden weights and biases uniformly on $S^d$. The script resets the PyTorch seed before each table (default `--seed 1`). The original random states were not recorded, so neuron counts and errors can differ from the paper.
- **Table 5** defaults to one solve per width based on the saved notebook output. Use `--trials6d 5` for the five trials specified in the later notebook code. Use `--solver6d direct` to try the direct solver.

### Figure 6 — Neumann Galerkin matrix condition numbers (§4.1.4)

[`neumannProblem_relu_condition.py`](code/H1Fitting/neumannProblem_relu_condition.py) computes the 2-norm condition number of the Neumann Galerkin matrix (mass plus stiffness) for fixed ReLU³ features on $[-1,1]^d$.

| Dimension | Hidden features | Numerical integration | Trials per width |
|---|---|---|---:|
| 1D | Deterministic semicircle grid, $\theta_j=j(\pi-0.001)/N$ for $j=0,\ldots,N-1$ | 1,024 intervals, 5 Gauss points each | 1 |
| 2D | Deterministic spiral on $S^2$ | $100^2$ cells, 3 Gauss points per axis per cell | 1 |
| 3D | Uniform random samples on $S^3$ | $50^3$ cells, 3 Gauss points per axis per cell | 5 |
| 4D–6D | Uniform random samples on $S^d$ | 1, 6 and 50 million unscrambled Sobol points, respectively | 5 |

Initial widths $N$ double from 8 through 512 in 1D–3D and through 256 in 4D–6D. After the vertex-based redundancy check, the script assembles $A$ and removes neurons with $A_{ii}<10^{-6}\max_j A_{jj}$ before computing the condition number. In 3D–6D, both the retained neuron count $n$ and the condition number are averaged over seeds 0–4. The plots and dashed log–log least-squares fits omit $N=8$.

**Redraw Figure 6 from the saved results.** From the repository root, run [`plot_neumann_condition_numbers.py`](code/H1Fitting/plot_neumann_condition_numbers.py). It reads the six `.npz` files in [`condition_number_neumann/`](code/H1Fitting/condition_number_neumann/) and replaces [`Neumann_condition_number_vs_neurons_relu3.png`](code/H1Fitting/condition_number_neumann/Neumann_condition_number_vs_neurons_relu3.png) in that directory.

```bash
python code/H1Fitting/plot_neumann_condition_numbers.py
```

**Rerun the experiment.** From the repository root, run the following commands.

```bash
cd code/H1Fitting
python neumannProblem_relu_condition.py
```

The experiment writes one `.npz` file per dimension and `progress.log` to `code/H1Fitting/condition_number_results/`. Repeated runs replace these files. To plot a fresh run while preserving the supplied results, make a copy of the plotting script in `code/H1Fitting/`, change its `folder` assignment to `Path(__file__).resolve().parent / 'condition_number_results'`, and run the copy. The new PNG will appear alongside the new arrays.

### Tables 6 and 7 — QMC errors for the Neumann problem (§4.1.5)

The tables report the **single deterministic QMC solve at each width** from the experiments for Figures 7 and 8. The five MC trials and their seeds apply only to the comparison curves. Use all six rows in each archive. In particular, Table 7 includes the first 5D solve ($N=64$, $n=63$ after pruning), which Figure 8 omits.

| Table | Experiment | Integration | Saved QMC data |
|---|---|---|---|
| 6 | [3D Neumann, Figure 7](code/H1Fitting/neumannProblem3d_QMC_compare.py) | $50^3$ cells, 3 Gauss points per axis per cell | [`mqc_compare_trials.npz`](code/H1Fitting/results_relu_qmc_compare/mqc_compare_trials.npz) |
| 7 | [5D Neumann, Figure 8](code/H1Fitting/neumannProblem5d_QMC_compare.py) | 6 million unscrambled Sobol points | [`mqc_compare_trials_5d.npz`](code/H1Fitting/results_relu_qmc_compare/mqc_compare_trials_5d.npz) |

**Print the tables from saved results.** From the repository root, run the following with NumPy. The columns follow the manuscript. For either error $e$, the order is $\log(e_{i-1}/e_i)/\log(n_i/n_{i-1})$ using the retained counts `qmc_n_kept` and unrounded errors. The first row has no previous width.

```bash
data=code/H1Fitting/results_relu_qmc_compare
python - "$data" <<'PY'
from pathlib import Path
import sys
import numpy as np

for table, name in [(6, "mqc_compare_trials.npz"), (7, "mqc_compare_trials_5d.npz")]:
    with np.load(Path(sys.argv[1]) / name) as results:
        n = results["qmc_n_kept"]
        l2 = results["qmc_l2"]
        h1 = results["qmc_h1"]
    print(f"Table {table}")
    print("n    L2 error   order   H1 seminorm error   order")
    for i, count in enumerate(n):
        p = q = "*"
        if i:
            step = np.log(count / n[i - 1])
            p = f"{np.log(l2[i - 1] / l2[i]) / step:.2f}"
            q = f"{np.log(h1[i - 1] / h1[i]) / step:.2f}"
        print(f"{count:4d} {l2[i]:.3e}  {p:>5}   {h1[i]:.3e}           {q:>5}")
PY
```

The supplied archives reproduce all 12 rows of Tables 6 and 7 at the precision shown in the manuscript.

**Recompute the tables.** Run the **Rerun and plot both experiments** block under Figures 7 and 8 below. It starts both simulations in a new directory so the completed 5D checkpoint cannot skip the calculation. Then repeat the table block in the same shell with `data="$run/results_relu_qmc_compare"` as its first line. The block prints the rows to the terminal and leaves both archives unchanged.

### Figures 7 and 8 — QMC vs. MC sampling for the Neumann problem (§4.1.5)

Both experiments solve the same Neumann problem as Tables 1–5 with fixed ReLU³ features. At each initial width $N$, the scripts compare one deterministic quasi-Monte Carlo (QMC) feature set with five Monte Carlo (MC) trials. QMC uses unscrambled Sobol points in $[0,1]^{d+1}$, clips the coordinates away from 0 and 1, applies the inverse standard normal CDF and normalizes the vectors onto $S^d$. MC normalizes independent Gaussian vectors onto the same sphere.

| Figure | Experiment | Initial widths $N$ | Numerical integration for both methods | MC seeds in saved results |
|---|---|---|---|---|
| 7 (3D) | [`neumannProblem3d_QMC_compare.py`](code/H1Fitting/neumannProblem3d_QMC_compare.py) | 32, 64, 128, 256, 512, 1024 | $50^3$ cells, 3 Gauss points per axis per cell | 0, 1, 2, 3, **4** |
| 8 (5D) | [`neumannProblem5d_QMC_compare.py`](code/H1Fitting/neumannProblem5d_QMC_compare.py) | 64, 128, 256, 512, 1024, 2048 | 6 million unscrambled Sobol points | 0, 1, 2, 3, **5** |

**Seed 4 was skipped only in 5D.** The seed list in §4.1.5 applies to Figure 8. The saved 3D trials for Figure 7 include seed 4. In 5D the direct solve failed for that MC trial. The 5D script tries successive seeds until five trials succeed and records the seeds used and skipped. For 5D QMC, it falls back to least squares if the direct solve fails.

The panels show the $L^2$ error and $H^1$ seminorm error against the retained neuron count $n$ after pruning. The MC curve uses the mean count and mean error at each width. Shading shows one sample standard deviation above and below the mean error. Figure 7 uses all six widths. Figure 8 omits $N=64$ from the plot but includes it in the saved data and Table 7.

**Saved results.** [`code/H1Fitting/results_relu_qmc_compare/`](code/H1Fitting/results_relu_qmc_compare/) contains the per-trial arrays, text summaries and figures. The data filenames use the spelling `mqc`.

| Figure | Numerical results | Plot |
|---|---|---|
| 7 | [`mqc_compare_trials.npz`](code/H1Fitting/results_relu_qmc_compare/mqc_compare_trials.npz) · [`.txt`](code/H1Fitting/results_relu_qmc_compare/mqc_compare_trials.txt) | [`3dneumann-qmc-compare.png`](code/H1Fitting/results_relu_qmc_compare/3dneumann-qmc-compare.png) |
| 8 | [`mqc_compare_trials_5d.npz`](code/H1Fitting/results_relu_qmc_compare/mqc_compare_trials_5d.npz) · [`.txt`](code/H1Fitting/results_relu_qmc_compare/mqc_compare_trials_5d.txt) | [`5d-neumann-qmc-compare.png`](code/H1Fitting/results_relu_qmc_compare/5d-neumann-qmc-compare.png) |

**Redraw both figures from saved data.** Run this block from the repository root with NumPy and Matplotlib installed. [`plot_qmc_compare.py`](code/H1Fitting/plot_qmc_compare.py) reads both archives from the directory beside the script and writes the PNGs there. These commands work on copies to preserve the originals.

```bash
src=code/H1Fitting
plots=$(mktemp -d ./figures7_8_plots_XXXXXX)
mkdir "$plots/results_relu_qmc_compare"
cp "$src/plot_qmc_compare.py" "$plots/"
data="$src/results_relu_qmc_compare"
cp "$data/mqc_compare_trials.npz" "$data/mqc_compare_trials_5d.npz" "$plots/results_relu_qmc_compare/"
MPLBACKEND=Agg python "$plots/plot_qmc_compare.py"
```

Both PNGs are saved in `$plots/results_relu_qmc_compare/`. The `Agg` backend saves files without opening a window, so Matplotlib may warn that it cannot display the figures.

**Rerun and plot both experiments.** The supplied `mqc_compare_trials_5d_partial.npz` checkpoint already contains every completed trial. The 5D script automatically resumes from it when present. Start in a new directory to force a fresh calculation and protect the supplied files. Run this block from the repository root with PyTorch, NumPy, SciPy, scikit-learn, SymPy and Matplotlib installed.

```bash
src=code/H1Fitting
run=$(mktemp -d ./figures7_8_run_XXXXXX)
cp "$src/neumannProblem3d_QMC_compare.py" "$src/neumannProblem5d_QMC_compare.py" "$src/plot_qmc_compare.py" "$run/"
(
    cd "$run" || exit 1
    python neumannProblem3d_QMC_compare.py &&
    python neumannProblem5d_QMC_compare.py &&
    MPLBACKEND=Agg python plot_qmc_compare.py
)
```

The new arrays, summaries, checkpoint and PNGs are in `$run/results_relu_qmc_compare/`. To resume an interrupted 5D run, run `python neumannProblem5d_QMC_compare.py` again from that same run directory, then run `python plot_qmc_compare.py` once both archives are available.

### Figures 17 and 18 — Elliptic PDEs with tanh collocation (§4.2.4)

[`tanh_ellipticProblem1d2d_sphere.py`](code/H1Fitting/tanh_ellipticProblem1d2d_sphere.py) solves $-\Delta u + u = f$ on $(-1,1)^d$ with homogeneous Dirichlet boundary conditions. The exact solution is $u(x)=\sum_{m\in\{1,2,4\}}\prod_{j=1}^{d}\sin(m\pi x_j)$. The script computes $f$ analytically and reports the $L^2$ error and the $H^1$ seminorm error.

| Figure | Sphere radii | Widths $n$ (doubling) | Uniform collocation grid | Piecewise Gauss–Legendre quadrature for errors |
|---|---|---|---|---|
| 17 (1D) | 1, 2, 4, 8 | 4–256 | 4,000 points including both endpoints, plus two Dirichlet equations | 1,024 intervals, 5 points per interval |
| 18 (2D) | 2, 4, 8, 16 | 16–4,096 | $100\times100$ points, comprising 9,604 interior and 396 boundary points | $50^2$ cells, 5 points per axis per cell |

**Figure 17.** The revised manuscript, [original collocation notebook](code/H1Fitting/tanh_ellipticProblem_collocation_sphere.ipynb), script and saved rerun agree on 4,000 collocation points and order-5 error quadrature.

**Figure 18.** At $R=4$ and $n=4096$, the saved rerun gives an $L^2$ error of $1.35\times10^{-10}$ and an $H^1$ seminorm error of $6.46\times10^{-9}$. These agree with the orders of magnitude reported in the revised manuscript.

**Initialization and solver.** The hidden weights and biases form a uniform semicircle in 1D and a Fibonacci grid on the sphere in 2D. The script rescales each matrix row to a maximum absolute entry of 100, applies the same factor to the corresponding right-hand side and solves for the output weights with `scipy.linalg.lstsq` in double precision on the CPU.

**Seeds and repetitions.** Each command-line run averages five repetitions of the same deterministic fit per radius and width. The seed counter starts at zero separately for each dimension. The script assigns consecutive NumPy and PyTorch seeds by increasing radius, then width, then repetition. Figure 17 uses seeds 0–139 and Figure 18 uses 0–179. The sphere initialization fixes the features independently of the seed.

**Saved results.** The [data directory](code/H1Fitting/data/) contains the rerun archives. Each stores the configuration, `seed_arr` and the mean errors `mean_err_l2` and `mean_err_h1`. The error arrays have one row per radius (`R_m_arr`) and one column per width (`neuron_num_arr`). The last axis of `seed_arr` indexes repetitions.

| Figure | Rerun archive | Original paper figure |
|---|---|---|
| 17 | [`sphere_elliptic_1d_m_1_2_4.npz`](code/H1Fitting/data/sphere_elliptic_1d_m_1_2_4.npz) | [`Sphere_elliptic_1d.png`](reluk_numerical_paper/figure/Sphere_elliptic_1d.png) |
| 18 | [`sphere_elliptic_2d_m_1_2_4.npz`](code/H1Fitting/data/sphere_elliptic_2d_m_1_2_4.npz) | [`Sphere_elliptic_2d.png`](reluk_numerical_paper/figure/Sphere_elliptic_2d.png) |

**Rerun or redraw.** The script writes to `data/` beside the script. From the repository root, copy the script and its [quadrature helper](code/utils_quad_init.py) into a fresh directory to preserve the supplied archives.

```bash
src=code/H1Fitting
run=$(mktemp -d ./figures17_18_XXXXXX)
mkdir "$run/data"
cp "$src/tanh_ellipticProblem1d2d_sphere.py" code/utils_quad_init.py "$run/"
echo "Output directory: $run/data"
```

Choose one option in the same shell. Both write PNGs to `$run/data/` using the filenames above.

```bash
# Redraw both figures from the saved archives without solving the PDEs.
cp "$src"/data/sphere_elliptic_?d_m_1_2_4.npz "$run/data/"
python "$run/tanh_ellipticProblem1d2d_sphere.py" --plot-only
```

```bash
# Recompute both experiments on the CPU and save the two archives and plots.
CUDA_VISIBLE_DEVICES="" python "$run/tanh_ellipticProblem1d2d_sphere.py"
```

To recompute only Figure 17 or Figure 18, append `--dim 1` or `--dim 2`, respectively, to the recomputation command. The `--plot-only` option always reads both archives and redraws both figures.

The [variational Neumann notebook](code/H1Fitting/neumanProblemVariational_RFM.ipynb) covers a separate experiment.
