# Numerical experiments

## [L2Fitting/tanh/](L2Fitting/tanh/)

This directory contains the scripts for the $L^2$ minimization experiments with tanh activation functions in Section 4.2 of the paper.

| Script | Formulation | Nonlinear parameter selection |
| --- | --- | --- |
| [L2minimizationVariational1d2dRFM.py](L2Fitting/tanh/L2minimizationVariational1d2dRFM.py) | Variational | Random sampling |
| [l2regression1d2dRFM.py](L2Fitting/tanh/l2regression1d2dRFM.py) | Collocation | Random sampling |
| [l2regression1d2dPetrushev.py](L2Fitting/tanh/l2regression1d2dPetrushev.py) | Collocation | Petrushev's scheme |
| [l2regression1d2dSphere.py](L2Fitting/tanh/l2regression1d2dSphere.py) | Collocation | Sphere scheme |

With the appropriate PyTorch environment and dependencies installed, you should be able to run these scripts directly to reproduce the results in the paper.

The Jupyter notebooks contain the original research code used to develop and test the methods in this work. They include exploratory implementations, intermediate experiments, and parameter studies that were later consolidated into the standalone Python scripts listed above.

## [Tables8_9/](Tables8_9/)

[run_sweep.py](Tables8_9/run_sweep.py) computes the 1D and 2D tanh mass matrix condition numbers for Tables 8 and 9 (§4.2.3). Run `python code/Tables8_9/run_sweep.py` from the repository root. Each run creates a new directory beside the script.

For the reported rerun, select `R=4` in the [saved comparison](Tables8_9/run_xoclin_k/comparison.csv) and use the `mean` column across seeds 0–4. See the [repository README](../README.md) for the quadrature settings and the comparison with the original manuscript.

## [L2Fitting/reluk/](L2Fitting/reluk/)

This directory contains the $L^2$ minimization experiments with ReLU activations in dimensions $d = 1, \ldots, 6$. Set `relu_k` to `1` or `2` for the desired activation in each dimension you plan to run.

| Script | Experiment |
| --- | --- |
| [L2minimization-nd.py](L2Fitting/reluk/L2minimization-nd.py) | Variational formulation of $L^2$ minimization |
| [l2regression-nd.py](L2Fitting/reluk/l2regression-nd.py) | Collocation formulation of $L^2$ minimization |
| [L2minimization_condition.py](L2Fitting/reluk/L2minimization_condition.py) | Condition number of the mass matrix in the variational formulation |

To plot the error decay curves from the saved data, run the corresponding script in [results_relu_L2/](L2Fitting/reluk/results_relu_L2/).

- [plot_variational_convergence_relu_k.py](L2Fitting/reluk/results_relu_L2/plot_variational_convergence_relu_k.py)
- [plot_collocation_convergence_relu_k.py](L2Fitting/reluk/results_relu_L2/plot_collocation_convergence_relu_k.py)

## [H1Fitting/](H1Fitting/)

1. [neumannProblem_relu_tables.py](H1Fitting/neumannProblem_relu_tables.py) reruns Tables 1–5 for the Neumann problem in dimensions 2–6 (§4.1.4). See the [repository README](../README.md) for configurations, commands and output files. Some original experiment code and saved outputs are also in [neumannProblemPredeterminedFeature_relu.ipynb](H1Fitting/neumannProblemPredeterminedFeature_relu.ipynb).
2. [neumannProblem_relu_condition.py](H1Fitting/neumannProblem_relu_condition.py) computes condition numbers for the Neumann problem with $\mathrm{ReLU}^3$ activation in dimensions $d = 1, \ldots, 6$.
3. [neumannProblem3d_QMC_compare.py](H1Fitting/neumannProblem3d_QMC_compare.py) and [neumannProblem5d_QMC_compare.py](H1Fitting/neumannProblem5d_QMC_compare.py) compare quasi-Monte Carlo (QMC) and Monte Carlo (MC) sampling of the nonlinear parameters in 3D and 5D, respectively.
4. [tanh_ellipticProblem1d2d_sphere.py](H1Fitting/tanh_ellipticProblem1d2d_sphere.py) solves an elliptic PDE in 1D and 2D using the collocation formulation with tanh activation and the sphere scheme.

To recreate the figures from saved data, use the following plotting scripts.

| Figures | Saved data | Plotting script |
| --- | --- | --- |
| QMC vs. MC | [results_relu_qmc_compare/](H1Fitting/results_relu_qmc_compare/) | [plot_qmc_compare.py](H1Fitting/plot_qmc_compare.py) |
| Neumann condition numbers | [condition_number_neumann/](H1Fitting/condition_number_neumann/) | [plot_neumann_condition_numbers.py](H1Fitting/plot_neumann_condition_numbers.py) |
