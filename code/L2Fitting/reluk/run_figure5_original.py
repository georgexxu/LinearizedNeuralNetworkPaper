"""Redraw Figure 5 from saved arrays and optionally recompute both curves on CPU.

Each invocation creates a new figure5_* directory in the working directory.
The default initializer matches the paper's saved data.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
from pathlib import Path
import platform
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def plot_pair(data_dir: Path, output: Path, title_suffix: str = "") -> None:
    with np.load(data_dir / "L2minimization-1d-relu2.npz") as data:
        n_mass = data["actual_neuron_arr"]
        err_mass = data["mean_err_l2_arr_2"]
    with np.load(data_dir / "L2VariationalLeastSquare-1d-relu2.npz") as data:
        n_ls = data["actual_neuron_arr"]
        err_ls = data["mean_err_l2_arr_2"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    ref = err_mass[0] * (n_mass.astype(float) / n_mass[0]) ** -3
    axes[0].loglog(n_mass, ref, "-.", label="Reference slope: -3")
    axes[0].loglog(n_mass, err_mass, ".-", label=r"ReLU$^2$")
    axes[1].loglog(n_ls, err_ls, ".-", label="Variational least squares")
    axes[1].loglog(n_mass, err_mass, ".-", label="Mass matrix assembly")
    for ax, panel in zip(axes, ("(a)", "(b)")):
        ax.set_title(r"$L^2$ minimization, ReLU$^2$, $u=\sin(\pi x/2)$" + title_suffix)
        ax.set_xlabel("Number of retained neurons n")
        ax.set_ylabel(r"$L^2$ error")
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend()
        ax.text(0.5, -0.22, panel, transform=ax.transAxes, ha="center")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output}")


def recompute(initializer: str, out: Path) -> None:
    # Execute the original, self-contained definitions without editing them.
    # Other notebook cells include exploratory parameter sweeps and are skipped.
    import scipy
    import torch

    notebook = json.loads((ROOT / "L2VariationalLeastSquares.ipynb").read_text())
    namespace = {"__name__": "figure5_original"}
    exec(compile("".join(notebook["cells"][0]["source"]),
                 "L2VariationalLeastSquares.ipynb:cell0", "exec"), namespace)
    if initializer == "script":
        # The historical LS archive matches pi-0.001 from L2minimization-nd.py.
        # Load only that initializer; do not execute its unrelated d=2..6 runs.
        source = ast.parse((ROOT / "L2minimization-nd.py").read_text())
        function = next(node for node in source.body
                        if isinstance(node, ast.FunctionDef) and node.name == "initialize_model_1d")
        exec(compile(ast.Module(body=[function], type_ignores=[]),
                     "L2minimization-nd.py:initialize_model_1d", "exec"), namespace)
    namespace["device"] = "cpu"
    namespace["ZERO"] = namespace["ZERO"].cpu()
    torch.set_num_threads(1)
    torch.manual_seed(0)  # Inner features are overwritten deterministically.
    weights, points = namespace["PiecewiseGQ1D_weights_points"](-1, 1, 1024, 3)
    requested = [2 ** i for i in range(3, 11)]
    retained, mass_errors, ls_errors = [], [], []
    log = io.StringIO()
    for count in requested:
        with contextlib.redirect_stdout(log), torch.no_grad():
            network = namespace["model"](1, count, 1, 2)
            network = namespace["initialize_model_1d"](network)
            network = namespace["remove_redundant_neuron"](network, dims=1, choice=2)
            retained.append(network.fc1.bias.numel())
            for kind, errors in (("mass", mass_errors), ("ls", ls_errors)):
                if kind == "mass":
                    coefficients = namespace["minimize_linear_layer_explicit_assemble"](
                        network, namespace["u_exact"], weights, points,
                        solver="direct", memory=2**28)
                else:
                    coefficients = namespace["minimize_linear_layer_least_square"](
                        network, namespace["u_exact"], weights, points,
                        solver="direct", cond=1e-10)
                network.fc2.weight.data[0, :] = coefficients.reshape(-1)
                error = namespace["compute_l2_error"](
                    namespace["u_exact"], network, len(points), len(points), weights, points)
                errors.append(error.item())
        print(f"N={count:4d}, n={retained[-1]:3d}, "
              f"mass={mass_errors[-1]:.8e}, weighted_ls={ls_errors[-1]:.8e}", flush=True)
    for name, errors in (("L2minimization", mass_errors),
                         ("L2VariationalLeastSquare", ls_errors)):
        np.savez(out / f"{name}-1d-relu2.npz", actual_neuron_arr=np.array(retained),
                 mean_err_l2_arr_2=np.array(errors))
    (out / "original_solver_log.txt").write_text(log.getvalue())
    metadata = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
        "device": "cpu", "dtype": "float64", "torch_threads": 1,
        "initial_widths": requested, "retained_widths": retained,
        "subintervals": 1024, "gauss_order": 3, "ls_cond": 1e-10,
        "initializer": initializer,
        "theta_endpoint": "pi" if initializer == "notebook" else "pi-0.001",
        "features": "Original selected initializer and original notebook pruning unchanged",
        "error_evaluation": "Same quadrature as the fit",
        "note": "Fresh computation; historical errors need not match across configurations or backends."
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="Also run the original notebook solvers")
    parser.add_argument("--initializer", choices=("notebook", "script"), default="script",
                        help="notebook: theta endpoint pi; script: pi-0.001, matching saved LS data")
    args = parser.parse_args()
    directory = Path(tempfile.mkdtemp(prefix="figure5_", dir=Path.cwd()))
    plot_pair(ROOT / "results_relu_variational_ls", directory / "figure5_saved_data.png")
    if args.recompute:
        recompute(args.initializer, directory)
        plot_pair(directory, directory / "figure5_rerun.png", " (fresh CPU run)")
