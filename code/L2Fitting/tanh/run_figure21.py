"""Recompute the Figure 21 experiment from L2FittingRFMVariational.ipynb.

Run with Python, NumPy, PyTorch and Matplotlib. No repository imports are needed.
The notebook's active cell uses uniform random features. The manuscript calls
them Petrushev features. Seed 0 defines a new reproducible draw because the
original draw was not saved. Each invocation writes to a fresh directory.
"""
import argparse
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


def gauss_rule(Nx, order):
    """Piecewise Gauss-Legendre nodes and weights on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(order)
    edges = torch.linspace(0, 1, Nx + 1, dtype=torch.float64)
    half = (edges[1:] - edges[:-1]) / 2
    mid = (edges[1:] + edges[:-1]) / 2
    points = mid[:, None] + half[:, None] * torch.from_numpy(x)
    weights = half[:, None] * torch.from_numpy(w)
    return points.reshape(-1, 1), weights.reshape(-1, 1)


@torch.no_grad()
def compute_singular_values(seed):
    Nx, order, R_m = 1024, 3, 8
    points, weights = gauss_rule(Nx, order)
    torch.manual_seed(seed)

    # Replay the notebook's draws through n=128, including construction of
    # both layers. Only the second trial at width 128 supplies the plotted data.
    for n in (4, 8, 16, 32, 64, 128):
        for _ in range(2):
            fc1 = nn.Linear(1, n, dtype=torch.float64)
            nn.Linear(n, 1, bias=False, dtype=torch.float64)
            nn.init.uniform_(fc1.weight, -R_m, R_m)
            nn.init.uniform_(fc1.bias, -R_m, R_m)

    # The target sin(4*pi*x) affects only the right-hand side of the system.
    Phi = torch.tanh(points @ fc1.weight.t() + fc1.bias)
    A = weights.sqrt() * Phi
    s = torch.linalg.svdvals(A)
    return dict(
        singular_values=s.numpy(), hidden_weights=fc1.weight.numpy(),
        hidden_biases=fc1.bias.numpy(), points=points.numpy(), weights=weights.numpy(),
        n=n, R_m=R_m, Nx=Nx, order=order, domain=[0., 1.], seed=seed,
        initialization="uniform", plotted_trial=2, torch_version=str(torch.__version__),
        numpy_version=np.__version__,
    )


def plot_spectrum(s, path):
    fig, ax = plt.subplots()
    ax.semilogy(s, 'o', markersize=4)
    ax.set_xlabel('Index')
    ax.set_ylabel('singular values')
    ax.grid(True, which="both", ls="--", alpha=0.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, default=0, help="PyTorch seed (default 0)")
    mode.add_argument("--plot-only", type=Path, metavar="NPZ",
                      help="Redraw the spectrum from a saved archive")
    parser.add_argument("--output-dir", type=Path, help="New directory for this run")
    args = parser.parse_args()

    if args.output_dir is None:
        out = Path(tempfile.mkdtemp(prefix="figure21_", dir=Path.cwd()))
    else:
        out = args.output_dir
        out.mkdir(parents=True, exist_ok=False)
    if args.plot_only is None:
        data = compute_singular_values(args.seed)
        np.savez(out / "figure21_uniform.npz", **data)
        s = data["singular_values"]
    else:
        with np.load(args.plot_only, allow_pickle=False) as data:
            s = data["singular_values"]
    plot_spectrum(s, out / "figure21_uniform.png")
    print(f"Saved {len(s)} singular values as a plot in {out.resolve()}")


if __name__ == "__main__":
    main()
