"""Diagnostic rerun of the tanh mass matrix experiments. Run with Python in this checkout."""
import csv
import os
from pathlib import Path
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT / "L2Fitting" / "tanh"))
import L2minimizationVariational1d2dRFM as rfm

WIDTHS = (4, 8, 16, 32)
SEEDS = (0, 1, 2, 3, 4)
RADII = (1, 2, 4, 8)
# Reference values transcribed from Tables 8 and 9 for comparison only.
PAPER = {1: (1.8e5, 5.5e13, 1.8e16, 2.4e17),
         2: (2.4e5, 5.1e7, 5.7e10, 1.6e16)}


@torch.no_grad()
def main():
    out = Path(tempfile.mkdtemp(prefix="run_", dir=HERE))
    print(out, flush=True)
    arrays = dict(widths=WIDTHS, seeds=SEEDS, radii=RADII, torch_version=str(torch.__version__),
                  numpy_version=np.__version__, torch_threads=torch.get_num_threads())
    with (out / "trials.csv").open("x", newline="") as trials, (out / "comparison.csv").open("x", newline="") as summary:
        raw = csv.writer(trials)
        stats = csv.writer(summary)
        config = ["table", "dimension", "n", "R", "Nx", "order"]
        raw.writerow(config + ["seed", "cond_mass", "cond_weighted_features_squared"])
        stats.writerow(config + ["paper", "mean", "median", "sample_std", "min", "max",
                                 "mean_divided_by_paper", "paper_in_trial_range"])
        for d, Nx, order in [(1, 1024, 5), (2, 100, 3)]:
            if d == 1:
                weights, points = rfm.PiecewiseGQ1D_weights_points(-1, 1, Nx, order)
            else:
                weights, points = rfm.PiecewiseGQ2D_weights_points(Nx, order, (-1,-1), (1,1))
            assert len(points) == (Nx * order)**d
            assert torch.all(weights > 0) and abs(weights.sum().item() - 2**d) < 1e-12
            assert points.dtype == weights.dtype == torch.float64
            # The target only affects the discarded right-hand side.
            def target(x):
                return torch.prod(torch.sin(rfm.pi * x), dim=1, keepdim=True)

            for R in RADII:
                for n, paper in zip(WIDTHS, PAPER[d]):
                    args = [7+d, d, n, R, Nx, order]
                    conds, checks = [], []
                    for seed in SEEDS:
                        # Reset the seed before model construction at every dimension and width.
                        rfm.set_seed(seed)
                        net = rfm.model_tanh(d, n, 1)
                        rfm.initialize_w_b_uniform(net, R)
                        mass, _ = rfm.minimize_linear_layer_explicit_assemble_mat(
                            net, target, weights, points, activation="tanh")
                        B = weights.sqrt() * net.hidden(points)
                        torch.testing.assert_close(mass, B.T @ B, rtol=1e-12, atol=1e-13)
                        cond = np.linalg.cond(mass.numpy())
                        # Additional precision diagnostic only. The table uses cond(mass).
                        check = np.linalg.cond(B.numpy())**2
                        conds.append(cond)
                        checks.append(check)
                        raw.writerow(args + [seed, cond, check])
                        key = f"d{d}_R{R}_n{n}_s{seed}"
                        arrays[key+"_mass"] = mass.numpy()
                        arrays[key+"_w"] = net.fc1.weight.numpy()
                        arrays[key+"_b"] = net.fc1.bias.numpy()
                    a = np.asarray(conds)
                    stats.writerow(args + [paper, a.mean(), np.median(a), a.std(ddof=1), a.min(),
                                           a.max(), a.mean()/paper, a.min() <= paper <= a.max()])
                    print(f"Table {7+d} R={R} n={n} mean={a.mean():.6g} median={np.median(a):.6g}", flush=True)
    np.savez_compressed(out / "matrices_and_features.npz", **arrays)


    # Compare rows symmetrically on a log scale. Smaller values are closer.
    with (out / "comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (out / "scores.csv").open("x", newline="") as f:
        score = csv.writer(f)
        score.writerow(["table", "R", "trial_summary", "mean_abs_log10_ratio", "typical_factor", "worst_factor"])
        for table in ("8", "9", "both"):
            for R in RADII:
                subset = [row for row in rows if int(row["R"]) == R and table in (row["table"], "both")]
                for metric in ("mean", "median"):
                    delta = np.abs(np.log10([float(row[metric])/float(row["paper"]) for row in subset]))
                    score.writerow([table, R, metric, delta.mean(), 10**delta.mean(), 10**delta.max()])

if __name__ == "__main__":
    main()

