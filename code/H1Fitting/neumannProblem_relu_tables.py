"""Neumann problem with predetermined ReLU^3 neurons, Tables 1-5.

Requires NumPy and PyTorch. Run from any directory, for example:
    python neumannProblem_relu_tables.py --tables 1
    python neumannProblem_relu_tables.py --tables 1 --nx2d 100
    python neumannProblem_relu_tables.py --tables 1 2 3 4 5 --quick
    python neumannProblem_relu_tables.py --tables 2 3 4 5

Extracted from neumannProblemPredeterminedFeature_relu.ipynb and
NeumannProblemPredeterminedFeature.ipynb. No notebook or saved data is read.
Table 1 uses the deterministic sphere grid. Tables 2-5 sample (w,b) on S^d.
The original random states were not recorded. The seed is reset per table.
Table 1 defaults to 400 cells per axis (closest of 100, 200 and 400 tested).
Table 2 averages five trials on 50^3 cells. Tables 3-5 use one trial with
1, 6 and 50 million Sobol points respectively. For Table 5 the saved run
shows one solve per width. Use --trials6d 5 for the later notebook setting.
Each run writes text tables, LaTeX rows and NumPy archives to a new directory.
"""

import argparse
import itertools
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


torch.set_default_dtype(torch.float64)
pi = torch.tensor(np.pi, dtype=torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class model(nn.Module):
    """Shallow network with a single hidden layer of ReLU^k neurons."""

    def __init__(self, input_size, hidden_size1, num_classes, k=3):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, num_classes, bias=False)
        self.k = k

    def forward(self, x):
        u1 = self.fc2(F.relu(self.fc1(x)) ** self.k)
        return u1

    def evaluate_derivative(self, x, i):
        if self.k == 1:
            u1 = self.fc2(
                torch.heaviside(self.fc1(x), x.new_zeros(())) * self.fc1.weight.t()[i - 1 : i, :]
            )
        else:
            u1 = self.fc2(
                self.k * F.relu(self.fc1(x)) ** (self.k - 1) * self.fc1.weight.t()[i - 1 : i, :]
            )
        return u1


def initialize_model_2(my_model, dim=2):
    # (w,b) ~ U(S^dim)
    neuron_nums = my_model.fc1.bias.size(0)
    points = torch.randn(neuron_nums, dim + 1)
    points = points / torch.norm(points, dim=1, keepdim=True)
    my_model.fc1.weight.data[:, :] = points[:, 0:dim]
    my_model.fc1.bias.data[:] = points[:, dim]
    return my_model


def initialize_model_3(my_model):
    # generate a uniform grid on S^2
    neuron_nums = my_model.fc1.bias.size(0)

    indices = torch.arange(0, neuron_nums, dtype=torch.float) + 0.5
    phi = torch.acos(1 - 2 * indices / neuron_nums)
    theta = pi * (1 + 5**0.5) * indices
    x = torch.sin(phi) * torch.cos(theta)
    y = torch.sin(phi) * torch.sin(theta)
    z = torch.cos(phi)

    points = torch.stack((x, y, z), dim=1)
    my_model.fc1.weight.data[:, :] = points[:, 0:2]
    my_model.fc1.bias.data[:] = points[:, 2]
    return my_model


def remove_redundant_neuron(my_model, dims):
    positions = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=dims)))
    counter = 0
    neuron_num = my_model.fc1.bias.size(0)
    relu_k = my_model.k
    recorded_neurons = []
    poly_dofs = math.comb(relu_k + dims, dims)
    for i in range(neuron_num):
        w = my_model.fc1.weight.data[i : i + 1, :]
        b = my_model.fc1.bias.data[i]
        values = torch.matmul(positions, w.T)
        left_end = -torch.max(values)
        right_end = -torch.min(values)
        offset = (right_end - left_end) / 50
        if b > left_end + offset / 2 and b < right_end - offset / 2:
            recorded_neurons.append((w, b))
        elif b >= right_end - offset / 2 and counter < poly_dofs:
            recorded_neurons.append((w, b))
            counter += 1

    new_neuron_num = len(recorded_neurons)
    new_model = model(dims, new_neuron_num, 1, k=relu_k).to(device)
    for i, (w, b) in enumerate(recorded_neurons):
        new_model.fc1.weight.data[i : i + 1, :] = w
        new_model.fc1.bias.data[i] = b

    return new_model


def PiecewiseGQ_weights_points(Nx, order, d):
    """Tensor Gauss quadrature on Nx**d cells of [-1,1]^d, d = 2 or 3."""
    x, w = np.polynomial.legendre.leggauss(order)
    gauss_pts = np.array(np.meshgrid(*([x] * d), indexing="ij")).reshape(d, -1).T
    weights = np.prod(np.meshgrid(*([w] * d), indexing="ij"), axis=0).ravel()
    h = 2 / Nx
    long_weights = torch.tensor(weights).repeat(Nx**d, 1).reshape(-1, 1) * h**d / 2**d
    index = np.arange(Nx)
    ordered_pairs = np.array(np.meshgrid(*([index] * d), indexing="ij")).reshape(d, -1).T
    translation = torch.tensor(ordered_pairs) * h + (torch.tensor([-1] * d) + h / 2)
    integration_points = h / 2 * torch.tensor(gauss_pts) + translation[:, None, :]
    return long_weights.to(device), integration_points.reshape(-1, d).to(device)


def MonteCarlo_Sobol_dDim_weights_points(M, d):
    # Draw successive blocks of the same sequence to limit peak memory in 6D.
    Sob_integral = torch.quasirandom.SobolEngine(dimension=d, scramble=False)
    integration_points = torch.empty(M, d, device=device)
    block = 10**6
    for j in range(0, M, block):
        points = Sob_integral.draw(min(block, M - j), dtype=torch.float64)
        integration_points[j : j + block] = points * 2 - 1
    weights = torch.full((M, 1), 1 / M * 2**d, device=device)
    return weights, integration_points


# -Delta u + u = f, with homogeneous Neumann boundary conditions.
def u_exact(x):
    return torch.prod(torch.sin(pi / 2 * x), dim=1, keepdim=True)


def target(x):
    d = x.size(1)
    if d <= 4:
        # Preserve the product order of the low-dimensional notebook cells.
        z = (d * (pi / 2) ** 2 + 1) * torch.sin(pi / 2 * x[:, 0:1])
        for i in range(1, d):
            z = z * torch.sin(pi / 2 * x[:, i : i + 1])
        return z
    return (d * (pi / 2) ** 2 + 1) * u_exact(x)


def u_exact_grad(dim):

    grad_list = []

    def make_u_i(i):
        def u_i(x):
            sin_terms = torch.sin(pi / 2 * x)
            cos_term = torch.cos(pi / 2 * x[:, i - 1 : i])
            sin_terms[:, i - 1 : i] = cos_term
            z = (pi / 2) * torch.prod(sin_terms, dim=1, keepdim=True)
            return z

        return u_i

    for i in range(1, dim + 1):
        grad_list.append(make_u_i(i))
    return grad_list


def minimize_linear_layer_H1_explicit_assemble_efficient_general_dim(
    model, target, weights, integration_points, batch_size, solver="direct"
):
    """Assemble the variational system in batches and solve for the output layer."""
    w = model.fc1.weight
    b = model.fc1.bias
    M, dim = integration_points.size()
    jac = torch.zeros(b.size(0), b.size(0), device=device)
    rhs = torch.zeros(b.size(0), 1, device=device)

    # Mass matrix and load vector. The Neumann boundary integral is zero.
    for j in range(0, M, batch_size):
        end_ind = j + batch_size
        x = integration_points[j:end_ind]
        basis_value_col = F.relu(x @ w.t() + b) ** model.k
        weighted_basis_value_col = basis_value_col * weights[j:end_ind]
        jac += weighted_basis_value_col.t() @ basis_value_col
        rhs += weighted_basis_value_col.t() @ target(x)

    # Stiffness matrix.
    for d in range(dim):
        for j in range(0, M, batch_size):
            end_ind = j + batch_size
            x = integration_points[j:end_ind]
            basis_value_dxi_col = (
                model.k * F.relu(x @ w.t() + b) ** (model.k - 1) * w.t()[d : d + 1, :]
            )
            weighted_basis_value_dx_col = basis_value_dxi_col * weights[j:end_ind]
            jac += weighted_basis_value_dx_col.t() @ basis_value_dxi_col

    if solver == "direct":
        # A feature can vanish at every quadrature point. Its entire row,
        # column and load are zero. Fix only that free coefficient to zero.
        inactive = jac.diagonal() == 0
        if inactive.any():
            print(f"Setting {inactive.sum().item()} unsampled coefficient(s) to zero.")
            jac.diagonal()[inactive] = 1
        sol = torch.linalg.solve(jac, rhs)
    elif solver == "ls":
        sol = torch.linalg.lstsq(jac.cpu(), rhs.cpu(), driver="gelsd").solution
    return sol.view(1, -1)


def compute_l2_error(u_exact, my_model, M, batch_size, weights, integration_points):
    err = 0
    for j in range(0, M, batch_size):
        x = integration_points[j : j + batch_size]
        func_values = u_exact(x) - my_model(x)
        err += torch.sum(func_values**2 * weights[j : j + batch_size])
    return err**0.5


def compute_gradient_error(u_exact_grad, my_model, M, batch_size, weights, integration_points):
    err_h10 = 0
    for ii, grad_i in enumerate(u_exact_grad(integration_points.size(1))):
        for j in range(0, M, batch_size):
            x = integration_points[j : j + batch_size]
            my_model_dxi = my_model.evaluate_derivative(x, ii + 1)
            err_h10 += torch.sum((grad_i(x) - my_model_dxi) ** 2 * weights[j : j + batch_size])
    return err_h10**0.5


def output_convergence_order(actual_neuron_list, err_list_l2, err_list_h1):
    lines = ["    n       L2 error   order     H1 seminorm   order"]
    latex = []
    for i, n in enumerate(actual_neuron_list):
        order_l2 = order_h1 = "*"
        if i > 0:
            log_ratio = math.log(n / actual_neuron_list[i - 1])
            order_l2 = f"{math.log(err_list_l2[i-1]/err_list_l2[i])/log_ratio:.2f}"
            order_h1 = f"{math.log(err_list_h1[i-1]/err_list_h1[i])/log_ratio:.2f}"
        lines.append(
            f"{n:5d}   {err_list_l2[i]:12.3e}   {order_l2:>5}    {err_list_h1[i]:12.3e}   {order_h1:>5}"
        )
        latex.append(
            f"{n} & {err_list_l2[i]:.3e} & {order_l2} & {err_list_h1[i]:.3e} & {order_h1}"
            + r" \\ \hline"
        )
    return "\n".join(lines), "\n".join(latex)


@torch.no_grad()
def run_table(table, args, output_dir):
    d = table + 1
    torch.manual_seed(args.seed)
    relu_k = 3
    neuron_num_list = [25, 50, 100, 200, 400, 800, 1600]
    if d >= 5:
        neuron_num_list.append(3200)
    if args.quick:
        neuron_num_list = [100, 200]

    trial_num = 5 if d == 3 else 1
    solver = "direct"
    if d == 6:
        # Saved output shows one solve per width. The edited cell requests five.
        trial_num = args.trials6d
        solver = args.solver6d

    if d <= 3:
        Nx = args.nx2d if d == 2 else 50
        if args.quick:
            Nx = 24 if d == 2 else 16
        order = 3
        integration_weights, integration_points = PiecewiseGQ_weights_points(Nx, order, d)
        rule = f"Gauss Nx={Nx}, order={order}"
    else:
        M = {4: 10**6, 5: 6 * 10**6, 6: 5 * 10**7}[d]
        if args.quick:
            M = 8192
        integration_weights, integration_points = MonteCarlo_Sobol_dDim_weights_points(M, d)
        rule = "Sobol (unscrambled)"

    M = integration_points.size(0)
    label = "Quick test" if args.quick else "Full run"
    config = (
        f"{label}, Table {table}, {d}D, ReLU^{relu_k}, {rule}, M={M}, "
        f"trials={trial_num}, solver={solver}, seed={args.seed}, device={device}, "
        f"memory={args.memory}"
    )
    print(config, flush=True)
    shape = (len(neuron_num_list), trial_num)
    neurons = np.empty(shape, dtype=int)
    errors_l2 = np.empty(shape)
    errors_h1 = np.empty(shape)
    for i, neuron_num in enumerate(neuron_num_list):
        for trial in range(trial_num):
            my_model = model(d, neuron_num, 1, relu_k)
            if d == 2:
                my_model = initialize_model_3(my_model)
            else:
                my_model = initialize_model_2(my_model, dim=d)
            my_model = remove_redundant_neuron(my_model, dims=d)
            n = my_model.fc1.bias.size(0)
            batch_size = max(1, M // (n * M // args.memory + 1))
            sol = minimize_linear_layer_H1_explicit_assemble_efficient_general_dim(
                my_model, target, integration_weights, integration_points, batch_size, solver
            )
            my_model.fc2.weight.copy_(sol)
            batch_size = max(1, M // ((n + 1) * M // args.memory + 1))
            errl2 = compute_l2_error(
                u_exact, my_model, M, batch_size, integration_weights, integration_points
            ).item()
            errh1 = compute_gradient_error(
                u_exact_grad, my_model, M, batch_size, integration_weights, integration_points
            ).item()
            neurons[i, trial] = n
            errors_l2[i, trial] = errl2
            errors_h1[i, trial] = errh1
            print(
                f"N={neuron_num}, trial={trial+1}, n={n}, L2={errl2:.6e}, |.|_H1={errh1:.6e}",
                flush=True,
            )

    # The notebooks also ran widths 25 and 50. The paper starts at 100.
    rows = np.array(neuron_num_list) >= 100
    actual_neuron_list = neurons.mean(axis=1).astype(int)
    err_list_l2 = errors_l2.mean(axis=1)
    err_list_h1 = errors_h1.mean(axis=1)
    result, latex = output_convergence_order(
        actual_neuron_list[rows], err_list_l2[rows], err_list_h1[rows]
    )
    print(result, flush=True)
    (output_dir / f"table{table}.txt").write_text(config + "\n" + result + "\n")
    (output_dir / f"table{table}.tex").write_text("% " + config + "\n" + latex + "\n")
    np.savez(
        output_dir / f"table{table}.npz",
        config=config,
        neuron_num_list=neuron_num_list,
        actual_neuron_list=actual_neuron_list,
        err_list_l2=err_list_l2,
        err_list_h1=err_list_h1,
        neurons=neurons,
        errors_l2=errors_l2,
        errors_h1=errors_h1,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tables", type=int, nargs="+", choices=range(1, 6), default=[1])
    parser.add_argument(
        "--nx2d",
        type=int,
        default=400,
        help="Table 1 intervals per axis (paper 100, notebook 200, test 400)",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--solver6d", choices=["ls", "direct"], default="ls")
    parser.add_argument("--trials6d", type=int, default=1)
    parser.add_argument(
        "--memory",
        type=int,
        default=2**24,
        help="Approximate number of elements per basis matrix batch",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use two widths and reduced quadrature for smoke tests only",
    )
    args = parser.parse_args()
    if min(args.nx2d, args.trials6d, args.memory) < 1:
        parser.error("Grid size, trial count and memory must be positive.")
    output_dir = Path(tempfile.mkdtemp(prefix="neumann_tables_", dir=Path.cwd()))
    print("Saving results in", output_dir, flush=True)
    for table in dict.fromkeys(args.tables):
        run_table(table, args, output_dir)


if __name__ == "__main__":
    main()
