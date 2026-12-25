"""Read CAP instances and build their SVF and PCF QUBO matrices.

Both formulations are written as in Eq. (3.4) of the paper,

    H(y) = sum_a q_a y_a + sum_{a<b} Q_ab y_a y_b + c,

and stored as one upper-triangular matrix with q on the diagonal, so that
H(y) = y^T Q y + c for every binary vector y. Coefficients are kept in full
(double) precision; no scaling or rounding is applied.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load_instance(path):
    """Read an instance file written by generate_instances.py."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def incidence(instance):
    """Return prices p, bid-item matrix A and bid-bidder matrix B.

    A[k, i] = 1 if item i is in S(k); B[k, j] = 1 if j(k) = j.
    """
    m = instance["n_bids"]
    p = np.zeros(m)
    A = np.zeros((m, instance["n_items"]))
    B = np.zeros((m, instance["n_bidders"]))
    for bid in instance["bids"]:
        k = bid["bid_id"]
        p[k] = bid["price"]
        A[k, bid["items"]] = 1
        B[k, bid["bidder_id"]] = 1
    return p, A, B


def build_pcf(instance, P):
    """Pairwise Conflict Formulation, Eqs. (3.25)-(3.26). Variables: x_1..x_m."""
    p, A, B = incidence(instance)
    # |S(k) & S(l)| + 1[j(k) = j(l)] for k < l
    conflicts = np.triu(A @ A.T + B @ B.T, 1)
    return np.diag(-p) + P * conflicts, 0.0


def build_svf(instance, P):
    """Slack Variable Formulation, Eqs. (3.11)-(3.16).

    Variables: x_1..x_m, item slacks s_1..s_n, bidder slacks t_1..t_b.
    """
    p, A, B = incidence(instance)
    m, n, b = len(p), A.shape[1], B.shape[1]
    Q = np.zeros((m + n + b, m + n + b))
    Q[:m, :m] = 2 * P * np.triu(A @ A.T + B @ B.T, 1)       # (3.14)
    Q[:m, m:m + n] = 2 * P * A                              # (3.15)
    Q[:m, m + n:] = 2 * P * B                               # (3.15)
    q = np.full(m + n + b, -float(P))                       # (3.13)
    q[:m] = -p - P * (A.sum(axis=1) + 1)                    # (3.12)
    Q[np.diag_indices_from(Q)] = q
    return Q, float(P * (n + b))


BUILDERS = {"svf": build_svf, "pcf": build_pcf}


def penalty_value(instance, penalty):
    """'pmax+1' -> p_max + 1, 'vmax' -> V_max, a number r -> r * p_max.

    The formulations are equivalent to the CAP if P > p_max (Theorems 4.1, 4.2).
    """
    if penalty == "pmax+1":
        return instance["p_max"] + 1
    if penalty == "vmax":
        return instance["V_max"]
    return float(penalty) * instance["p_max"]


def main():
    parser = argparse.ArgumentParser(description="Build SVF and PCF QUBO matrices.")
    parser.add_argument("input", help="instance file, or a folder searched recursively")
    parser.add_argument("--formulation", nargs="+", default=["svf", "pcf"], choices=sorted(BUILDERS))
    parser.add_argument("--penalty", default="pmax+1",
                        help="pmax+1 (default), vmax, or a number r for P = r * p_max")
    parser.add_argument("--output-dir", default="qubo")
    args = parser.parse_args()

    source = Path(args.input)
    paths = sorted(source.rglob("*.json")) if source.is_dir() else [source]
    if not paths:
        parser.error(f"no instance files found in {source}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        instance = load_instance(path)
        P = penalty_value(instance, args.penalty)
        for name in args.formulation:
            Q, offset = BUILDERS[name](instance, P)
            target = output_dir / f"{instance['instance_id']}_{name}.npz"
            np.savez_compressed(target, Q=Q, offset=offset, P=P)
    print(f"{len(paths)} instance(s) written to {output_dir}")


if __name__ == "__main__":
    main()
