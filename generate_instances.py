"""Instance generator for the Combinatorial Auction Problem (CAP) with XOR bids.

An instance consists of n items, b bidders and m bids. Bid k is a tuple
(j(k), S(k), p_k): the bidder, the requested bundle and the offered price.
The items of a bundle are drawn uniformly without replacement. Bid distributions:

  uniform          same bundle size for every bid, price uniform on [0, 1]
  weighted_random  bundle size uniform on {1, ..., n}, price uniform on [0, |S|]
  decay            start with one item, add another with probability alpha until
                   an addition fails; price uniform on [0, |S|]
  quadratic        same bundle size for every bid, price
                   sum_i v_i + sum_{i<i'} v_i v_i' over the bundle, where v_i is
                   the bidder's value of item i, uniform on [0, 1]
"""

import argparse
import json
from pathlib import Path

import numpy as np

DISTRIBUTIONS = ("uniform", "weighted_random", "decay", "quadratic")

# Settings of the experiments: (bid counts m, distributions, instances per scale
# and distribution). Table 6.3 uses the m = 100, 200, 500 part of table6.2.
SUITES = {
    "table6.1": ((10, 20, 50, 100, 200, 500), DISTRIBUTIONS, 3),
    "table6.2": ((100, 200, 300, 400, 500, 600), DISTRIBUTIONS, 1000),
    "fig6.1": ((200, 500), ("uniform",), 100),
}


class InstanceGenerator:
    """Draws a reproducible sequence of CAP instances from a single seed."""

    def __init__(self, n_items=100, n_bidders=100, bundle_size=3, alpha=0.55, seed=42):
        if not 1 <= bundle_size <= n_items:
            raise ValueError("bundle_size must lie between 1 and n_items")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must lie in [0, 1]")
        self.n_items = n_items
        self.n_bidders = n_bidders
        self.bundle_size = bundle_size
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

    def generate(self, n_bids, distribution, instance_id):
        """Return one instance as a JSON-serialisable dictionary."""
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f"unknown distribution: {distribution}")

        item_values = None
        if distribution == "quadratic":
            # item_values[j, i]: value of item i to bidder j, uniform on [0, 1).
            item_values = self.rng.random((self.n_bidders, self.n_items))

        bids = []
        for bidder, count in enumerate(self._bids_per_bidder(n_bids)):
            for _ in range(count):
                size = self._bundle_size(distribution)
                items = self.rng.choice(self.n_items, size=size, replace=False)
                items = sorted(int(i) for i in items)
                values = None if item_values is None else item_values[bidder, items]
                bids.append({
                    "bid_id": len(bids),
                    "bidder_id": bidder,
                    "items": items,
                    "price": self._price(distribution, size, values),
                })

        prices = [bid["price"] for bid in bids]
        return {
            "instance_id": instance_id,
            "distribution": distribution,
            "n_items": self.n_items,
            "n_bidders": self.n_bidders,
            "n_bids": n_bids,
            "p_max": max(prices),
            "V_max": sum(prices),
            "bids": bids,
        }

    def _bids_per_bidder(self, n_bids):
        """Spread the bids at random; every bidder gets at least one if m >= b."""
        if n_bids < self.n_bidders:
            counts = [0] * self.n_bidders
            for j in self.rng.choice(self.n_bidders, size=n_bids, replace=False):
                counts[j] = 1
            return counts
        counts = [1] * self.n_bidders
        for _ in range(n_bids - self.n_bidders):
            counts[self.rng.integers(self.n_bidders)] += 1
        return counts

    def _bundle_size(self, distribution):
        if distribution == "weighted_random":
            return int(self.rng.integers(1, self.n_items + 1))
        if distribution == "decay":
            size = 1
            while size < self.n_items and self.rng.random() < self.alpha:
                size += 1
            return size
        return self.bundle_size  # uniform, quadratic: same size for every bid

    def _price(self, distribution, size, values):
        if distribution == "uniform":
            return float(self.rng.random())
        if distribution in ("weighted_random", "decay"):
            return float(size * self.rng.random())
        # quadratic: sum_i v_i + sum_{i<i'} v_i v_i'
        return float(values.sum() + (values.sum() ** 2 - (values ** 2).sum()) / 2)


def write_batch(output_dir, n_bids, distribution, count, **params):
    """Write `count` instances of one scale and distribution, one JSON file each."""
    generator = InstanceGenerator(**params)
    folder = Path(output_dir) / distribution / f"m{n_bids}"
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        instance_id = f"cap_{generator.n_items}_{n_bids}_{distribution}_{index:03d}"
        instance = generator.generate(n_bids, distribution, instance_id)
        path = folder / f"{instance_id}.json"
        path.write_text(json.dumps(instance, separators=(",", ":")), encoding="utf-8")
    print(f"{folder}: {count} instance(s)")


def main():
    parser = argparse.ArgumentParser(description="Generate CAP instances with XOR bids.")
    parser.add_argument("--suite", choices=sorted(SUITES),
                        help="use the settings of a table or figure of the paper")
    parser.add_argument("--n-bids", type=int, nargs="+", default=[100], metavar="M",
                        help="bid counts m (ignored with --suite)")
    parser.add_argument("--distribution", nargs="+", default=["uniform"], choices=DISTRIBUTIONS,
                        help="bid distribution modes (ignored with --suite)")
    parser.add_argument("--num-instances", type=int, default=1,
                        help="instances per scale and distribution (ignored with --suite)")
    parser.add_argument("--n-items", type=int, default=100, help="number of items n")
    parser.add_argument("--n-bidders", type=int, default=100, help="number of bidders b")
    parser.add_argument("--bundle-size", type=int, default=3,
                        help="items per bid in the uniform and quadratic modes")
    parser.add_argument("--alpha", type=float, default=0.55, help="parameter of the decay mode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="instances")
    args = parser.parse_args()

    scales, distributions, count = (
        SUITES[args.suite] if args.suite
        else (args.n_bids, args.distribution, args.num_instances)
    )
    # Every (distribution, m) batch restarts from the same seed, so each batch can
    # be regenerated on its own.
    for distribution in distributions:
        for n_bids in scales:
            write_batch(
                args.output_dir, n_bids, distribution, count,
                n_items=args.n_items, n_bidders=args.n_bidders,
                bundle_size=args.bundle_size, alpha=args.alpha, seed=args.seed,
            )


if __name__ == "__main__":
    main()
