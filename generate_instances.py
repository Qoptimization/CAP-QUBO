"""Instance generator for the Combinatorial Auction Problem (CAP) with XOR bids.

An instance consists of n items, b bidders and m bids. Bid k is a tuple
(j(k), S(k), p_k): the bidder, the requested bundle and the offered price.
The items of a bundle are drawn uniformly without replacement, and prices are
rounded to integers. With the default settings (bundle sizes 1 to 3, price range
10 to 100) the bid distributions are:

  uniform          bundle size uniform on {1, 2, 3}, price uniform on {10, ..., 100}
  weighted_random  bundle size uniform on {1, 2, 3}, price uniform on
                   [10 |S|, 100 |S|]
  decay            start with one item, add another with probability alpha until an
                   addition fails or the size is 3; price uniform on [10 |S|, 100 |S|]
  quadratic        bundle size uniform on {1, 2, 3}, price
                   10 + 90 (sum_i v_i + sum_{i<i'} v_i v_i') / (|S| + |S| (|S| - 1) / 2),
                   where v_i is the bidder's value of item i, uniform on [0, 1]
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

    def __init__(self, n_items=100, n_bidders=100, bundle_min=1, bundle_max=3,
                 price_min=10, price_max=100, alpha=0.55, seed=42):
        if not 1 <= bundle_min <= bundle_max <= n_items:
            raise ValueError("need 1 <= bundle_min <= bundle_max <= n_items")
        if not 1 <= price_min <= price_max:
            raise ValueError("need 1 <= price_min <= price_max")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must lie in [0, 1]")
        self.n_items = n_items
        self.n_bidders = n_bidders
        self.bundle_min = bundle_min
        self.bundle_max = bundle_max
        self.price_min = price_min
        self.price_max = price_max
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        # item_values[j, i]: value of item i to bidder j (quadratic mode).
        self.item_values = self.rng.random((n_bidders, n_items))

    def generate(self, n_bids, distribution, instance_id):
        """Return one instance as a JSON-serialisable dictionary."""
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f"unknown distribution: {distribution}")

        bids = []
        for bidder, count in enumerate(self._bids_per_bidder(n_bids)):
            seen = set()
            for _ in range(count):
                items = self._bundle(distribution)
                # Avoid repeated bundles of the same bidder (at most 20 redraws).
                for _ in range(20):
                    if items not in seen:
                        break
                    items = self._bundle(distribution)
                seen.add(items)
                bids.append({
                    "bid_id": len(bids),
                    "bidder_id": bidder,
                    "items": list(items),
                    "price": self._price(distribution, bidder, items),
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
        if n_bids <= self.n_bidders:
            counts = [0] * self.n_bidders
            for j in self.rng.choice(self.n_bidders, size=n_bids, replace=False):
                counts[j] = 1
            return counts
        counts = [1] * self.n_bidders
        for _ in range(n_bids - self.n_bidders):
            counts[self.rng.integers(self.n_bidders)] += 1
        return counts

    def _bundle(self, distribution):
        if distribution == "decay":
            size = 1
            while size < self.bundle_max and self.rng.random() <= self.alpha:
                size += 1
            size = max(size, self.bundle_min)
        else:
            size = int(self.rng.integers(self.bundle_min, self.bundle_max + 1))
        items = self.rng.choice(self.n_items, size=size, replace=False)
        return tuple(sorted(int(i) for i in items))

    def _price(self, distribution, bidder, items):
        low, high, size = self.price_min, self.price_max, len(items)
        if distribution == "uniform":
            return int(self.rng.integers(low, high + 1))
        if distribution in ("weighted_random", "decay"):
            return round(float(self.rng.uniform(low * size, high * size)))
        # quadratic: item values plus pairwise complementarities, rescaled
        v = self.item_values[bidder, list(items)]
        total = v.sum() + sum(v[a] * v[b] for a in range(size) for b in range(a + 1, size))
        return round(float(low + (high - low) * total / (size + size * (size - 1) / 2)))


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
    parser.add_argument("--bundle-min", type=int, default=1, help="smallest bundle size")
    parser.add_argument("--bundle-max", type=int, default=3, help="largest bundle size")
    parser.add_argument("--price-min", type=int, default=10, help="lower end of the price range")
    parser.add_argument("--price-max", type=int, default=100, help="upper end of the price range")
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
                bundle_min=args.bundle_min, bundle_max=args.bundle_max,
                price_min=args.price_min, price_max=args.price_max,
                alpha=args.alpha, seed=args.seed,
            )


if __name__ == "__main__":
    main()
