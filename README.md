# CAP Instances and QUBO Matrices

## Installation

```bash
pip install -r requirements.txt
```

## 1. Generate instances

With the settings of a table or figure of the paper:

```bash
python generate_instances.py --suite table6.1
python generate_instances.py --suite table6.2
python generate_instances.py --suite fig6.1
```

With custom settings:

```bash
python generate_instances.py --n-bids 100 200 --distribution uniform decay --num-instances 5
```

| Option | Default | Meaning |
|---|---|---|
| `--n-bids` | 100 | numbers of bids |
| `--distribution` | `uniform` | `uniform`, `weighted_random`, `decay`, `quadratic` |
| `--num-instances` | 1 | instances per number of bids and distribution |
| `--n-items` | 100 | number of items |
| `--n-bidders` | 100 | number of bidders |
| `--bundle-min`, `--bundle-max` | 1, 3 | range of the bundle size |
| `--price-min`, `--price-max` | 10, 100 | price range |
| `--alpha` | 0.55 | parameter of `decay` |
| `--seed` | 42 | random seed |
| `--output-dir` | `instances` | output folder |

The first three options are ignored when `--suite` is given.

## 2. Build the SVF and PCF matrices

For all instances in a folder, or for a single instance file:

```bash
python build_qubo.py instances
python build_qubo.py instances/uniform/m100/cap_100_100_uniform_000.json --formulation pcf
```

| Option | Default | Meaning |
|---|---|---|
| `--formulation` | `svf pcf` | formulations to build |
| `--penalty` | `pmax+1` | `pmax+1` for `P = p_max + 1`, `vmax` for `P = V_max`, or a number `r` for `P = r * p_max` |
| `--output-dir` | `qubo` | output folder |

## 3. Load a matrix

```python
import numpy as np

data = np.load("qubo/cap_100_100_uniform_000_pcf.npz")
Q, c, P = data["Q"], float(data["offset"]), float(data["P"])
# energy of a binary vector y: y @ Q @ y + c
```
