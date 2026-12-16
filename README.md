# ebsdkit

EBSD analysis in plain Python (numpy, scipy, pandas): grains, KAM and GND density, boundary character,
cubic and hexagonal crystal symmetry, and, for transformed microstructures, Kurdjumov-Sachs (K-S) variants
and the deviation of a measured orientation relationship from the named ones. More analyses will be added.

It was written for, and is used by, the reasoning-microscope code released with the paper
*An autonomous reasoning microscope with two decades of steel research knowledge examines metallurgical
mechanisms*.

## Install

```bash
pip install .            # or: pip install ".[plot,test]"
```

Python 3.11 or later. `plot` adds matplotlib for the figure helpers in `ebsdkit.plotting`.

## Quick start

```python
from ebsdkit import cleanup, grains, local
from ebsdkit.io import ctf

emap = ctf.load("martensite.ctf")
labels = emap.as_map(cleanup.label_by_tolerance(emap, 15.0).astype(float), fill=-1).astype(int)
grains.planimetric_diameter(labels, emap.step_x, step_y_um=emap.step_y)   # grain size
local.kam(emap, order=3, max_deg=3.0)                                       # KAM of each point [deg]
```

`examples/quickstart.py` prints the grain size, mean KAM and high-angle boundary fraction of a `.ctf` file.

## Modules

| Module | What it gives |
|---|---|
| `io.ctf` | Oxford Instruments `.ctf` reader. The `EbsdMap` type also holds hexagonal grids. |
| `grains`, `cleanup` | grain labels, planimetric and intercept grain size |
| `boundaries` | boundary misorientations, high/low-angle fractions, CSL (Σ3, Σ9 …) |
| `local`, `dislocation` | KAM (shell order and cut-off as arguments) and the GND density estimated from it |
| `variants` | the 24 K-S variants in Morito's numbering (packets and blocks) |
| `orientation_relations` | deviation of a measured pair of phases from K-S, N-W, Burgers, Shoji-Nishiyama |

## Tests

```bash
pip install ".[test]"
pytest
```

The tests read a small synthetic `.ctf` file and a synthetic martensite map built with the K-S relationship,
and check the reader, grain labelling, KAM and boundary character.

## Licence

MIT License; see `LICENSE`.
