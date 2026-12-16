from __future__ import annotations

from pathlib import Path

import numpy as np

from ebsdkit import boundaries, cleanup, local
from ebsdkit.io import ctf

from synthetic import martensite_map

DATA = Path(__file__).parent / "data" / "synthetic_bcc.ctf"


def test_ctf_reader():
  emap = ctf.load(DATA)
  assert ctf.detect(DATA)
  assert emap.n_points == emap.ncols_odd * emap.nrows
  assert emap.euler.shape == (emap.n_points, 3)
  assert emap.ci is None and emap.iq is not None


def test_grains_kam_boundaries():
  emap = ctf.load(DATA)
  labels = emap.as_map(cleanup.label_by_tolerance(emap, 15.0).astype(float), fill=-1).astype(int)
  assert len(set(labels.ravel()) - {-1}) >= 2
  k = local.kam(emap)
  vals = k["kam_deg"] if isinstance(k, dict) else k
  assert np.nanmax(np.asarray(vals, dtype=float)) <= 3.0 + 1e-9
  char = boundaries.boundary_character(emap)
  assert char


def test_martensite_has_many_boundaries():
  emap, _, _ = martensite_map(seed=2)
  char = boundaries.boundary_character(emap)
  assert char
