"""Orientation relationships of the martensitic transformation and the 24 variants.

In the transformation from fcc (γ) to bcc (α), one parent γ grain gives several crystallographically
equivalent α orientations (variants). Under the Kurdjumov-Sachs (K-S) relationship there are 24.

    g_alpha = V_i . g_gamma        (i = 1..24, g is the sample→crystal rotation matrix)

The variants are grouped in two ways.

- **CP groups** (packets): the 6 variants sharing the same {111}γ as close-packed plane. 4 kinds.
- **Bain groups** (blocks): the 8 variants sharing the same Bain correspondence. 3 kinds.

Misorientations between variants within the same Bain group are 10.5-21.1°, and between different Bain
groups at least 49.5°. These values can be used to check the implementation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .orientation import (
  cubic_symmetry_matrices,
  cubic_symmetry_quaternions,
  matrix_to_quaternion,
  misorientation_angle,
)

KS_PLANE_FCC = np.array([1.0, 1.0, 1.0])
KS_PLANE_BCC = np.array([0.0, 1.0, 1.0])
KS_DIR_FCC = np.array([-1.0, 0.0, 1.0])
KS_DIR_BCC = np.array([-1.0, -1.0, 1.0])

def _frame(plane: np.ndarray, direction: np.ndarray) -> np.ndarray:
  """Build an orthonormal basis from a plane normal and an in-plane direction (columns are the basis vectors)."""
  n = plane / np.linalg.norm(plane)
  d = direction / np.linalg.norm(direction)
  d = d - np.dot(d, n) * n
  d /= np.linalg.norm(d)
  t = np.cross(n, d)
  return np.stack([d, t, n], axis=1)


def orientation_relation(plane_fcc: np.ndarray, dir_fcc: np.ndarray,
                         plane_bcc: np.ndarray, dir_bcc: np.ndarray) -> np.ndarray:
  """Build the orientation-relationship matrix V from two parallelism conditions (v_bcc = V . v_fcc)."""
  return _frame(plane_bcc, dir_bcc) @ _frame(plane_fcc, dir_fcc).T


def ks_matrix() -> np.ndarray:
  """The base orientation-relationship matrix of the K-S relationship."""
  return orientation_relation(KS_PLANE_FCC, KS_DIR_FCC, KS_PLANE_BCC, KS_DIR_BCC)


def variants(base: np.ndarray | None = None, *, tol_deg: float = 0.1) -> np.ndarray:
  """List the crystallographically distinct variants of an orientation relationship.

  V . S, with S a symmetry operator of the parent, can give different α orientations, but some coincide under
  the symmetry of α. **The set left after merging those that coincide** is the variants: 24 for K-S, 12 for N-W.

  Args:
    base: orientation-relationship matrix. K-S if omitted.
    tol_deg: misorientation below which two are regarded as identical [degrees].

  Returns:
    Shape (n, 3, 3). Use as `g_alpha = variants[i] @ g_gamma`.
  """
  if base is None:
    base = ks_matrix()
  sym = cubic_symmetry_matrices()
  sym_q = cubic_symmetry_quaternions()
  tol = np.deg2rad(tol_deg)

  kept: list[np.ndarray] = []
  kept_q: list[np.ndarray] = []
  for s in sym:
    cand = base @ s
    q = matrix_to_quaternion(cand[None])
    if kept_q:
      angles = misorientation_angle(np.concatenate(kept_q), np.repeat(q, len(kept_q), axis=0), sym_q)
      if np.any(angles < tol):
        continue
    kept.append(cand)
    kept_q.append(q)
  return np.asarray(kept)


MORITO_KS_TABLE = (
  ((1, 1, 1), ((-1, 0, 1), (0, 1, -1), (1, -1, 0))),
  ((1, -1, 1), ((1, 0, -1), (-1, -1, 0), (0, 1, 1))),
  ((-1, 1, 1), ((0, -1, 1), (-1, 0, -1), (1, 1, 0))),
  ((1, 1, -1), ((-1, 1, 0), (0, -1, -1), (1, 0, 1))),
)
MORITO_KS_ALPHA_DIRS = ((-1, -1, 1), (-1, 1, -1))


@lru_cache(maxsize=1)
def morito_symmetry_order() -> tuple[int, ...]:
  """The k of `V_i = K-S . S_gamma,k`, arranged in the order of Morito's numbering V1-V24.

  In the order of the cubic symmetry operators (`cubic_symmetry_matrices`), the numbers are scattered across
  packets and Bain groups and do not match Morito's numbering.
  """
  base = ks_matrix()
  sym = cubic_symmetry_matrices()
  sym_q = cubic_symmetry_quaternions()
  q_all = matrix_to_quaternion(np.stack([base @ s for s in sym]))
  order = []
  for plane, dirs in MORITO_KS_TABLE:
    for d in dirs:
      for a in MORITO_KS_ALPHA_DIRS:
        target = orientation_relation(np.array(plane, float), np.array(d, float),
                                      np.array([0.0, 1.0, 1.0]), np.array(a, float))
        q = matrix_to_quaternion(target[None])
        angles = misorientation_angle(np.repeat(q, len(q_all), axis=0), q_all, sym_q)
        k = int(np.argmin(angles))
        if angles[k] > 1e-6 or k in order:
          raise RuntimeError("the Morito K-S table does not match the cubic symmetry operations")
        order.append(k)
  return tuple(order)


def ks_variants() -> np.ndarray:
  """The 24 variants of the K-S relationship. **Ordered by Morito's numbering (V1-V24)**."""
  base = ks_matrix()
  sym = cubic_symmetry_matrices()
  return np.stack([base @ sym[k] for k in morito_symmetry_order()])


