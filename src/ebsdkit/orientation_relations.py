"""Deviation of interphase boundaries from orientation relationships (K-S, N-W, Burgers, Shoji-Nishiyama, Inverse N-W).

The orientation relationship of an interphase boundary is evaluated in two ways.

1. **Deviation angle Δθ from the relationship**: the rotation angle of the difference between the
   misorientation obtained from the orientations on both sides of the boundary and the ideal relationship,
   minimised over the symmetry operators of both phases. For example, α/β boundaries with Δθ within 5 degrees
   are taken as boundaries satisfying the Burgers relationship (B-OR), and evaluated by their fraction f_B-OR
   and the frequency distribution of Δθ.
2. **Deviation from parallelism of close-packed planes and directions** (ΔθCPP, ΔθCPD): the angles between
   the close-packed planes and between the close-packed directions of the two phases. Used for γ with bainite
   or martensite, and for the pairs among α, γ, γ' and ε, etc. (in the figure the horizontal axis is the
   plane and the vertical axis the direction). In these coordinates K-S, Burgers and S-N lie at (0, 0), N-W at
   (0, 5.26) and Inverse N-W at (5.26, 0).

The close-packed planes and directions are {111}<110> for fcc, {110}<111> for bcc and (0001)<11-20> for hcp.
The combination with the smallest "squared plane deviation + squared direction deviation" (the nearest
variant) is taken. **The papers do not state how this choice is made**, so the values may shift slightly with
a different choice.

How the hexagonal crystal frame is set (a1 along x, or a* rotated by 30 degrees along x) differs between
instrument software, and changes the orientation of <11-20> by 30 degrees. Choose with `hex_x_axis`. With the
wrong choice the direction deviation of Burgers and S-N comes out at 19.5 degrees, so in real data only one of
the two choices clusters near 0.
"""

from __future__ import annotations

import itertools

import numpy as np

from .orientation import (
  matrix_to_quaternion,
  quaternion_conjugate,
  quaternion_multiply,
  quaternion_to_matrix,
  symmetry_quaternions,
)
from .variants import orientation_relation

_CONJ = np.array([1.0, -1.0, -1.0, -1.0])

STRUCTURES = ("fcc", "bcc", "hcp")

RELATIONS = {
  "KS": ("fcc", "bcc", (1, 1, 1), (-1, 0, 1), (0, 1, 1), (-1, -1, 1)),
  "NW": ("fcc", "bcc", (1, 1, 1), (-1, -1, 2), (0, 1, 1), (0, -1, 1)),
  "inverse_NW": ("fcc", "bcc", (0, 1, 0), (-1, 0, 1), (-1, 1, 0), (-1, -1, 1)),
  "Burgers": ("bcc", "hcp", (1, 1, 0), (1, -1, 1), "basal", "a1"),
  "SN": ("fcc", "hcp", (1, 1, 1), (-1, 0, 1), "basal", "a1"),
}

def _hex_angle0(hex_x_axis: str) -> float:
  if hex_x_axis == "a":
    return 0.0
  if hex_x_axis == "a*":
    return np.pi / 6.0
  raise ValueError(f"hex_x_axis must be 'a' or 'a*', got {hex_x_axis!r}")


def _vector(v, hex_x_axis: str) -> np.ndarray:
  """Turn a plane or direction specification into a unit vector in Cartesian coordinates."""
  if v == "basal":
    out = np.array([0.0, 0.0, 1.0])
  elif v == "a1":
    t = _hex_angle0(hex_x_axis) + np.pi / 3.0
    out = np.array([np.cos(t), np.sin(t), 0.0])
  else:
    out = np.asarray(v, dtype=float)
  return out / np.linalg.norm(out)


def close_packed_pairs(structure: str, hex_x_axis: str = "a") -> tuple[np.ndarray, np.ndarray]:
  """Return all pairs of a close-packed plane normal and a close-packed direction in that plane (sign variants merged).

  Returns:
    (normals, directions), both unit vectors of shape (number of pairs, 3). 12 pairs for fcc and bcc, 3 for hcp.
  """
  if structure == "hcp":
    t0 = _hex_angle0(hex_x_axis)
    dirs = np.array([[np.cos(t0 + k * np.pi / 3), np.sin(t0 + k * np.pi / 3), 0.0]
                     for k in range(3)])
    return np.tile([0.0, 0.0, 1.0], (3, 1)), dirs
  if structure == "fcc":
    planes = [np.array(p, float) for p in ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))]
    dir_family = [np.array(d, float) * sg for d in set(itertools.permutations((1, 1, 0)))
                  for sg in itertools.product((1, -1), repeat=3)]
  elif structure == "bcc":
    planes = [np.array(p, float) for p in ((1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
                                           (0, 1, 1), (0, 1, -1))]
    dir_family = [np.array(d, float) for d in itertools.product((1, -1), repeat=3)]
  else:
    raise ValueError(f"unknown structure {structure!r}; use one of {STRUCTURES}")
  normals, directions = [], []
  for p in planes:
    seen: list[np.ndarray] = []
    for d in dir_family:
      if abs(np.dot(p, d)) > 1e-9:
        continue
      if any(np.allclose(d, s) or np.allclose(d, -s) for s in seen):
        continue
      seen.append(d)
      normals.append(p / np.linalg.norm(p))
      directions.append(d / np.linalg.norm(d))
  return np.asarray(normals), np.asarray(directions)


def relation_matrix(name: str, hex_x_axis: str = "a") -> tuple[np.ndarray, str, str]:
  """Return the orientation-relationship matrix R (v_B = R·v_A, crystal coordinates) and the structures of A and B."""
  if name not in RELATIONS:
    raise ValueError(f"unknown relation {name!r}; known: {sorted(RELATIONS)}")
  sa, sb, pa, da, pb, db = RELATIONS[name]
  r = orientation_relation(_vector(pa, hex_x_axis), _vector(da, hex_x_axis),
                           _vector(pb, hex_x_axis), _vector(db, hex_x_axis))
  return r, sa, sb


def relation_deviation(q_a: np.ndarray, q_b: np.ndarray, relation_q: np.ndarray,
                       sym_a: np.ndarray, sym_b: np.ndarray) -> np.ndarray:
  """Deviation angle from the orientation relationship [degrees].

  The boundary misorientation M = g_B·g_A^T is varied with the symmetry operators of both phases, minimising
  the rotation angle of the difference from the ideal relationship R, S_B·M·S_A·R^-1. S_A is looped over one
  at a time, and S_B is applied all at once by a matrix product.
  """
  q_m = quaternion_multiply(q_b, quaternion_conjugate(q_a))
  conj_r = quaternion_conjugate(relation_q)
  best = np.zeros(q_m.shape[0])
  sym_b_conj = (sym_b * _CONJ).T
  for k in range(sym_a.shape[0]):
    p = quaternion_multiply(quaternion_multiply(q_m, sym_a[k:k + 1]), conj_r)
    w = np.max(np.abs(p @ sym_b_conj), axis=1)
    best = np.maximum(best, w)
  return np.rad2deg(2.0 * np.arccos(np.clip(best, 0.0, 1.0)))


def close_packed_deviation(g_a: np.ndarray, g_b: np.ndarray, struct_a: str, struct_b: str,
                           hex_x_axis: str = "a", chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
  """Return, for each pair, the deviation from parallelism of the close-packed planes and of the close-packed directions [degrees].

  The (close-packed plane, close-packed direction in that plane) pairs of both phases are transformed to the
  sample frame, and the combination with the smallest sum of the squared plane angle and the squared direction
  angle is taken.

  Args:
    g_a, g_b: rotation matrices (sample → crystal). Shape (N, 3, 3).
  """
  na, da = close_packed_pairs(struct_a, hex_x_axis)
  nb, db = close_packed_pairs(struct_b, hex_x_axis)
  n = g_a.shape[0]
  plane = np.empty(n)
  direc = np.empty(n)
  for lo in range(0, n, chunk):
    hi = min(lo + chunk, n)
    nas = np.einsum("pj,njk->npk", na, g_a[lo:hi])
    das = np.einsum("pj,njk->npk", da, g_a[lo:hi])
    nbs = np.einsum("pj,njk->npk", nb, g_b[lo:hi])
    dbs = np.einsum("pj,njk->npk", db, g_b[lo:hi])
    tp = np.degrees(np.arccos(np.clip(np.abs(np.einsum("npk,nqk->npq", nas, nbs)), 0, 1)))
    td = np.degrees(np.arccos(np.clip(np.abs(np.einsum("npk,nqk->npq", das, dbs)), 0, 1)))
    score = (tp ** 2 + td ** 2).reshape(hi - lo, -1)
    best = np.argmin(score, axis=1)
    plane[lo:hi] = tp.reshape(hi - lo, -1)[np.arange(hi - lo), best]
    direc[lo:hi] = td.reshape(hi - lo, -1)[np.arange(hi - lo), best]
  return plane, direc


def describe_relation(q_relation: np.ndarray) -> dict:
  """Describe an fcc→bcc orientation relationship (quaternion) by its close-packed plane and direction deviations and its angles from known relationships.

  Places a relationship determined from measurements in the coordinates of close-packed plane and direction
  deviation (ΔθCPP, ΔθCPD).
  """
  r = quaternion_to_matrix(np.atleast_2d(q_relation))[0]
  cpp, cpd = close_packed_deviation(np.eye(3)[None], r[None], "fcc", "bcc")
  sym = symmetry_quaternions(11)
  q = matrix_to_quaternion(r[None])
  out = {"plane_deg": float(cpp[0]), "direction_deg": float(cpd[0])}
  for name in ("KS", "NW"):
    ref, _, _ = relation_matrix(name)
    out[f"from_{name}_deg"] = float(relation_deviation(
      np.array([[1.0, 0.0, 0.0, 0.0]]), q, matrix_to_quaternion(ref[None]), sym, sym)[0])
  return out
