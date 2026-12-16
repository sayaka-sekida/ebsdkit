"""Representation of crystal orientations and computation of misorientations.

Converts between Bunge Euler angles, rotation matrices and quaternions, and computes misorientation angles
taking crystal symmetry into account. Everything is vectorised, so maps of hundreds of thousands of points
are processed in one go.
"""

from __future__ import annotations

import itertools

import numpy as np

_CONJ = np.array([1.0, -1.0, -1.0, -1.0])


def euler_to_matrix(euler: np.ndarray) -> np.ndarray:
  """Convert Bunge Euler angles (φ1, Φ, φ2 / rad) to rotation matrices g (sample→crystal).

  Args:
    euler: shape (N, 3).
  Returns:
    Shape (N, 3, 3). v_crystal = g @ v_sample.
  """
  euler = np.atleast_2d(euler)
  phi1, Phi, phi2 = euler[:, 0], euler[:, 1], euler[:, 2]
  c1, s1 = np.cos(phi1), np.sin(phi1)
  c, s = np.cos(Phi), np.sin(Phi)
  c2, s2 = np.cos(phi2), np.sin(phi2)

  g = np.empty((euler.shape[0], 3, 3), dtype=np.float64)
  g[:, 0, 0] = c1 * c2 - s1 * s2 * c
  g[:, 0, 1] = s1 * c2 + c1 * s2 * c
  g[:, 0, 2] = s2 * s
  g[:, 1, 0] = -c1 * s2 - s1 * c2 * c
  g[:, 1, 1] = -s1 * s2 + c1 * c2 * c
  g[:, 1, 2] = c2 * s
  g[:, 2, 0] = s1 * s
  g[:, 2, 1] = -c1 * s
  g[:, 2, 2] = c
  return g


def matrix_to_euler(g: np.ndarray) -> np.ndarray:
  """Convert rotation matrices back to Bunge Euler angles [rad].

  When Φ is 0 or π, φ1 and φ2 are degenerate (only their sum or difference is determined), so φ2 = 0 is set
  by convention.
  """
  g = np.atleast_3d(g).reshape(-1, 3, 3)
  Phi = np.arccos(np.clip(g[:, 2, 2], -1.0, 1.0))
  s = np.sin(Phi)

  euler = np.zeros((g.shape[0], 3))
  euler[:, 1] = Phi

  regular = np.abs(s) > 1e-8
  euler[regular, 0] = np.arctan2(g[regular, 2, 0], -g[regular, 2, 1])
  euler[regular, 2] = np.arctan2(g[regular, 0, 2], g[regular, 1, 2])
  deg = ~regular
  euler[deg, 0] = np.arctan2(g[deg, 0, 1], g[deg, 0, 0])
  euler[deg, 2] = 0.0
  return np.mod(euler, 2.0 * np.pi)


def matrix_to_quaternion(g: np.ndarray) -> np.ndarray:
  """Convert rotation matrices to quaternions (w, x, y, z) (Shepperd's branching method).

  Where the trace (sum of the diagonal elements) is negative, the computation branches on the largest
  diagonal element to avoid division by zero.
  """
  g = np.atleast_3d(g).reshape(-1, 3, 3)
  n = g.shape[0]
  q = np.empty((n, 4))
  trace = g[:, 0, 0] + g[:, 1, 1] + g[:, 2, 2]

  m = trace > 0
  s = np.sqrt(trace[m] + 1.0) * 2.0
  q[m, 0] = 0.25 * s
  q[m, 1] = (g[m, 2, 1] - g[m, 1, 2]) / s
  q[m, 2] = (g[m, 0, 2] - g[m, 2, 0]) / s
  q[m, 3] = (g[m, 1, 0] - g[m, 0, 1]) / s

  rest = ~m
  d0 = rest & (g[:, 0, 0] >= g[:, 1, 1]) & (g[:, 0, 0] >= g[:, 2, 2])
  s = np.sqrt(1.0 + g[d0, 0, 0] - g[d0, 1, 1] - g[d0, 2, 2]) * 2.0
  q[d0, 0] = (g[d0, 2, 1] - g[d0, 1, 2]) / s
  q[d0, 1] = 0.25 * s
  q[d0, 2] = (g[d0, 0, 1] + g[d0, 1, 0]) / s
  q[d0, 3] = (g[d0, 0, 2] + g[d0, 2, 0]) / s

  d1 = rest & ~d0 & (g[:, 1, 1] >= g[:, 2, 2])
  s = np.sqrt(1.0 + g[d1, 1, 1] - g[d1, 0, 0] - g[d1, 2, 2]) * 2.0
  q[d1, 0] = (g[d1, 0, 2] - g[d1, 2, 0]) / s
  q[d1, 1] = (g[d1, 0, 1] + g[d1, 1, 0]) / s
  q[d1, 2] = 0.25 * s
  q[d1, 3] = (g[d1, 1, 2] + g[d1, 2, 1]) / s

  d2 = rest & ~d0 & ~d1
  s = np.sqrt(1.0 + g[d2, 2, 2] - g[d2, 0, 0] - g[d2, 1, 1]) * 2.0
  q[d2, 0] = (g[d2, 1, 0] - g[d2, 0, 1]) / s
  q[d2, 1] = (g[d2, 0, 2] + g[d2, 2, 0]) / s
  q[d2, 2] = (g[d2, 1, 2] + g[d2, 2, 1]) / s
  q[d2, 3] = 0.25 * s
  return q


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
  """Convert quaternions (w, x, y, z) back to rotation matrices."""
  q = np.atleast_2d(q)
  q = q / np.linalg.norm(q, axis=1, keepdims=True)
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  g = np.empty((q.shape[0], 3, 3))
  g[:, 0, 0] = 1 - 2 * (y * y + z * z)
  g[:, 0, 1] = 2 * (x * y - w * z)
  g[:, 0, 2] = 2 * (x * z + w * y)
  g[:, 1, 0] = 2 * (x * y + w * z)
  g[:, 1, 1] = 1 - 2 * (x * x + z * z)
  g[:, 1, 2] = 2 * (y * z - w * x)
  g[:, 2, 0] = 2 * (x * z - w * y)
  g[:, 2, 1] = 2 * (y * z + w * x)
  g[:, 2, 2] = 1 - 2 * (x * x + y * y)
  return g


def euler_to_quaternion(euler: np.ndarray) -> np.ndarray:
  """Convert Bunge Euler angles to quaternions (via matrices, to keep the conventions consistent)."""
  return matrix_to_quaternion(euler_to_matrix(euler))


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """Quaternion product a x b. No broadcasting (same length, or one of them a single quaternion)."""
  a, b = np.atleast_2d(a), np.atleast_2d(b)
  aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
  bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
  return np.stack([
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ], axis=1)


def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
  """Quaternion conjugate (= inverse rotation; assumes unit quaternions)."""
  return np.atleast_2d(q) * _CONJ


def cubic_symmetry_matrices() -> np.ndarray:
  """The 24 rotational symmetry operators of cubic m-3m (matrices).

  From the 48 combinations of axis permutations (6) × sign changes (8), only those with positive determinant
  are kept. Mirrors are excluded because only proper rotations are meaningful as rotations describing a
  crystal's orientation.
  """
  mats = []
  for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1.0, -1.0), repeat=3):
      m = np.zeros((3, 3))
      for row, (col, sign) in enumerate(zip(perm, signs)):
        m[row, col] = sign
      if np.linalg.det(m) > 0:
        mats.append(m)
  return np.asarray(mats)


def cubic_symmetry_quaternions() -> np.ndarray:
  """The 24 rotational symmetry operators of cubic m-3m (quaternions)."""
  return matrix_to_quaternion(cubic_symmetry_matrices())


def hexagonal_symmetry_matrices() -> np.ndarray:
  """The 12 rotational symmetry operators of hexagonal 6/mmm (Laue group 9).

  They consist of 6 rotations about the c axis in steps of 60 degrees and 6 rotations of 180 degrees about
  the perpendicular 2-fold axes. **Do not use the 24 cubic operators instead** — applying cubic symmetry to
  hcp measurements (Ti alloys, etc.) folds the misorientations with symmetry operators that do not exist,
  and the values come out too small.
  """
  mats = []
  for k in range(6):
    angle = k * np.pi / 3.0
    c, s_ = np.cos(angle), np.sin(angle)
    mats.append(np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]))
    mats.append(np.array([[c, s_, 0.0], [s_, -c, 0.0], [0.0, 0.0, -1.0]]))
  return np.asarray(mats)


def hexagonal_symmetry_quaternions() -> np.ndarray:
  """The 12 rotational symmetry operators of hexagonal 6/mmm (quaternions)."""
  return matrix_to_quaternion(hexagonal_symmetry_matrices())


_SYMMETRY_BY_LAUE = {
  11: cubic_symmetry_quaternions,
  9: hexagonal_symmetry_quaternions,
}


SUPPORTED_LAUE_GROUPS = frozenset(_SYMMETRY_BY_LAUE)


def symmetry_quaternions(laue_group: int) -> np.ndarray:
  """Return the symmetry-operator quaternions for a Laue group number.

  **Unknown groups raise an exception.** Substituting cubic symmetry would give values, but physically wrong
  misorientations. Knowing that "it cannot be computed" is better than being silently wrong.
  """
  factory = _SYMMETRY_BY_LAUE.get(laue_group)
  if factory is None:
    raise ValueError(
      f"no symmetry operations for Laue group {laue_group}; "
      f"known groups are {sorted(_SYMMETRY_BY_LAUE)} (11 = cubic, 9 = hexagonal)")
  return factory()


def misorientation_angle_by_phase(q: np.ndarray, phase: np.ndarray,
                                  laue_by_phase: dict[int, int],
                                  a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
  """Return misorientation angles [rad], choosing the symmetry operators for each phase.

  **One measurement may contain several crystal structures**, such as cementite (orthorhombic) in ferrite,
  Ti-hcp in bcc, or Cr2N (trigonal). Applying the 24 cubic symmetry operators to all of them folds the angles
  with symmetries that do not exist, and they come out too small. Choosing the right operators for each phase
  lets the KAM and boundaries of the main phase be measured as they are.

  The following pairs are set to **NaN** (so it is clear they cannot be computed):

  - pairs of phases whose symmetry operators are not implemented (orthorhombic, trigonal, tetragonal, etc.)
  - pairs of different phases (the crystal structures differ, so the misorientation has no physical meaning)

  Args:
    q: quaternions of all points (N, 4).
    phase: phase numbers of all points (N,).
    laue_by_phase: phase number -> Laue group number.
    a_idx, b_idx: indices of the pairs.

  Returns:
    Misorientation angle of each pair [rad]. Same length as a_idx.
  """
  out = np.full(a_idx.shape, np.nan, dtype=float)
  if a_idx.size == 0:
    return out

  phase_a, phase_b = phase[a_idx], phase[b_idx]
  for pid in np.unique(phase_a):
    laue = laue_by_phase.get(int(pid))
    if laue is None:
      continue
    try:
      sym = symmetry_quaternions(laue)
    except ValueError:
      continue
    same = (phase_a == pid) & (phase_b == pid)
    if same.any():
      out[same] = misorientation_angle(q[a_idx[same]], q[b_idx[same]], sym)
  return out


_PAIR_CHUNK = 2_000_000


def misorientation_angle(qa: np.ndarray, qb: np.ndarray,
                         sym_q: np.ndarray | None = None) -> np.ndarray:
  """Compute the misorientation angle [rad] between two orientations, taking crystal symmetry into account.

  The symmetrised quaternion with the largest real part w corresponds to the smallest angle. The real part of
  q_sym x q_mis equals the inner product of conj(q_sym) and q_mis, so all 24 can be obtained at once by a
  matrix product.

  Only the 24 operators of one side are applied. **In the low-angle range handled by KAM this reaches the
  minimum angle** (if a pair of operators (S1, S2) gives a low angle θ, S1^-1 S2^-1 is also a symmetry
  operator, so a one-sided search always finds it). For high angles such as grain boundaries it agrees in
  practice, but where the exact disorientation is needed, extend this to the 576 two-sided combinations.

  The angle is computed as `2*atan2(|vec|, |w|)` rather than `2*arccos(w)`. **At low angles w approaches 1
  and arccos amplifies rounding errors by a square root** (even identical orientations leave a residual of
  1e-6 degrees). KAM analysis reads values of the order of 0.1 degrees, so the stable form is used here.

  Args:
    qa, qb: quaternions (N, 4). Equal lengths, or one of them a single quaternion.
    sym_q: symmetry-operator quaternions (M, 4). The 24 cubic operators if omitted.
  """
  if sym_q is None:
    sym_q = cubic_symmetry_quaternions()
  qa, qb = np.atleast_2d(qa), np.atleast_2d(qb)
  n = max(qa.shape[0], qb.shape[0])
  if n <= _PAIR_CHUNK:
    return _misorientation_chunk(qa, qb, sym_q)

  out = np.empty(n, dtype=float)
  for lo in range(0, n, _PAIR_CHUNK):
    hi = min(lo + _PAIR_CHUNK, n)
    a = qa[lo:hi] if qa.shape[0] == n else qa
    b = qb[lo:hi] if qb.shape[0] == n else qb
    out[lo:hi] = _misorientation_chunk(a, b, sym_q)
  return out


def _misorientation_chunk(qa: np.ndarray, qb: np.ndarray, sym_q: np.ndarray) -> np.ndarray:
  """The body of `misorientation_angle`, called on chunks of the pairs."""
  q_mis = quaternion_multiply(qb, quaternion_conjugate(qa))
  best = np.argmax(np.abs(q_mis @ (sym_q * _CONJ).T), axis=1)
  q_best = quaternion_multiply(sym_q[best], q_mis)
  w = np.abs(q_best[:, 0])
  v = np.linalg.norm(q_best[:, 1:], axis=1)
  return 2.0 * np.arctan2(v, w)

