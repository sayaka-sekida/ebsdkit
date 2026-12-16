"""Synthetic martensite maps with a known parent austenite, for tests."""

from __future__ import annotations

import numpy as np

from ebsdkit.orientation import matrix_to_euler, matrix_to_quaternion, quaternion_multiply, quaternion_to_matrix
from ebsdkit.types import EbsdMap, Phase
from ebsdkit.variants import ks_variants


def random_quaternion(rng: np.random.Generator) -> np.ndarray:
  q = rng.normal(size=4)
  q /= np.linalg.norm(q)
  return q if q[0] >= 0 else -q


def small_rotation(rng: np.random.Generator, n: int, sigma_deg: float) -> np.ndarray:
  axis = rng.normal(size=(n, 3))
  axis /= np.linalg.norm(axis, axis=1, keepdims=True)
  angle = np.deg2rad(rng.normal(scale=sigma_deg, size=n))
  return np.column_stack([np.cos(angle / 2), axis * np.sin(angle / 2)[:, None]])


def martensite_map(*, nx: int = 60, ny: int = 40, step_um: float = 0.5, block_px: int = 4,
                   noise_deg: float = 0.5, seed: int = 1,
                   quadrants: bool = False) -> tuple[EbsdMap, np.ndarray, np.ndarray]:
  """Two prior-austenite grains (left and right halves; four quadrants with `quadrants=True`) transformed
  with the K-S relationship.

  Each block of `block_px` x `block_px` pixels takes one of the 24 variants at random, and every pixel gets
  a small random rotation of `noise_deg`.

  Returns:
    the map, the parent quaternion of each pixel (ny*nx, 4), and the parent quaternions (2 or 4, 4).
  """
  rng = np.random.default_rng(seed)
  q_vars = matrix_to_quaternion(ks_variants())
  parents = np.stack([random_quaternion(rng) for _ in range(4 if quadrants else 2)])
  iy, ix = np.mgrid[0:ny, 0:nx]
  grain = (ix >= nx // 2).astype(int).ravel()
  if quadrants:
    grain = grain + 2 * (iy >= ny // 2).astype(int).ravel()
  nbx, nby = -(-nx // block_px), -(-ny // block_px)
  block_variant = rng.integers(0, 24, size=(nby, nbx))
  variant = block_variant[iy // block_px, ix // block_px].ravel()
  q_gamma = parents[grain]
  q_alpha = quaternion_multiply(q_vars[variant], q_gamma)
  q_alpha = quaternion_multiply(small_rotation(rng, q_alpha.shape[0], noise_deg), q_alpha)
  euler = matrix_to_euler(quaternion_to_matrix(q_alpha))
  emap = EbsdMap(ncols_odd=nx, nrows=ny, step_x=step_um, step_y=step_um, euler=euler,
                 phase=np.ones(nx * ny, dtype=int), grid="square",
                 xy=np.column_stack([ix.ravel() * step_um, iy.ravel() * step_um]).astype(float),
                 phases={1: Phase(phase_id=1, name="Iron bcc", laue_group=11)})
  return emap, q_gamma, parents
