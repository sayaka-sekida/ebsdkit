"""Conversion of low-angle boundaries to dislocation density, and an estimate of boundary strengthening.

Derives a dislocation density from the low-angle boundary information measured by EBSD. It converts EBSD misorientation information into a dislocation density,
close to the idea of the GND (geometrically necessary dislocation) density.

A low-angle boundary can be regarded as an array of dislocations, so a tilt boundary of misorientation θ
contains `θ / b` dislocations per unit length. For a microstructure with boundary spacing d

    rho = alpha * theta * f / (b * d)

gives a dislocation density of about this order (alpha is a factor depending on the boundary morphology:
1 for tilt boundaries, about 3 assuming a 3-D network).

The contribution to strength is of the Bailey-Hirsch type,

    sigma_dis = M * alpha_t * G * b * sqrt(rho)

**This conversion rests on many assumptions.** To discuss absolute dislocation densities, take the TEM
intercept method or the modified Williamson-Hall method (XRD) as the reference, and use this only for
relative comparisons within EBSD.
"""

from __future__ import annotations

import numpy as np

BURGERS_NM = 0.248
SHEAR_MODULUS_GPA = 80.0
TAYLOR_FACTOR = 3.06
ALPHA_TAYLOR = 0.3


GND_ALPHA_MIXED = 3.0


def gnd_density_from_kam(kam_deg: np.ndarray, step_um: float, *, order: int = 1,
                         burgers_nm: float = BURGERS_NM, alpha: float = GND_ALPHA_MIXED) -> np.ndarray:
  """Estimate the GND (geometrically necessary dislocation) density [m^-2] point by point from KAM.

      rho_GND = alpha * theta / (u * b)

  θ is the KAM [rad], u the distance to the neighbours over which the KAM was taken (step × order), and b
  the Burgers vector. alpha is a factor depending on the boundary type; 2 for tilt, 4 for twist and 3 for
  mixed are common choices (the formula of Kubin and Mortensen; DOI:10.1016/j.matchar.2020.110437 explains
  how the factor is treated).

  **The value changes with the step and the order** (θ is not proportional to the distance, so changing u
  changes ρ). Compare only scans with the same step, the same order and the same cleanup. It is derived from
  the 2-D orientation gradient in the scan plane, so it is a lower-bound estimate and does not include
  statistically stored dislocations (SSD). Obtain absolute dislocation densities by TEM or the modified
  Williamson-Hall method (XRD); use this for relative comparisons within a scan.

  Args:
    kam_deg: KAM per point [degrees] (the output of `local.kam`). NaN points stay NaN.
    step_um: step of the measurement [µm].
    order: neighbour order of the KAM (u = step_um × order).
    burgers_nm: Burgers vector [nm] (about 0.248 for bcc iron, 0.254 for fcc iron).
    alpha: the factor.
  """
  if step_um <= 0 or order < 1:
    raise ValueError("step_um must be positive and order >= 1")
  u_m = step_um * order * 1e-6
  return alpha * np.deg2rad(np.asarray(kam_deg, dtype=float)) / (u_m * burgers_nm * 1e-9)
