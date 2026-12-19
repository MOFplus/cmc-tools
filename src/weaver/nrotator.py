"""
frotator.py — Numba drop-in replacement for frotator.f90 (f2py compiled).

All functions preserve the original f2py interface:
  - v1, v2, xyz arrays have shape (3, n) — each column is a 3D vector
  - `which` is 0-based (as passed from Python; the Fortran code did which(i)+1)
  - `triple` is a length-3 array parameterizing SO(3) via Hopf fibration

Usage:
    Replace  `from frotator import <func>`
    with     `from frotator import <func>`
    — signatures are identical.
"""

import numpy as np
from numba import njit
from math import sqrt, cos, sin, acos, pi


# ---------------------------------------------------------------------------
# Core: triple -> quaternion -> rotation matrix
# ---------------------------------------------------------------------------


@njit(cache=True)
def get_rotmat(triple):
    """Convert a Hopf-fibration triple to a 3x3 rotation matrix.

    Parameters
    ----------
    triple : array(3,)

    Returns
    -------
    R : array(3, 3)
    """
    R = np.eye(3)

    t0 = triple[0]
    if t0 < 0.0:
        t0 = 0.0
    if t0 > 1.0:
        t0 = 1.0

    rr0 = sqrt(1.0 - t0)
    rr1 = sqrt(t0)
    t1 = 2.0 * pi * (triple[1] % 1.0)
    t2 = 2.0 * pi * (triple[2] % 1.0)

    # quaternion: (w, x, y, z) stored as (q0, q1, q2, q3)
    q0 = cos(t2) * rr1
    q1 = sin(t1) * rr0
    q2 = cos(t1) * rr0
    q3 = sin(t2) * rr1

    nn = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
    if nn < 1.0e-14:
        return R

    s = sqrt(2.0 / nn)
    q0 *= s
    q1 *= s
    q2 *= s
    q3 *= s

    R[0, 0] = 1.0 - q2 * q2 - q3 * q3
    R[0, 1] = q1 * q2 + q3 * q0
    R[0, 2] = q1 * q3 - q2 * q0
    R[1, 0] = q1 * q2 - q3 * q0
    R[1, 1] = 1.0 - q1 * q1 - q3 * q3
    R[1, 2] = q2 * q3 + q1 * q0
    R[2, 0] = q1 * q3 + q2 * q0
    R[2, 1] = q2 * q3 - q1 * q0
    R[2, 2] = 1.0 - q1 * q1 - q2 * q2

    return R


# ---------------------------------------------------------------------------
# rotate_by_triple  (in-place on a copy — returns the rotated array)
# ---------------------------------------------------------------------------


@njit(cache=True)
def rotate_by_triple(n, xyz, triple):
    """Rotate an array of 3D vectors by the rotation defined by *triple*.

    Parameters
    ----------
    n     : int          — number of vectors
    xyz   : array(3, n)  — modified **in-place**
    triple: array(3,)

    Note: The Fortran version modified xyz in-place via intent(inout).
          This version does the same.
    """
    R = get_rotmat(triple)
    for i in range(n):
        x = xyz[0, i]
        y = xyz[1, i]
        z = xyz[2, i]
        xyz[0, i] = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z
        xyz[1, i] = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z
        xyz[2, i] = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z


# ---------------------------------------------------------------------------
# is_superpose
# ---------------------------------------------------------------------------


@njit(cache=True)
def is_superpose(n, v1, v2, thresh):
    """Check if two sets of unit vectors are superimposable (nearest-neighbor).

    Parameters
    ----------
    n      : int
    v1, v2 : array(3, n)
    thresh : float

    Returns
    -------
    tof  : bool   — True if all nearest-neighbor distances < thresh
    rmsd : float  — sqrt(sum(dmin^2)) / n
    """
    rmsd = 0.0
    tof = True
    for i in range(n):
        dmin = 1.0e5
        for j in range(n):
            dx = v2[0, i] - v1[0, j]
            dy = v2[1, i] - v1[1, j]
            dz = v2[2, i] - v1[2, j]
            d = sqrt(dx * dx + dy * dy + dz * dz)
            if d < dmin:
                dmin = d
        if dmin > thresh:
            tof = False
        rmsd += dmin * dmin
    rmsd = sqrt(rmsd) / n
    return tof, rmsd


# ---------------------------------------------------------------------------
# calc_acos_mat
# ---------------------------------------------------------------------------


@njit(cache=True)
def calc_acos_mat(n, v1, v2):
    """Compute pairwise 1 - dot(v1_i, v2_j) matrix.

    Parameters
    ----------
    n      : int
    v1, v2 : array(3, n)

    Returns
    -------
    acos_mat : array(n, n)
    """
    acos_mat = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            acos_mat[i, j] = 1.0 - (v1[0, i] * v2[0, j] + v1[1, i] * v2[1, j] + v1[2, i] * v2[2, j])
    return acos_mat


# ---------------------------------------------------------------------------
# calc_penalty  (mean angular deviation in degrees)
# ---------------------------------------------------------------------------


@njit(cache=True)
def calc_penalty(n, v1, v2, which, triple):
    """Compute mean angular penalty after rotating v2 by *triple*.

    Parameters
    ----------
    n      : int
    v1, v2 : array(3, n)
    which  : array(n,) int, 0-based — v1[:,i] is matched to v2[:,which[i]]
    triple : array(3,)

    Returns
    -------
    pen : float — mean angular deviation in degrees
    """
    # work on a copy so v2 is not modified
    x2 = v2.copy()
    rotate_by_triple(n, x2, triple)
    pen = 0.0
    for i in range(n):
        j = which[i]  # already 0-based
        val = v1[0, i] * x2[0, j] + v1[1, i] * x2[1, j] + v1[2, i] * x2[2, j]
        # clamp to [-1, 1] for numerical safety
        if val < -1.0:
            val = -1.0
        elif val > 1.0:
            val = 1.0
        pen += acos(val) / pi * 180.0
    pen /= n
    return pen


# ---------------------------------------------------------------------------
# calc_penaltysq  (RMS angular deviation in degrees)
# ---------------------------------------------------------------------------


@njit(cache=True)
def calc_penaltysq(n, v1, v2, which, triple):
    """Like calc_penalty but with squared angles, then sqrt/n.

    Returns
    -------
    pen : float
    """
    x2 = v2.copy()
    rotate_by_triple(n, x2, triple)
    pen = 0.0
    for i in range(n):
        j = which[i]
        val = v1[0, i] * x2[0, j] + v1[1, i] * x2[1, j] + v1[2, i] * x2[2, j]
        if val < -1.0:
            val = -1.0
        elif val > 1.0:
            val = 1.0
        ang = acos(val) / pi * 180.0
        pen += ang * ang
    pen = sqrt(pen) / n
    return pen


# ---------------------------------------------------------------------------
# grad  (single-sided finite-difference gradient of calc_penalty)
# ---------------------------------------------------------------------------


@njit(cache=True)
def grad(n, v1, v2, which, triple, delt):
    """Compute the penalty and its finite-difference gradient.

    The gradient is single-sided: left-sided if triple[i] rounds to 1,
    right-sided otherwise (matching the Fortran logic).

    Parameters
    ----------
    n      : int
    v1, v2 : array(3, n)
    which  : array(n,) int, 0-based
    triple : array(3,)
    delt   : float — finite-difference step size

    Returns
    -------
    pen      : float     — penalty at current triple
    gradient : array(3,) — finite-difference gradient
    """
    pen = calc_penalty(n, v1, v2, which, triple)
    gradient = np.empty(3)

    for i in range(3):
        tt = triple.copy()
        # Fortran: nint(triple(i)).eq.1  =>  round to nearest int == 1
        if round(triple[i]) == 1.0:
            # left-sided
            tt[i] = triple[i] - delt
            p_i = calc_penalty(n, v1, v2, which, tt)
            gradient[i] = (pen - p_i) / delt
        else:
            # right-sided
            tt[i] = triple[i] + delt
            p_i = calc_penalty(n, v1, v2, which, tt)
            gradient[i] = (p_i - pen) / delt

    return pen, gradient
