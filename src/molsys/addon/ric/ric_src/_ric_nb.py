"""
_ric_nb.py -- Numba drop-in replacement for the f2py compiled Fortran module _ric
(ric_math.f90, ric_stretches.f90, ric_in_bends.f90, ric_out_bends.f90, ric_lin_bends.f90,
ric_torsions.f90, ric_eckart.f90).

The functions keep the f2py interface of the Fortran routines, so ric.py calls them unchanged:
  - coords has shape (3, natom), hmat (3, 3) (all zero: non-periodic)
  - defs and ibrs hold 1-based indices (Fortran convention), 0 means "no atom" in torsion defs
  - bmat (3*natom, nric) and vals are changed in place (Fortran intent(inout))

Conventions are kept exactly, e.g. the torsion B-matrix row is the derivative of the
negative dihedral value (as in ff_gen_internals.f), and the rotational Eckart values are huge.

The LAPACK based bmat_invert and hessian_project of ric.f90 are not ported: ric.py uses numpy for these.
"""

import numpy as np
from numba import njit
from math import sqrt, acos, copysign

HUGE = np.finfo(np.float64).max


# ---------------------------------------------------------------------------
# ric_math
# ---------------------------------------------------------------------------


@njit(cache=True)
def _cross(a, b):
    c = np.empty(3)
    c[0] = a[1] * b[2] - a[2] * b[1]
    c[1] = a[2] * b[0] - a[0] * b[2]
    c[2] = a[0] * b[1] - a[1] * b[0]
    return c


@njit(cache=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _normalize(a):
    return a / sqrt(_dot(a, a))


@njit(cache=True)
def _clamp(x):
    """min(max(x,-1._dp),1._dp) as gfortran does it: max/min ignore a NaN argument, so NaN gives -1"""
    if not x >= -1.0:
        return -1.0
    if x > 1.0:
        return 1.0
    return x


@njit(cache=True)
def _is_zero(hmat):
    for i in range(3):
        for j in range(3):
            if hmat[i, j] != 0.0:
                return False
    return True


@njit(cache=True)
def rel_vec(hmat, a1, a2):
    """vector from a1 to a2 (minimum image if hmat is not zero): returns (vec, unit vec, length)"""
    if _is_zero(hmat):
        ee = a2 - a1
        r = _dot(ee, ee)
        if r <= 1.0e-12:
            # Fortran returns here without setting the unit vector (and r is the squared length)
            return ee, np.zeros(3), r
        r = sqrt(r)
        return ee, ee / r, r
    r = HUGE
    ee = np.zeros(3)
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                c2 = a2 + x * hmat[0, :] + y * hmat[1, :] + z * hmat[2, :]
                t = c2 - a1
                rt = _dot(t, t)
                if rt < r:
                    r = rt
                    ee = t
    r = sqrt(r)
    return ee, ee / r, r


@njit(cache=True)
def cdc(hmat, a1, a2, a3):
    """cosine of the angle a1-a2-a3"""
    v1 = rel_vec(hmat, a2, a1)[1]
    v2 = rel_vec(hmat, a2, a3)[1]
    return _clamp(_dot(v1, v2))


@njit(cache=True)
def _set(bmat, col, atom, v):
    """bmat(3*(atom-1)+1:3*atom, col) = v (1-based atom and col)"""
    k = 3 * (atom - 1)
    for i in range(3):
        bmat[k + i, col - 1] = v[i]


@njit(cache=True)
def _get(bmat, col, atom):
    k = 3 * (atom - 1)
    return bmat[k:k + 3, col - 1].copy()


# ---------------------------------------------------------------------------
# stretches
# ---------------------------------------------------------------------------


@njit(cache=True)
def ric_stretches_bmat(hmat, coords, defs, ibrs, bmat, vals):
    for i in range(defs.shape[1]):
        d1 = defs[0, i]
        d2 = defs[1, i]
        _, v, r = rel_vec(hmat, coords[:, d1 - 1], coords[:, d2 - 1])
        vals[i] = r
        _set(bmat, ibrs[i], d1, -v)
        _set(bmat, ibrs[i], d2, v)


# ---------------------------------------------------------------------------
# in-plane bends
# ---------------------------------------------------------------------------


@njit(cache=True)
def ric_in_bends_bmat(hmat, coords, defs, ibrs, bmat, vals):
    for i in range(defs.shape[1]):
        d1 = defs[0, i]
        d2 = defs[1, i]
        d3 = defs[2, i]
        a1 = coords[:, d1 - 1]
        a2 = coords[:, d2 - 1]
        a3 = coords[:, d3 - 1]
        _, v1, r1 = rel_vec(hmat, a2, a1)
        _, v2, r2 = rel_vec(hmat, a2, a3)
        c = _clamp(_dot(v1, v2))
        vals[i] = acos(c)
        axis = _normalize(_cross(v1, v2))
        b1 = _cross(v1, axis) / r1
        b3 = -_cross(v2, axis) / r2
        _set(bmat, ibrs[i], d1, b1)
        _set(bmat, ibrs[i], d3, b3)
        _set(bmat, ibrs[i], d2, -(b1 + b3))


# ---------------------------------------------------------------------------
# out-of-plane bends (def(1) is the central atom)
# ---------------------------------------------------------------------------


@njit(cache=True)
def ric_out_bends_bmat(hmat, coords, defs, ibrs, bmat, vals):
    for i in range(defs.shape[1]):
        dc = defs[0, i]
        d1 = defs[1, i]
        d2 = defs[2, i]
        d3 = defs[3, i]
        a1 = coords[:, d1 - 1]
        a2 = coords[:, d2 - 1]
        a3 = coords[:, d3 - 1]
        a4 = coords[:, dc - 1]  # central atom
        _, e41, r41 = rel_vec(hmat, a4, a1)
        _, e42, r42 = rel_vec(hmat, a4, a2)
        _, e43, r43 = rel_vec(hmat, a4, a3)
        c234 = cdc(hmat, a3, a4, a2)
        pn = sqrt(max(1.0 - c234 * c234, 0.0))
        os23 = _cross(e42, e43)
        ss = _dot(e41, os23)
        vals[i] = acos(ss / pn)
        cc = e41 - os23 * ss / pn ** 2 + a4
        e41_ = rel_vec(hmat, a4, cc)[1]
        a1_ = _cross(e41_, e42)
        a2_ = _cross(e43, e41_)
        a3_ = a4 + os23
        _, e41_, r1 = rel_vec(hmat, a4, a1)
        e42_ = rel_vec(hmat, a4, a3_)[1]
        c = cdc(hmat, a1, a4, a3_)
        s = sqrt(max(1.0 - c * c, 0.0))
        b1 = (c * e41_ - e42_) / (r1 * s)
        b2 = -a2_ / (r42 * pn)
        b3 = -a1_ / (r43 * pn)
        _set(bmat, ibrs[i], d1, b1)
        _set(bmat, ibrs[i], d2, b2)
        _set(bmat, ibrs[i], d3, b3)
        _set(bmat, ibrs[i], dc, -b1 - b2 - b3)


# ---------------------------------------------------------------------------
# linear bends (def(2) is the central atom)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _lin_bend(hmat, coords, d1, d2, d3, axis, bmat, col):
    a1 = coords[:, d1 - 1]
    a2 = coords[:, d2 - 1]
    a3 = coords[:, d3 - 1]
    _, v1, r1 = rel_vec(hmat, a2, a1)
    _, v2, r2 = rel_vec(hmat, a2, a3)
    ax = _normalize(axis)
    n1 = _normalize(_cross(_cross(v1, ax), ax))
    n2 = _normalize(_cross(_cross(v2, ax), ax))
    dn1 = _dot(v1, n1) * r1
    dn2 = _dot(v2, n2) * r2
    nn = _cross(n1, n2)
    c = _clamp(-_dot(n1, n2))
    val = copysign(1.0, _dot(nn, ax)) * acos(c)
    b1 = -_cross(n1, ax) / dn1
    b3 = _cross(n2, ax) / dn2
    _set(bmat, col, d1, b1)
    _set(bmat, col, d3, b3)
    _set(bmat, col, d2, -(b1 + b3))
    return val


@njit(cache=True)
def ric_lin_bends_bmat(hmat, coords, defs, inds, axes, ibrs, bmat, vals):
    for i in range(defs.shape[1]):
        if inds[i] != 0:
            a1 = coords[:, defs[0, i] - 1]
            a2 = coords[:, defs[1, i] - 1]
            a3 = coords[:, defs[2, i] - 1]
            a4 = coords[:, abs(inds[i]) - 1]
            vec = rel_vec(hmat, a1, a3)[1]
            ref = rel_vec(hmat, a2, a4)[1]
            if inds[i] > 0:
                ax = _normalize(_cross(vec, _cross(ref, vec)))
            else:
                ax = _normalize(_cross(ref, vec))
            for k in range(3):
                axes[k, i] = ax[k]
        vals[i] = _lin_bend(hmat, coords, defs[0, i], defs[1, i], defs[2, i], axes[:, i].copy(), bmat, ibrs[i])


# ---------------------------------------------------------------------------
# torsions: def has 12 entries, def(6) and def(7) are the axis atoms, def(1:5) the atoms
# on the left and def(8:12) on the right (0 = no atom), ival selects the dihedral
# ---------------------------------------------------------------------------

MAX_ATOM = 12
IB = 6  # 1-based, as in the Fortran code
IC = 7


@njit(cache=True)
def _torsion(hmat, coords, d, ival, bmat, col):
    at = np.empty((3, MAX_ATOM))
    for i in range(MAX_ATOM):
        if d[i] > 0:
            at[:, i] = coords[:, d[i] - 1]
        else:
            at[:, i] = HUGE
    _, axis, d_axis = rel_vec(hmat, at[:, IB - 1], at[:, IC - 1])
    nleft = 0
    for i in range(IB - 1):
        if d[i] > 0:
            nleft += 1
    nright = 0
    for i in range(IC, MAX_ATOM):
        if d[i] > 0:
            nright += 1
    zero = np.zeros(3)
    _set(bmat, col, d[IB - 1], zero)
    _set(bmat, col, d[IC - 1], zero)
    m = np.zeros(3)
    n = np.zeros(3)
    mset = False
    nset = False
    for ia in range(1, MAX_ATOM + 1):
        if ia == IB or ia == IC or d[ia - 1] == 0:
            continue
        if ia <= MAX_ATOM // 2:
            ibs = IB
            ics = IC
            ax = axis
            nat = nleft
        else:
            ibs = IC
            ics = IB
            ax = -axis
            nat = nright
        _, vec, d_vec = rel_vec(hmat, at[:, ibs - 1], at[:, ia - 1])
        c = _dot(ax, vec)
        s = 1.0 - c * c
        f = _cross(ax, vec) / (d_axis * d_vec * s * nat)
        _set(bmat, col, d[ia - 1], -f * d_axis)
        _set(bmat, col, d[ibs - 1], _get(bmat, col, d[ibs - 1]) + f * (d_axis - d_vec * c))
        _set(bmat, col, d[ics - 1], _get(bmat, col, d[ics - 1]) + f * d_vec * c)
        # the Fortran code reads "if (ia == ival(1)) m = cross_prod(axis,vec); m = m/sqrt(sum(m*m))", so m (and n)
        # are normalized again in every pass once set: done the same way here to get identical values
        if ia == ival[0]:
            m = _cross(axis, vec)
            mset = True
        if mset:
            m = m / sqrt(_dot(m, m))
        if ia == IC + ival[1]:
            n = _cross(axis, vec)
            nset = True
        if nset:
            n = n / sqrt(_dot(n, n))
    # for an undefined dihedral (an end atom on the axis, e.g. trans N-Pd-N) m or n is 0/0 = NaN, the value
    # is then +-pi as in the Fortran code (see _clamp)
    d_mn = _clamp(_dot(m, n))
    c_mn = -_cross(m, n)
    return copysign(acos(d_mn), _dot(axis, c_mn))


@njit(cache=True)
def ric_torsions_bmat(hmat, coords, defs, ivals, ibrs, bmat, vals):
    for i in range(defs.shape[1]):
        vals[i] = _torsion(hmat, coords, defs[:, i], ivals[:, i], bmat, ibrs[i])


# ---------------------------------------------------------------------------
# Eckart coordinates (translations and rotations), defs are the Cartesian components 1..3
# ---------------------------------------------------------------------------


@njit(cache=True)
def ric_eckart_trans_bmat(coords, masses, defs, ibrs, bmat, vals):
    msum = masses.sum()
    natom = masses.size
    fact = 1.0 / (msum * natom)
    for i in range(defs.size):
        k = defs[i] - 1
        for j in range(natom):
            bmat[3 * j + k, ibrs[i] - 1] = fact * masses[j]
    for i in range(defs.size):
        k = defs[i] - 1
        s = 0.0
        for j in range(natom):
            s += coords[k, j] * masses[j]
        vals[i] = fact * s


@njit(cache=True)
def ric_eckart_rot_bmat(coords, masses, defs, ibrs, bmat, vals):
    msum = masses.sum()
    natom = masses.size
    cent = np.zeros(3)
    for k in range(3):
        s = 0.0
        for j in range(natom):
            s += coords[k, j] * masses[j]
        cent[k] = s / msum
    fact = 1.0 / (msum * natom)
    e = np.zeros(3)
    for i in range(defs.size):
        e[:] = 0.0
        e[defs[i] - 1] = 1.0
        for j in range(natom):
            b = fact * masses[j] * _cross(e, coords[:, j] - cent)
            for k in range(3):
                bmat[3 * j + k, ibrs[i] - 1] = b[k]
    for i in range(defs.size):
        vals[i + 3] = HUGE  # not implemented (as in the Fortran code)
