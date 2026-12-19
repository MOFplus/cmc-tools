# -*- coding: utf-8 -*-

import numpy as np

"""
converts lattice vectors to abc/alpha/beta/gamma
and vice versa
note: angles are always in degrees!!!!

we use the usual convention
vector a is along the x axis
vector b is in the xy plane
vector c forms a right handed system with a/b
"""


def abc_from_vectors(vec):
    av = vec[0]
    bv = vec[1]
    cv = vec[2]
    a = np.sqrt(np.sum(av * av))
    b = np.sqrt(np.sum(bv * bv))
    c = np.sqrt(np.sum(cv * cv))
    cosa = np.sum(bv * cv) / (b * c)
    cosb = np.sum(av * cv) / (a * c)
    cosc = np.sum(av * bv) / (a * b)
    alpha = np.arccos(cosa) * 180.0 / np.pi
    beta = np.arccos(cosb) * 180.0 / np.pi
    gamma = np.arccos(cosc) * 180.0 / np.pi
    return [a, b, c, alpha, beta, gamma]


def vectors_from_abc(abc, molden=False) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    a, b, c, alpha, beta, gamma = abc
    alpha *= np.pi / 180.0
    beta *= np.pi / 180.0
    gamma *= np.pi / 180.0
    cosa = np.cos(alpha)
    cosb = np.cos(beta)
    sinb = np.sin(beta)
    cosc = np.cos(gamma)
    sinc = np.sin(gamma)
    bterm = (cosa - cosb * cosc) / sinc
    cterm = np.sqrt(1.0 - (cosb * cosb) - (bterm * bterm))
    vectors = []
    if molden:
        vectors.append([sinc, cosc, 0])
        vectors.append([0, 1, 0])
        vectors.append([cosb, bterm, cterm])
    else:
        vectors.append([1, 0, 0])
        vectors.append([cosc, sinc, 0])
        vectors.append([cosb, bterm, cterm])
    vectors = np.array(vectors, dtype="float64")
    vectors[0] *= a
    vectors[1] *= b
    vectors[2] *= c
    vectors = np.round(vectors, decimals=15)
    return vectors


def get_cart_deformed_cell(cell, axis=0, size=1):
    """
    Return the cell (with atoms) deformed along one
    of the cartesian directions
    (0,1,2 = x,y,z ; sheers: 3,4,5 = yz, xz, xy) by
    size percent.
    """
    uc = cell
    l = size / 100.0
    L = np.diag(np.ones(3))
    if axis < 3:
        L[axis, axis] += l
    else:
        if axis == 3:
            L[1, 2] += l
        elif axis == 4:
            L[0, 2] += l
        else:
            L[0, 1] += l
    uc = np.dot(uc, L)
    v = np.linalg.det(uc)
    print("volume:", v)
    return uc


def monoclinic_strain(cell, size=1):
    uc = cell
    l = size / 100.0
    L = np.zeros((3, 3))
    L[0, 1] = 0.5 * l
    L[1, 0] = 0.5 * l
    L[2, 2] = l**2 / (4 - l**2)
    print(L)
    uc = np.dot(uc, L)
    return uc
