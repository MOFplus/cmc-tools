#!/usr/bin/env python
# -*- coding: utf-8 -*-

from . import (
    xyz,
    txyz,
    cif,
    plain,
    array,
    turbo,
    mol2,
    aginp,
    lammpstrj,
    freq,
    castep,
    pdb_,
    old_mfpx,
)
from .mfpx import MfpxIO

read = {
    "xyz": xyz.read,
    "txyz": txyz.read,
    "mfpx": MfpxIO.read,
    "legacy_mfpx": old_mfpx.read,
    "cif": cif.read,
    "plain": plain.read,
    "array": array.read,
    "turbo": turbo.read,
    "freq": freq.read,
    "mol2": mol2.read,
    "cell": castep.read,
    "aginp": aginp.read,
    "lammpstrj": lammpstrj.read,
}

write = {
    "xyz": xyz.write,
    "txyz": txyz.write,
    "mfpx": MfpxIO.write,
    "legacy_mfpx": old_mfpx.write,
    "cif": cif.write,
    "plain": plain.write,
    "turbo": turbo.write,
    "lammpstrj": lammpstrj.write,
    "pdb": pdb_.write,  # to avoid conflict w/ pdb = python debugger
}

# def read(mol, filename, fmt, **kwargs):
# reads[fmt](mol,filename, **kwargs)

# def write(mol, filename, fmt, **kwargs):
# writes[fmt](mol,filename, **kwargs)
