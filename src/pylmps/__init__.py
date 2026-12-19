# -*- coding: utf-8 -*-
from __future__ import absolute_import

from .pylmps import pylmps
from .expot_base import expot_base, expot_test, expot_central_force
from molsys.util.version import get_stamp, git_info

# lammps is optional on import (nothing is printed); pylmps() raises an error without it
try:
    import lammps

    if getattr(lammps, "__file__", None) is None:
        # a directory named lammps (e.g. the source tree) found as namespace package
        lammps = None
except ImportError:
    lammps = None


# version stamp of cmc-tools (see molsys/util/version.py); nothing is printed on import
_stamp = get_stamp()
__version__ = _stamp["version"]
__commit__ = _stamp["commit"]
__dirty__ = _stamp["dirty"]
# lammps: commit of the git checkout the lammps python module comes from, else its version
if lammps is None:
    __lammps_commit__ = "dummy_commit"
else:
    _info = git_info(lammps.__file__)
    if _info is not None:
        __lammps_commit__ = _info[1]
    else:
        __lammps_commit__ = str(getattr(lammps, "__version__", None) or "unknown")

__all__ = ["pylmps", "expot_base", "expot_test", "expot_central_force"]
