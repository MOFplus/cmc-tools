# -*- coding: utf-8 -*-
from __future__ import absolute_import

from .molsys_mpi import mpiobject
from . import molsys_mpi
from .mol import mol

# from .topo import topo
from . import addon
from .util.version import get_stamp


# version stamp from git (development checkout) or from the installed cmc-tools
# metadata (stamped at build time by hatch-vcs); nothing is printed on import
# (see molsys/util/version.py)
_stamp = get_stamp()
__version__ = _stamp["version"]
__commit__ = _stamp["commit"]
__dirty__ = _stamp["dirty"]


__all__ = ["mol", "mpiobject", "molsys_mpi"]
