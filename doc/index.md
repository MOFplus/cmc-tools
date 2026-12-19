# cmc-tools

cmc-tools is a collection of Python tools for force field simulations of metal-organic
frameworks (MOFs) and other materials with MOF-FF and related force fields, developed by the
Computational Materials Chemistry (CMC) group at Ruhr University Bochum.

* **molsys**: molecular and periodic systems, file I/O, atom typing, fragments, force field
  assignment and charge models (e.g. topoQEq)
* **pylmps**: Python wrapper around LAMMPS for single points, optimizations and MD
* **weaver**: construction of framework structures from building blocks and a topology

The source code is on [GitHub](https://github.com/MOFplus/cmc-tools).

```{toctree}
:maxdepth: 2
:caption: User guide

install
molsys
ff_assignment
topoqeq
pylmps
weaver
oviewer
file_formats
```

```{toctree}
:maxdepth: 1
:caption: Reference

api
```

