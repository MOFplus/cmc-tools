# File formats

This page describes the file formats of cmc-tools. Standard formats (xyz, CIF, ...) are listed
in [molsys](molsys.md#reading-and-writing).

| file | content | described in |
|---|---|---|
| `.mfpx` | structure: coordinates, connectivity, atom types, fragments, cell | below |
| `.ric`, `.par` | force field: internal coordinates and parameters | below and [Force field assignment](ff_assignment.md#the-ric-and-par-files) |
| `.mfp5` | MD stages with trajectories and restarts (HDF5) | [pylmps](pylmps.md#the-mfp5-file) |
| topoQEq parameter files | `atype sigma J chi` per line | [topoQEq](topoqeq.md) |

## mfpx

mfpx is an extended Tinker xyz format. A header of lines starting with `#` is followed by the
number of atoms and one line per atom. A file written by molsys looks like this
(`hkust1.mfpx` with the charges of its force field):

```
# type xyz
# version 2.1
# cellvect 26.4408 0.0 0.0 2e-15 26.4408 0.0 2e-15 2e-15 26.4408
# charge ff
# colnames atom_ids elements coordinates atomic_charges molecule_ids atom_types fragment_names fragment_ids connectivities
624
  1 c       8.511363   10.227518    8.511602     0.15000000   0 c3_c3                    ph                   0     2     6   240
  2 c       9.663229    9.663426    7.945909    -0.12000000   0 c3_c2h1                  ph                   0     1     3     7
...
```

### Header

Each header line is `# <keyword> <values>`:

| keyword | values |
|---|---|
| `type` | `xyz` (atomistic system), `bb` (building block), `topo` (net, see below) |
| `version` | version of the mfpx format (currently 2.1) |
| `cellvect` | cell vectors a, b, c as 9 numbers (Angstrom); the system is periodic if present |
| `cell` | alternative to `cellvect`: a b c alpha beta gamma (read only, molsys writes `cellvect`) |
| `colnames` | names of the columns of the atom lines (see below) |
| `charge` | method the charges were computed with |
| `bbcenter`, `bbconn`, `bbatypes` | building block information (type `bb`, see below) |
| `topo_spgr`, `topo_coord_seq`, `topo_transitivity`, `topo_emapping` | net information (type `topo`) |

Unknown keywords are an error.

### Atom lines

Without `colnames` the columns are

```
index  element  x  y  z  atom_type  fragment_name  fragment_number  bonded atoms ...
```

The atom index runs from 1, the bonded atoms at the end of the line refer to these indices.
Unassigned atom types are the element, unassigned fragments `-1`. `colnames` adds the
optional columns `atomic_charges` and `molecule_ids` after the coordinates; molsys always
writes `molecule_ids` and writes `atomic_charges` if the system has charges.

### Building blocks (type `bb`)

Building blocks for [weaver](weaver.md) carry the connectors in the header:

```
# type bb
# bbcenter coc
# bbconn 1*1 3*3 5*5
```

* `bbconn` lists the connectors as `atoms*connector` (1-based): the atoms before `*` bond to
  the next building block, the connector after `*` (an atom or a dummy) is used to orient the
  building block. Often both are the same atom (`1*1`). Connectors of different type are
  separated by `/`.
* `bbcenter` is the center of the building block: `com` (center of mass), `coc` (center of
  the connectors) or `special x y z`.

### Nets (type `topo`)

Nets (topologies) for weaver have one line per vertex with the vertex type in the atom type
column, and the connectivity contains the periodic image of the bonded vertex as
`vertex/image`:

```
# type topo
# cellvect 4.899 0.0 0.0 0.0 4.899 0.0 0.0 0.0 4.899
# colnames atom_ids elements coordinates atom_types connectivities
56
  1 n       1.632837    1.632837    1.632837   0       48/13    50/13    54/13
```

The image index is 9(a+1) + 3(b+1) + (c+1) for a shift by (a, b, c) cells with a, b, c in
{-1, 0, 1}; 13 is the same cell.

### Older mfpx files

The mfpx reader was rewritten in 2026. Files from older molsys versions with header keywords
the new reader does not know (e.g. `topo_RCSRname` or `topo_systrekey` in older nets) are read
with the legacy reader:

```python
m = molsys.mol.from_file("old_net.mfpx", ftype="legacy_mfpx")
m.write("new_net.mfpx")      # written in the current format
```

Header information the current format has no keyword for (such as `topo_RCSRname`) is not
written to the new file.

The legacy reader does not read files written by the current version (with `version` and
`colnames`).

## ric

The `.ric` file lists the internal coordinates of the force field in the sections `bnd`,
`ang`, `dih`, `oop`, `cha` and `vdw`, each starting with its name and the number of entries:

```
HASH: 3d2d9e34-0bff-4f21-94c1-f468a248bb39
bnd 792
1 3 1 2
2 3 1 6
...
ang 1536
1 7 2 1 6
```

Each line has a running index, the index of the parameter set (the `ric` entry of the
potential in the `.par` file) and the atom indices (1-based): two for bonds, three for angles,
four for dihedrals and out-of-plane terms (central atom first), one for charges and vdW terms.
The hash must match the hash of the `.par` file. The `.par` file (YAML) is described in
[Force field assignment](ff_assignment.md#the-ric-and-par-files).
