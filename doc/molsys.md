# Working with molsys

molsys is the structure library of cmc-tools. Its central object is `molsys.mol`: a molecular
or periodic system with elements, coordinates (Angstrom), connectivity, atom types, fragments
and the unit cell. Further functionality (force field, charges, symmetry, ...) is attached to a
mol object as *addons*. pylmps and weaver work on mol objects.

## Reading and writing

```python
import molsys

m = molsys.mol.from_file("hkust1.mfpx")   # format from the extension
m.write("hkust1.xyz")
m.write("hkust1.cif")
```

The format is taken from the file extension; `ftype` overrides it, e.g.
`molsys.mol.from_file("structure.txt", ftype="xyz")`. Without an extension mfpx is assumed.

| format | `ftype` | read | write | notes |
|---|---|---|---|---|
| mfpx | `mfpx` | yes | yes | our format with connectivity, atom types, fragments, cell (see [File formats](file_formats.md)) |
| old mfpx | `legacy_mfpx` | yes | yes | reader for older mfpx files (see [File formats](file_formats.md#older-mfpx-files)) |
| xyz | `xyz` | yes | yes | periodic systems are written as extended xyz (cell in `Lattice="..."`) and the cell is read back |
| Tinker xyz | `txyz` | yes | yes | with connectivity and atom types, cell in the first line |
| CIF | `cif` | yes | yes | symmetry is expanded to P1 on reading and the connectivity is detected; written in P1 |
| PDB | `pdb` | no | yes | |
| LAMMPS trajectory | `lammpstrj` | yes | yes | |

Further parsers (Turbomole, mol2, CASTEP, ...) are listed in `molsys.fileIO.formats`.

Files without connectivity (xyz) need a connectivity detection based on covalent radii. Check
the result, e.g. by viewing the structure with bonds:

```python
m = molsys.mol.from_file("molecule.xyz")
m.detect_conn()                    # thresh=0.1 (Angstrom, added to the sum of covalent radii)
m.write("molecule.mfpx")
```

The script `x2x2 in.xyz out.mfpx [thresh]` does the same on the command line (the connectivity
is detected only for xyz input).

## Accessing the system

```python
m.get_natoms()
m.get_elems()          # ['c', 'c', ..., 'cu']  (lower case)
m.get_xyz()            # numpy array (natoms, 3), Angstrom
m.get_conn()           # list of bonded atom indices per atom (indices start at 0)
m.get_atypes()         # MOF-FF atom types, e.g. 'c3_c2h1'
m.get_fragtypes()      # fragment name per atom, e.g. 'ph'
m.get_fragnumbers()    # fragment number per atom
m.get_bcond()          # 0 non-periodic, 1 cubic, 2 orthorhombic, 3 triclinic
m.get_cell()           # cell vectors as rows (3, 3)
m.get_cellparams()     # [a, b, c, alpha, beta, gamma]
```

`set_xyz()` and `set_cell()` change coordinates and cell. `set_cell(cell)` changes only the
cell; `set_cell(cell, cell_only=False)` scales the coordinates with it.

A supercell, with the connectivity across the cell boundaries, is generated with

```python
m.make_supercell([2, 1, 1])
m.write("hkust1_211.mfpx")
```

## Atom types and fragments

The MOF-FF atom type is the element, the number of bonded atoms and the elements of the
neighbors: `c3_c2h1` is a carbon with three neighbors, two carbons and one hydrogen. Fragments
are small chemical units (e.g. `ph` for phenyl, `co2` for carboxylate) that are used to assign
force field parameters. Both are needed for [force field assignment](ff_assignment.md) and are
written to the mfpx file:

```bash
atype molecule.mfpx          # atom types only
fragmentize molecule.mfpx    # atom types and fragments (fragment definitions from the server)
```

In Python:

```python
from molsys.util import atomtyper, fragmentizer

m = molsys.mol.from_file("molecule.mfpx")
at = atomtyper(m)
at()                         # sets m.atypes
frag = fragmentizer()
frag(m)                      # sets fragment types and numbers
m.write("molecule.mfpx")
```

## Addons

An addon is attached with `m.addon(name)` and is then available as `m.<name>`:

| addon | purpose | documentation |
|---|---|---|
| `ff` | force field: assignment, reading/writing ric and par files | [Force field assignment](ff_assignment.md) |
| `charge` | atomic charges, e.g. from topoQEq | [topoQEq](topoqeq.md) |
| `spg` | space group detection (spglib), e.g. `m.spg.get_spacegroup()` -> `('Fm-3m', 225)` | API |
| `molecules` | molecules in the system (connected components), e.g. for guest molecules | API |
| `graph` | molecular graph (graph-tool), used by the fragmentizer and weaver | API |
| `bb` | building block information for weaver | [weaver](weaver.md) |

The methods of all addons are listed in the API reference (`molsys.addon`).

## Scripts

All scripts are in the `PATH` of the pixi environment:

| script | purpose |
|---|---|
| `x2x2` | convert between formats (detects the connectivity for xyz input) |
| `atype` | atom types in an mfpx file |
| `fragmentize` | atom types and fragments in an mfpx file |
| `assign_FF` | assign force field parameters from the server ([Force field assignment](ff_assignment.md)) |
| `par_txt2yaml` | convert old text par files to YAML |
| `mfp5_view` | list stages of an mfp5 file, extract structures ([pylmps](pylmps.md#the-mfp5-file)) |
| `oviewer` | interactive viewer for mfpx and mfp5 files, image and movie rendering ([oviewer](oviewer.md)) |
| `make_bb` | building block from a molecule with marker atoms ([weaver](weaver.md)) |
