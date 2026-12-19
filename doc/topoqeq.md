# Topological charge equilibration (topoQEq)

topoQEq computes atomic partial charges with a charge equilibration (QEq) model in which the
Coulomb interaction between two atoms does not depend on their Cartesian distance but on their
*topological* distance: the length of the shortest path between them through the bond graph,
with bond lengths from covalent radii. The charges therefore depend only on the connectivity
and the atom types of a system, not on its geometry. This makes them suitable as fixed charges
for a force field, and they can be computed quickly for large periodic systems like MOFs.
The model and its parametrization are described in

B. Farhadi Jahromi, S. S. Sharadaprasad, R. Schmid, Predicting Atomic Charges in MOFs by
Topological Charge Equilibration, *Adv. Funct. Mater.* **2026**, 36, e23872,
[doi:10.1002/adfm.202523872](https://doi.org/10.1002/adfm.202523872).

Each atom type has three parameters: the width $\sigma$ of its Slater (or Gaussian) charge
distribution, a correction to its hardness $J$ and its electronegativity $\chi$. The fitted
parameter sets of the paper are published with its supporting data, and parameter sets are also
stored on the force field server.

In cmc-tools topoQEq is a charge model of the molsys `charge` addon. This page shows how to
use it as a charge generator.

## Requirements

* the pixi environment of cmc-tools (topoQEq uses graph-tool, which is part of it)
* a structure in `.mfpx` format with connectivity and MOF-FF atom types. From an `.xyz` file:

  ```bash
  x2x2 molecule.xyz molecule.mfpx
  fragmentize molecule.mfpx
  ```

* topoQEq parameters for all atom types of the system (see below)

## Getting the parameters

The parameters are given per atom type and come either from a parameter file or from the
`.par` file of a force field.

### Published parameter sets

The parameters of the paper are in its [supporting data](https://github.com/cmc-rub/supporting_data/tree/master/116-FarhadiJahromi_AFM_2026) (folder `data`),
one file per atom type resolution (see [rule](#atom-types-and-missing-parameters) below):

| file | rule | atom types |
|---|---|---|
| `etypes.par` | 0 | elements |
| `ctypes.par` | 1 | elements with coordination number |
| `atypes.par` | 2 | MOF-FF atom types (most accurate) |

The files are in the [parameter file format](#parameter-file-format) and are used with the
matching `rule`:

```python
q = m.charge.get_from_topoqeq(rule=2, from_ff=False, qeq_parfile="atypes.par")
```

They cover the atom types of the training set (the curated QMOF database). The coarser sets
cover more systems, at lower accuracy: if `atypes.par` lacks an atom type of your system, use
`ctypes.par` with `rule=1` or `etypes.par` with `rule=0`.

### With the force field assignment

`assign_FF` adds the topoQEq parameters to the `.par` file with the option `--topoqeq`:

```bash
assign_FF molecule.mfpx --topoqeq
```

The parameters are written to the `topoqeq` section of `molecule.par`, together with the name
of the fit they come from:

```yaml
topoqeq:
    fit: split2to1
    par:
        c3_c1o2:
          -   0.138145
          -   52.648041
          -   460.481678
        ...
```

### Directly from the server

To get only the parameters (without a force field), ask the server for the atom types of
your system and write them to a parameter file:

```python
import molsys
from molsys.util import napi

m = molsys.mol.from_file("molecule.mfpx")
api = napi.connect()                    # credentials from ~/.mofplus.ini, otherwise guest
fits = api.get_topoqeq_fits()           # available parameter sets (by name)
par = api.get_topoqeq_par(fits["split2to1"]["id"], sorted(set(m.atypes)))

with open("topoqeq_params.txt", "w") as f:
    for atype, p in par.items():
        f.write("%-20s %12.6f %12.6f %12.6f\n" % (atype, *p))
```

`get_topoqeq_fits()` lists the parameter sets on the server with a comment for each.
`split2to1` is the one used by `assign_FF`.

### Parameter file format

A text file with one line per atom type: the atom type followed by $\sigma$, $J$ and $\chi$.
Empty lines and lines starting with `#` are ignored.

```
# atype          sigma            J          chi
c3_c1o2       0.138145    52.648041   460.481678
c3_c2h1       0.263330     0.011672   777.638863
h1_c1         0.165993  1118.112593   600.000000
```

## Computing charges

With the parameters in the `.par` file (read by the `ff` addon):

```python
import molsys

m = molsys.mol.from_file("molecule.mfpx")
m.addon("ff")
m.ff.read("molecule")          # molecule.ric and molecule.par with a topoqeq section
m.addon("charge")
q = m.charge.get_from_topoqeq()
```

With a parameter file (no force field needed):

```python
m = molsys.mol.from_file("molecule.mfpx")
m.addon("charge")
q = m.charge.get_from_topoqeq(from_ff=False, qeq_parfile="topoqeq_params.txt")
```

or in one step with the default settings:

```python
m = molsys.mol.from_file("molecule.mfpx")
m.set_topoqeq_charges(par_file="topoqeq_params.txt")   # without par_file: from the ff addon
```

The charges are returned as a numpy array (in units of the elementary charge, in the order of
the atoms) and stored in the mol object (`m.get_charges()`). They sum up to the total charge
`q_tot` (default 0). Writing the system to `.mfpx` keeps them:

```python
m.write("molecule_q.mfpx")
```

### Options

`get_from_topoqeq()` uses the standard settings for MOF-FF. They can be changed with these
arguments:

| argument | default | meaning |
|---|---|---|
| `from_ff` | `True` | take the parameters from the `topoqeq` section of the loaded `ff` addon |
| `qeq_parfile` | `None` | parameter file (use with `from_ff=False`) |
| `q_tot` | `0` | total charge of the system |
| `rule` | `2` | atom type resolution used to look up the parameters (see below) |
| `sparse` | `True` | sparse matrices and solver; use `False` for small molecules |
| `dtype` | `"slater_dsf"` | charge distribution and damping: `slater`, `slater_wolf`, `slater_dsf`, `slater_hybrid` (the dense version also supports `gauss`, `gauss_wolf`, `gauss_dsf`, `point`) |
| `cutoff` | `24.0` | maximum topological distance (in Angstrom along the bonds) for which interactions are computed |
| `solver`, `solvertols` | `"cg"`, `[1e-6, 0.0]` | solver of the linear equations (`cg`, `bicg`, `bicgstab`, `gmres` from scipy, or `spsolve`/`gesv` for an exact solution) and its [relative, absolute] tolerances |
| `remove_annotations` | `True` | strip annotations (`%...`) from the atom types before the parameter lookup |
| `ignore_missing` | `False` | use initial values for atom types without parameters instead of stopping (for fitting) |

The model and the full set of options are documented in the API reference of
`molsys.addon.charge` and `molsys.util.chargemodels`.

### Atom types and missing parameters

The parameters are looked up by atom type. `rule` selects how detailed the atom types are:

| rule | atom type | example |
|---|---|---|
| 0 | element | `c` |
| 1 | element and coordination number | `c3` |
| 2 | MOF-FF atom type (with the bonded neighbors) | `c3_c2h1` |
| 3 | MOF-FF atom type extended by the second neighbors | `c3_c2h1_c3_c3` |

The parameter file must match the rule (e.g. `etypes.par` with `rule=0`). The parameter sets
on the server are given for MOF-FF atom types (rule 2). If an atom type of the system has no
parameters, `get_from_topoqeq()` stops with an error that lists the missing
types:

```
ValueError: Missing QEq parameters for: c3_c2n1, n2_c2
```

Charges computed with initial values for the missing types (`ignore_missing=True`) are
meaningless; this option is only meant as a starting point for fitting new parameters.

## Example

Charges of HKUST-1 (`examples/molsys/system_manipulation/add_guest_molecules/hkust1.mfpx`)
with the parameter set `split2to1` from the server (rule 2) and with the published sets for
rules 1 and 0 (`atypes.par` has no parameters for the paddlewheel copper `cu5_cu1o4`):

| atom type | `split2to1`, rule 2 | `ctypes.par`, rule 1 | `etypes.par`, rule 0 |
|---|---|---|---|
| `cu5_cu1o4` | 0.828 | 0.708 | 0.626 |
| `o2_c1cu1` | -0.500 | -0.502 | -0.517 |
| `c3_c1o2` | 0.591 | 0.608 | 0.665 |
| `c3_c3` | -0.034 | -0.081 | -0.050 |
| `c3_c2h1` | -0.091 | -0.045 | -0.062 |
| `h1_c1` | 0.120 | 0.168 | 0.169 |

## topoQEq in pylmps

Force fields that were fitted with topoQEq charges set this in their `.par` file
(`chargegen: topoqeq` in the settings). pylmps then computes the charges with topoQEq
automatically during `setup()`, nothing has to be done by hand. If the structure already
carries charges (e.g. read from an `.mfpx` file with charges), these are used instead. This
part is currently being reworked.

## Citing

If you use topoQEq charges in published work, please cite

B. Farhadi Jahromi, S. S. Sharadaprasad, R. Schmid, Predicting Atomic Charges in MOFs by
Topological Charge Equilibration, *Adv. Funct. Mater.* **2026**, 36, e23872,
[doi:10.1002/adfm.202523872](https://doi.org/10.1002/adfm.202523872).
