# Force field assignment

MOF-FF and related force fields are parametrized for building blocks: each parameter set is
fitted to first-principles reference data of a small, non-periodic reference system (for
example benzene, or a copper paddlewheel with formates). To simulate a MOF, the parameters
of all building blocks it contains have to be combined correctly. In cmc-tools this is done
automatically by the force field assignment, with the parameters from the force field
database server `ffdb.aci.rub.de`.

## How it works

The assignment needs the connectivity of the system and three labels per atom:

* the **atom type** describes the local bonding: element, coordination number and the elements
  of the bonded atoms. The aromatic carbon in benzene is `c3_c2h1`, its hydrogen `h1_c1`.
* the **fragment type** assigns each atom to a chemical fragment from a catalogue on the
  server, e.g. `ph` (phenyl) or `co2` (carboxylate).
* the **fragment number** tells which fragment an atom belongs to: in biphenyl all atoms have
  the fragment type `ph`, the atoms of the two rings differ in their fragment number.

From the connectivity all internal coordinates are generated (bonds, angles, dihedrals,
out-of-plane bends, plus charges and van der Waals terms per atom). Then the reference
systems of the chosen force field are searched in the fragment graph of the system. Their
parameters are distributed to the internal coordinates, starting with the largest reference
system: parameters fitted to a larger system are considered more accurate, smaller systems
fill in what is still missing. For biphenyl, parameters of a biphenyl reference system take
precedence over those of benzene, if both exist.

Internal coordinates that no reference system covers stay unassigned. They can be dropped, or
filled with initial guesses (MOF-FF potential forms with starting values from the structure)
that are marked as variables for a new parametrization. Such initial guesses are not fitted
parameters: a system with fixed up terms needs a fit before it gives meaningful results.

## Server access

Without any configuration, cmc-tools connects to `https://ffdb.aci.rub.de` as guest. Guests
can read the public force fields (e.g. `MOF-FF`), which is all that is needed to assign
parameters.

Members of the CMC group log in with their e-mail address and an API token. The credentials
are read from `~/.mofplus.ini` (make it readable only for you with `chmod 600`):

```ini
[default]
server = ffdb

[ffdb]
url = https://ffdb.aci.rub.de
user = your.name@rub.de
token = ffdb_xxxxxxxx
```

Alternatively the environment variables `MFPUSER` and `MFPPW` are used. Logins only work from
the CMC group network.

## Prepare the structure

The assignment starts from an `.mfpx` file with connectivity, atom types and fragments. From
an `.xyz` file:

```bash
x2x2 molecule.xyz molecule.mfpx     # detects the connectivity
fragmentize molecule.mfpx           # atom types and fragments (written into the file)
```

`x2x2` takes an optional third argument, a tolerance for the bond detection, if bonds are
missing or too many. `atype molecule.mfpx` assigns only the atom types, and
`fragmentize molecule.mfpx keep_atypes` keeps atom types that were set before. The fragment
catalogue comes from the server.

Check the atom types and fragments (columns of the `.mfpx` file, or visually with the
[VMD plugins](install.md#vmd-plugins)) before assigning: wrong connectivity is the most common
reason for missing parameters.

## Assign with `assign_FF`

```bash
assign_FF molecule.mfpx
```

The script is interactive:

1. it lists the force fields on the server and asks which one to use (default `MOF-FF`),
2. it lists the reference systems of this force field that contain fragments of the system
   and the available fits for each, and asks which to use (default: all, first fit),
3. it assigns the parameters and lists the terms that are still unassigned, with the options
   *Fixup_RICs* (initial guesses marked for fitting, under a new reference system name),
   *Drop_RICs* (delete these terms) and *Change* (change potentials or make them fittable),
4. it writes `molecule.ric` and `molecule.par`.

Options:

| option | meaning |
|---|---|
| `--FF NAME` | use this force field (can be given several times), no question |
| `--ref NAME` | use this reference system (can be given several times), no question |
| `--topoqeq` | add topoQEq charge parameters to the `.par` file, see [topoQEq](topoqeq.md) |
| `--ring` | detect small rings (3, 4 and 5 membered) |
| `--cache DIR` | save the reference systems and their parameters in `DIR` |
| `--offline DIR` | assign from the files saved with `--cache`, without the server |
| `--skip` | with `--offline`: no assignment, only set up the terms (e.g. for a new fit) |
| `--server`, `--ca` | another server (alias from `~/.mofplus.ini` or URL), CA file to verify it |
| `--debug` | print the parameters of all reference systems |

`--cache` and `--offline` are useful on machines without access to the server (e.g. compute
nodes): assign once with `--cache`, copy the directory, then repeat with `--offline`.

## Assign in Python

The same assignment without questions, for scripts and workflows:

```python
import molsys
from molsys.util.assign import assign_FF

m = molsys.mol.from_file("molecule.mfpx")
a = assign_FF(m, ff=["MOF-FF"], fixup="MOF-FF", topoqeq=True, write="molecule")
```

`fixup` decides what happens with unassigned terms: `None` (keep them and print a warning),
`"MOF-FF"` (initial guesses following MOF-FF rules, marked for fitting) or `"drop"` (delete
them). `refs` and `fits` select
reference systems and fits, `cache` saves them for offline use. The individual steps
(finding, selecting and detecting reference systems, assigning, fixing up) are methods of
`molsys.util.assign.assigner`, see its documentation in the API reference.

## The ric and par files

The result is stored in two files that belong together and share a hash (a random id written
into both):

* `molecule.ric` lists the internal coordinates by section (`bnd`, `ang`, `dih`, `oop`, `cha`,
  `vdw`). Each line has the index of the term, the index of its parameter set and the atom
  indices.
* `molecule.par` (YAML) contains the global settings (cutoffs, mixing rules, charge type, ...)
  and the parameter sets per section. Each set is named by potential, atom types with fragments
  and reference system:

```yaml
bnd :
    mm3->(c3_c1o2@co2,c3_c3@ph)|CuPW :
        ric : 2
        pot : mm3
        par :
            kb : ...
            r0 : ...
```

Read and write them with the `ff` addon:

```python
m = molsys.mol.from_file("molecule.mfpx")
m.addon("ff")
m.ff.read("molecule")        # molecule.ric + molecule.par
m.ff.write("molecule_copy")
```

`read` checks that the hashes of the two files match.

Older `.par` and `.fpar` files (text format with `HASH:` in the first line) are converted to
the YAML format with:

```bash
par_txt2yaml molecule.par molecule_new.par
```

and read together with the unchanged `.ric` file:
`m.ff.read(par_fname="molecule_new.par", ric_fname="molecule.ric")`.

With the `.mfpx`, `.ric` and `.par` files the system is ready for simulations with pylmps
(see the quick start in the [README](https://github.com/MOFplus/cmc-tools#quick-start)).
