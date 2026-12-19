# Simulations with pylmps

pylmps is a Python wrapper around LAMMPS (our fork, see [Installation](install.md)). It sets up
LAMMPS from a molsys system with an assigned force field and runs single points, geometry and
cell optimizations and molecular dynamics. MD runs are organized in *stages* (e.g.
equilibration and production), which are stored with trajectory, thermodynamic data and a
restart in one HDF5 based `.mfp5` file.

pylmps uses the LAMMPS `real` units: energies in kcal/mol, distances in Angstrom, time in fs
(timestep) or ps (relaxation times), temperature in K and pressure in atm.

## Setup

A pylmps instance has a name, which is used for its files. `setup()` reads the system and the
force field, converts them to LAMMPS input and computes the initial energy:

```python
import pylmps

pl = pylmps.pylmps("hkust1")
pl.setup()          # reads hkust1.mfpx, hkust1.ric and hkust1.par
```

Instead of the files, a mol object with a loaded force field can be passed. This allows to
modify the system in Python before the simulation:

```python
import molsys
import pylmps

m = molsys.mol.from_file("hkust1.mfpx")
m.addon("ff")
m.ff.read("hkust1")

pl = pylmps.pylmps("hkust1")
pl.setup(mol=m)
```

`setup()` writes the LAMMPS input (`hkust1.in`, `hkust1.data`) and creates `hkust1.mfp5` for the
system data and later MD stages. It prints the energy terms and a version stamp of cmc-tools
and LAMMPS (stored in the `.mfp5` file as well, to know later which code produced a result).

Important options of `setup()`:

| option | default | meaning |
|---|---|---|
| `mol` | `None` | mol object with force field (otherwise `<name>.mfpx/.ric/.par` are read) |
| `kspace` | `True` | Ewald summation for the electrostatics; `False` for a cutoff based method |
| `kspace_style` | `"ewald"` | LAMMPS kspace style, e.g. `"pppm"` for large systems |
| `restart` | `None` | name of an MD stage to start from (see [Restarts](#restarts)) |
| `mfp5` | `None` | name of the `.mfp5` file (default `<name>.mfp5`) |
| `silent` | `False` | do not print the energy terms |

## Energies and forces

```python
e = pl.calc_energy()                  # total potential energy (kcal/mol)
e, f = pl.calc_energy_force()         # energy and forces (natoms x 3, kcal/mol/Ang)
pl.get_energy_contribs()              # dict with the energy terms (vdW, Coulomb, bond, ...)
```

Other properties of the current state: `get_xyz()`, `get_cell()`, `get_vel()`,
`get_stress_tensor()` (kcal/mol/Ang^3), `get_cell_volume()`, `get_charge()`. `set_xyz()` and
`set_cell()` change the structure.

## Optimization

Geometry optimization with the conjugate gradient method of LAMMPS:

```python
pl.MIN_cg(0.1)                        # until the rms force is below 0.1 kcal/mol/Ang
pl.write("hkust1_opt.mfpx")
```

Optimization of the atom positions and the cell, alternating a geometry optimization and a
steepest descent step on the cell vectors:

```python
pl.LATMIN_sd(0.5, 0.1)                # thresholds for the cell and the atom forces
pl.write("hkust1_latopt.mfpx")
```

`write()` writes the current structure in any format molsys supports (e.g. `.mfpx`, `.xyz`).

## Molecular dynamics

An MD stage is defined with `MD_init()` and run with `MD_run()`:

```python
pl = pylmps.pylmps("hkust1_md")
pl.setup(mol=m)

# equilibration: initial velocities at 300 K, Berendsen thermostat
pl.MD_init("equil", T=300, startup=True, ensemble="nvt", thermo="ber", timestep=1.0)
pl.MD_run(5000)

# production: Nose-Hoover thermostat, coordinates and velocities every 100 steps
pl.MD_init("prod", T=300, ensemble="nvt", thermo="hoover", traj=["xyz", "vel"], tnstep=100)
pl.MD_run(50000)

# constant pressure (1 atm), cell written as well
pl.MD_init("npt", T=300, p=1.0, ensemble="npt", thermo="hoover", traj=["xyz", "cell"])
pl.MD_run(50000)
```

Each stage continues from the end of the previous one. Stage names must be unique within a
`.mfp5` file.

Ensembles and thermostats:

| `ensemble` | `thermo` | |
|---|---|---|
| `"nve"` | - | constant energy |
| `"nvt"` | `"ber"`, `"csvr"`, `"hoover"` | Berendsen, stochastic velocity rescaling (CSVR), Nose-Hoover chains |
| `"npt"` | `"hoover"`, `"ber"`, `"csvr"` | Nose-Hoover barostat; `ber`/`csvr` use a Berendsen barostat (not for triclinic cells) |

For `npt` the cell is scaled isotropically, anisotropically or fully (triclinic) depending on
the cell of the system (cubic, orthorhombic or triclinic).

Important options of `MD_init()`:

| option | default | meaning |
|---|---|---|
| `T`, `Tinit` | 300, `T` | temperature; with `Tinit` a linear ramp from `Tinit` to `T` |
| `p`, `pinit` | 1.0, `p` | pressure (atm), ramp as for `T` |
| `Trelax`, `prelax` | 0.1, 1.0 | relaxation times of thermostat and barostat (ps) |
| `startup` | `False` | draw initial velocities for `T` (Maxwell-Boltzmann), seed `startup_seed` |
| `timestep` | 1.0 | timestep (fs) |
| `traj` | `[]` | data written to the trajectory: `"xyz"`, `"vel"`, `"forces"`, `"cell"`, `"img"`, `"charges"` |
| `tnstep` | 100 | trajectory every `tnstep` steps |
| `thermostep` | 100 | thermodynamic data (printed and stored) every `thermostep` steps |
| `rnstep` | 100 | restart data every `rnstep` steps |
| `maxstep` | 0 | total length of the stage (see below) |

`MD_run(nsteps)` runs `nsteps` steps and closes the stage. With `maxstep` the length of the
stage is fixed in advance: `MD_run()` without argument runs until `maxstep`, and
`MD_run(nsteps, finish=False)` runs only a part and keeps the stage open (`MD_finish()` closes
it early).

## The mfp5 file

`<name>.mfp5` is an HDF5 file with the system (elements, atom types, connectivity, force field)
in the group `system` and one group per stage:

```
hkust1_md.mfp5
  system/              elements, atom types, fragments, connectivity, ff
  equil/
  prod/
    init/              xyz, vel, cell, img at the start of the stage
    restart/           xyz, vel, cell, img at the last restart step
    thermo             thermodynamic data (columns in the attribute "labels")
    traj/xyz           trajectory (nframes x natoms x 3)
    traj/vel
```

The settings of a stage are stored as attributes of its group, and the version stamp as
attribute `stamp` of the file and of each stage. The data can be read with h5py:

```python
import h5py

with h5py.File("hkust1_md.mfp5", "r") as f:
    xyz = f["prod/traj/xyz"][...]                   # (nframes, natoms, 3)
    labels = f["prod/thermo"].attrs["labels"].split()
    thermo = f["prod/thermo"][...]                   # (nrows, ncolumns)
    temp = thermo[:, labels.index("temp")]
```

The script `mfp5_view` lists the stages of a file (`mfp5_view file.mfp5 -l`), extracts the
structure at the restart of a stage (`-s prod -m last.mfpx`, writes `.mfpx`, `.ric` and `.par`)
and copies a stage into a new file (`-s prod -c new.mfp5`, with `-t` also the trajectory).
`.mfp5` trajectories can be viewed with [oviewer](oviewer.md) or in VMD with our plugin (see
[Installation](install.md#vmd-plugins)).

## Restarts

To continue from the end of a stage in a new run, give the stage to `setup()`. Structure,
velocities and force field are read from the `.mfp5` file, and the new stages are added to it:

```python
import pylmps

pl = pylmps.pylmps("hkust1_md")
pl.setup(restart="prod")             # from hkust1_md.mfp5, stage prod
pl.MD_init("prod2", T=300, ensemble="nvt", thermo="hoover", traj=["xyz"], tnstep=100)
pl.MD_run(50000)
```

A stage with `maxstep` that was not completed (e.g. a job that hit its time limit) is
continued from its last restart with `MD_resume()`:

```python
import pylmps

pl = pylmps.pylmps("hkust1_md")
pl.setup(restart="long")
pl.MD_resume("long")
pl.MD_run()                          # until maxstep of the stage
```

Use an `rnstep` that matches how much simulation time you can afford to lose.

## Parallel runs

pylmps runs in parallel with MPI, without changes to the script:

```bash
mpirun -np 4 python md.py
```

LAMMPS distributes the atoms over the MPI ranks. The mol object and the `.mfp5` file are
handled on the first rank only.

## Further features

The API reference of `pylmps.pylmps` documents more features, among others restraints
(`add_restraint`), external potentials (`add_external_potential`), electric fields
(`set_efield`), groups (`define_group`), numerical forces and stresses for checks
(`calc_numforce`, `calc_numstress`) and further cell optimizers (`LATMIN_boxrel`).
