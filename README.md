# cmc-tools

cmc-tools is a collection of Python tools for force field simulations of metal-organic
frameworks (MOFs) and other materials with MOF-FF and related force fields. It is developed
by the Computational Materials Chemistry (CMC) group at Ruhr University Bochum.

The packages:

* **molsys**: handling of molecular and periodic systems (the `mol` object with its addons),
  file I/O, atom typing, fragments, and the assignment of force field parameters.
* **pylmps**: a Python wrapper around LAMMPS for single points, optimizations and MD with
  stages, trajectories and restarts stored in HDF5 based `.mfp5` files.
* **weaver**: construction of framework structures from building blocks and a topology
  (reverse topological approach).

pylmps needs our fork of LAMMPS ([MOFplus/lammps](https://github.com/MOFplus/lammps), branch
`new_Sept2025`). It contains the MOF-FF potentials and the HDF5 trajectory output that pylmps
uses. molsys and weaver also work without LAMMPS.

Force field parameters are assigned from the force field database server `ffdb.aci.rub.de`.
The public force fields can be read without an account.

Documentation: <https://cmc-tools.readthedocs.io>

## Installation

You need Linux (tested on Ubuntu 24.04 based systems), git, a C/C++ compiler, CMake, make,
an MPI library and [pixi](https://pixi.sh). On Ubuntu/Debian:

```bash
sudo apt install git build-essential cmake libopenmpi-dev openmpi-bin
curl -fsSL https://pixi.sh/install.sh | sh
```

Get the code and set up the Python environment (Python, numpy, h5py, HDF5, graph-tool, ... from
conda-forge, with cmc-tools installed in editable mode):

```bash
mkdir -p ~/sandbox && cd ~/sandbox
git clone https://github.com/MOFplus/cmc-tools
git clone -b new_Sept2025 https://github.com/MOFplus/lammps
cd cmc-tools
pixi install
pixi shell
```

Build LAMMPS inside this environment (`pixi shell` must be active, the build uses its HDF5):

```bash
cd ~/sandbox/lammps
mkdir build && cd build
cmake -C ../cmc_lammps.cmake ../cmake
make -j 8
ln -s ../../build/liblammps.so ../python/lammps/liblammps.so
```

Add to your `~/.bashrc`:

```bash
export CMC_INSTALL_DIR=~/sandbox
export PYTHONPATH=$CMC_INSTALL_DIR/lammps/python:$PYTHONPATH
export REAXFF_FILES=$CMC_INSTALL_DIR/lammps/potentials
export PATH=$CMC_INSTALL_DIR/cmc-tools/scripts/molsys:$PATH
export PATH=$CMC_INSTALL_DIR/cmc-tools/scripts/pylmps:$PATH
export PATH=$CMC_INSTALL_DIR/cmc-tools/scripts/weaver:$PATH
```

Check the installation (in a new shell, after `pixi shell --manifest-path ~/sandbox/cmc-tools`):

```bash
python -c 'import pylmps; pl = pylmps.pylmps("test"); pl.test_hdf5()'
```

This prints the LAMMPS version (`... CMC new_Sept2025 ...`) and should end with
`SUCCESS: h5py and lammps are using the same libhdf5 version!`.

Details, other setups (HPC clusters, several LAMMPS builds) and the VMD plugins are described
in [doc/install.md](doc/install.md).

## Quick start

All commands and scripts below run in the pixi environment (`pixi shell`).

### Assign a force field

Starting from an `.xyz` file, convert it to `.mfpx` (our structure format with coordinates,
connectivity, atom types and fragments; the connectivity is detected here), assign atom types
and fragments, and then the parameters from the server:

```bash
x2x2 molecule.xyz molecule.mfpx
fragmentize molecule.mfpx
assign_FF molecule.mfpx
```

`assign_FF` is interactive: it lists the available force fields and reference systems and
writes `molecule.ric` (internal coordinates) and `molecule.par` (parameters). Without an
account it connects as guest and uses the public force fields.

### molsys

```python
import molsys

m = molsys.mol.from_file("molecule.mfpx")
m.addon("ff")
m.ff.read("molecule")  # reads molecule.ric and molecule.par

print(m.get_natoms(), m.get_elems()[:5])
print(m.xyz[:5])        # coordinates (numpy array, Angstrom)
print(m.conn[:5])       # connectivity (list of bonded atom indices per atom)
```

### pylmps

A ready-to-run system with parameters is in
`examples/molsys/system_manipulation/add_guest_molecules` (`hkust1.mfpx/.ric/.par`).

Single point and geometry optimization:

```python
import molsys
import pylmps

m = molsys.mol.from_file("hkust1.mfpx")
m.addon("ff")
m.ff.read("hkust1")

pl = pylmps.pylmps("hkust1")
pl.setup(mol=m)          # kspace=True (Ewald) is the default
e, f = pl.calc_energy_force()
print(e)
pl.MIN_cg(thresh=0.1)    # optimize until the rms force is below 0.1 kcal/mol/Ang
pl.write("hkust1_opt.mfpx")
```

Molecular dynamics in stages:

```python
pl = pylmps.pylmps("hkust1_md")
pl.setup(mol=m)
# heat up and equilibrate with a Berendsen thermostat, then a Nose-Hoover production run
pl.MD_init("equil", T=300, startup=True, ensemble="nvt", thermo="ber", timestep=1.0)
pl.MD_run(5000)
pl.MD_init("prod", T=300, ensemble="nvt", thermo="hoover", timestep=1.0,
           traj=["xyz", "vel"], tnstep=100)
pl.MD_run(50000)
```

Each stage is stored in `hkust1_md.mfp5` (HDF5) with its settings, the trajectory data listed
in `traj` (here every 100 steps) and a restart. pylmps runs in parallel with MPI, for example
`mpirun -np 4 python md.py`.

## Documentation

The documentation (user guide and API reference) is at <https://cmc-tools.readthedocs.io>:
`stable` is the latest release, `latest` the main branch. Its sources are in [doc/](doc/); the
API reference is generated from the docstrings.

To build it locally run `pixi run docs` and open `doc/_build/html/index.html`.

## License

cmc-tools is released under the MIT license, see [LICENSE](LICENSE).

## Citing

If you use cmc-tools with MOF-FF in published work, please cite:

S. Bureekaew, S. Amirjalayer, M. Tafipolsky, C. Spickermann, T. K. Roy, R. Schmid,
*Phys. Status Solidi B* **2013**, 250, 1128-1141.

For topoQEq charges (see [doc/topoqeq.md](doc/topoqeq.md)):

B. Farhadi Jahromi, S. S. Sharadaprasad, R. Schmid, *Adv. Funct. Mater.* **2026**, 36, e23872,
[doi:10.1002/adfm.202523872](https://doi.org/10.1002/adfm.202523872).
