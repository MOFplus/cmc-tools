# Installation

A working setup consists of three parts:

1. the cmc-tools repository with its Python environment (managed by [pixi](https://pixi.sh)),
2. our fork of LAMMPS, compiled as a shared library against the HDF5 of this environment
   (only needed for pylmps),
3. optionally the VMD plugins to visualize `.mfpx` and `.mfp5` files.

The [README](https://github.com/MOFplus/cmc-tools#installation) has the short version of these
steps. This page explains them and
covers other setups.

## Requirements

* Linux (tested on Ubuntu 24.04 based systems). The pixi environment is also defined for
  macOS on Apple silicon, but the LAMMPS build is not tested there.
* git, a C/C++ compiler, CMake and make
* an MPI library with development files (Open MPI or MPICH)
* pixi

On Ubuntu/Debian:

```bash
sudo apt install git build-essential cmake libopenmpi-dev openmpi-bin
curl -fsSL https://pixi.sh/install.sh | sh
```

On an HPC cluster, load the modules for the compiler, CMake and MPI instead (see
[HPC clusters](#hpc-clusters) below).

HDF5, h5py, numpy and all other Python packages come from the pixi environment. Do not
install h5py with pip: the wheels from PyPI bring their own copy of libhdf5, but LAMMPS and h5py
must use the same libhdf5 (see [The HDF5 check](#the-hdf5-check)).

## Get the code

The location is up to you. We use `~/sandbox` in this guide:

```bash
mkdir -p ~/sandbox && cd ~/sandbox
git clone https://github.com/MOFplus/cmc-tools
git clone -b new_Sept2025 https://github.com/MOFplus/lammps
```

The LAMMPS fork contains the MOF-FF potentials, the HDF5 trajectory output (`dump mfp5`) and
other extensions used by pylmps. The official LAMMPS does not work with pylmps.

## The Python environment

The environment is defined in `pyproject.toml` (with the exact versions in `pixi.lock`) and
is created in `cmc-tools/.pixi`:

```bash
cd ~/sandbox/cmc-tools
pixi install
```

Python, numpy, scipy, HDF5, h5py, graph-tool and packmol come from conda-forge, the remaining
packages from PyPI. cmc-tools itself is installed in editable mode, so changes to the sources
(for example after a `git pull`) are used directly.

To work in the environment, start a shell with it:

```bash
pixi shell                                        # in the cmc-tools directory
pixi shell --manifest-path ~/sandbox/cmc-tools    # from any directory
```

`exit` leaves the environment. In scripts (for example batch jobs), activate it with:

```bash
eval "$(pixi shell-hook --manifest-path ~/sandbox/cmc-tools)"
```

The version of cmc-tools is taken from git (a release tag like `2026.12.0`, or the commit for
other versions). pylmps writes it to the output and into the `.mfp5` files, so you can later
see which code version produced a result.

## Build LAMMPS

Build LAMMPS **inside the pixi environment**. The build takes HDF5 from the active
environment (`$CONDA_PREFIX`, set by `pixi shell`) and the numpy headers from its Python:

```bash
pixi shell --manifest-path ~/sandbox/cmc-tools
cd ~/sandbox/lammps
mkdir build && cd build
cmake -C ../cmc_lammps.cmake ../cmake
make -j 8
```

`cmc_lammps.cmake` sets the options needed for pylmps: a shared library, the packages
(among them MOFFF, PYLMPS, PYTHON, KSPACE, MANYBODY, MOLECULE, CLASS2, QEQ, REAXFF, MC, MISC
and the EXTRA-* packages) and the HDF5 of the environment. MPI is found automatically. If
the `cmake` step does not find MPI or HDF5, check that the MPI development files are installed
(or the module is loaded) and that `echo $CONDA_PREFIX` shows the environment
(`.../cmc-tools/.pixi/envs/default`).

To change options, add them on the command line (for example `-D PKG_COLVARS=on`) or run
`ccmake ../cmake` after the first `cmake` run, then configure (`c`), generate (`g`) and run
`make` again.

The result is `build/liblammps.so`. The LAMMPS Python module in `lammps/python` loads it from
its own directory, so link it there:

```bash
cd ~/sandbox/lammps/python/lammps
ln -s ../../build/liblammps.so liblammps.so
```

### Several LAMMPS builds

The Python module can load differently named libraries: `pylmps.pylmps("name", soname="2025")`
loads `liblammps_2025.so` instead of `liblammps.so`. To keep several builds (for example a
debug build next to the normal one), use one build directory per build and link each library
under its own name:

```bash
cd ~/sandbox/lammps/python/lammps
ln -s ../../build_debug/liblammps.so liblammps_debug.so
```

## Environment variables

Add to your `~/.bashrc` (adapt `CMC_INSTALL_DIR` to where you cloned the repositories):

```bash
export CMC_INSTALL_DIR=~/sandbox
# LAMMPS python module (loads lammps/python/lammps/liblammps.so)
export PYTHONPATH=$CMC_INSTALL_DIR/lammps/python:$PYTHONPATH
# ReaxFF parameter files (only needed for ReaxFF)
export REAXFF_FILES=$CMC_INSTALL_DIR/lammps/potentials
# command line scripts
export PATH=$CMC_INSTALL_DIR/cmc-tools/scripts/molsys:$PATH
export PATH=$CMC_INSTALL_DIR/cmc-tools/scripts/pylmps:$PATH
export PATH=$CMC_INSTALL_DIR/cmc-tools/scripts/weaver:$PATH
```

The cmc-tools packages themselves need no `PYTHONPATH` entry: they are installed in the pixi
environment. The scripts use `python3` from the active environment, so run them inside it.

## Check the installation

In a new shell:

```bash
pixi shell --manifest-path ~/sandbox/cmc-tools
python -c 'import pylmps; pl = pylmps.pylmps("test"); pl.test_hdf5()'
```

The output starts with the LAMMPS version, which must contain `CMC new_Sept2025`:

```
LAMMPS (22 Jul 2025 | CMC new_Sept2025 - Update 3)
```

and ends with:

```
SUCCESS: h5py and lammps are using the same libhdf5 version!
```

If Python reports that pylmps needs the LAMMPS python module, `lammps/python` is not in your
`PYTHONPATH` or the link to `liblammps.so` is missing.

### The HDF5 check

pylmps writes trajectories to `.mfp5` files: the file is opened in Python with h5py and LAMMPS
writes into it through the same open HDF5 file handle. This only works if h5py and LAMMPS use
the very same `libhdf5.so`. `test_hdf5()` compares the two. If it prints
`WARNING: h5py and lammps are using different libhdf5 versions!`, LAMMPS was built outside the
pixi environment or against another HDF5: remove the build directory and build again inside
`pixi shell`.

## Running in parallel

pylmps runs in parallel with MPI:

```bash
mpirun -np 4 python my_md.py
```

mpi4py (from PyPI) and LAMMPS both use the MPI library of your system. Check which one mpi4py
uses with:

```bash
python -c 'from mpi4py import MPI; print(MPI.Get_library_version())'
```

## HPC clusters

The same steps work on a cluster, with these differences:

* Load the modules for compiler, CMake and MPI before building LAMMPS, and load the same MPI
  module in your job scripts. LAMMPS and mpi4py must use the same MPI library at runtime.
* `pixi install` needs internet access (to conda-forge and PyPI). If the compute nodes have
  none, install on a login node; the environment in `cmc-tools/.pixi` is then used from the
  nodes.
* In job scripts, activate the environment with
  `eval "$(pixi shell-hook --manifest-path <path to cmc-tools>)"` and set the variables from
  [Environment variables](#environment-variables).

## Updating

```bash
cd ~/sandbox/cmc-tools && git pull && pixi install
cd ~/sandbox/lammps && git pull
```

If the LAMMPS sources changed, run `make` again in the build directory (inside `pixi shell`).
After a change of the pixi environment (a new HDF5 or Python version in `pixi.lock`), remove the
build directory and build LAMMPS again, then repeat the [HDF5 check](#the-hdf5-check).

## VMD plugins

[VMD](https://www.ks.uiuc.edu/Research/vmd/) can read `.mfpx` and `.mfp5` files with the
plugins in `cmc-tools/misc/VMD-plugins` (see the README there). The Makefiles assume VMD
is installed in `/usr/local/lib/vmd`.

The mfp5 plugin needs HDF5. Build it with the HDF5 of the system, not with the one of the pixi
environment (its `h5cc` only works together with the conda-forge compilers):

```bash
sudo apt install libhdf5-dev
```

and set in `misc/VMD-plugins/mfp5/Makefile`:

```make
CC=/usr/bin/h5cc -shlib
```

VMD does not need the same libhdf5 as LAMMPS, a similar version that reads the files is
enough.
