# -*- coding: utf-8 -*-
"""
Created on Tue Jul 23 17:26:02 CEST 2019

@author: rochus

                 expot _base

   base calss to derive external potentials for use with pylmps

   derive your class from this base class and overload the calc_energy_force and setup methods

   You can either set all params during the instantiation or within setup where you have access to the
   mol object and its ff addon etc.
   Note that parameter fitting with ff_gen only works if you define params from the mol.ff object.

"""

import numpy as np
from molsys import mpiobject

# lammps is optional on import (the callbacks are only called from a running lammps)
try:
    from lammps import lammps
except ImportError:
    lammps = None
from molsys.util.constants import kcalmol, electronvolt, bohr
from mpi4py import MPI
import time



class expot_base(mpiobject):
    def __init__(self, mpi_comm=None, out=None, local=False):
        super(expot_base, self).__init__(mpi_comm, out)
        self.name = "base"
        self.is_expot = True
        self.expot_time = 0.0
        # get xyz wrapped or unwrapped
        self.unwrapped = False
        # fix generates forces (this is the default but can be switched off)
        self.do_forces = True
        # if local use a local callback without any gather and scatter (need to get your stuff yourself)
        self.local = local
        if local:
            self.callback = self.callback_local
        else:
            self.callback = self.callback_full
        return

    def setup(self, pl):
        # keep access to pylmps object
        self.pl = pl
        # allocate arrays
        self.natoms = self.pl.get_natoms()
        self.energy = 0.0
        self.force = np.zeros([self.natoms, 3], dtype="float64")
        self.step = 0
        return

    def calc_energy_force(self):
        """main class to be rewritten"""
        # in base we do nothing ... in principle self.xyz exists
        return self.energy, self.force

    def calc_energy(self):
        # do nothing ... needs to be redefiend
        return self.energy

    def callback_full(self, lmps, vflag):
        """The callback function called by lammps .. should not be changed"""
        tstart = time.time()
        lmps = lammps(ptr=lmps)
        # get the current atom positions
        self.xyz = self.pl.get_xyz(unwrapped=self.unwrapped)
        # get current cell
        self.cell = self.pl.get_cell()
        if self.do_forces:
            # calculate energy and force
            self.calc_energy_force()
            # distribute the forces back
            lmps.scatter_atoms("f", 2, 3, np.ctypeslib.as_ctypes(self.force))
        else:
            self.calc_energy()
        self.step += 1
        self.expot_time += time.time() - tstart
        return self.energy

    def callback_local(self, lmps, com, fcom):
        """callback function for a local fix"""
        tstart = time.time()
        lmps = lammps(ptr=lmps)  # not needed becasue we have access to it anyway
        self.calc_energy_force_local(com, fcom)
        self.step += 1
        self.expot_time += time.time() - tstart
        return self.energy

    def callback_new(self, lmp, ntimestep, nlocal, tag, x, f):
        """The callback function called by lammps .. should not be changed"""
        root = 0
        nprocs = self.mpi_comm.Get_size()

        # TODO Not really MPI parallel yet:
        # -> Forces need to be scattered to all slaves
        tstart = time.time()
        #
        # get the current atom positions
        #
        #  -> gather atom positions from all nodes on master
        #
        sendbuf_coord = np.ctypeslib.as_array(x)
        sendbuf_tags = np.ctypeslib.as_array(tag)
        sendcounts_coord = np.array(self.mpi_comm.gather(sendbuf_coord.size, root))
        sendcounts2 = np.array(self.mpi_comm.gather(sendbuf_tags.size, root))
        if self.is_master:
            xyz = np.empty(sum(sendcounts_coord), dtype=np.float64)
            tags = np.empty(sum(sendcounts2), dtype=np.int32)
        else:
            xyz = None
            tags = None
        self.mpi_comm.Gatherv(sendbuf=sendbuf_coord, recvbuf=(xyz, sendcounts_coord), root=root)
        self.mpi_comm.Gatherv(sendbuf=sendbuf_tags, recvbuf=(tags, sendcounts2), root=root)
        if self.is_master:
            # get current cell
            self.cell = self.pl.get_cell()
            self.xyz = np.ctypeslib.as_array(xyz)
            self.xyz.shape = (self.natoms, 3)
            # Reorder according to tags
            idx = tags - 1
            self.xyz = self.xyz[idx]
            # calculate energy and force
            self.calc_energy_force()
            forces = np.ctypeslib.as_array(self.force)
            # prepare to scatter forces. Counts per worker should be the same as for the coordinates
            sendcounts_force = np.array(sendcounts_coord, copy=True)
        else:
            forces = None
            sendcounts_force = np.zeros(nprocs, dtype=np.int)
        # for scatterv we need the counts on all workers
        self.mpi_comm.bcast(sendcounts_force, root=root)
        dspls = np.zeros(nprocs, dtype=np.int)
        dspls[0] = 0
        for i in range(1, nprocs):
            dspls[i] = dspls[i - 1] + sendcounts_force[i - 1]
        # scatter forces to nodes
        forces_local = np.zeros(nlocal * 3, dtype=np.float64)
        # self.mpi_comm.Scatterv(sendbuf=forces, recvbuf=(forces_local, sendcounts_force), root=root)
        self.mpi_comm.Scatterv(
            [forces, sendcounts_force, dspls, MPI.DOUBLE], forces_local, root=root
        )
        forces_local.shape = (nlocal, 3)
        # distribute the forces back
        for i in range(nlocal):
            f[i][0] = forces_local[i][0]
            f[i][1] = forces_local[i][1]
            f[i][2] = forces_local[i][2]
        self.step += 1
        self.expot_time += time.time() - tstart
        if self.is_master:
            # only master adds total energy to the fix
            lmp.fix_external_set_energy_global("expot_" + self.name, self.energy)
        return

    def test_deriv(self, delta=0.0001, verbose=True):
        """test the analytic forces by numerical differentiation

        make shure to call the energy and force once before you call this function
        to make shure all is set up and self.xyz exisits and is initalized

        Args:
            delta (float, optional): shift of coords. Defaults to 0.0001.
            verbose (boolen, optiona): print while we go. Defaults to True

        """
        xyz_keep = self.xyz.copy()
        force_analytik = self.force.copy()
        force_numeric = np.zeros(force_analytik.shape)
        for i in range(self.natoms):
            for j in range(3):
                self.xyz[i, j] += delta
                ep, f = self.calc_energy_force()
                self.xyz[i, j] -= 2.0 * delta
                em, f = self.calc_energy_force()
                self.xyz[i, j] = xyz_keep[i, j]
                force_numeric[i, j] = -(ep - em) / (2.0 * delta)
                if verbose:
                    print(
                        "atom %5d dim %2d : analytik %10.5f numeric %10.5f (delta %8.2f)"
                        % (
                            i,
                            j,
                            force_analytik[i, j],
                            force_numeric[i, j],
                            force_analytik[i, j] - force_numeric[i, j],
                        )
                    )
        return force_numeric




class expot_central_force(expot_base):
    def __init__(self, mol, periodic=None, force_k=0.01, central_force_freq=500):
        """constructor for an artifical central force potential

        This will construct an external potential which applies a force central to the box

        Args:
            mol (molsys object): molecular system

        """
        super(expot_central_force, self).__init__()
        self.mol = mol
        if periodic == None:
            self.periodic = mol.periodic
        else:
            self.periodic = periodic
        self.central_force_counter = 0
        self.name = "central"
        self.add_central_force = add_central_force
        self.central_force_freq = central_force_freq
        self.force_k = force_k
        return

    def setup(self, pl):
        super(expot_central_force, self).setup(pl)
        self.pprint("A central force potential was added")
        print("Periodic Boundary Conditions:")
        print(self.periodic)
        return

    def calc_energy_force(self):
        self.energy = 0.0
        self.central_force_counter += 1
        if self.central_force_counter == self.central_force_freq:
            self.central_force_counter = 0
            force = np.zeros((self.get_natoms(), 3))
            origin = [0.0, 0.0, 0.0]
            # origin = self.mol.get_com()
            self.mol.set_real_mass()
            amass = self.mol.get_mass()
            for idx, (row, xyz) in enumerate(zip(force, self.get_xyz())):
                row[0] = (
                    self.force_k
                    * amass[idx]
                    * (xyz[0] - origin[0]) ** 2
                    * np.sign(xyz[0] - origin[0])
                )
                row[1] = (
                    self.force_k
                    * amass[idx]
                    * (xyz[1] - origin[1]) ** 2
                    * np.sign(xyz[1] - origin[1])
                )
                row[2] = (
                    self.force_k
                    * amass[idx]
                    * (xyz[2] - origin[2]) ** 2
                    * np.sign(xyz[2] - origin[2])
                )
        self.force = force
        return self.energy, self.force


"""
   As an illustration this is a derived external potential that just fixes one interatomic distance by a harmonic potential
  
"""


class expot_test(expot_base):
    def __init__(self, a1, a2, r0, k):
        """a test external potential

        Args:
            a1 (int): atom1
            a2 (int): atom2
            r0 (float): refdist
            k (float): force constant
        """
        super(expot_test, self).__init__()
        self.name = "test"
        self.a1 = a1
        self.a2 = a2
        self.r0 = r0
        self.k = k
        return

    def setup(self, pl):
        super(expot_test, self).setup(pl)
        # check if a1 and a2 are in range
        assert self.a1 < self.natoms
        assert self.a2 < self.natoms
        self.pprint(
            "a test external potential between atoms %d (%s) and %d (%s)"
            % (self.a1, self.pl.mol.elems[self.a1], self.a2, self.pl.mol.elems[self.a2])
        )
        return

    def calc_energy_force(self):
        d = self.xyz[self.a1] - self.xyz[self.a2]
        r = np.sqrt(np.sum(d * d))
        rr = r - self.r0
        self.energy = 0.5 * self.k * rr * rr
        dE = self.k * rr
        self.force[self.a1] = -d / r * dE
        self.force[self.a2] = +d / r * dE
        return self.energy, self.force
