"""

                            mfp5io

    implements a hdf5/h5py based class to handle storage of
    molecular systems (used for restart and trajectory data)

    V 1.3
    This is a revision from 2026 removing all the postprocessing part.
    The paramters are stored in the system group now as the yaml string (as uint8 np array)
    Major changes:
        - allow to continue a stage either afer a crash or when the available cpu time is not sufficient.
        - store all kinds of metadata in order to allow a restart of a stage
        - store also the initial conditions of a stage (and potentially where it comes from)
        - allow recording minimaztions
        - limit this to pylmps (no pydloply support anymore) and remove all the pydlpoly related code
        - remove default stage. The initial state is kept in the init group of the corresponding first stage.
        - store timesteps along with the data.

    This is a rewrite of the V1.0 that ships with molsys and is based on a
    molsys type mol object.

    one part of the data is "fixed" (system group)
    - number of atoms
    - elements
    - atom types
    - connectivity
    - boundary conditions
    - forcefield parameters
    in a restart this data is used as a replacement to the usual file input

    the other part is "staged"
    in other words if needed multiple stages can be defined like "equilibration",
    "sample1", "sample2" etc.
    for each stage current restart information (position/velocitites/cell) is
    automatically stored every N steps. restart data is stored in double precision
    in addition, trajectory info is stored every M steps. (both N and M can be changed)
    trajectory data (pos or pos/vel or pos/vel/force) can be stored both in single and
    double precision on request.

    Versions (in file attribute "version"
    - no version info == 1.0 : original
    - version 1.1            : nstep of trajectories is stored per dataset and not for the stage
    - version 1.2            : mfp5io version to work with new mol objects (can write par info)
    - version 1.3            : store par info as a yaml string (as uint8 np array)

This has been renamed in 2021 from pdlpio2 to mfp5io (according with the name change in lammps)

2026 RS (V1.3) remove non hpc_mode
    Note: this must still run in parallel on all nodes (only master writes and reads from file)
          because it should be able to grab data  from pylmps (get_xyz etc) and this needs to be doen in parallel
          becasue it is a gather operation. So we keep the MPI communication in lammps (knows it best)
          and read/write from the master. But still: the module needs to run in parallel on all nodes.
          It can get logger and mpi communicator from its pylmps instance.

"""

import os
import json

from h5py import File, Group, special_dtype
import numpy as np

import molsys
from molsys.util.version import get_stamp


class mfp5io:
    def __init__(self, fname, pylmps, check_system=False):
        """generates a mfp5 file object

        Args:
            fname (string): filename (including .mfp5 extension)
            pylmps (object): Force Field engine (must contain a pylmps.mol instance of type molsys)
        """
        # helper object for hdf5 variable length strings
        self.str_dt = special_dtype(vlen=str)
        #
        self.pylmps = pylmps
        self.is_master = self.pylmps.is_master
        self.mpi_comm = self.pylmps.mpi_comm
        self.fname = fname
        if self.is_master:
            self.fexists = os.path.isfile(self.fname)
        else:
            self.fexists = None
        self.fexists = self.mpi_comm.bcast(self.fexists)
        self.file_version = 1.3
        self.restart_stage = None
        self.source_stage = None
        self.current_stage = None
        self.restart_stage = None
        self.source_stage = None
        self.current_stage = None
        # In case the file exists we expect reading restart at a later time (then correspondance between the
        # system on file and the actual mol will be tested)
        # if it does not exist we need to set it up with the system info
        if self.fexists:
            # file exists: open on master and find out version
            if self.is_master:
                # TODO: use try and catch if this is not a proper file or anything went wrong.
                self.h5file = File(self.fname, "r+")
                file_version = self.h5file.attrs["version"]
                h5file_id = self.h5file.id.id
            else:
                file_version = None
                self.h5file = None
                h5file_id = None
            file_version, self.h5file_id = self.mpi_comm.bcast((file_version, h5file_id))
            assert self.file_version == file_version, (
                "MFP5 ERROR: Exisiting file has a different version! Can not add data"
            )
            # if check_system is True the file exists but no restart was read so we should test
            if check_system:
                self.compare_system()
        else:
            # file is new .. set version
            if self.is_master:
                self.h5file = File(self.fname, "w")
                self.h5file.attrs["version"] = self.file_version
                # version stamp of the code that created the file (json string)
                self.h5file.attrs["stamp"] = json.dumps(self.get_stamp())
                h5file_id = self.h5file.id.id
            else:
                self.h5file = None
                h5file_id = None
            self.h5file_id = self.mpi_comm.bcast(h5file_id)
            # generate the system group
            self.write_system()
            self.source_stage = "init"
        return

    def get_stamp(self):
        """version stamp of the code: from the pylmps engine (incl. lammps) if available"""
        if hasattr(self.pylmps, "get_stamp"):
            return self.pylmps.get_stamp()
        return get_stamp()

    # TODO make this working: close on del
    # def __del__(self):
    #     self.close()
    #     return
    @staticmethod
    def generate_mol_from_file(fname: str, stage: str):
        # WARN: adding -> molsys.mol causes circular import?!
        with File(fname, "r") as f:
            system: Group = f["system"]  # type: ignore
            stage_group: Group = f[stage]  # type: ignore

            xyz: np.ndarray = stage_group["restart/xyz"][:]  # type: ignore
            cell: np.ndarray = stage_group["restart/cell"][:]  # type: ignore

            mol = mfp5io._create_mol_from_system(
                system_group=system,
                xyz=xyz,
                cell=cell,
                restart_ff=True,
            )
        return mol

    def close(self):
        """method to make sure that the file is closed"""
        if self.is_master and self.h5file is not None:
            self.h5file.close()
            self.h5file = None
        return

    # system IO
    #
    # The system group contains all the time independent information of the system (connectivity, atomtypes, parameter)
    # Note: in the old pdlpio system this data was prepared by the mol (assign_FF) class and just written here
    #       Now in mfpfio we expect a certain interface, namely the mol object from molsys and collect all the
    #       data in an active way
    #
    # RS 2025  added fixed charges
    #       he legacy method was to generate charges from the FF which is in the system group. It was cheap to
    #       regenerate and so no need to store.
    #       Now we generate charges by topoqeq (they are differnt for all atoms even if atype is the same)
    #       this takes a while and we prefer to store them
    #       This is different from any fluctuating charge model where q needs to be stored in the trajectory info
    #       TODO do we need charges in restart??? only if charge is a dynamic variable (extended lagrangian methods)

    def write_system(self):
        """Writes all the info from a mol object to the system group in the mfp5 file

        The following info is written:
            - elems       (strings)
            - atypes      (strings)
            - fragtypes   (strings)
            - fragnumbers (int)
            - bcd         (int)

        Further info is stored in subgroups for different addons
            - ff addon (parameter and rics)
            - molecules addon (TBI)
            - charges from charge addon IF these are made by topoqeq (including metadata)

        refact 2026 RS:
        files are always open (on master) and do not get closed inbetween (we use the file handle id to write from C)
        all is in "hpc_mode" so mol is only on master but also file is open only on master
        """
        if self.is_master:
            system = self.h5file.require_group("system")
            # elems
            na = self.pylmps.mol.get_natoms()
            elems = self.pylmps.mol.get_elems()
            mfp5_elems = system.require_dataset("elems", shape=(na,), dtype=self.str_dt)
            mfp5_elems[...] = elems
            # atypes
            atypes = self.pylmps.mol.get_atypes()
            mfp5_atypes = system.require_dataset("atypes", shape=(na,), dtype=self.str_dt)
            mfp5_atypes[...] = atypes
            # fragtypes
            fragtypes = self.pylmps.mol.get_fragtypes()
            mfp5_fragtypes = system.require_dataset("fragtypes", shape=(na,), dtype=self.str_dt)
            mfp5_fragtypes[...] = fragtypes
            # fragnumbers
            fragnumbers = self.pylmps.mol.get_fragnumbers()
            mfp5_fragnumbers = system.require_dataset("fragnumbers", shape=(na,), dtype="i")
            mfp5_fragnumbers[...] = fragnumbers
            # get connectivity table
            cnc_table = self.pylmps.mol.get_conn_as_ctab()
            if len(cnc_table) > 0:
                # catch if there are no bonds at all: h5py does not like zero size selections
                cnc_table = np.array(cnc_table, dtype="i")
                mfp5_cnc_table = system.require_dataset(
                    "cnc_table", shape=cnc_table.shape, dtype=cnc_table.dtype
                )
                mfp5_cnc_table[...] = cnc_table
            system.attrs["bcd"] = self.pylmps.mol.get_bcond()
            if "ff" in self.pylmps.mol.loaded_addons:
                # a force field is loaded: we assume it is also initialized. TBI: a switch in the ff addon to verify this
                data = self.pylmps.mol.ff.pack()
                ff = system.require_group("ff")
                ric = ff.require_group("ric")
                par = ff.require_group("par")
                if data["FF"] is not None:
                    par.attrs["FF"] = data["FF"]
                else:
                    par.attrs["FF"] = ""
                for r in ["bnd", "ang", "dih", "oop", "cha", "vdw"]:
                    # write ric arrays to mfp5 file
                    if r in data:
                        d = data[r]
                        fd = ric.require_dataset(r, shape=d.shape, dtype="i")
                        fd[...] = d
                # write par data to mfp5 file
                # new in 2026 : par is a single uint8 array witht he yaml string
                par_data = data["par_yaml"]
                fd = par.require_dataset("par_yaml", shape=par_data.shape, dtype="uint8")
                fd[...] = par_data
            # now check if we have a charge addon and if charges are made by topoqeq
            if self.pylmps.mol.has_charges:
                # we need to store charges
                chgf = system.require_dataset("charge", shape=(na,), dtype="float32")
                chgf[...] = self.pylmps.mol.get_charges()
            if self.pylmps.mol.has_molid:
                # we need to store molid
                molidf = system.require_dataset("molid", shape=(na,), dtype="int32")
                molidf[...] = self.pylmps.mol.get_molids()
            return

    def compare_system(self):
        """method to verify that the mol object in pylmps is consistent with the stuff on file
        NOTE: this can get arbitrary complex .. do a simple test of atypes here

        refact 2026 RS:

        No hpc_mode anymore so mol is on master only
        """
        OK = None
        if self.is_master:
            system = self.h5file["system"]
            mfp5_atypes = list(np.array(system["atypes"]).astype("str"))
            atypes = self.pylmps.mol.get_atypes()
            OK = True
            if len(mfp5_atypes) == len(atypes):
                for a1, a2 in zip(mfp5_atypes, atypes):
                    if a1 != a2:
                        self.pylmps.warning("not matching atomtypes %s %s" % (a1, a2))
                        OK = False
            else:
                OK = False
        OK = self.mpi_comm.bcast(OK)
        assert OK, (
            "MFP5 ERROR: The system in the mfp5 file is not equivalent to your actual system. Aborting!"
        )
        return

    def get_mol_from_system(self, restart_stage, restart_ff=True):
        """
        read mol info from system group and generate a mol object only on the head node

        refact 2026 RS:
        what is new:
            - thre MUST be a restart stage given (why should we read from a file without)
            - we alays get vel and img
            - we return also xyz, cell, vel and img global (on mol they are only on master)

        Note: we know nothing and do not even know the number of atoms
        """
        # start with restart data before we make the mol object
        self.restart_stage = self.source_stage = restart_stage
        na = -1
        if self.is_master:
            # if we do a restart we need to check if it is an existing stage
            if restart_stage not in list(self.h5file.keys()):
                self.pylmps.error(
                    "MFP5 ERROR: The requested restart stage %s does not exist in the file!"
                    % restart_stage
                )
            else:
                restart = self.h5file[restart_stage]["restart"]
                xyz = np.array(restart["xyz"], dtype="float64")
                cell = np.array(restart["cell"], dtype="float64")
                velocities = np.array(restart["vel"], dtype="float64")
                images = np.array(restart["img"], dtype="int32")
                na = xyz.shape[0]
                # TODO get current timestep from restart
        # now check if all went ok
        na = self.mpi_comm.bcast(na)
        if na < 0:
            self.pylmps.error(
                "MFP5 ERROR: Something went wrong with reading the restart info from file!"
            )
            raise IOError
        if not self.is_master:
            # prepare empty arrays to receive the restart info
            xyz = np.empty([na, 3], dtype="float64")
            cell = np.empty([3, 3], dtype="float64")
            velocities = np.empty([na, 3], dtype="float64")
            images = np.empty([na, 3], dtype="int32")
        # now broadcast the restart info to all nodes
        self.mpi_comm.Bcast(xyz)
        self.mpi_comm.Bcast(cell)
        self.mpi_comm.Bcast(velocities)
        self.mpi_comm.Bcast(images)
        ###
        # now we can read the mol info and generate the mol object on the master
        if self.is_master:
            mol = self._create_mol_from_system(
                system_group=self.h5file["system"],
                xyz=xyz,
                cell=cell,
                restart_ff=restart_ff,
            )
        else:
            mol = None
        return (mol, xyz, cell, velocities, images)

    @staticmethod
    def _create_mol_from_system(
        system_group: Group,
        xyz: np.ndarray,
        cell: np.ndarray,
        restart_ff: bool,
    ):
        # WARN: adding -> molsys.mol causes circular import?!
        assert xyz.ndim == 2, "Need single structure"
        assert cell.ndim == 2, "Need single cell"

        system = system_group
        natoms = len(xyz)

        elems = list(np.array(system["elems"]).astype("str"))
        atypes = list(np.array(system["atypes"]).astype("str"))
        fragtypes = list(np.array(system["fragtypes"]).astype("str"))
        fragnumbers = list(system["fragnumbers"])  # type: ignore
        if "cnc_table" in list(system.keys()):
            cnc_table = list(system["cnc_table"])  # type: ignore
        else:
            cnc_table = []
        bcd = system.attrs["bcd"]

        # generate mol object
        assert natoms == len(elems) == len(atypes) == len(fragtypes) == len(fragnumbers), (
            f"{natoms=}, {len(elems)=}, {len(atypes)=}, {len(fragtypes)=}, {len(fragnumbers)=}"
        )
        mol = molsys.mol()
        mol.set_natoms(natoms)
        mol.set_elems(elems)
        mol.set_atypes(atypes)
        mol.set_fragnumbers(fragnumbers)
        mol.set_fragtypes(fragtypes)
        mol.set_ctab(cnc_table, conn_flag=True)
        mol.bcond = bcd
        # check for charges present in the system group
        if "charge" in list(system.keys()):
            mol.addon("charge")
            mol.charge.q[:] = np.array(system["charge"], dtype="float64")
            if "method" in system["charge"].attrs.keys():
                mol.charge.method = system["charge"].attrs["method"]
            mol.charge.has_charges = True
        # now read the restart info that needs to be passed to the mol instance (Note: no velocities etc are read here)
        mol.set_xyz(xyz)
        mol.set_cell(cell)
        # new check if addon data is present in the system group
        # start with ff
        ff_data = None
        if ("ff" in list(system.keys())) and restart_ff:
            # ok, there is force field data in this file lets read it in as a packed directory
            ff_data = {}
            ff = system["ff"]
            ric = ff["ric"]  # type: ignore
            par = ff["par"]  # type: ignore
            ff_data["FF"] = par.attrs["FF"]
            for r in ["bnd", "ang", "dih", "oop", "cha", "vdw"]:
                # read in ric integer arrays
                if r in ric:  # type: ignore
                    ff_data[r] = np.array(ric[r])  # type: ignore
            # now get the parameter
            ff_data["par_yaml"] = np.array(par["par_yaml"])  # type: ignore
        if ff_data is not None:
            # yes there was ff data .. set up mol addon ff
            mol.addon("ff")
            mol.ff.unpack(ff_data)
        if "charge" in list(system.keys()):
            # we have charges in the system group
            mol.set_charges(np.array(system["charge"], dtype="float64"))
        if "molid" in list(system.keys()):
            # we have molid in the system group
            mol.set_molids(np.array(system["molid"], dtype="int32"))  # type: ignore

        return mol

    ##### group stuff ##################################################################

    # We store lammps groups as atom index integer arrays in the system group.
    # so there is a group called "groups" in "system".
    # In each dataset the name defines the group's name and the integer array refers to the atoms
    # We keep this seperate from the system read and write since this is not part of the mol object but
    # exists only within lammps.

    def add_group(self, name, indices):
        """add a group to the system

        Args:
            name (string): name of the group
            indices (list): list of atom indices in the group
        """
        OK = True
        if self.is_master:
            system = self.h5file["system"]
            groups = system.require_group("groups")
            if name in groups:
                OK = False
            else:
                gset = groups.require_dataset(name, shape=(len(indices),), dtype="int32")
                gset[...] = indices
        OK = self.mpi_comm.bcast(OK)
        if not OK:
            self.pylmps.error("MFP5 ERROR: Group %s already exists! Can not add group!" % name)
            raise IOError
        return

    def read_groups(self):
        """read all groups from the system

        Returns:
            dict: dictionary with group names as keys and list of atom indices as values
        """
        groups = None
        if self.is_master:
            system = self.h5file["system"]
            groups = {}
            if "groups" in system:
                for g in system["groups"]:
                    groups[g] = list(system["groups"][g])
        groups = self.mpi_comm.bcast(groups)
        return groups

    ##### expot stuff ##################################################################

    def expot_write_to_system(self, name, data):
        """write setup info for an expot to system

        we provide a dictionary of fixed size numpy arrays (either int32 or float)
        and these will be written to the file for a retrieval
        we asume this info does NOT exist ... or overwrite it
        use expot_in_system to check

        Args:
            name (string): name of the expot
            data (dict): dict of numpy arrays
        """
        if self.is_master:
            system = self.h5file["system"]
            expot = system.require_group("expot")
            # within the expot group we need a group with the name of the expot
            this_expot = expot.require_group(name)
            for d in data:
                assert type(d) == type("")
                a = data[d]
                mfp5_a = this_expot.require_dataset(d, shape=a.shape, dtype=a.dtype)
                mfp5_a[...] = a
        return

    def expot_in_system(self, name):
        FOUND = False
        if self.is_master:
            system = self.h5file["system"]
            if "expot" in system:
                expot = system["expot"]
                if name in expot:
                    FOUND = True
        FOUND = self.mpi_comm.bcast(FOUND)
        return FOUND

    def expot_read_from_system(self, name):
        if self.is_master:
            system = self.h5file["system"]
            expot = system["expot"]
            this_expot = expot[name]
            data = {}
            for k in this_expot:
                data[k] = np.array(this_expot[k])
        else:
            data = None
        data = self.mpi_comm.bcast(data)
        return data

    #######################################################################

    # RS 2026 : What is sthis good for??? do we need it?
    def setup_molecules(self, mol):
        mol.addon("molecules")
        mm = mol.molecules
        molnames = ["xyz"]
        for i, wm in enumerate(mm.whichmol):
            if wm != 0:
                if mol.fragtypes[i] not in molnames:
                    molnames.append(mol.fragtypes[i])
        mm.molnames = molnames
        mm.moltypes = [0] + [i + 1 for i in mm.moltypes[1:]]
        return mol

    ########## STAGES ##################################################################

    # refact 2026 RS:
    #
    # New and revised stage system:
    # - stages are generated in init (combines add and prepape)
    # - init requires the stage not to exist and makes both restart and traj group
    # - restart is always xyz, cell, vel and img and potentially restart info from thermo/barostat (nose hoover)
    # - traj data is pulled from pylmps via data_funcs and can be defined on a per stage basis (also the frequency of writing)
    # - in addition we store simluation_parameter (timestep, temperature, pressure etc) as attributes to the stage group (as key value pairs)
    #      in order to restart a stage
    # - we also have a method to continue a stage and to close it on pylmps level
    # - add a method has_stage to check if a stage exists and get_stages to get a list of stages
    #     becasue mpf5io runs parallel but only on master access to the hdf5 file is possible.

    def get_stages(self):
        if self.is_master:
            stagelist = list(self.h5file.keys())
            stagelist.remove("system")
        else:
            stagelist = None
        stagelist = self.mpi_comm.bcast(stagelist)
        return stagelist

    def has_stage(self, stagename):
        stagelist = self.get_stages()
        return stagename in stagelist

    def init_stage(
        self,
        stagenname: str,
        simparam: dict,
        thermo_values: list[str],
        traj_data: list[str],
        traj_nsteps: list[int],
        traj_fprec: str = "float32",
        traj_iprec: str = "int32",
    ):
        """initialize a stage for trajectory writing

        Args:
            stagenname (str): name of the stage to initialize (must not exist)
            simparam (dict): dictionary of simulation parameters to be stored as attributes to the stage
            thermo_values (list[str]): list of strings with the names of the thermo values to be written
            traj_data (list): list of strings with the names of the data to be written in the trajectory (must be in pylmps.data_funcs)
            traj_nsteps (list[int]): list of integers with the number of steps between trajectory writes
            traj_fprec (str, optional): precision of the trajectory data. Defaults to "float32".
            traj_iprec (str, optional): precision of the trajectory data. Defaults to "int32".
        """
        if self.has_stage(stagenname):
            msg = "MFP5 ERROR: Stage %s already exists in %s! Can not initialize!" % (stagenname, self.fname)
            self.pylmps.error(msg)
            raise IOError(msg)
        # prepare stage and restart on master
        # first collect data for restart and init group on all nodes (lammps gather)
        data = {}
        for d in ["xyz", "vel", "cell", "img"]:
            df = self.pylmps.data_funcs[d]
            data[d] = df.func()
        OK = True
        if self.is_master:
            try:
                sgroup = self.h5file.create_group(stagenname)
                # make an init group with the initial configuration
                igroup = sgroup.create_group("init")
                for d in ["xyz", "vel", "cell", "img"]:
                    df = self.pylmps.data_funcs[d]
                    idset = igroup.require_dataset(d, shape=df.shape, dtype=np.dtype(df.dtype))
                    idset[...] = data[d]
                # version stamp of the code that runs this stage (json string)
                sgroup.attrs["stamp"] = json.dumps(self.get_stamp())
                # prepare the restart group (no need to )
                rgroup = sgroup.create_group("restart")
                rgroup.attrs.create("nstep", data=0, dtype="int64")
                rgroup.attrs.create("valid", data=True, dtype="bool")
                for d in ["xyz", "vel", "cell", "img"]:
                    df = self.pylmps.data_funcs[d]
                    rset = rgroup.require_dataset(d, shape=df.shape, dtype=np.dtype(df.dtype))
                    rset[...] = data[d]
                # write simulation parameter as attributes to the stage group
                # to facilitate things we use the following convention:
                # int/float/string/bool are written literally as attributes but dict is written as a json string
                # in this case a "d_" is prepended to the key (no key should start with d_)
                # a list is written as a json with a "l_" prepended to the key (no key should start with l_)
                for key, value in simparam.items():
                    if type(value) == type({}):
                        svalue = json.dumps(value)
                        sgroup.attrs["d_" + key] = svalue
                    elif type(value) == type([]):
                        svalue = json.dumps(value)
                        sgroup.attrs["l_" + key] = svalue
                    else:
                        sgroup.attrs[key] = value
                # in case nthermo > 0 prepare a dataset for the thermo values
                nthermo = len(thermo_values)
                if nthermo > 0:
                    thset = sgroup.create_dataset(
                        "thermo",
                        shape=(1, nthermo),
                        maxshape=(None, nthermo),
                        chunks=(1, nthermo),
                        dtype="float64",
                    )
                    thset.attrs["labels"] = " ".join(thermo_values)
                # finally prepare the trajectory group
                traj = sgroup.create_group("traj")
                for d, nstep in zip(traj_data, traj_nsteps):
                    assert d in self.pylmps.data_funcs, (
                        "MFP5 ERROR: data %s is not available in pylmps.data_funcs" % d
                    )
                    df = self.pylmps.data_funcs[d]
                    dtype = df.dtype
                    if dtype.name[:5] == "float":
                        dtype = np.dtype(traj_fprec)
                    if dtype.name[:3] == "int":
                        dtype = np.dtype(traj_iprec)
                    tset = traj.require_dataset(
                        d,
                        shape=tuple([1] + list(df.shape)),
                        maxshape=tuple([None] + list(df.shape)),
                        chunks=tuple([1] + list(df.shape)),
                        dtype=dtype,
                    )
                    tset.attrs["nstep"] = nstep
            except Exception as e:
                self.pylmps.error("MFP5 ERROR: Initializing stage %s failed!" % stagenname)
                self.pylmps.error("MFP5 ERROR: %s" % str(e))
                OK = e
        OK = self.mpi_comm.bcast(OK)
        if OK is not True:
            self.pylmps.error("MFP5 ERROR: Initializing stage %s failed!" % stagenname)
            self.pylmps.error("MFP5 ERROR: %s" % str(OK))
            raise IOError
        return

    def get_simparam(self, stagename):
        """get the simulation parameters for a stage

        Args:
            stagename (str): name of the stage
        Returns:
            int:  timestep of the restart
            dict: dictionary of simulation parameters (with dicts as json strings)
            list: list of thermo labels
        """
        assert self.has_stage(stagename), (
            "MFP5 ERROR: Stage %s does not exist! Can not get simulation parameters!" % stagename
        )
        simparam = None
        labels = None
        rstep = None
        if self.is_master:
            sgroup = self.h5file[stagename]
            simparam = {}
            for key, value in sgroup.attrs.items():
                # some attrs are not simdata but have other special use
                if key not in ("finished", "fixdata", "stamp"):
                    if type(value) == type(""):
                        if key.startswith("d_"):
                            skey = key[2:]
                            svalue = value
                            value = json.loads(svalue)
                            simparam[skey] = value
                        elif key.startswith("l_"):
                            skey = key[2:]
                            svalue = value
                            value = json.loads(svalue)
                            simparam[skey] = value
                        else:
                            simparam[key] = value
                    else:
                        simparam[key] = value
            thgroup = sgroup["thermo"]
            labels = thgroup.attrs["labels"].split()[1:]  # Skip the first label "step"
            rgroup = sgroup["restart"]
            rstep = rgroup.attrs["nstep"]
        rstep, simparam, labels = self.mpi_comm.bcast((rstep, simparam, labels))
        return rstep, simparam, labels

    def store_fixes(self, stagename, fixdata):
        """store fix info for a stage

        for simplicity we store all fixes in a string using a json from the dict of dicts.
        each fix is a dict with fix_type, nstep, settings and group.

        Args:
            stagename (str): name of the stage
            fixdata (dict): dictionary of fix information
        """
        assert self.has_stage(stagename), (
            "MFP5 ERROR: Stage %s does not exist! Can not get simulation parameters!" % stagename
        )
        if self.is_master:
            sgroup = self.h5file[stagename]
            sgroup.attrs["fixdata"] = json.dumps(fixdata)
        return

    def get_fixes(self, stagename):
        """get fix info for a stage

        Args:
            stagename (str): name of the stage
        Returns:
            dict: dictionary of fix information
        """
        assert self.has_stage(stagename), (
            "MFP5 ERROR: Stage %s does not exist! Can not get simulation parameters!" % stagename
        )
        fixdata = None
        if self.is_master:
            sgroup = self.h5file[stagename]
            if "fixdata" in sgroup.attrs:
                fixdata = json.loads(sgroup.attrs["fixdata"])
        fixdata = self.mpi_comm.bcast(fixdata)
        return fixdata

    def finish_stage(self, stagename):
        """finish a stage on pylmps level

        Args:
            stagename (str): name of the stage
        """
        assert self.has_stage(stagename), (
            "MFP5 ERROR: Stage %s does not exist! Can not finish stage!" % stagename
        )
        if self.is_master:
            sgroup = self.h5file[stagename]
            sgroup.attrs["finished"] = True
        return

    def is_stage_finished(self, stagename):
        """check if a stage is finished

        Args:
            stagename (str): name of the stage
        Returns:
            bool: True if the stage is finished, False otherwise
        """
        assert self.has_stage(stagename), (
            "MFP5 ERROR: Stage %s does not exist! Can not check if stage is finished!" % stagename
        )
        finished = False
        if self.is_master:
            sgroup = self.h5file[stagename]
            if "finished" in sgroup.attrs:
                finished = sgroup.attrs["finished"]
        finished = self.mpi_comm.bcast(finished)
        return finished

    def get_restart_step(self, stagename):
        """get the current restart step for a stage

        Args:
            stagename (str): name of the stage
        Returns:
            int: current restart step
        """
        assert self.has_stage(stagename), (
            "MFP5 ERROR: Stage %s does not exist! Can not get restart step!" % stagename
        )
        nstep = -1
        if self.is_master:
            sgroup = self.h5file[stagename]
            rgroup = sgroup["restart"]
            if rgroup.attrs["valid"]:
                nstep = rgroup.attrs["nstep"]
        nstep = self.mpi_comm.bcast(nstep)
        return nstep

    def write_restart(self, stagename, nstep):
        """write restart info for a stage

        Args:
            stagename (str): name of the stage
            nstep (int): current step to be written in the restart
        """
        assert self.has_stage(stagename), (
            "MFP5 ERROR: Stage %s does not exist! Can not write restart!" % stagename
        )
        data = {}
        for d in ["xyz", "vel", "cell", "img"]:
            df = self.pylmps.data_funcs[d]
            data[d] = df.func()
        OK = True
        if self.is_master:
            try:
                sgroup = self.h5file[stagename]
                rgroup = sgroup["restart"]
                rgroup.attrs["nstep"] = nstep
                for d in ["xyz", "vel", "cell", "img"]:
                    rset = rgroup[d]
                    rset[...] = data[d]
            except Exception:
                OK = False
        OK = self.mpi_comm.bcast(OK)
        if not OK:
            self.pylmps.error("MFP5 ERROR: Writing restart for stage %s failed!" % stagename)
            raise IOError
        return

    ## TODO !!! fix this

    def add_bondtab(self, stage, nbondsmax, bond_tab=None, bond_order=None):
        """generates a bondtab/bondorder entry in the trajectory group of the current stage for ReaxFF

        Args:
            stage (string): name of the current stage
            nbondsmax (int): size of the tables
            bond_tab (list) : bond table
            bond_order (list) : bond order
        """
        if self.is_master:
            st = self.h5file[stage]
            traj = st["traj"]
            bondtab = traj.require_dataset(
                "bondtab",
                shape=(1, nbondsmax, 2),
                maxshape=(None, nbondsmax, 2),
                chunks=(1, nbondsmax, 2),
                dtype="int32",
            )
            bondord = traj.require_dataset(
                "bondord",
                shape=(1, nbondsmax),
                maxshape=(None, nbondsmax),
                chunks=(1, nbondsmax),
                dtype="float32",
            )
            if bond_tab is not None and bond_order is not None:
                bondtab[...] = bond_tab
                bondord[...] = bond_order
        return
