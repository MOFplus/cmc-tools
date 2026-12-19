"""
             traj addon

RS 2020: an addon to attach a trajectory source to a mol object

you can advance a frame or pick a selected frame, define a source (should be essentially a numpy xyz array with proper size
and potentially a cell array)

supports also the writing to a trajectory file (just a concatenation ... use pdb if possible .. mfpx does not support trajectories)

RS 2024: make this addon mpi tolerant for source=mpf5 (mfp5io is already parallel).

"""

from dataclasses import dataclass, field
import numpy as np
import h5py


@dataclass(kw_only=True)
class FrameData:
    # This should probably be defined in mfp5io
    xyz: np.ndarray | None = field(default=None)
    cell: np.ndarray | None = field(default=None)
    img: np.ndarray | None = field(default=None)
    vel: np.ndarray | None = field(default=None)
    forces: np.ndarray | None = field(default=None)
    charges: np.ndarray | None = field(default=None)
    stress: np.ndarray | None = field(default=None)


# TODO: Ensure file is always closed in the end!
class traj:
    """Get data from the mfp5 file format"""

    # taken from pylmps
    bcond_map_num2word = {0: "non", 1: "iso", 2: "aniso", 3: "tri"}
    bcond_map_word2num = {v: k for k, v in bcond_map_num2word.items()}

    def __init__(self, mol, fname: str, stage: str, start_frame: int = 0, step: int = 1):
        # WARN: The handling of step is a bit ambigious across the class!
        self._mol = mol
        self.fname: str = fname
        self.stage: str = stage
        self.step: int = step

        self.file_handle: h5py.File = h5py.File(fname)
        self.traj_group: h5py.Group

        self.frame_properties: list[str] = []

        self.frame_id: int = start_frame - 1
        self.max_frame: int = 0
        self.variable_cell = False

        self.timestep: float
        self.frame_writeout_step: int
        self.bcond: int

        # start up
        self._read_mfp5()
        return

    def __iter__(self):
        return self

    def __next__(self) -> FrameData:
        if self.frame_id < self.max_frame:
            self.frame_id += self.step
            return self.get_frame_data()
        else:
            raise StopIteration

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.close()
        return None

    def __getitem__(self, idx):
        if type(idx) is int:
            return self.get_frame_data(idx)
        elif type(idx) is slice:
            if idx.step is None:
                step = self.step
            else:
                step = idx.step
            return self.get_frame_data(idx.start, idx.stop, step)
        else:
            raise ValueError("Invalid indexing")

    def close(self) -> None:
        self.file_handle.close()
        return None

    def get_frame_data(
        self,
        frame_id: int | None = None,
        stop_id: int | None = None,
        step: int | None = None,
    ) -> FrameData:
        # TODO: Do we need to assert indexing bounds? (Not default numpy behavior!)
        if frame_id is None:
            frame_id = self.frame_id

        frame_data = FrameData()
        for data_type in self.frame_properties:
            if (stop_id is None) and (step is None):
                data: np.ndarray = np.array(self.traj_group[data_type][frame_id])  # type: ignore
            else:
                data: np.ndarray = np.array(self.traj_group[data_type][frame_id:stop_id:step])  # type: ignore
            setattr(frame_data, data_type, data)

        return frame_data

    def read_frame(self):
        try:
            return self.__next__()
        except StopIteration:
            return FrameData

    def dump(
        self,
        frame_id: int = 0,
        stop_id: int | None = None,
        step: int = 1,
        file: str = "dump.xyz",
    ) -> None:
        """Dump trajectory in ASCII"""
        if stop_id is None:
            stop_id = self.max_frame

        mol = self._mol
        elems = mol.get_elems()
        natoms = mol.get_natoms()

        with open(file, "w") as f:
            for frame in range(frame_id, stop_id, step):
                xyz = self.traj_group["xyz"][frame]

                header = ""
                if mol.periodic:
                    header += (
                        'Lattice="%12.6f %12.6f %12.6f %12.6f %12.6f %12.6f %12.6f %12.6f %12.6f" '
                        % tuple(mol.cell.ravel())
                    )
                header += "Properties=species:S:1:pos:R:3"
                f.write("%d\n" % mol.natoms)
                f.write(header)
                f.write("\n")
                for i in range(natoms):
                    f.write(
                        "%2s %12.8f %12.8f %12.8f\n"
                        % (elems[i].capitalize(), xyz[i, 0], xyz[i, 1], xyz[i, 2])
                    )
        return None

    def _read_mfp5(self) -> None:
        stage_group: h5py.Group = self.file_handle[self.stage]  # type: ignore
        self.traj_group = stage_group["traj"]  # type: ignore
        self.max_frame = self.traj_group["xyz"].shape[0]  # type: ignore
        self.frame_properties = list(self.traj_group.keys())

        self.frame_writeout_step: int = stage_group.attrs["tnstep"]  # type: ignore
        self.timestep: int = stage_group.attrs["timestep"]  # type: ignore

        bcond_keyword: str = stage_group.attrs["bcond"]  # type: ignore
        self.bcond = self.bcond_map_word2num[bcond_keyword]

        if "cell" in self.frame_properties:
            self.variabale_cell = True
        return
