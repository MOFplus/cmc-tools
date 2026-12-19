from __future__ import annotations
from dataclasses import dataclass, field, Field, fields
from typing import Any, Type, Callable, TYPE_CHECKING
from abc import ABC
from warnings import deprecated

import numpy as np

from molsys.util.misc import argsorted
from molsys.util.images import images
import molsys.util.unit_cell

if TYPE_CHECKING:
    import molsys.mol

import logging

logger = logging.getLogger("molsys.mfpxIO")
logger.setLevel(logging.ERROR)


__MFPX_VERSION__ = "2.1"


@dataclass(kw_only=True)
class GenericType(ABC):
    pass


@dataclass(kw_only=True)
class XYZ_type(GenericType):
    """This class defines the information and parsing related to the mfpx type xyz file

    The order of attributes carries over to the order in the file.
    Each field with a default of "None" is considered optional.
    Each field needs to provide the following information in the metadata dict:
        ncol: number of coloums in file (reading/writing)
        line_converter: function that converts the relevant part of the line into the approriate data types (reading)
        line_formatter: reverse to line_converter data -> str per line (writing)
        init: values to initalize depending on number of atoms (for examples see below) (reading)
        to_mol: how to transfer the information of the attribute to the mol object (reading)
        from_mol: how to get the relvant info from mol into the attribute (writing)
    """

    atom_ids: np.ndarray[tuple[int], np.dtype[np.int64]] = field(
        metadata={
            "ncol": 1,
            "line_converter": lambda x: int(x),
            "line_formatter": lambda x: f"{x:3d} ",
            "init": lambda x: np.zeros(x, dtype=np.int64),
            "to_mol": lambda slf, mol: mol.set_natoms(len(slf)),
            "from_mol": lambda mol: np.arange(1, mol.get_natoms() + 1, dtype=np.int64),
        }
    )
    elements: list[str] = field(
        metadata={
            "ncol": 1,
            "line_converter": lambda x: str(x),
            "line_formatter": lambda x: f"{x:3s} ",
            "init": lambda x: [""] * x,
            "to_mol": lambda slf, mol: mol.set_elems(slf),
            "from_mol": lambda mol: mol.get_elems(),
        }
    )
    coordinates: np.ndarray[tuple[int, int], np.dtype[np.float64]] = field(
        metadata={
            "ncol": 3,
            "line_converter": lambda x: np.array(list(map(float, x)), dtype=np.float64),
            "line_formatter": lambda x: f"{x[0]:12.6f}{x[1]:12.6f}{x[2]:12.6f}   ",
            "init": lambda x: np.zeros((x, 3), dtype=np.float64),
            "to_mol": lambda slf, mol: mol.set_xyz(slf),
            "from_mol": lambda mol: mol.get_xyz(),
        }
    )
    atomic_charges: np.ndarray[tuple[int], np.dtype[np.float64]] | None = field(
        default=None,
        metadata={
            "ncol": 1,
            "line_converter": lambda x: float(x),
            "line_formatter": lambda x: f"{x:12.8f} ",
            "init": lambda x: np.zeros(x, dtype=np.float64),
            "to_mol": lambda slf, mol: mol.set_charges(atomic_charges=slf),  # TODO: May need method
            "from_mol": lambda mol: mol.get_charges(),
        },
    )
    molecule_ids: np.ndarray[tuple[int], np.dtype[np.int64]] | None = field(
        default=None,
        metadata={
            "ncol": 1,
            "line_converter": lambda x: int(x),
            "line_formatter": lambda x: f"{x:3d} ",
            "init": lambda x: np.zeros(x, dtype=np.int64),
            "to_mol": lambda slf, mol: mol.set_molids(slf),
            "from_mol": lambda mol: mol.get_molids(),
        },
    )
    atom_types: list[str] = field(
        metadata={
            "ncol": 1,
            "line_converter": lambda x: str(x),
            "line_formatter": lambda x: f"{x:24s} ",
            "init": lambda x: [""] * x,
            "to_mol": lambda slf, mol: mol.set_atypes(slf),
            "from_mol": lambda mol: mol.get_atypes(),
        }
    )
    fragment_names: list[str] = field(
        metadata={
            "ncol": 1,
            "line_converter": lambda x: str(x),
            "line_formatter": lambda x: f"{x:16s} ",
            "init": lambda x: [""] * x,
            "to_mol": lambda slf, mol: mol.set_fragtypes(slf),
            "from_mol": lambda mol: mol.get_fragtypes(),
        }
    )
    fragment_ids: np.ndarray[tuple[int], np.dtype[np.int64]] = field(
        metadata={
            "ncol": 1,
            "line_converter": lambda x: int(x),
            "line_formatter": lambda x: f"{x:5d} ",
            "init": lambda x: np.zeros(x, dtype=np.int64),
            "to_mol": lambda slf, mol: mol.set_fragnumbers(slf),
            "from_mol": lambda mol: mol.get_fragnumbers(),
        }
    )
    connectivities: list[list[int]] = field(
        metadata={
            "ncol": -1,
            "line_converter": lambda x: list(map(lambda y: int(y) - 1, x)),
            "line_formatter": lambda x: "".join([f"{i + 1:5d} " for i in x]),
            "init": lambda x: [[0]] * x,
            "to_mol": lambda slf, mol: mol.set_conn(slf),
            "from_mol": lambda mol: mol.get_conn(),
        }
    )


@dataclass(kw_only=True)
class Topo_type(GenericType):
    atom_ids: np.ndarray[tuple[int], np.dtype[np.int64]] = field(
        metadata={
            "ncol": 1,
            "line_converter": lambda x: int(x),
            "line_formatter": lambda x: f"{x:3d} ",
            "init": lambda x: np.zeros(x, dtype=np.int64),
            "to_mol": lambda slf, mol: mol.set_natoms(len(slf)),
            "from_mol": lambda mol: np.arange(1, mol.get_natoms() + 1, dtype=np.int64),
        }
    )
    elements: list[str] = field(
        metadata={
            "ncol": 1,
            "line_converter": lambda x: str(x),
            "line_formatter": lambda x: f"{x:3s} ",
            "init": lambda x: [""] * x,
            "to_mol": lambda slf, mol: mol.set_elems(slf),
            "from_mol": lambda mol: mol.get_elems(),
        }
    )
    coordinates: np.ndarray[tuple[int, int], np.dtype[np.float64]] = field(
        metadata={
            "ncol": 3,
            "line_converter": lambda x: np.array(list(map(float, x)), dtype=np.float64),
            "line_formatter": lambda x: f"{x[0]:12.6f}{x[1]:12.6f}{x[2]:12.6f}   ",
            "init": lambda x: np.zeros((x, 3), dtype=np.float64),
            "to_mol": lambda slf, mol: mol.set_xyz(slf),
            "from_mol": lambda mol: mol.get_xyz(),
        }
    )
    atom_types: list[str] = field(
        metadata={
            "ncol": 1,
            "line_converter": lambda x: str(x),
            "line_formatter": lambda x: f"{x:24s} ",
            "init": lambda x: [""] * x,
            "to_mol": lambda slf, mol: mol.set_atypes(slf),
            "from_mol": lambda mol: mol.get_atypes(),
        }
    )

    @staticmethod
    def _read_conn_line(line: list[str]) -> list[tuple[int, int]]:
        info: list[tuple[int, int]] = []
        for num in line:
            conn_id, image_id = num.split("/")
            info.append((int(conn_id), int(image_id)))
        return info

    @staticmethod
    def _format_conn_line(info: list[tuple[int, int]]) -> str:
        line_str: str = ""
        for atom_id, image_id in info:
            line_str += f" {atom_id + 1:5d}/{image_id}"
        return line_str

    @staticmethod
    def _set_conn_info(conn_info: list[list[tuple[int, int]]], mol: molsys.mol) -> None:
        conn = []
        pconn = []
        pimages = []

        for i, line_info in enumerate(conn_info):
            conn.append([])
            pconn.append([])
            pimages.append([])
            for atom_id, image_id in line_info:
                conn[i].append(atom_id - 1)
                pconn[i].append(images[image_id])
                pimages[i].append(image_id)

        mol.set_conn(conn)
        mol.set_pconn(pconn)
        mol.set_pimages(pimages)
        return

    @staticmethod
    def _get_conn_from_mol(mol: molsys.mol) -> list[list[tuple[int, int]]]:
        conn = mol.get_conn()
        pimages = mol.get_pimages()

        conn_info: list[list[tuple[int, int]]] = []
        for atom in range(len(conn)):
            conn_info.append([])
            for conn_id, image_id in zip(conn[atom], pimages[atom]):
                conn_info[atom].append((conn_id, image_id))
        return conn_info

    connectivities: list[list[int]] = field(
        metadata={
            "ncol": -1,
            "line_converter": _read_conn_line,
            "line_formatter": _format_conn_line,
            "init": lambda x: [[(0, 0)]] * x,
            "to_mol": _set_conn_info,
            "from_mol": _get_conn_from_mol,
        }
    )


@dataclass(kw_only=True)
class BB_type(XYZ_type):
    pass


@dataclass(kw_only=True)
class HeaderKeyword:
    """Stores info related to a single keyword in the mfpx header

    Args:
        keyword: keyword as stated in the mfpx file
        read_form_file: Function to parse the arguments after the keyword
        cast_to_mol: Function to parse information to mol object
        get_form_mol: Function to get relevant information from mol object (or other sources)
        write_to_file: Function to create string line in header
        cast: if to cast info to mol (defaults to True)
        write_out: if to write info to file (e.g. if multiple formats are support only one needs to be written out, but all need to be read in)
        value: Value accociated with the keyword, defaults to None
    """

    keyword: str
    read_from_file: Callable
    cast_to_mol: Callable
    get_from_mol: Callable
    write_to_file: Callable
    cast: bool = field(default=True)
    write_out: bool = field(default=True)
    is_bb: bool = field(default=False)
    is_topo: bool = field(default=False)
    value: Any = field(default=None)

    def set_value(self, new_value: Any) -> None:
        self.value = new_value
        return None

    def get_value(self) -> Any:
        return self.value


class HeaderInfo:
    """A collection of HeaderKeywords.
    The needed callables are specified in this class.
    """

    def __init__(self) -> None:
        self.subtype: HeaderKeyword = HeaderKeyword(
            keyword="type",
            read_from_file=self._read_subtype_from_file,
            cast_to_mol=self._cast_subtype_to_mol,
            get_from_mol=self._get_subtype_from_mol,
            write_to_file=self._write_subtype_to_file,
        )
        self.version: HeaderKeyword = HeaderKeyword(
            keyword="version",
            read_from_file=self._read_version_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_version_from_mol,
            write_to_file=self._write_version_to_file,
            cast=False,
        )
        self.cellvect: HeaderKeyword = HeaderKeyword(
            keyword="cellvect",
            read_from_file=self._read_cellvect_from_file,
            cast_to_mol=self._cast_cellvect_to_mol,
            get_from_mol=self._get_cellvect_from_mol,
            write_to_file=self._write_cellvect_to_file,
        )
        self.cell: HeaderKeyword = HeaderKeyword(
            keyword="cell",
            read_from_file=self._read_cell_from_file,
            cast_to_mol=self._cast_cell_to_mol,
            get_from_mol=self._dummy,
            write_to_file=self._dummy,
            write_out=False,  # only write out in cellvect format
        )
        self.orient: HeaderKeyword = HeaderKeyword(
            keyword="orient",
            read_from_file=self._read_orient_from_file,
            cast_to_mol=self._cast_orient_to_mol,
            get_from_mol=self._get_orient_from_mol,
            write_to_file=self._write_orient_to_file,
        )
        self.origin: HeaderKeyword = HeaderKeyword(
            keyword="origin",
            read_from_file=self._read_origin_from_file,
            cast_to_mol=self._cast_origin_to_mol,
            get_from_mol=self._get_origin_from_mol,
            write_to_file=self._write_origin_to_file,
        )
        self.charge_method: HeaderKeyword = HeaderKeyword(
            keyword="charge",
            read_from_file=self._read_charge_method_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_charge_method_from_mol,
            write_to_file=self._write_charge_method_to_file,
            cast=False,
        )
        self.bbcenter: HeaderKeyword = HeaderKeyword(
            keyword="bbcenter",
            read_from_file=self._read_bbcenter_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_bbcenter_from_mol,
            write_to_file=self._write_bbcenter_to_file,
            cast=False,
            is_bb=True,
        )
        self.bbconn: HeaderKeyword = HeaderKeyword(
            keyword="bbconn",
            read_from_file=self._read_bbconn_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_bbconn_from_mol,
            write_to_file=self._write_bbconn_to_file,
            cast=False,
            is_bb=True,
        )
        self.bbatypes: HeaderKeyword = HeaderKeyword(
            keyword="bbatypes",
            read_from_file=self._read_bbatypes_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_bbatypes_from_mol,
            write_to_file=self._write_bbatypes_to_file,
            cast=False,
            is_bb=True,
        )
        #         self.systrekey: HeaderKeyword = HeaderKeyword(
        #             keyword="topo_systrekey",
        #             read_from_file=self._read_systrekey_from_file,
        #             cast_to_mol=self._dummy,
        #             get_from_mol=self._get_systrekey_from_mol,
        #             write_to_file=self._write_systrekey_to_file,
        #             cast=False,
        #             is_topo=True,
        #         )
        #         self.RCSRname: HeaderKeyword = HeaderKeyword(
        #             keyword="topo_RCSRname",
        #             read_from_file=self._read_RCSRname_from_file,
        #             cast_to_mol=self._dummy,
        #             get_from_mol=self._get_RCSRname_from_mol,
        #             write_to_file=self._write_RCSRname_to_file,
        #             cast=False,
        #             is_topo=True,
        #         )
        self.spgr: HeaderKeyword = HeaderKeyword(
            keyword="topo_spgr",
            read_from_file=self._read_spgr_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_spgr_from_mol,
            write_to_file=self._write_spgr_to_file,
            cast=False,
            is_topo=True,
        )
        self.coord_seq: HeaderKeyword = HeaderKeyword(
            keyword="topo_coord_seq",
            read_from_file=self._read_coord_seq_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_coord_seq_from_mol,
            write_to_file=self._write_coord_seq_to_file,
            cast=False,
            is_topo=True,
        )
        self.transitivity: HeaderKeyword = HeaderKeyword(
            keyword="topo_transitivity",
            read_from_file=self._read_transitivity_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_transitivity_from_mol,
            write_to_file=self._write_transitivity_to_file,
            cast=False,
            is_topo=True,
        )
        self.emapping: HeaderKeyword = HeaderKeyword(
            keyword="topo_emapping",
            read_from_file=self._read_emapping_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_emapping_from_mol,
            write_to_file=self._write_emapping_to_file,
            cast=False,
            is_topo=True,
        )
        self.colnames: HeaderKeyword = HeaderKeyword(
            keyword="colnames",
            read_from_file=self._read_colnames_from_file,
            cast_to_mol=self._dummy,
            get_from_mol=self._get_colnames_from_GenericType,
            write_to_file=self._write_colnames_to_file,
            cast=False,  # do not put this info into the mol object
            value=["use defaults"],
        )
        return None

    def generate_attr_dict_map(self) -> dict[str, HeaderKeyword]:
        """Map the name of the attribute to the pointer of the attribute object"""
        raw_attrs: dict[str, Any] = vars(self)
        mapper: dict[str, HeaderKeyword] = {}
        for value in raw_attrs.values():
            if type(value) is HeaderKeyword:
                mapper[value.keyword] = value

        return mapper

    def _dummy(self, *args, **kwargs) -> None:
        raise IOError("You should not be here! Did you forget to set `cast=False`?")

    def _read_subtype_from_file(self, args: list[str]) -> str:
        file_subtype = args[0]
        self.subtype.set_value(file_subtype)
        return file_subtype

    def _cast_subtype_to_mol(self, mol: molsys.mol, *args, **kwargs) -> str:
        subtype = self.subtype.get_value()
        if subtype == "topo":
            mol.is_topo = True
        elif subtype == "xyz":
            mol.is_xyz = True
        elif subtype == "bb":
            mol.is_bb = True
        else:
            raise IOError(f"{subtype} is not a known subtype of mfpx file!")
        # TODO: Check available GenericType classes instead of manual if else?
        return subtype

    def _get_subtype_from_mol(self, mol: molsys.mol, *args, **kwargs) -> str:
        file_subtype: str = ""
        if mol.is_topo:
            file_subtype = "topo"
        elif mol.is_bb:
            file_subtype = "bb"
        else:
            file_subtype = "xyz"

        self.subtype.set_value(file_subtype)
        return file_subtype

    def _write_subtype_to_file(self) -> str:
        keyword_string = f"# {self.subtype.keyword} {self.subtype.get_value()}\n"
        return keyword_string

    def _read_version_from_file(self, args: list[str]) -> str:
        version = args[0]
        assert len(version.split(".")) == 2, "Version must be in the format mayor.minor"
        self.version.set_value(version)
        return version

    def _get_version_from_mol(self, mol: molsys.mol, *args, **kwargs) -> str:
        self.version.set_value(__MFPX_VERSION__)
        return __MFPX_VERSION__

    def _write_version_to_file(self) -> str:
        keyword_string = f"# {self.version.keyword} {self.version.get_value()}\n"
        return keyword_string

    def _read_cellvect_from_file(
        self, args: list[str]
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        cell_vector = np.zeros((3, 3), dtype=np.float64)
        _id: int
        num: str

        for _id, num in enumerate(args):
            i = _id // 3
            j = _id % 3
            cell_vector[i][j] = float(num)

        self.cellvect.set_value(cell_vector)
        return cell_vector

    def _cast_cellvect_to_mol(
        self, mol: molsys.mol, *args, **kwargs
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        cellvect = self.cellvect.get_value()
        mol.set_cell(cell=cellvect)
        return cellvect

    def _get_cellvect_from_mol(
        self, mol: molsys.mol, *args, **kwargs
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]] | None:
        if mol.periodic is True:
            value = mol.get_cell()
            self.cellvect.set_value(value)
        else:
            value = None
            self.cellvect.set_value(value)
        return value

    def _write_cellvect_to_file(self, *args, **kwargs) -> str:
        data_raw: list[float] = self.cellvect.get_value().flatten().tolist()
        data: list[str] = list(map(str, data_raw))
        keyword_string = f"# {self.cellvect.keyword} {' '.join(data)}\n"
        return keyword_string

    def _read_cell_from_file(self, args: list[str]) -> list[float]:
        cell: list[float] = list(map(float, args))
        self.cell.set_value(cell)
        return cell

    def _cast_cell_to_mol(
        self, mol: molsys.mol, *args, **kwargs
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        cell = self.cell.get_value()
        cell_vector = molsys.util.unit_cell.vectors_from_abc(cell)
        mol.set_cell(cell=cell_vector)
        return cell_vector

    def _read_colnames_from_file(self, args: list[str]) -> list[str]:
        self.colnames.set_value(args)
        return args

    def _get_colnames_from_GenericType(
        self, generic_type: GenericType, *args, **kwargs
    ) -> list[str]:
        colnames: list[str] = []
        for _field in fields(generic_type):
            name = _field.name
            value = getattr(generic_type, name)
            if value is not None:
                colnames.append(name)
        self.colnames.set_value(colnames)
        return colnames

    def _write_colnames_to_file(self) -> str:
        keyword_string = f"# {self.colnames.keyword} " + " ".join(self.colnames.get_value()) + "\n"
        return keyword_string

    def _read_orient_from_file(self, args: list[str]) -> list[int]:
        orientation = list(map(int, args))
        self.orient.set_value(orientation)
        return orientation

    def _cast_orient_to_mol(self, mol: molsys.mol, *args, **kwargs) -> list[int]:
        orientation = self.orient.get_value()
        mol.orientation = orientation
        return orientation

    def _get_orient_from_mol(self, mol: molsys.mol, *args, **kwargs) -> None | list[int]:
        value = None
        if hasattr(mol, "orientation"):
            value = mol.orientation
            self.orient.set_value(value)
        else:
            self.orient.set_value(value)
        return value

    def _write_orient_to_file(self, *args, **kwargs) -> str:
        data = self.orient.get_value()
        data_str = list(map(str, data))
        keyword_string = f"# {self.orient.keyword} {' '.join(data_str)}\n"
        return keyword_string

    def _read_origin_from_file(self, args: list[str]) -> str:
        self.origin.set_value(args[0])
        return args[0]

    def _cast_origin_to_mol(self, mol: molsys.mol, *args, **kwargs) -> str:
        origin = self.origin.get_value()
        mol.set_origin(origin=origin)
        return origin

    def _get_origin_from_mol(self, mol: molsys.mol, *args, **kwargs) -> str | None:
        origin = mol.get_origin()
        self.origin.set_value(origin)
        return origin

    def _write_origin_to_file(self, *args, **kwargs) -> str:
        origin = self.origin.get_value()
        keyword_string = f"# {self.origin.keyword} {origin}\n"
        return keyword_string

    def _read_charge_method_from_file(self, args: list[str]) -> str:
        self.charge_method.set_value(args[0])
        return args[0]

    @deprecated(
        "Messes with the correct load order for charge addon (needs to be after natoms is known)"
    )
    def _cast_charge_method_to_mol(self, mol: molsys.mol, *args, **kwargs) -> str:
        charge_method = self.charge_method.get_value()
        if "charge" not in mol.loaded_addons:
            mol.addon("charge")

        mol.charge.method = charge_method
        return charge_method

    def _get_charge_method_from_mol(self, mol: molsys.mol, *args, **kwargs) -> str | None:
        if "charge" not in mol.loaded_addons:
            charge_method = None
        else:
            charge_method = mol.charge.method
        self.charge_method.set_value(charge_method)
        return charge_method

    def _write_charge_method_to_file(self, *args, **kwargs) -> str:
        charge_method = self.charge_method.get_value()
        keyword_string = f"# {self.charge_method.keyword} {charge_method}\n"
        return keyword_string

    def _read_bbcenter_from_file(
        self, args: list[str]
    ) -> dict[str, str | np.ndarray[tuple[int], np.dtype[np.float64]]]:
        data: dict[str, str | np.ndarray[tuple[int], np.dtype[np.float64]]] = {}
        data["center_type"] = args[0]
        if args[0] == "special":
            data["center_xyz"] = np.array([float(i) for i in args[1:4]])
        self.bbcenter.set_value(data)
        return data

    def _get_bbcenter_from_mol(
        self, mol: molsys.mol, *args, **kwargs
    ) -> None | dict[str, str | np.ndarray[tuple[int], np.dtype[np.float64]]]:
        if mol.is_bb is False:
            self.bbcenter.set_value(None)
            return None

        data: dict[str, str | np.ndarray[tuple[int], np.dtype[np.float64]]] | None = {}
        if mol.bb.center_type is None:
            data = None
        elif mol.bb.center_type == "speical":
            data["center_type"] = mol.bb.center_type
            data["center_xyz"] = mol.bb.center_xyz
        else:
            data["center_type"] = mol.bb.center_type

        self.bbcenter.set_value(data)
        return data

    def _write_bbcenter_to_file(self, *args, **kwargs) -> str:
        data = self.bbcenter.get_value()
        if "center_xyz" in data.keys():
            data_str = list(map(str, data["center_xyz"]))
        else:
            data_str = [""]
        keyword_string = f"# {self.bbcenter.keyword} {data['center_type']} {' '.join(data_str)}\n"
        return keyword_string

    def _read_bbconn_from_file(
        self,
        args: list[str],
    ) -> dict[str, list[int] | list[list[int]]]:
        data: dict[str, list[int] | list[list[int]]] = {}

        connector = []
        connector_atoms = []
        connector_types = []
        contype_count = 0
        for conn in args:
            if conn == "/":
                contype_count += 1
            else:
                ss = conn.split("*")  # ss[0] is the dummy neighbors, ss[1] is the connector atom
                if len(ss) > 2:
                    raise IOError("This is not a proper BB file, convert with script before!")
                elif len(ss) < 2:  # neighbor == connector
                    ss *= 2
                stt = ss[0].split(",")
                connector.append(int(ss[1]) - 1)
                connector_types.append(contype_count)
                connector_atoms.append((np.array([int(i) for i in stt]) - 1).tolist())

        data["connector"] = connector
        data["connector_atoms"] = connector_atoms
        data["connector_types"] = connector_types
        self.bbconn.set_value(data)
        return data

    def _get_bbconn_from_mol(
        self, mol: molsys.mol, *args, **kwargs
    ) -> dict[str, list[int] | list[list[int]]]:
        data: dict[str, list[int] | list[list[int]]] = {}
        data["connector"] = mol.bb.connector
        data["connector_atoms"] = mol.bb.connector_atoms
        data["connector_types"] = mol.bb.connector_types
        self.bbconn.set_value(data)
        return data

    def _write_bbconn_to_file(self, *args, **kwargs) -> str:
        data = self.bbconn.get_value()

        argsorted_type = argsorted(data["connector_types"])

        connectors_type_list: list[int] = []
        connector_atoms_list: list[list[int]] = []
        connectors_list: list[int] = []
        for idx in argsorted_type:
            connectors_type_list.append(data["connector_types"][idx])
            connector_atoms_list.append(sorted(data["connector_atoms"][idx]))
            connectors_list.append(data["connector"][idx])

        connectors_type: np.ndarray[tuple[int], np.dtype[np.int64]] = np.array(connectors_type_list)
        connector_atoms: np.ndarray[tuple[int, int], np.dtype[np.int64]] = np.array(
            connector_atoms_list
        )
        connectors: np.ndarray[tuple[int], np.dtype[np.int64]] = np.array(connectors_list)

        max_conn_atom_id: int = connector_atoms.max() + 1

        # sort by connector atoms after connectors' types
        type_sort_priority: np.ndarray[tuple[int], np.dtype[np.int64]] = (
            max_conn_atom_id * connectors_type
        )
        # each set of atoms is offset by its respective type prio
        connector_atoms_priority: np.ndarray[tuple[int, int], np.dtype[np.int64]]
        connector_atoms_priority = connector_atoms + type_sort_priority[:, np.newaxis]

        sorted_idx_conn_atoms = argsorted(connector_atoms_priority)
        connector_atoms_list = [list(connector_atoms[idx]) for idx in sorted_idx_conn_atoms]
        connectors_list = [int(connectors[idx]) for idx in sorted_idx_conn_atoms]

        # make bbcon line
        connstrings = ""
        ctype = 0
        for i, conn_atoms in enumerate(connector_atoms_list):
            if connectors_type[i] != ctype:
                ctype += 1
                connstrings += "/ "  # ctypes sep
            for atom in conn_atoms:
                connstrings = connstrings + str(atom + 1) + ","  # connector_atoms sep
            connstrings = connstrings[0:-1] + "*" + str(connectors[i] + 1) + " "

        keyword_string = f"# {self.bbconn.keyword} {connstrings}\n"
        return keyword_string

    def _read_bbatypes_from_file(
        self,
        args: list[str],
    ) -> dict[str, list[str]]:
        data: dict[str, list[str]] = {}
        data["connector_atypes"] = args
        self.bbatypes.set_value(data)
        return data

    def _get_bbatypes_from_mol(
        self,
        mol: molsys.mol,
        *args,
        **kwargs,
    ) -> dict[str, list[str]] | None:
        data: dict[str, list[str]] | None = None
        if mol.bb.connector_atypes is None:
            self.bbatypes.set_value(data)
        else:
            data = {}
            data["connector_atypes"] = mol.bb.connector_atypes
            self.bbatypes.set_value(data)
        return data

    def _write_bbatypes_to_file(self, *args, **kwargs) -> str:
        data = self.bbatypes.get_value()
        keyword_string = f"# {self.bbconn.keyword} {data['connector_atypes']}\n"
        return keyword_string

    def _read_systrekey_from_file(
        self,
        args: list[str],
    ) -> dict[str, str]:
        data: dict[str, str] = {}
        data["skey"] = " ".join(args)
        return data

    def _get_systrekey_from_mol(
        self,
        mol: molsys.mol,
        *args,
        **kwargs,
    ) -> dict[str, str] | None:
        data: dict[str, str] = {}
        key = mol.topo.systrekey
        if key is None:
            return key
        data["skey"] = key
        return data

    def _write_systrekey_to_file(self, *args, **kwargs) -> str:
        data = self.systrekey.get_value()
        keyword_string = f"# {self.systrekey.keyword} {data['skey']}"
        return keyword_string

    def _read_RCSRname_from_file(
        self,
        args: list[str],
    ) -> dict[str, str]:
        data: dict[str, str] = {}
        data["RCSRname"] = args[0]
        return data

    def _get_RCSRname_from_mol(
        self,
        mol: molsys.mol,
        *args,
        **kwargs,
    ) -> dict[str, str] | None:
        data: dict[str, str] = {}
        value = mol.topo.RCSRname
        if value is None:
            return value
        data["RCSRname"] = value
        return data

    def _write_RCSRname_to_file(self, *args, **kwargs) -> str:
        data = self.RCSRname.get_value()
        keyword_string = f"# {self.RCSRname.keyword} {data['RCSRname']}"
        return keyword_string

    def _read_spgr_from_file(
        self,
        args: list[str],
    ) -> dict[str, str]:
        data: dict[str, str] = {}
        data["spgr"] = args[0]
        return data

    def _get_spgr_from_mol(
        self,
        mol: molsys.mol,
        *args,
        **kwargs,
    ) -> dict[str, str] | None:
        data: dict[str, str] = {}
        value = mol.topo.spgr
        if value is None:
            return value
        data["spgr"] = value
        return data

    def _write_spgr_to_file(self, *args, **kwargs) -> str:
        data = self.spgr.get_value()
        keyword_string = f"# {self.spgr.keyword} {data['spgr']}"
        return keyword_string

    def _read_coord_seq_from_file(
        self,
        args: list[str],
    ) -> dict[str, str]:
        data: dict[str, str] = {}
        data["coord_seq"] = " ".join(args)
        return data

    def _get_coord_seq_from_mol(
        self,
        mol: molsys.mol,
        *args,
        **kwargs,
    ) -> dict[str, str] | None:
        data: dict[str, str] = {}
        value = mol.topo.coord_seq
        if value is None:
            return value
        data["coord_seq"] = value
        return data

    def _write_coord_seq_to_file(self, *args, **kwargs) -> str:
        data = self.coord_seq.get_value()
        keyword_string = f"# {self.coord_seq.keyword} {data['coord_seq']}"
        return keyword_string

    def _read_transitivity_from_file(
        self,
        args: list[str],
    ) -> dict[str, str]:
        data: dict[str, str] = {}
        data["transitivity"] = " ".join(args)
        return data

    def _get_transitivity_from_mol(
        self,
        mol: molsys.mol,
        *args,
        **kwargs,
    ) -> dict[str, str] | None:
        data: dict[str, str] = {}
        value = mol.topo.transitivity
        if value is None:
            return value
        data["transitivity"] = value
        return data

    def _write_transitivity_to_file(self, *args, **kwargs) -> str:
        data = self.transitivity.get_value()
        keyword_string = f"# {self.transitivity.keyword} {data['transitivity']}"
        return keyword_string

    def _read_emapping_from_file(
        self,
        args: list[str],
    ) -> dict[str, str]:
        data: dict[str, str] = {}
        data["emapping"] = [int(i) for i in args]
        return data

    def _get_emapping_from_mol(
        self,
        mol: molsys.mol,
        *args,
        **kwargs,
    ) -> dict[str, str] | None:
        data: dict[str, str] = {}
        value = mol.topo.sk_emapping
        if value is None:
            return value
        data["emapping"] = value
        return data

    def _write_emapping_to_file(self, *args, **kwargs) -> str:
        data = self.emapping.get_value()
        keyword_string = f"# {self.emapping.keyword} {' '.join(data['emapping'])}"
        return keyword_string

# To allow reading and writing StringIO objects (eg coming from a requests call to a server)
import contextlib

# replaces all "with open(file_path, mode=)"  
def _open_src(src, mode="r"):
    if hasattr(src, "read") or hasattr(src, "write"):
        if "r" in mode:
            src.seek(0)
        return contextlib.nullcontext(src)
    return open(src, mode)

class MfpxIO:
    """Dedicated class for mfpx IO"""

    dataclass_mapper: dict[str, Type[GenericType]] = {
        "xyz": XYZ_type,
        "topo": Topo_type,
        "bb": BB_type,
    }

    def __init__(self, file_path: str) -> None:
        self.file_path: str = file_path
        self.header_info: HeaderInfo = HeaderInfo()
        self.header_keywords: dict[str, HeaderKeyword] = self.header_info.generate_attr_dict_map()
        self.container: GenericType

        self.str_to_field_map: dict[str, Field]
        self.natoms: int
        self.header_length: int
        return None

    @classmethod
    def read(cls, mol: molsys.mol, file_path: str = "", *args, **kwargs) -> GenericType:
        self = cls(file_path=file_path)
        self._read_header()
        self._read_body()
        self._cast_container_to_mol(mol=mol)
        # topo (and cromo) files carry an explicit pconn -> it must be used, otherwise
        # get_neighb_coords falls back to the closest image and multiple bonds to the
        # same vertex via different images collapse (as in the legacy reader)
        if mol.is_topo:
            mol.use_pconn = True
        mol.set_ctab_from_conn(pconn_flag=mol.use_pconn)
        mol.set_etab_from_tabs()
        self._setup_building_block_addon(mol=mol)
        self._setup_topo_addon(mol=mol)
        return self.container

    @classmethod
    def write(cls, mol: molsys.mol, file_name: str, *args, **kwargs) -> str:
        self = cls(file_path=file_name)
        self.container = self._container_from_mol(mol=mol)
        self._get_headerinfo_from_mol(mol=mol, data_container=self.container)
        self.natoms = int(mol.get_natoms())

        file_string = ""
        file_string += self._write_header()
        file_string += f"{self.natoms}\n"
        file_string += self._write_body()

        with _open_src(self.file_path, mode="w") as f:
            f.write(file_string)
        return file_string

    def _get_headerinfo_from_mol(self, mol: molsys.mol, data_container: GenericType) -> None:
        value: HeaderKeyword
        for value in vars(self.header_info).values():
            if type(value) is not HeaderKeyword:
                continue
            if value.write_out is False:
                continue
            if value.is_bb is True:
                if mol.is_bb is False:
                    continue
            if value.is_topo is True:
                if mol.is_topo is False:
                    continue
            try:
                value.get_from_mol(mol=mol, generic_type=data_container)
            except ValueError as e:
                logger.info(f"Skipping to get value for {value.keyword} due to: {e}")
                continue
        return

    def _container_from_mol(self, mol: molsys.mol) -> GenericType:
        self.header_info.subtype.get_from_mol(mol=mol)
        file_subtype = self.header_info.subtype.get_value()
        container_cls = MfpxIO.dataclass_mapper[file_subtype]
        data: dict[str, Any] = {}

        _field: Field
        value: Any
        for _field in fields(container_cls):
            key: str = _field.name
            from_mol: Callable = _field.metadata["from_mol"]
            # some properties might not be present in mol
            try:
                value = from_mol(mol)
            except (AssertionError, AttributeError):
                value = None

            data[key] = value

        return container_cls(**data)

    def _write_header(self) -> str:
        header_string: str = ""
        keyword: HeaderKeyword
        for keyword in self.header_keywords.values():
            if keyword.write_out is False:
                continue
            if keyword.get_value() is None:
                continue
            header_string += keyword.write_to_file()

        return header_string

    def _write_body(self) -> str:
        body_string = ""
        for line_num in range(self.natoms):
            body_string += self._write_body_line(line_num=line_num)

        return body_string

    def _write_body_line(self, line_num: int) -> str:
        line_string: str = ""

        _field: Field
        for _field in fields(self.container):
            name: str = _field.name
            line_formatter: Callable = _field.metadata["line_formatter"]

            values = getattr(self.container, name)
            if values is None:
                continue

            line_string += line_formatter(values[line_num])

        line_string += "\n"
        return line_string

    def _read_header(self) -> None:
        """Header lines are leading lines preceeded by a "#" """
        self.header_length = 0
        with _open_src(self.file_path) as f:
            line: str = "#"
            while line[0] == "#":
                self.header_length += 1
                line = f.readline()
                if line[0] == "#":
                    components: list[str] = line.split()
                    keyword: str = components[1]
                    args: list[str] = components[2:]

                    try:
                        attr_pointer: HeaderKeyword = self.header_keywords[keyword]
                    except KeyError as e:
                        raise Exception(
                            f"The keyword '{keyword}' is not known. Only know: {list(self.header_keywords.keys())}"
                        ) from e
                    attr_pointer.read_from_file(args=args)

            self.natoms = int(line)
        self._assert_mandatory_info()
        container_cls = MfpxIO.dataclass_mapper[self.header_info.subtype.get_value()]

        if self.header_info.colnames.get_value() == ["use defaults"]:
            self.header_info.colnames.set_value(
                self._create_default_col_names(container_cls=container_cls)
            )

        self.container, self.str_to_field_map = self._create_container_instance(
            container_cls=container_cls
        )
        return None

    def _setup_building_block_addon(self, mol: molsys.mol) -> dict[str, Any]:
        bbinfo: dict[str, Any] = {}
        data_exists = False

        keyword: HeaderKeyword
        for keyword in self.header_keywords.values():
            if keyword.is_bb is False:
                continue
            data_dict: dict[str, Any] | None = keyword.get_value()
            if data_dict is None:
                continue
            data_exists = True
            for key, value in data_dict.items():
                bbinfo[key] = value

        if data_exists:
            mol.bb.setup(**bbinfo)
        return bbinfo

    def _setup_topo_addon(self, mol: molsys.mol) -> dict[str, Any]:
        topoinfo: dict[str, Any] = {}
        data_exists = False

        keyword: HeaderKeyword
        for keyword in self.header_keywords.values():
            if keyword.is_topo is False:
                continue
            data_dict: dict[str, Any] | None = keyword.get_value()
            if data_dict is None:
                continue
            data_exists = True
            for key, value in data_dict.items():
                topoinfo[key] = value

        if data_exists:
            mol.topo.set_topoinfo(**topoinfo)
        return topoinfo

    def _assert_mandatory_info(self) -> None:
        assert self.header_info.subtype.get_value()
        assert self.natoms
        return None

    def _create_default_col_names(self, container_cls: Type[GenericType]) -> list[str]:
        col_names = []
        for _field in fields(container_cls):
            if _field.default is None:
                # Assure that charges are read if "charge" keyword is present,
                # backwards compatibility to old mfpxIO!
                if _field.name == "atomic_charges":
                    if self.header_keywords["charge"].get_value() is not None:
                        col_names.append(_field.name)

                continue
            col_names.append(_field.name)
        return col_names

    def _create_container_instance(
        self, container_cls: Type[GenericType]
    ) -> tuple[GenericType, dict[str, Field]]:
        defaults: dict[str, Any] = {}
        str_to_field_map: dict[str, Field] = {}

        _field: Field
        for _field in fields(container_cls):
            start_value = _field.metadata["init"](self.natoms)
            name = _field.name
            defaults[name] = start_value
            str_to_field_map[name] = _field

        container = container_cls(**defaults)
        return container, str_to_field_map

    def _read_body(self) -> None:
        with _open_src(self.file_path) as f:
            for i in range(self.header_length):
                next(f)

            for i in range(self.natoms):
                line = f.readline()
                self._read_body_line(nline=i, line=line)
        return None

    def _read_body_line(self, nline: int, line: str) -> None:
        """Read the info from a single line into the appropriate datastructures"""
        line_info: list[str] = line.split()

        curr_col: int = 0

        for col_name in self.header_info.colnames.get_value():
            data_field = self.str_to_field_map[col_name]

            rel_info: list[Any] | Any
            ncol = data_field.metadata["ncol"]
            if ncol == 1:
                rel_info = line_info[curr_col]
            elif ncol > 1:
                rel_info = line_info[curr_col : curr_col + ncol]
            else:
                rel_info = line_info[curr_col:None]
            try:
                typed_rel_info = data_field.metadata["line_converter"](rel_info)
            # TODO: Add more errors that can occure here!
            except ValueError as e:
                raise Exception(
                    f"Run into: {type(e)} while parsing info for '{col_name}' with line data: {rel_info}"
                ) from e

            attr_pointer = getattr(self.container, data_field.name)
            attr_pointer[nline] = typed_rel_info
            curr_col += ncol

        return None

    def _cast_container_to_mol(self, mol: molsys.mol):
        assert self.header_info.colnames.get_value() != "use defaults", (
            "Coloum name parsing failed."
        )
        # Header Info
        for attr in self.header_keywords.values():
            if attr.cast is False:
                continue
            if attr.get_value() is None:
                continue
            if attr.cast_to_mol is not None:
                attr.cast_to_mol(mol=mol)

        # Body Info
        for info_type in self.header_info.colnames.get_value():
            _field = self.str_to_field_map[info_type]
            value = getattr(self.container, _field.name)
            _field.metadata["to_mol"](value, mol)
        return None
