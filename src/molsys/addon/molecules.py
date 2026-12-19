import string
import numpy
import copy
import molsys.mol
from molsys.addon import base
from tqdm import tqdm

import os
import tempfile
# from molsys.molsys_mpi import mpiobject
# molecules module

# atm it is just those routines that are removed from the old molsys stored here as backup
import logging

logger = logging.getLogger("molsys.molecules")


class mgroup:
    """class to keep a set of groups/molecules

    any atom must be in exactly one group/molecule
    Note that we use the names molecules and groups synonymously
    """

    def __init__(self, mol):
        self.whichmol = []  # a list of length natoms -> index of the molecule
        self.mols = []  # a list of lists (length nmols) with the atom indices // OPTIONAL
        self.moltypes = []  # a list of length nmols with indices of molnames
        self.molnames = []  # a list of molnames
        self.nmols = 0  # len of moltypes/mols
        self.setup = False
        self.parent_mol = mol
        return

    def detect_molecules(self):
        """
        2026 RS

        revision: No need to detect becasue mol objects have a molid (and generate it if not)
        """
        assert (
            self.setup is False
        )  # in the future just return ... just to see if it is called twice errouneously
        self.whichmol = list(self.parent_mol.get_molids())
        # now we need to construct the other data from whichmol
        self.nmols = max(self.whichmol) + 1
        # since we do not know molnames if this is a pure mfpx file we give them for the time being all the name of the parent mol obejct
        self.molnames = [self.parent_mol.name]
        self.moltypes = int(self.nmols) * [
            0
        ]  # BFJ: without int conversion this can end up as a gt propertyarray
        # generate mols (list of lists)
        for i in range(self.nmols):
            self.mols.append([])  # nmols*[[]] does not work -> side effect
        for i, m in enumerate(self.whichmol):
            self.mols[m].append(i)
        return


    def add_molecules(self, name, n, natoms):
        """add a number of molecules to this mgroup

        this implies that the molecules have been added to the parent_mol already

        Args:
            name (string): name of the molecule
            n (integer): number of molecules to be added
            natoms (integer): number of atoms in one molecule
        """
        orig_natoms = len(self.whichmol)
        self.molnames.append(name)
        mtype = len(self.molnames) - 1
        for i in range(n):
            # add n molecules
            self.moltypes.append(mtype)
            self.mols.append(list(range(orig_natoms + i * natoms, orig_natoms + (i + 1) * natoms)))
            self.whichmol += natoms * [self.nmols + i]
        self.nmols = len(self.mols)
        assert len(self.whichmol) == self.parent_mol.natoms
        return

    def name_molecules(self, name, atypes):
        """name already detected molecules

        Args:
            name (string): name of the molecule
            atypes (list of strings): atomtypes (atype:frag) in the molecules (all atoms must be in the list)

        """
        success = False
        self.molnames.append(name)
        mtype = len(self.molnames) - 1
        for m in range(self.nmols):
            hit = True
            midx = self.mols[m]
            for i in midx:
                if (self.parent_mol.atypes[i] + "@" + self.parent_mol.fragtypes[i]) not in atypes:
                    hit = False
            if hit:
                self.moltypes[m] = mtype
                success = True
        if not success:
            # no such molecule was found .. remove name again
            self.molnames = self.molname[:-1]
        return

    def get_indices(self, mname):
        """get the indices of the atoms in the molecules with mname

        Args:
            mname (string): name of the molecule

        Returns:
            list: list of list of atom indices
        """
        assert mname in self.molnames
        mtype = self.molnames.index(mname)
        idx = []
        for i, m in enumerate(self.mols):
            if self.moltypes[i] == mtype:
                idx.append(m)
        return idx

    def make_group(self, mname, gname=None):
        if "groups" not in self.parent_mol.loaded_addons:
            self.parent_mol.addon("groups")
        if gname == None:
            gname = mname
        idx = self.get_indices(mname)
        self.parent_mol.groups.add_group(gname, "molecules", idx)
        return


class molecules(base):
    def __init__(self, mol):
        super(molecules, self).__init__(mol)
        self.mgroups = {}
        self.mgroups["molecules"] = mgroup(self._mol)
        self.mgroups["molecules"].detect_molecules()
        self.default_mgroup = "molecules"
        return

    def __call__(self):
        """
        keep deprecated call method for legacy reasons and map it onto detect_molecules'
        """
        return

    def __getattr__(self, name):
        """Overridden for temporary back compatibility

        Since both, pydlpoly and pylmps rely on mol.molecules.[lots of attributes], we map here
        the attributes of the default molecule group to the molecules instanace.
        may interfere at some point when mgroups[molecules] and this class have same named attributes
        currently this is not the case.

        Args:
            self (base): molecules instance
            name (str): attribute to be obtainde from the underlying mgroup

        Returns:
            varying: whatever the value of name is
        """
        try:
            return object.__getattribute__(self, name)
        except:
            return getattr(self.mgroups[self.default_mgroup], name)

    def add_molecule(
        self,
        newmol,
        nmols=1,
        randomize_xyz=True,
        pack=False,
        packbound=0.5,
        ff=None,
        custom_pack=False,
        sphere=None,
    ):
        """Adds a molecule to the parent mol object

        A molecules is a sub mol object that can be added to the parent system many times

        Args:
            - mol (molsys obeject): nonperiodic molecule to be added (must be ONE connected molecule)
            - randomize_xyz (boolean): defaults to True: if True randomize positions of the added molecule
            - pack (boolean): defaults to False: if True use packmol to pack (needs to be installed and in the path)
            - packbound (float): defaults to 0.5: distance in Angstrom to reduce the box for packmol filling
            - ff (None):  dummy variable added for legacy reasons - hack vanessa: False if addon shall not be set
            - custom_pack (string, optional): if given, use this string to define the box of interest
            - sphere (list of 4 float, optional): if not None pack in a spere defined as [x, y, z, r]
        """

        # temporary hook to get legacy scripts running (JK)
        if type(newmol) == type("string"):
            name = newmol
            newmol = molsys.mol.from_file(name + ".mfpx")
            if ff != False:
                newmol.addon("ff")
                newmol.ff.read(name)

        # if pack is True we first try to use packmol to generate proper xyz coords and keep them.
        if pack:
            randomize_xyz = False  # set this to False since we use packmol
            assert self._mol.get_bcond() < 3
            if sphere == None:
                # assume pydlpoly boundary conditions (orig in the center of box) -- this is what we get from MOF+
                cell = self._mol.get_cell().diagonal()
                cellh = (cell * 0.5) - packbound
                xyz = self._mol.get_xyz()
                if xyz.min() > 0:
                    box = [packbound, packbound, packbound]
                    box += (cell - packbound).tolist()
                else:
                    box = (-cellh).tolist()
                    box += cellh.tolist()
                if custom_pack == False:
                    custom_pack = ""
                else:
                    custom_pack = "\n                    " + custom_pack + "\n"
                constraint = "inside box %5.3f %5.3f %5.3f %5.3f %5.3f %5.3f %s" % (
                    tuple(box) + (custom_pack,)
                )
            else:
                constraint = "inside sphere %5.3f %5.3f %5.3f %5.3f" % tuple(sphere)
            # make a temp file and go there
            tmpd = tempfile.mkdtemp()
            cwd = os.getcwd()
            os.chdir(tmpd)
            # write parent periodic mol as xyz
            self._mol.write("self.xyz")
            # write to be added mol
            newmol.write("newmol.xyz")
            packmolf = """
                tolerance 2.0
                output final.xyz
                filetype xyz
                seed -1

                structure self.xyz
                    filetype xyz
                    number 1
                    fixed 0.0 0.0 0.0 0.0 0.0 0.0
                end structure

                structure newmol.xyz
                    filetype xyz
                    number %d
                    %s 
                end structure
            """ % (nmols, constraint)
            with open("pack.inp", "w") as packf:
                packf.write(packmolf)
            # now try to execute packmol
            print("Executing packmol ...")
            os.system("packmol <pack.inp > pack.out")
            print("Packmol finished")
            # check if final.xyz has been generated ... if not it probably failed becasue packmol is not installed or other reasons
            if os.path.isfile("final.xyz"):
                tempm = molsys.mol.from_file("final.xyz")
                pack_xyz = tempm.get_xyz()
                del tempm
                remove_files = ["self.xyz", "newmol.xyz", "pack.inp", "pack.out", "final.xyz"]
                # for f in remove_files:
                #   os.remove(tmpd+"/"+f)
                # os.rmdir(tmpd)
                print("Temporary files are in %s" % tmpd)
                logger.info("Molecules packed with packmol")
            else:
                self._mol.pprint("packing with packmol failed. Temporary files at %s" % tmpd)
                logger.warning("packing with packmol failed. Temporary files at %s" % tmpd)
                pack = False
            os.chdir(cwd)
        # TBI verify that the added molecule is really only one molecule ...
        from molsys.addon.ff import ic

        # add newmol to parent mol
        offset = self._mol.natoms - 1
        self._mol.add_nmol(newmol, nmols)
        # for i in range(nmols):
        #     if randomize_xyz:
        #         rndxyz = self._mol.get_xyz_from_frac(numpy.random.uniform(0,1,(3,)))
        #         self._mol.add_mol(newmol,translate=rndxyz)
        #     else:
        #         self._mol.add_mol(newmol)
        # now add to mgroups
        for mg in self.mgroups:
            self.mgroups[mg].add_molecules(newmol.name, nmols, newmol.natoms)
        # if parent mol has a ff then the newmol needs it too
        if "ff" in self._mol.loaded_addons:
            assert "ff" in newmol.loaded_addons, "Added molecule object needs to have a ff setup"
            ### par update
            print("Found a force field in parent mol .. updating ff parameters")
            for k in newmol.ff.par.keys():
                self._mol.ff.par[k].update(newmol.ff.par[k])
            logger.info("ff information of molecule %s read in" % (newmol.name,))
            ### ric_type update
            temp_ric_type = copy.copy(newmol.ff.ric_type)
            for k in temp_ric_type.keys():
                print("Updating ric type %s" % (k,))
                for moli in range(nmols):
                    for i in range(len(temp_ric_type[k])):
                        # get attributes of ric
                        atrs = temp_ric_type[k][i].__dict__
                        rictype = []
                        for j in range(len(temp_ric_type[k][i])):
                            rictype.append(
                                temp_ric_type[k][i][j] + offset + (moli * newmol.natoms) + 1
                            )
                        if rictype != []:
                            new_ric = ic(rictype)
                            for a in atrs.keys():
                                if (a != "used") and (a != "type"):
                                    new_ric.__dict__[a] = atrs[a]
                            self._mol.ff.ric_type[k] += [new_ric]
                    self._mol.ff.parind[k] += newmol.ff.parind[k]
            ### molid has been updated using self._mol.add_mol => update the molid in ff
            self._mol.ff._mol = self._mol
            # self._mol.ff.update_molid()
        # if parent mol has charges addon loaded and set up (method != None) then try to merge in the charges from mol
        if "charge" in self._mol.loaded_addons:
            if self._mol.charge.method != None:
                # ok, there are charges, can we add the newmol charges?
                if "charge" in newmol.loaded_addons:
                    if newmol.charge.method != None:
                        # yes .. all is set up so copy charges over
                        old_natoms = offset + 1
                        new_atoms = nmols * newmol.get_natoms()
                        new_natoms = old_natoms + new_atoms
                        self._mol.charge.natoms = new_natoms
                        new_q = numpy.zeros([new_natoms])
                        new_q[:old_natoms] = self._mol.charge.q
                        for i in range(nmols):
                            fr = old_natoms + i * newmol.natoms
                            to = old_natoms + (i + 1) * newmol.natoms
                            new_q[fr:to] = newmol.charge.q
                        self._mol.charge.q = new_q
                        self._mol.charge.method += "|" + newmol.charge.method
                else:
                    # seems like we do not have proper charges in the loaded molecules ... keep them zero or invalidate?
                    print("WARNING .. your charges could be invalid after adding molecules!!")
        # finish up packing
        if pack:
            self._mol.set_xyz(pack_xyz)
        return

    def get_names(self, legacy=True):
        """get a list of the molecule names stored in the default molecules dictionary

        Args:
            legacy (bool, optional): Defaults to True. if True, remove the name of the parent mol

        Returns:
            list: list of strings of molecule names
        """
        namelist = list(set(self.mgroups[self.default_mgroup].molnames))
        if legacy is True:
            namelist.remove(self.mgroups[self.default_mgroup].parent_mol.name)
        return namelist
