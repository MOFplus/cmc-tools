import molsys

# read the MOF and the guest molecule from mfpx, and their MOF-FF force fields from ric/par
#  note: only the hkust1 MOF is periodic
mof = molsys.mol.from_file("hkust1.mfpx")
mof.addon("ff")
mof.ff.read("hkust1")
b = molsys.mol.from_file("benz.mfpx")
b.addon("ff")
b.ff.read("benz")

# load the molecules addon of the mof
mof.addon("molecules")

# add 20 benzene molecules using packmol (part of the pixi environment)
mof.molecules.add_molecule(b, 20, pack=True)

# write out mfpx/ric/par of the combined system
mof.ff.write("hkust1_benz")
mof.write("hkust1_benz.mfpx")

# packmol does not know about periodic images: guests near the cell boundary can be close
# to framework atoms of the next cell, so optimize the structure before an MD, e.g.
#   import pylmps
#   pl = pylmps.pylmps("hkust1_benz")
#   pl.setup(local=True, mfpx="hkust1_benz.mfpx", ff="file")
#   pl.MIN_cg(0.1)
