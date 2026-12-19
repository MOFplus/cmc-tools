# JAST-1 type pillared paddlewheel framework Zn2(bdc)2(dabco) on the net pcu
# (one vertex type for the paddlewheel, two 2-connected vertex types for the linkers)
import weaver

f = weaver.framework("jast1")
f.read_topo("pcu_2c_tertiary.mfpx")

# the paddlewheel has two connector types (bbconn groups separated by "/"):
# the carboxylate carbons bind to vertex type 1 (bdc), the Zn atoms to vertex type 2 (dabco)
f.assign_bb("0", "ZnPWL6.mfpx", specific_conn=["1", "2"])
# 2-connected linkers: only the connector axis is aligned
f.assign_bb("1", "bdc.mfpx", linker=True)
f.assign_bb("2", "dabco.mfpx", linker=True)

# the net has edge length 1: scale anisotropically to the cell (Angstrom)
f.scale_net([11.1, 11.1, 9.75])
f.scan_orientations(20)

# first orientation of each building block
f.generate_framework()
f.write_framework("jast1.mfpx")
