# Building frameworks with weaver

weaver constructs periodic frameworks (e.g. MOFs) from a net (topology) and building blocks
(BBs). Each vertex of the net gets a building block. weaver scales the net to the size of the
building blocks, finds orientations of the building blocks in which their connectors point
along the edges of the net, and connects them.

## Example: HKUST-1

HKUST-1 has the net `tbo` with two vertex types: 3-connected vertices (`0`) for the
benzene-1,3,5-tricarboxylate linker and 4-connected vertices (`1`) for the copper paddlewheel.
The input files are in `examples/weaver/HKUST-1`:

* `tbo.mfpx`: the net (mfpx type `topo`)
* `btc.mfpx`: the phenyl core of the linker with three connectors (type `bb`)
* `CuPW.mfpx`: the copper paddlewheel with the four carboxylates (type `bb`)

The building blocks carry atom types and fragments (see [Building blocks](#building-blocks)).

```python
import weaver

f = weaver.framework("HKUST-1")
f.read_topo("tbo.mfpx")
f.assign_bb("0", "btc.mfpx")           # vertex type 0
f.assign_bb("1", "CuPW.mfpx")          # vertex type 1
f.autoscale_net(fiddle_factor=1.5)     # scale the net to the size of the BBs
f.scan_orientations(10)                # orientations of the BBs, 10 trials per vertex
f.write_orientations("HKUST-1.orients")
f.generate_framework()
f.framework.write("HKUST-1.mfpx")
```

The result has 624 atoms in the cubic cell (Cu48 O192 C288 H96).

The steps:

* `read_topo` reads the net. Nets are usually stored with edge lengths of 1.
* `assign_bb(vertex, file)` assigns a building block to all vertices of a type (the atom type
  column of the net file). The number of connectors must match the coordination of the vertex
  (otherwise `generate_framework` stops with an error).
* `autoscale_net(fiddle_factor)` scales the net isotropically from the size of the building
  blocks; `fiddle_factor` is the length (Angstrom) of the bonds formed between the BBs (here
  the C-C bond between the phenyl ring and the carboxylate). `scale_net(factor)` scales by a
  given factor (one number or one per cell vector).
* `scan_orientations(n)` optimizes the orientation of the building blocks on the vertices.
  `write_orientations` stores them, `read_orientations` reads them back.
* `generate_framework()` builds the structure and connects the building blocks; `f.framework`
  is a mol object. Atom types and fragments are taken from the building blocks, only the
  atom types at the connectors are completed.

## Linkers and several connector types

The example `examples/weaver/jast-1` builds the pillared paddlewheel framework
Zn2(bdc)2(dabco) on a `pcu` net with three vertex types:

```python
import weaver

f = weaver.framework("jast1")
f.read_topo("pcu_2c_tertiary.mfpx")
f.assign_bb("0", "ZnPWL6.mfpx", specific_conn=["1", "2"])
f.assign_bb("1", "bdc.mfpx", linker=True)
f.assign_bb("2", "dabco.mfpx", linker=True)
f.scale_net([11.1, 11.1, 9.75])
f.scan_orientations(20)
f.generate_framework()
f.write_framework("jast1.mfpx")
```

* The paddlewheel `ZnPWL6.mfpx` has two connector types (separated by `/` in `bbconn`): the
  four carboxylate carbons and the two Zn atoms. `specific_conn=["1", "2"]` binds the first
  connector type to vertices of type `1` (bdc) and the second to type `2` (dabco).
* `linker=True` is for 2-connected building blocks: only the axis through the two connectors
  is aligned to the edge (`nrot` rotations about the axis; `zflip=True` also flips
  asymmetric linkers).
* `scale_net([a, b, c])` scales each cell vector separately.
* `generate_framework()` uses the first orientation found for each building block. If
  building blocks have several distinct orientations (`f.norientations`, isoreticular
  isomers), `generate_framework(oindex)` takes a list with the orientation index per building
  block.

## Building blocks

A building block is an mfpx file of type `bb`: the molecule with the connectors in the header
(see [File formats](file_formats.md#building-blocks-type-bb)). To make one, replace the atoms
of the neighboring building blocks by marker atoms (default He) at bonding distance, so that
they are bonded in the connectivity detection, and run

```bash
make_bb molecule.xyz          # writes bb_molecule.mfpx (He markers)
make_bb molecule.mfpx Ne      # other marker element
```

The atoms bonded to the markers become the connectors, the markers are removed. In Python:

```python
import molsys

m = molsys.mol.from_file("molecule.xyz")
m.detect_conn()
m.addon("bb")
m.bb.setup_with_bb_info(conn_identifier="He", center_point="coc")
m.write("bb_molecule.mfpx")
```

The building blocks must have atom types and fragments, including the annotations of the atom
types that are set by the fragmentizer. Run `fragmentize` on the building block file:

```bash
fragmentize bb_molecule.mfpx
```

The connector atoms get atom types with `*` for the missing neighbor (e.g. `c3_*1c2`).

## After weaving

weaver does not type the whole framework: it takes the atom types and fragments from the
building blocks and completes only the atom types at the connectors (the types with `*`). For
large systems (e.g. nanocrystals) atom typing and fragmentizing the complete structure can be
very expensive, therefore the building blocks have to be typed and fragmentized beforehand.
The completed connector atom types carry no annotations.
The framework can then directly be used to [assign a force field](ff_assignment.md):

```bash
assign_FF HKUST-1.mfpx
```

and be optimized with [pylmps](pylmps.md) (`LATMIN_sd` to relax the cell).
