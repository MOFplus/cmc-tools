# Examples

Run the examples in the pixi environment (`pixi shell` in the cmc-tools directory), each in
its own directory. Copy a directory first if you do not want the output files in the repo.

| directory | what it shows |
|---|---|
| `molsys/system_manipulation/add_guest_molecules` | add 20 benzene molecules to HKUST-1 with packmol, merge the force fields |
| `fill_box` | pack O2 molecules around an anisole molecule in a box (start structure of `reaxff_comb_md`) |
| `reaxff_comb_md` | short ReaxFF MD with pylmps (heat-up and sampling stage in one mfp5 file) |
| `weaver/HKUST-1` | build HKUST-1 from building blocks and the tbo net ([weaver docs](../doc/weaver.md)) |
| `weaver/jast-1` | pillared paddlewheel framework with two connector types and a linker |

The documentation of the packages is in `doc/` (user guide). The files
`hkust1.mfpx/.ric/.par` in `add_guest_molecules` are also used by the code snippets in the
user guide.

