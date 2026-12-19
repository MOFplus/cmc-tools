# oviewer

`oviewer` is an interactive viewer for mfpx structures and mfp5 trajectories, built on the
[OVITO](https://www.ovito.org) Python module (installed with the pixi environment). It can
also render images and movies without a window, e.g. on a remote machine.

```bash
oviewer HKUST-1.mfpx
oviewer hkust1_md.mfp5
```

Only `.mfpx` and `.mfp5` files are read; convert other formats first with `x2x2`. Both the
current and the older mfp5 layout (version 1.2 and before) are supported. For very large
periodic systems, `--no-pconn` skips the detection of bonds that cross the cell boundary.

## Features

The menu switches between task modes (also with Ctrl+1 to Ctrl+6); the controls are
explained in their tooltips.

| mode | what it does |
|---|---|
| View > Structure | spheres and bonds, sphere scale, cell, periodic bonds |
| Select > Selection | highlight or hide atoms by atom type, fragment type, fragment index, LAMMPS group (mfp5), atom index or an OVITO expression; distance-based "reactive bonds" between two atom types, recomputed for every frame |
| Render > Render output | render an image or a trajectory movie with Tachyon, OSPRay, OpenGL or ANARI, with preview; ground plane as shadow catcher |
| Render > Staging | perspective or orthographic projection, rotation of the system for a render |
| Thermo > Thermo | (mfp5) plot of a thermo column with running average and a frame marker; the plot can be drawn into rendered images and movies; HDF5 attributes of the stage (ensemble, temperature, ...) |

For trajectories, a bar with a stage selector, frame controls and a play button is shown.
Spheres are off by default and only bonds are drawn. Files without bonds, e.g. ReaxFF
trajectories (no `cnc_table` in the mfp5 file), show nothing until "Show spheres" is
switched on.


## Configuration and scenes

* **`oviewer.yaml`**: defaults such as sphere scale, element colours, cell colour and line
  width, renderer settings and movie defaults. oviewer reads `./oviewer.yaml` if it exists,
  otherwise the commented default file next to the script (`scripts/molsys/oviewer.yaml`).
  A local file replaces the default one completely, so start from a copy of it. The
  key `origin` defines where the cell box is drawn: `zero` for a box from 0 to the cell
  vector, as in files written by molsys, weaver and pylmps; `center` for a box centered at
  the origin.
* **Scene files**: File > Save scene writes the complete display setup (representation,
  hidden and highlighted atoms, orientation, camera, render settings) to a `.scene.yaml`
  file; File > Load scene or `--scene` restores it. Selections are stored as rules (atom
  type, fragment, group, expression), so a scene also works for another file of the same
  system, e.g. a re-optimized structure or another trajectory.

## Rendering without a window

Set up the view in the GUI, save it as a scene, then render it, for example on a machine
without a display:

```bash
oviewer hkust1_md.mfp5 --headless --scene fig1.scene.yaml -o fig1.png --size 1920x1080
oviewer hkust1_md.mfp5 --headless --stage prod --frame 3 -o frame3.png
oviewer hkust1_md.mfp5 --headless --movie --scene fig1.scene.yaml --stage prod --every 5 --fps 25 -o run.mp4
```

Stage and frame numbers are 1-based, as shown in the viewer. Movies need `ffmpeg` in the
`PATH`; it is not part of the pixi environment. Without it, `--keep-frames` renders the PNG
frames and prints the `ffmpeg` command to assemble them later. `oviewer -h` lists all
options.
