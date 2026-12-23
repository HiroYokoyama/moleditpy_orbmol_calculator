# Changelog

## 0.2.3 — 2026-12-24

### Changed

- The two tasks with frequencies now run with float32-highest, which
  orb-models recommends for them, unless you choose a precision yourself.
  Frequencies differ slightly from those of earlier versions with the default
  setting. Energies and optimizations keep float32-high.

## 0.2.2 — 2026-12-23

### Wrong results

- A project, XYZ or input file saved while a vibration was playing contained
  the displaced geometry (by up to the amplitude, 0.3 A by default). Play and
  Save GIF now draw a copy. Save again any file written during Play.
- Opening the molecule of a loaded run changed only the 3D structure: the 2D
  drawing and the file name of the open project stayed, so the next save
  wrote both structures into that project. It now opens as a new document,
  after the usual question about unsaved changes. Check projects saved right
  after loading a run of another molecule.
- Load results took an isomer with the same element order (o- and m-xylene)
  for the saved molecule and could put the coordinates on the wrong bonds.
- A long linear molecule that was slightly bent (diacetylene) lost a bending
  mode, which made the ZPE too low. Atoms up to 0.05 A off the axis (was
  0.01) now count as linear. Repeat frequencies of linear molecules that
  list 3N-6 instead of 3N-5 modes.

### Fixed

- Going back to a precision used earlier in the session stopped with a dtype
  error, and a second float32-highest run could use float32-high. The
  precision is now set for every run.
- Frequencies with float32-high carry a note in the summary: orb-models
  recommends float32-highest for them. The default is unchanged.
- Loading results while a mode was playing put the old geometry back.
- Save results asks before it replaces an existing `<name>.json`.

## 0.2.1 — 2026-12-23

- Metal complexes loaded from XYZ can be calculated. Every run of a
  molecule with a d- or f-block metal, or of any XYZ loaded without
  chemistry checks, stopped with "Failed to read molecule".
- Such a file gives no charge or spin, so Run shows the values it would
  use and asks before it starts. No question when they are set by hand.

## 0.2.0 — 2026-12-18

- Dialog layout follows the Tblite Calculator: settings in a scrolling
  left column (the wheel scrolls it instead of changing the field under
  the mouse), summary and tabs on the right; long summary values wrap.
- Save plot: the optimisation graph and the IR spectrum as PNG, SVG or
  CSV. Save GIF: the selected mode's animation, with FPS / transparent
  background / high-quality options; arrow scale setting.
- Save results writes a text report (`.txt`) and the run as JSON
  (`.json`, no custom extension); Load results shows a saved run again,
  molecule included. Optimisation records Fmax per step.
- Requirements: PyTorch < 2.16 (orb-models 0.7.0 uses `torch.jit.script`,
  which PyTorch 2.16 removed).

## 0.1.3 — 2026-12-16

- Fixed frequencies of nearly linear molecules losing a bending mode.
- Impossible charge / multiplicity pairs are refused before the
  calculation starts.
- Cancel during model loading now stops the run.
- Citation section asks for the Orb-v3 and OMol25 papers along with
  this plugin's DOI.

## 0.1.2 — 2026-12-16

- Metadata release: added the Zenodo DOI badge to the README. No code or
  behaviour changes.

## 0.1.1 — 2026-12-16

- Metadata release: re-released so Zenodo archives the plugin and issues a
  DOI. No code or behaviour changes.

## 0.1.0 — 2026-12-16

- New results view, the same in the AIMNet2, OrbMol and Tblite Calculators:
  a summary panel with the energy on top, the other values in a labelled
  grid, warnings highlighted, and a Copy button.
- Optimization tab: a live graph of the energy (relative to the latest
  step) and the largest force (log scale, with the threshold) per step,
  above the step table.
- Vibrations tab (was Frequencies): selecting a mode shows its displacement
  arrows in the 3D view, and Play animates it; the editor's coordinates are
  put back when it stops, when a new run starts and when the dialog closes.
  Modes are animated only on the molecule and geometry they were computed
  for.
- Stick spectrum of the modes of band positions (orb-models 0.7.0 gives no atomic charges, so no IR intensities; later releases that report charges add approximate ones). Click a stick to select its mode.

## 0.0.1 — 2026-12-16

- First release: OrbMol machine-learning potential calculations for the
  molecule in the editor, through orb-models' ASE calculator.
- Single point, geometry optimization (LBFGS / BFGS / FIRE), harmonic
  frequencies from a numerical Hessian, and optimization followed by
  frequencies.
- All released OrbMol models (OrbMol-v2, OrbMol-v1 conservative, OrbMol-v1
  direct) at any of orb-models' three precisions, on CPU or CUDA.
- Any charge and multiplicity, from the molecule or set by hand, for
  elements H to Bi.
