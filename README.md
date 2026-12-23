# OrbMol Calculator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25275686.svg)](https://doi.org/10.5281/zenodo.25275686)

A MoleditPy plugin for machine-learning potential calculations with
[OrbMol](https://github.com/orbital-materials/orb-models) through its ASE
calculator: near-DFT (ωB97M-V/def2-TZVPD) energies and forces for
molecules of almost any element, including metal complexes, ions and
open-shell species.

The AIMNet2 Calculator plugin has the same layout with AIMNet2 as the backend.

![OrbMol Calculator after an optimization](docs/screenshot.png)

## Features

- **Tasks:** single point, geometry optimization, harmonic frequencies, and
  optimization followed by frequencies
- **Models:** every released OrbMol model
  - OrbMol-v2 — adds a learned long-range Coulomb term (default)
  - OrbMol-v1 conservative — forces are exact energy gradients
  - OrbMol-v1 direct — fastest; forces are predicted directly
- **Precision:** automatic (float32-highest for frequencies, float32-high for
  the other tasks), or float32-high, float32-highest or float64 for every task
- **Properties:** total energy (eV, Hartree, kcal/mol), forces (max / RMS),
  frequencies with imaginary modes marked and the zero-point energy.
  orb-models releases after 0.7.0 also report OrbMol-v2's experimental
  atomic charges and the dipole from them
- **Optimization:** LBFGS, BFGS or FIRE (ASE), with a live graph of the
  energy and the largest force per step, a step table, and Cancel;
  optimized coordinates go back to the editor with an undo checkpoint
- **Frequencies:** numerical Hessian from the forces, with translations and
  rotations projected out
- **Vibrations:** pick a mode to see its displacement arrows in the 3D view,
  or press Play to animate a copy; the molecule in the editor does not move.
  The modes are also drawn as a stick spectrum of band positions;
  orb-models 0.7.0 gives no atomic charges, so there are no IR intensities
  (later releases that report charges add approximate ones)
- **Charge / spin:** read from the molecule (RDKit formal charge and radical
  electrons) or set by hand; every model takes any charge and multiplicity
- **Device:** CPU, CUDA, or automatic
- **Summary:** the energy on top and the other results in a labelled grid,
  with warnings highlighted and a Copy button for plain text
- **Saving:** Save plot (optimisation graph / IR spectrum as PNG, SVG or
  CSV), Save GIF (the selected mode's animation, with an arrow scale
  setting), and Save / Load results (a text report plus the run as plain
  JSON, molecule included, shown again on load)
- Calculations run on a background thread; the dialog stays responsive

![Vibrations tab](docs/frequencies.png)

## Supported elements

H to Bi (atomic numbers 1–83), the range of the OMol25 training data.

## Requirements

- MoleditPy >= 5.0.0, < 6.0.0
- Python 3.12. orb-models 0.7.0 pins `dm-tree==0.1.8`, which has no wheels
  for Python 3.13 or later and does not build from source there.
- `orb-models` (pulls in PyTorch). PyTorch must be older than 2.16:
  orb-models 0.7.0 calls `torch.jit.script`, which PyTorch 2.16 removed.

```bash
pip install "torch<2.16" orb-models
```

On a machine without an NVIDIA GPU, installing the CPU build of PyTorch
first avoids several GB of CUDA libraries:

```bash
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu
pip install orb-models
```

The first calculation with each model downloads its weights (about 100 MB)
to the cached-path cache directory; later runs work offline.

orb-models 0.7.0 and `aimnet` require different versions of
`nvalchemi-toolkit-ops`, so the OrbMol and AIMNet2 Calculators cannot share
one Python environment with these releases.

## Notes

- All three models share the ωB97M-V reference, so their energies are on
  the same scale.
- Frequencies are meaningful only at a stationary point. The summary warns
  when the largest force is above 0.05 eV/Å; use "Optimization +
  frequencies" in that case.
- The direct model's forces are not exact energy gradients, so its
  frequencies are less reliable than those of the conservative models.
- OrbMol was trained on molecules; periodic systems are not supported here.

## License

The plugin is LGPL-3.0-or-later. orb-models and the OrbMol weights are
Apache-2.0 licensed by Orbital Materials.

## Citation

If you use OrbMol results, please cite the Orb-v3 paper (Rhodes et al.,
2025, arXiv:2504.06231) and the OMol25 dataset (Levine et al., 2025,
arXiv:2505.08762) along with this plugin: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25275686.svg)](https://doi.org/10.5281/zenodo.25275686)
