"""Results written to disk: a text report and the run as JSON.

The model runs inside MoleditPy and writes nothing by itself, so this
is the plugin's only record of a run. Qt-free; the dialog collects the
pieces and calls :func:`write_results`. Shared line for line by the
AIMNet2 and OrbMol Calculators, following the Tblite Calculator --
except that the JSON keeps its plain ``.json`` extension (the
``format`` field inside says which plugin wrote it), so there is no
custom extension and no File > Open association.

Unlike the Tblite Calculator there are no orbitals, so no orbital CSV
or Molden file is written.
"""

from __future__ import annotations

import json
import os

import numpy as np

from . import core

RESULT_FORMAT = f"{core.BACKEND_NAME.lower()}_calculator_results"
RESULT_FORMAT_VERSION = 1


def _section(title: str) -> list[str]:
    return ["", title, "-" * len(title)]


def text_report(result: dict, *, symbols, positions, summary_text: str,
                settings: dict | None = None, plugin_version: str = "") -> str:
    """A plain-text record of everything the dialog shows for one run."""
    title = f"{core.BACKEND_NAME} Calculator {plugin_version}"
    lines = [f"{title} -- {result.get('mode', '')}".rstrip(" -")]

    if settings:
        lines += _section("Settings")
        keys = ("mode", "model", "device", "charge", "multiplicity",
                "optimizer", "fmax", "max_steps", "backend_options")
        for key in keys:
            if key in settings:
                lines.append(f"{key:24s}{settings[key]}")

    lines += _section("Summary")
    lines += summary_text.splitlines()

    forces = result.get("forces_ev_per_angstrom") or []
    if forces:
        lines += _section("Atoms (charge, force)")
        lines.append(f"{'#':>4} {'El':<3}{'charge (e)':>12}"
                     f"{'Fx':>11}{'Fy':>11}{'Fz':>11}  (eV/A)")
        charges = result.get("charges")
        for i, f in enumerate(forces):
            sym = symbols[i] if i < len(symbols) else "?"
            q = f"{charges[i]:>+12.5f}" if charges else f"{'-':>12}"
            lines.append(f"{i + 1:>4} {sym:<3}{q}"
                         f"{f[0]:>+11.5f}{f[1]:>+11.5f}{f[2]:>+11.5f}")

    if result.get("energies_ev"):
        lines += _section("Optimization steps")
        fmaxes = result.get("fmaxes") or [None] * len(result["energies_ev"])
        lines.append(f"{'step':>5}{'E (eV)':>18}{'Fmax (eV/A)':>14}")
        for step, (energy, fmax) in enumerate(zip(result["energies_ev"], fmaxes)):
            tail = f"{fmax:>14.6f}" if fmax is not None else ""
            lines.append(f"{step:>5}{energy:>18.6f}{tail}")

    if result.get("frequencies_cm1"):
        lines += _section("Vibrational frequencies (negative = imaginary)")
        lines.append(f"{'mode':>5}{'cm-1':>12}{'IR (km/mol)':>14}")
        ir = result.get("ir_intensities_km_mol") or [None] * len(result["frequencies_cm1"])
        for k, (freq, inten) in enumerate(zip(result["frequencies_cm1"], ir)):
            tail = f"{inten:>14.3f}" if inten is not None else ""
            lines.append(f"{k + 1:>5}{freq:>12.2f}{tail}")

    if positions is not None and len(positions):
        lines += _section("Geometry (Angstrom)")
        lines.append(str(len(positions)))
        lines.append(f"{result.get('model', '')} "
                     f"E = {result.get('energy_hartree', 0.0):.10f} Eh")
        for i, (x, y, z) in enumerate(positions):
            sym = symbols[i] if i < len(symbols) else "X"
            lines.append(f"{sym:<3}{x:>15.8f}{y:>15.8f}{z:>15.8f}")
    return "\n".join(lines) + "\n"


# --- the whole run as JSON (Load results) --------------------------------

def _plain(value):
    """numpy values to JSON types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def result_json(result: dict, *, symbols, positions, settings=None,
                plugin_version: str = "", molblock: str = "") -> str:
    """Everything Load results needs to show the run again.

    ``molblock`` is the calculated molecule (bonds included) at the final
    geometry, so opening the file can put it back into the editor.
    """
    doc = {
        "format": RESULT_FORMAT,
        "format_version": RESULT_FORMAT_VERSION,
        "plugin_version": plugin_version,
        "symbols": list(symbols),
        "positions_angstrom": _plain(positions),
        "settings": _plain(settings or {}),
        "molblock": molblock,
        "result": _plain(result),
    }
    return json.dumps(doc, indent=1)


def load_result_json(path: str) -> dict:
    """Read a file written by :func:`result_json`."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict) or doc.get("format") != RESULT_FORMAT:
        raise ValueError(
            f"This is not a {core.BACKEND_NAME} Calculator results file.")
    if int(doc.get("format_version", 0)) > RESULT_FORMAT_VERSION:
        raise ValueError(
            f"This results file is from a newer {core.BACKEND_NAME} Calculator.")
    result = doc["result"]
    for key in ("energy_hartree", "energy_ev", "mode"):
        if key not in result:
            raise ValueError(f"The results file has no {key!r}.")
    return doc


def molecule_from_doc(doc: dict):
    """The saved molecule as an RDKit Mol with 3D coordinates, or None."""
    from rdkit import Chem

    block = doc.get("molblock")
    if block:
        # A molecule from an unchecked XYZ must come back unchecked, or RDKit
        # adds hydrogens to its distance-based single bonds.
        unchecked = bool((doc.get("settings") or {}).get("unchecked_xyz"))
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=not unchecked)
        if mol is not None:
            if unchecked:
                mol.SetIntProp("_xyz_skip_checks", 1)
            return mol
    symbols = doc.get("symbols") or []
    positions = doc["result"].get("positions") or doc.get("positions_angstrom")
    if not symbols or positions is None or len(positions) != len(symbols):
        return None
    from rdkit.Chem import rdDetermineBonds

    rw = Chem.RWMol()
    for sym in symbols:
        rw.AddAtom(Chem.Atom(sym))
    conf = Chem.Conformer(len(symbols))
    for i, (x, y, z) in enumerate(positions):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    rw.AddConformer(conf, assignId=True)
    mol = rw.GetMol()
    try:
        rdDetermineBonds.DetermineConnectivity(mol)
    except (ValueError, RuntimeError):
        pass  # atoms only
    mol.SetIntProp("_xyz_skip_checks", 1)  # distance bonds, as from an XYZ file
    return mol


def same_bonds(mol, doc: dict) -> bool:
    """False when ``mol`` joins other atom pairs than the saved molecule.

    True as well when the file holds no bonds to compare with.
    """
    if not doc.get("molblock"):
        return True
    from rdkit import Chem

    saved = Chem.MolFromMolBlock(doc["molblock"], removeHs=False, sanitize=False)
    if saved is None:
        return True

    def pairs(m):
        return {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in m.GetBonds()}

    return pairs(mol) == pairs(saved)


# --- both files at once --------------------------------------------------

def write_results(base_path: str, result: dict, *, symbols, positions,
                  summary_text: str, settings=None, plugin_version="",
                  molblock: str = "", confirm=None) -> list[str]:
    """Write <base>.txt and <base>.json; return the paths written.

    The .json file is what Load results reads.  ``confirm(paths)`` is asked
    before files other than ``base_path`` itself are replaced; nothing is
    written when it returns False.
    """
    root, ext = os.path.splitext(base_path)
    if ext.lower() not in (".txt", ".json"):
        root = base_path
    outputs = [
        (root + ".txt",
         text_report(result, symbols=symbols, positions=positions,
                     summary_text=summary_text, settings=settings,
                     plugin_version=plugin_version)),
        (root + ".json",
         result_json(result, symbols=symbols, positions=positions,
                     settings=settings, plugin_version=plugin_version,
                     molblock=molblock)),
    ]
    # The save dialog has only asked about the path chosen in it.
    chosen = os.path.normcase(os.path.abspath(base_path))
    existing = [path for path, _ in outputs if os.path.exists(path)
                and os.path.normcase(os.path.abspath(path)) != chosen]
    if existing and confirm is not None and not confirm(existing):
        return []
    written = []
    for path, text in outputs:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        written.append(path)
    return written
