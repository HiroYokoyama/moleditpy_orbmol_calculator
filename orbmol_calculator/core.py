"""Core calculations for the OrbMol Calculator plugin.

Qt-free and RDKit-light so it can be unit tested headlessly: everything
takes plain lists / numpy arrays and returns plain dictionaries.

The backend-specific part of this module is small and sits at the top
(``MODELS``, ``load_model``, ``make_calculator``, ``check_model``).  The
rest -- molecule extraction, single point, optimisation and frequencies
-- only talks to an ASE calculator, so the AIMNet2 Calculator plugin keeps
it line for line.  Fix a bug below the backend section in one plugin and
the same fix applies to the other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Backend: OrbMol (https://github.com/orbital-materials/orb-models, Apache-2.0)
# ---------------------------------------------------------------------------

BACKEND_NAME = "OrbMol"
INSTALL_HINT = "pip install orb-models"

# OMol25, the training set of every OrbMol model, covers H to Bi.
_OMOL_ELEMENTS = frozenset(range(1, 84))


@dataclass(frozen=True)
class ModelSpec:
    """One selectable model."""

    key: str            # identifier passed to the backend loader
    label: str          # what the user sees
    elements: frozenset  # supported atomic numbers
    charged: bool       # accepts a non-zero total charge
    open_shell: bool    # accepts multiplicity > 1
    note: str


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "orbmol-v2", "OrbMol-v2 (electrostatics)", _OMOL_ELEMENTS, True, True,
        "Newest model, with a learned long-range Coulomb term. Recommended "
        "default. Newer orb-models releases also report experimental atomic "
        "charges.",
    ),
    ModelSpec(
        "orbmol-v1-conservative", "OrbMol-v1 conservative", _OMOL_ELEMENTS,
        True, True,
        "Forces are exact energy gradients. Suited to optimisation and "
        "frequencies.",
    ),
    ModelSpec(
        "orbmol-v1-direct", "OrbMol-v1 direct (fast)", _OMOL_ELEMENTS, True, True,
        "Fastest. Forces are predicted directly rather than as energy "
        "gradients, so frequencies are less reliable.",
    ),
)
MODELS_BY_KEY = {m.key: m for m in MODELS}
DEFAULT_MODEL = "orbmol-v2"
# Every OrbMol model handles open shells, so no model switch is needed.
OPEN_SHELL_FALLBACK: dict = {}

DEVICES = ("auto", "cpu", "cuda")

# Numerical precision of the network (orb-models' "precision" argument).
PRECISIONS = ("float32-high", "float32-highest", "float64")
AUTO_PRECISION = "auto"

# Extra backend settings the dialog shows as combo boxes:
# (keyword for make_calculator, label, [(text, value), ...], tooltip).
BACKEND_OPTIONS = (
    ("precision", "Precision:",
     [("Automatic (default)", AUTO_PRECISION),
      ("float32-high", "float32-high"),
      ("float32-highest", "float32-highest"),
      ("float64 (slowest, most precise)", "float64")],
     "Numerical precision of the network. Automatic uses float32-highest "
     "for the tasks with frequencies, as orb-models recommends, and "
     "float32-high, the fastest, for the others. float64 is the smoothest."),
)


def resolve_precision(precision: str, mode: str) -> str:
    """The precision a task runs with when it is left on Automatic."""
    if precision != AUTO_PRECISION:
        return precision
    return "float32-highest" if mode in ("frequencies", "opt_freq") else "float32-high"


_base_cache: dict = {}


def _resolve_device(device: str) -> str:
    if device in (None, "", "auto"):
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_model(key: str, device: str = "auto", precision: str = "float32-high"):
    """Load (and cache) a model and its atoms adapter.

    The first call for a model downloads its weights (about 100 MB) to
    the cached-path cache directory; later runs reuse both the file and
    this in-process object, so the second calculation starts immediately.

    orb-models sets PyTorch's process-wide precision only while loading, and
    builds every later input with it, so it is set again for a cached model.
    """
    if key not in MODELS_BY_KEY:
        raise ValueError(f"Unknown model: {key!r}")
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision: {precision!r}")
    device = _resolve_device(device)
    cache_key = (key, device, precision)
    if cache_key not in _base_cache:
        import inspect

        from orb_models.forcefield import pretrained

        loader = pretrained.ORB_PRETRAINED_MODELS[key]
        kwargs = {"device": device, "precision": precision, "compile": False}
        # OrbMol-v2's atomic charges are opt-in, and only orb-models
        # releases after 0.7.0 offer the switch.
        if "expose_experimental_charges" in inspect.signature(loader).parameters:
            kwargs["expose_experimental_charges"] = True
        _base_cache[cache_key] = loader(**kwargs)
    from orb_models.common.training.util import set_torch_precision

    set_torch_precision(precision)
    return _base_cache[cache_key]


def make_calculator(key: str, *, charge: int, multiplicity: int,
                    device: str = "auto", precision: str = "float32-high"):
    """Return a fresh ASE calculator for one run.

    OrbMol reads the total charge and multiplicity from ``atoms.info``
    (``build_atoms`` puts them there), so they are not passed here.
    """
    from orb_models.forcefield.inference.calculator import ORBCalculator

    model, adapter = load_model(key, device, precision)
    return ORBCalculator(model, atoms_adapter=adapter, device=_resolve_device(device))


def check_model(key: str, numbers, charge: int, multiplicity: int) -> tuple[str, list[str]]:
    """Validate a run before any model is loaded.

    Returns ``(model_key_to_use, notes)``; raises ``ValueError`` with a
    user-facing message when the run cannot be done with this model.
    """
    spec = MODELS_BY_KEY.get(key)
    if spec is None:
        raise ValueError(f"Unknown model: {key!r}")
    notes: list[str] = []

    unsupported = sorted({int(z) for z in numbers} - spec.elements)
    if unsupported:
        raise ValueError(
            f"{spec.label} does not support: {', '.join(element_symbol(z) for z in unsupported)}.\n"
            "Supported: H to Bi (atomic numbers 1-83)."
        )
    check_spin_state(numbers, charge, multiplicity)
    return spec.key, notes


# ---------------------------------------------------------------------------
# Backend-independent part (kept identical in the AIMNet2 Calculator)
# ---------------------------------------------------------------------------

HARTREE_TO_EV = 27.211386245988
EV_TO_KCAL_MOL = 23.060547830619
DEBYE_PER_E_ANGSTROM = 4.80320471
# |d(mu)/dQ|^2 in e^2/amu -> IR intensity in km/mol
KM_MOL_PER_E2_AMU = 974.88

OPTIMIZERS = ("LBFGS", "BFGS", "FIRE")


class CalculationCancelled(RuntimeError):
    """Raised from inside a run when the user pressed Cancel."""


def element_symbol(z: int) -> str:
    from ase.data import chemical_symbols

    return chemical_symbols[z] if 0 < z < len(chemical_symbols) else str(z)


def check_spin_state(numbers, charge: int, multiplicity: int) -> None:
    """Refuse a charge / multiplicity pair no molecule can have.

    A manually entered pair is otherwise handed to the model as it is,
    and the model returns an energy for it without complaint.  Same check
    as the Tblite Calculator plugin.
    """
    n_electrons = sum(int(z) for z in numbers) - int(charge)
    unpaired = int(multiplicity) - 1
    if multiplicity < 1 or unpaired > n_electrons or (n_electrons - unpaired) % 2:
        raise ValueError(
            f"Charge {charge:+d} with multiplicity {multiplicity} is impossible "
            f"for this molecule ({n_electrons} electrons). Adjust the charge "
            "or the multiplicity."
        )


def is_unchecked_xyz(mol) -> bool:
    """True for a molecule MoleditPy loaded from XYZ without RDKit chemistry.

    MoleditPy does this for d- and f-block metals and on request. Bonds come
    from distances, there are no formal charges, and RDKit has not worked out
    the hydrogen counts: asking for them raises an error. Every atom,
    hydrogens included, came from the file, so no hydrogen is missing.
    """
    return bool(mol.HasProp("_xyz_skip_checks"))


def derive_charge_and_multiplicity(mol) -> tuple[int, int]:
    """Total charge and spin multiplicity from an RDKit molecule.

    Multiplicity comes from the explicit radical electrons, reconciled
    with the electron count (implicit hydrogens included) so the model is
    never handed an impossible combination.  Same logic as the Tblite
    Calculator plugin.
    """
    from rdkit import Chem

    charge = Chem.GetFormalCharge(mol)
    unpaired = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    n_electrons = sum(atom.GetAtomicNum() for atom in mol.GetAtoms()) - charge
    if not is_unchecked_xyz(mol):
        n_electrons += sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
    if (n_electrons - unpaired) % 2 != 0:
        unpaired = unpaired + 1 if unpaired == 0 else unpaired - 1
    return charge, unpaired + 1


def extract_numbers_positions(mol) -> tuple[list[int], list[list[float]]]:
    """Atomic numbers and Angstrom coordinates of an RDKit molecule.

    Raises ``ValueError`` with a user-facing message for the cases the
    xTB Optimizer plugin learned to guard against: no 3D coordinates,
    hydrogens with no coordinates (they would silently drop out of the
    calculation), and dummy atoms.
    """
    if mol is None:
        raise ValueError("No molecule loaded.")
    if mol.GetNumConformers() == 0:
        raise ValueError(
            "The molecule has no 3D coordinates.\n"
            "Use '3D Edit > Generate 3D Coordinates' first."
        )
    missing_h = 0
    if not is_unchecked_xyz(mol):
        missing_h = sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
    if missing_h:
        raise ValueError(
            f"The molecule has {missing_h} hydrogen(s) with no 3D coordinates, "
            "which would be left out of the calculation.\n\n"
            "Add explicit hydrogens first."
        )
    conf = mol.GetConformer()
    numbers, positions = [], []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 0:
            raise ValueError("Molecule contains dummy atoms (*). Remove them first.")
        p = conf.GetAtomPosition(atom.GetIdx())
        numbers.append(z)
        positions.append([float(p.x), float(p.y), float(p.z)])
    return numbers, positions


def build_atoms(numbers, positions, charge: int = 0, multiplicity: int = 1):
    """ASE Atoms carrying charge and multiplicity in ``info``.

    Both spellings are set: AIMNet2 reads ``mult``, OrbMol / fairchem read
    ``spin`` (both mean 2S+1).
    """
    from ase import Atoms

    atoms = Atoms(numbers=list(numbers), positions=np.asarray(positions, dtype=float))
    atoms.info.update({"charge": int(charge), "spin": int(multiplicity),
                       "mult": int(multiplicity)})
    return atoms


def _masses(atoms) -> np.ndarray:
    return np.asarray(atoms.get_masses(), dtype=float)


def summarise(atoms) -> dict:
    """Energy, forces and (when the model gives them) charges and dipole."""
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    norms = np.sqrt((forces ** 2).sum(axis=1))
    result = {
        "energy_ev": energy,
        "energy_hartree": energy / HARTREE_TO_EV,
        "energy_kcal_mol": energy * EV_TO_KCAL_MOL,
        "forces_ev_per_angstrom": forces.tolist(),
        "max_force_ev_per_angstrom": float(norms.max()) if len(norms) else 0.0,
        "rms_force_ev_per_angstrom": float(np.sqrt((norms ** 2).mean())) if len(norms) else 0.0,
        "charges": None,
        "dipole_debye": None,
        "dipole_magnitude_debye": None,
    }
    charges = (atoms.calc.results or {}).get("charges") if atoms.calc else None
    if charges is not None:
        q = np.asarray(charges, dtype=float).reshape(-1)
        if q.shape[0] == len(atoms):
            result["charges"] = q.tolist()
            # Point-charge dipole about the centre of mass: for an ion the
            # dipole depends on the origin, and the editor's origin is
            # arbitrary.
            m = _masses(atoms)
            com = (atoms.positions * m[:, None]).sum(axis=0) / m.sum()
            mu = (q[:, None] * (atoms.positions - com)).sum(axis=0) * DEBYE_PER_E_ANGSTROM
            result["dipole_debye"] = mu.tolist()
            result["dipole_magnitude_debye"] = float(np.linalg.norm(mu))
    return result


def run_singlepoint(numbers, positions, calc, *, charge=0, multiplicity=1) -> dict:
    atoms = build_atoms(numbers, positions, charge, multiplicity)
    atoms.calc = calc
    result = summarise(atoms)
    result.update({"mode": "singlepoint", "charge": charge,
                   "multiplicity": multiplicity,
                   "positions": atoms.get_positions().tolist()})
    return result


def run_optimization(numbers, positions, calc, *, charge=0, multiplicity=1,
                     fmax=0.05, max_steps=500, optimizer="LBFGS",
                     on_step=None, should_stop=None) -> dict:
    """Relax the geometry with an ASE optimizer.

    ``on_step(step, energy_ev, fmax)`` is called after every step;
    ``should_stop()`` returning True cancels the run with
    :class:`CalculationCancelled`.
    """
    from ase import optimize

    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer!r}")
    atoms = build_atoms(numbers, positions, charge, multiplicity)
    atoms.calc = calc
    trajectory: list[float] = []
    trajectory_fmax: list[float] = []

    def observer():
        if should_stop is not None and should_stop():
            raise CalculationCancelled("Optimization cancelled by user.")
        e = float(atoms.get_potential_energy())
        f = atoms.get_forces()
        fm = float(np.sqrt((f ** 2).sum(axis=1).max())) if len(atoms) else 0.0
        trajectory.append(e)
        trajectory_fmax.append(fm)
        if on_step is not None:
            on_step(len(trajectory) - 1, e, fm)

    opt = getattr(optimize, optimizer)(atoms, logfile=None)
    opt.attach(observer, interval=1)
    converged = bool(opt.run(fmax=fmax, steps=max_steps))

    new_positions = atoms.get_positions()
    if not np.isfinite(new_positions).all():
        raise RuntimeError("The optimizer produced non-finite coordinates.")
    result = summarise(atoms)
    result.update({
        "mode": "optimization",
        "charge": charge,
        "multiplicity": multiplicity,
        "converged": converged,
        "steps": max(len(trajectory) - 1, 0),
        "energies_ev": trajectory,
        "fmaxes": trajectory_fmax,
        "positions": new_positions.tolist(),
        "optimizer": optimizer,
        "fmax_threshold": fmax,
    })
    return result


def _numerical_hessian(atoms, delta, should_stop=None) -> np.ndarray:
    """Central-difference Hessian (eV/A^2) from forces."""
    n = len(atoms)
    hessian = np.zeros((3 * n, 3 * n))
    ref = atoms.get_positions().copy()
    try:
        for i in range(n):
            for k in range(3):
                if should_stop is not None and should_stop():
                    raise CalculationCancelled("Frequency calculation cancelled by user.")
                pos = ref.copy()
                pos[i, k] += delta
                atoms.set_positions(pos)
                f_plus = atoms.get_forces().reshape(-1).copy()
                pos[i, k] -= 2 * delta
                atoms.set_positions(pos)
                f_minus = atoms.get_forces().reshape(-1).copy()
                hessian[3 * i + k] = -(f_plus - f_minus) / (2 * delta)
    finally:
        atoms.set_positions(ref)
    return 0.5 * (hessian + hessian.T)


# An atom farther than this from the molecular axis makes the molecule
# non-linear.  An absolute distance, not a ratio of singular values: an
# optimizer leaves a linear molecule slightly bent (a soft one such as
# diacetylene by about 0.02 angstrom at a force of 0.01 eV/angstrom), and
# such a molecule must still get 3N-5 modes.
LINEAR_TOLERANCE_ANGSTROM = 0.05


def _is_linear(positions, tol=LINEAR_TOLERANCE_ANGSTROM) -> bool:
    """True when every atom lies within ``tol`` angstrom of one line."""
    pos = np.asarray(positions, dtype=float)
    if len(pos) < 3:
        return True
    centred = pos - pos.mean(axis=0)
    axis = np.linalg.svd(centred)[2][0]
    off_axis = centred - np.outer(centred @ axis, axis)
    return float(np.sqrt((off_axis ** 2).sum(axis=1)).max()) <= tol


def _translation_rotation_basis(positions, masses) -> np.ndarray:
    """Orthonormal mass-weighted basis of rigid-body motions (3N x k).

    k is 3 for one atom, 5 for a linear molecule and 6 otherwise.  For a
    (nearly) linear molecule the rotation about the molecular axis is left
    out: its vector is tiny and points along a bending mode, so keeping it
    would remove a real vibration.
    """
    pos = np.asarray(positions, dtype=float)
    sqm = np.sqrt(masses)
    com = (pos * masses[:, None]).sum(axis=0) / masses.sum()
    r = pos - com
    vecs = []
    for k in range(3):
        v = np.zeros_like(pos)
        v[:, k] = sqm
        vecs.append(v.reshape(-1))
    if len(pos) > 1:
        if _is_linear(pos):
            line = np.linalg.svd(r)[2][0]
            axes = np.linalg.svd(np.eye(3) - np.outer(line, line))[0][:, :2].T
        else:
            axes = np.eye(3)
        for axis in axes:
            vecs.append((np.cross(axis, r) * sqm[:, None]).reshape(-1))
    mat = np.array(vecs).T
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    return u[:, s > 1e-6 * s.max()]


def harmonic_frequencies(hessian, positions, masses) -> dict:
    """Wavenumbers (cm^-1) with rigid-body motions projected out.

    Imaginary frequencies are returned as negative numbers.
    """
    from ase import units

    masses = np.asarray(masses, dtype=float)
    n = len(masses)
    inv_sqm = np.repeat(1.0 / np.sqrt(masses), 3)
    hmw = np.asarray(hessian, dtype=float) * np.outer(inv_sqm, inv_sqm)
    basis = _translation_rotation_basis(positions, masses)
    # Diagonalise in the space orthogonal to the rigid-body motions, so
    # exactly 3N-6 (3N-5) vibrations come out and none is dropped by size.
    internal = np.linalg.svd(basis, full_matrices=True)[0][:, basis.shape[1]:]
    if internal.shape[1]:
        h_int = internal.T @ hmw @ internal
        evals, vecs = np.linalg.eigh(0.5 * (h_int + h_int.T))
        evecs = internal @ vecs
    else:
        evals, evecs = np.zeros(0), np.zeros((3 * n, 0))
    keep = np.arange(len(evals))
    # eigenvalue eV/(A^2 amu) -> hbar*omega in eV -> cm^-1 (as ase.vibrations)
    s = units._hbar * 1e10 / math.sqrt(units._e * units._amu)
    freqs = []
    for ev in evals[keep]:
        energy = s * math.sqrt(abs(ev))
        freqs.append((energy if ev >= 0 else -energy) / units.invcm)
    modes = (evecs[:, keep] * inv_sqm[:, None]).T.reshape(len(keep), n, 3)
    norms = np.linalg.norm(modes.reshape(len(keep), 3 * n), axis=1)
    modes = modes / np.where(norms > 0, norms, 1.0)[:, None, None]
    real = [f for f in freqs if f > 0]
    zpe_ev = 0.5 * sum(f * units.invcm for f in real)
    return {
        "frequencies_cm1": freqs,
        "normal_modes": modes.tolist(),
        "n_imaginary": sum(1 for f in freqs if f < 0),
        "zpe_ev": zpe_ev,
        "zpe_kcal_mol": zpe_ev * EV_TO_KCAL_MOL,
    }


def _dipole_e_angstrom(atoms, origin):
    """Point-charge dipole (e*A) from the model's atomic charges, or None."""
    atoms.get_potential_energy()
    charges = (atoms.calc.results or {}).get("charges") if atoms.calc else None
    if charges is None:
        return None
    q = np.asarray(charges, dtype=float).reshape(-1)
    if q.shape[0] != len(atoms):
        return None
    return (q[:, None] * (atoms.positions - origin)).sum(axis=0)


def ir_intensities(atoms, modes, step=0.01, should_stop=None):
    """Approximate IR intensities (km/mol) from charge-model dipoles.

    For each normal mode the point-charge dipole is evaluated at +/- ``step``
    A along the (unit, Cartesian) mode; its derivative with respect to the
    mass-weighted normal coordinate gives the intensity in the double
    harmonic approximation.  Returns None when the model gives no charges.
    """
    masses = _masses(atoms)
    rest = atoms.get_positions().copy()
    origin = (rest * masses[:, None]).sum(axis=0) / masses.sum()
    out = []
    try:
        for mode in np.asarray(modes, dtype=float):
            if should_stop is not None and should_stop():
                raise CalculationCancelled()
            reduced_mass = float((masses[:, None] * mode ** 2).sum())
            dip = []
            for sign in (1.0, -1.0):
                atoms.set_positions(rest + sign * step * mode)
                mu = _dipole_e_angstrom(atoms, origin)
                if mu is None:
                    return None
                dip.append(mu)
            dmu_dq = (dip[0] - dip[1]) / (2 * step) / math.sqrt(reduced_mass)
            out.append(float(KM_MOL_PER_E2_AMU * (dmu_dq ** 2).sum()))
    finally:
        atoms.set_positions(rest)
    return out


def run_frequencies(numbers, positions, calc, *, charge=0, multiplicity=1,
                    delta=0.005, should_stop=None, prefer_analytic=True) -> dict:
    """Harmonic frequencies at the given geometry.

    Uses the model's analytic Hessian when the calculator offers
    ``get_hessian`` (AIMNet2 does), otherwise central differences of the
    forces (6N force calls).
    """
    atoms = build_atoms(numbers, positions, charge, multiplicity)
    atoms.calc = calc
    result = summarise(atoms)
    hessian = None
    method = "numerical"
    if prefer_analytic and hasattr(calc, "get_hessian"):
        try:
            hessian = np.asarray(calc.get_hessian(atoms), dtype=float)
            method = "analytic"
        except Exception:  # noqa: BLE001 - fall back to finite differences
            hessian = None
    if hessian is None:
        hessian = _numerical_hessian(atoms, delta, should_stop)
    result.update(harmonic_frequencies(hessian, atoms.get_positions(), _masses(atoms)))
    result["ir_intensities_km_mol"] = None
    if result["charges"] is not None and result["normal_modes"]:
        result["ir_intensities_km_mol"] = ir_intensities(
            atoms, result["normal_modes"], should_stop=should_stop)
    result.update({
        "mode": "frequencies",
        "charge": charge,
        "multiplicity": multiplicity,
        "hessian_method": method,
        "positions": atoms.get_positions().tolist(),
        # Frequencies away from a stationary point are not meaningful.
        "stationary": result["max_force_ev_per_angstrom"] < 0.05,
    })
    return result
