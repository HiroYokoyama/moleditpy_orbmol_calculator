"""OrbMol Calculator plugin for MoleditPy.

Machine-learning interatomic potential calculations with OrbMol
(orbital-materials/orb-models): single-point energy and forces,
geometry optimisation and harmonic frequencies, through orb-models' ASE
calculator.  Runs on CPU; uses CUDA when available.

The AIMNet2 Calculator plugin has the same structure with AIMNet2 as the
backend; only the backend section of ``core.py`` differs.
"""

from __future__ import annotations

import logging

from PySide6.QtWidgets import QMessageBox

from .gui import CalculatorDialog

PLUGIN_NAME = "OrbMol Calculator"
PLUGIN_VERSION = "0.2.0"
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_SUPPORTED_PYTHON_VERSION = ">=3.12, <3.13"
PLUGIN_LICENSE = "LGPL-3.0-or-later"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Machine-learning potential calculations with OrbMol (trained on "
    "OMol25, wB97M-V): single-point energy and forces, geometry "
    "optimization and harmonic frequencies for molecules of elements H to "
    "Bi, with any charge and multiplicity. Runs on CPU or CUDA. Install: "
    "pip install orb-models (needs Python 3.12)."
)
PLUGIN_TAGS = ["Analysis", "Optimization"]
PLUGIN_DEPENDENCIES = ["orb-models", "ase"]

logger = logging.getLogger(__name__)

_launch_fn = None


def run_plugin(context):
    """Open (or raise) the calculator dialog."""
    mw = context.get_main_window()

    if not context.current_mol:
        QMessageBox.warning(mw, PLUGIN_NAME, "No molecule loaded.")
        return

    win = context.get_window("main_panel")
    if win:
        win.show()
        win.raise_()
        win.activateWindow()
        return

    dialog = CalculatorDialog(context, parent=mw)
    context.register_window("main_panel", dialog)
    dialog.show()


def initialize(context):
    """Register the plugin in the Extensions menu."""
    global _launch_fn
    _launch_fn = lambda: run_plugin(context)  # noqa: E731
    context.add_menu_action(f"Extensions/{PLUGIN_NAME}...", _launch_fn)


def run(mw):
    """Legacy entry point (Plugins menu auto-registration)."""
    if hasattr(mw, "host"):
        mw = mw.host
    if _launch_fn:
        _launch_fn()
