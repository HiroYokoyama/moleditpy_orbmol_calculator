"""Dialog for the OrbMol Calculator plugin.

Layout follows the Tblite Calculator (settings left, results right;
Save plot / Save GIF; Save / Load results) and the optimisation flow
follows the xTB Optimizer (live step table, Cancel, coordinates
written back with an undo checkpoint).  Everything that does not name
the backend is shared line for line with the AIMNet2 Calculator.
"""

from __future__ import annotations

import logging
import math
import os

import numpy as np

from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import core
from .plots import ConvergencePlot
from .summary import SummaryPanel, SummaryRow
from .vibrations import VibrationPanel
from .worker import CalculationWorker

logger = logging.getLogger(__name__)

FRAMES_PER_GIF = 20  # one cycle, as the 3D animation

PLUGIN_NAME = "OrbMol Calculator"

MODE_LABELS = (
    ("singlepoint", "Single point (energy, forces, charges)"),
    ("optimization", "Geometry optimization"),
    ("frequencies", "Frequencies (at current geometry)"),
    ("opt_freq", "Optimization + frequencies"),
)


class CalculatorDialog(QDialog):
    """Settings + results dialog."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle(PLUGIN_NAME)
        self.setMinimumSize(900, 600)
        self.resize(1200, 780)
        self._worker: CalculationWorker | None = None
        self._symbols: list[str] = []
        self._run_mol = None
        # The last finished run, for Save results.
        self._result: dict | None = None
        self._settings: dict | None = None
        self._positions: list | None = None
        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Settings on the left (scrolls when the screen is short), results
        # on the right, so the summary and the plots keep their height.
        outer = QVBoxLayout(self)
        outer.setSpacing(8)
        self.body = QSplitter(Qt.Orientation.Horizontal)
        settings = QWidget()
        root = QVBoxLayout(settings)
        root.setContentsMargins(0, 0, 6, 0)
        root.setSpacing(8)

        grp = QGroupBox("Settings")
        form = QFormLayout(grp)

        self.combo_mode = QComboBox()
        for key, label in MODE_LABELS:
            self.combo_mode.addItem(label, key)
        self.combo_mode.currentIndexChanged.connect(self._update_enabled)
        form.addRow("Task:", self.combo_mode)

        self.combo_model = QComboBox()
        for spec in core.MODELS:
            self.combo_model.addItem(spec.label, spec.key)
            self.combo_model.setItemData(
                self.combo_model.count() - 1, spec.note, Qt.ItemDataRole.ToolTipRole
            )
        self.combo_model.setCurrentIndex(
            max(0, self.combo_model.findData(core.DEFAULT_MODEL))
        )
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        form.addRow("Model:", self.combo_model)
        self.lbl_model_note = QLabel()
        self.lbl_model_note.setWordWrap(True)
        form.addRow("", self.lbl_model_note)

        # Backend-specific choices (declared in core.BACKEND_OPTIONS).
        self.backend_combos: dict[str, QComboBox] = {}
        for name, label, choices, tip in core.BACKEND_OPTIONS:
            combo = QComboBox()
            for text, value in choices:
                combo.addItem(text, value)
            combo.setToolTip(tip)
            self.backend_combos[name] = combo
            form.addRow(label, combo)

        self.combo_device = QComboBox()
        self.combo_device.addItems(list(core.DEVICES))
        self.combo_device.setToolTip("auto = CUDA when available, otherwise CPU.")
        form.addRow("Device:", self.combo_device)

        self.chk_auto_charge = QCheckBox("Read charge and spin from the molecule")
        self.chk_auto_charge.setChecked(True)
        self.chk_auto_charge.setToolTip(
            "Uses the RDKit formal charge and radical electrons. Uncheck to "
            "set them by hand, e.g. for a triplet."
        )
        self.chk_auto_charge.toggled.connect(self._update_enabled)
        form.addRow("", self.chk_auto_charge)

        self.spin_charge = QSpinBox()
        self.spin_charge.setRange(-20, 20)
        form.addRow("Charge:", self.spin_charge)

        self.spin_multiplicity = QSpinBox()
        self.spin_multiplicity.setRange(1, 21)
        self.spin_multiplicity.setValue(1)
        self.spin_multiplicity.setToolTip(
            "Spin multiplicity 2S+1. 1 = closed shell, 2 = doublet, 3 = triplet."
        )
        form.addRow("Spin multiplicity:", self.spin_multiplicity)
        root.addWidget(grp)

        grp_opt = QGroupBox("Optimization")
        opt = QFormLayout(grp_opt)
        self.combo_optimizer = QComboBox()
        self.combo_optimizer.addItems(list(core.OPTIMIZERS))
        opt.addRow("Optimizer:", self.combo_optimizer)
        self.spin_fmax = QDoubleSpinBox()
        self.spin_fmax.setRange(1e-4, 10.0)
        self.spin_fmax.setDecimals(4)
        self.spin_fmax.setSingleStep(0.01)
        self.spin_fmax.setValue(0.01)
        self.spin_fmax.setToolTip("Convergence threshold on the largest atomic force (eV/A).")
        opt.addRow("Force threshold (eV/A):", self.spin_fmax)
        self.spin_maxsteps = QSpinBox()
        self.spin_maxsteps.setRange(1, 10000)
        self.spin_maxsteps.setValue(500)
        opt.addRow("Max steps:", self.spin_maxsteps)
        self.grp_opt = grp_opt
        root.addWidget(grp_opt)

        root.addStretch(1)
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidget(settings)
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.settings_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.settings_scroll.setMinimumWidth(
            settings.minimumSizeHint().width()
            + self.settings_scroll.verticalScrollBar().sizeHint().width())
        self.body.addWidget(self.settings_scroll)
        # Scrolling the settings must not change the value under the mouse.
        self._wheel_guard = _ScrollWheelGuard(self.settings_scroll)
        for widget in settings.findChildren(QAbstractSpinBox) + settings.findChildren(QComboBox):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(self._wheel_guard)

        # -- Results ----------------------------------------------------
        results = QWidget()
        root = QVBoxLayout(results)
        root.setContentsMargins(6, 0, 0, 0)
        root.setSpacing(8)
        self.summary = SummaryPanel()
        root.addWidget(self.summary)

        self.tabs = QTabWidget()
        self.conv_plot = ConvergencePlot()
        self.tbl_steps = self._make_table(["Step", "Energy (eV)", "Fmax (eV/A)"])
        self.opt_tab = QSplitter(Qt.Orientation.Vertical)
        self.opt_tab.addWidget(self.conv_plot)
        self.opt_tab.addWidget(self.tbl_steps)
        self.opt_tab.setStretchFactor(0, 3)
        self.opt_tab.setStretchFactor(1, 1)
        self.tabs.addTab(self.opt_tab, "Optimization")
        self.tbl_atoms = self._make_table(["#", "Element", "Charge (e)", "|F| (eV/A)"])
        self.tabs.addTab(self.tbl_atoms, "Atoms")
        self.vibrations = VibrationPanel(self.context)
        self.tabs.addTab(self.vibrations, "Vibrations")
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(5000)
        self.tabs.addTab(self.log_text, "Log")
        root.addWidget(self.tabs, 1)
        save_row = QHBoxLayout()
        save_row.addStretch()
        self.btn_save_plot = QPushButton("Save plot…")
        self.btn_save_plot.setToolTip(
            "Save the graph on this tab as PNG or SVG, or its data as CSV.")
        self.btn_save_plot.clicked.connect(self.save_plot)
        save_row.addWidget(self.btn_save_plot)
        self.btn_save_gif = QPushButton("Save GIF…")
        self.btn_save_gif.setToolTip("Save the selected mode's animation as a GIF.")
        self.btn_save_gif.clicked.connect(self.save_gif)
        save_row.addWidget(self.btn_save_gif)
        root.addLayout(save_row)
        self.tabs.currentChanged.connect(lambda _i: self._update_media_buttons())
        self.vibrations.table.currentCellChanged.connect(
            lambda *_: self._update_media_buttons())
        self.body.addWidget(results)
        self.body.setStretchFactor(0, 0)
        self.body.setStretchFactor(1, 1)
        self.body.setChildrenCollapsible(False)
        self._sized = False
        outer.addWidget(self.body, 1)
        root = outer

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        self.lbl_status = QLabel("Ready.")
        root.addWidget(self.lbl_status)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("Run")
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self._on_run)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_save = QPushButton("Save results…")
        self.btn_save.setToolTip(
            "Writes a text report (.txt) and the run for Load results (.json).")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self.save_results)
        self.btn_load = QPushButton("Load results…")
        self.btn_load.setToolTip(
            "Show a run saved with Save results (its .json file) again.")
        self.btn_load.clicked.connect(self.load_results)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_run)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_save)
        btn_row.addWidget(self.btn_load)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        self._on_model_changed()
        self._update_enabled()

    @staticmethod
    def _make_table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setStretchLastSection(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        return table

    # ------------------------------------------------------------------
    # Widget state
    # ------------------------------------------------------------------

    def _mode(self) -> str:
        return self.combo_mode.currentData()

    def _on_model_changed(self):
        spec = core.MODELS_BY_KEY.get(self.combo_model.currentData())
        self.lbl_model_note.setText(spec.note if spec else "")

    def _update_enabled(self):
        running = self._worker is not None
        manual = not self.chk_auto_charge.isChecked()
        for w in (self.combo_mode, self.combo_model, self.combo_device,
                  self.chk_auto_charge, *self.backend_combos.values()):
            w.setEnabled(not running)
        self.spin_charge.setEnabled(not running and manual)
        self.spin_multiplicity.setEnabled(not running and manual)
        self.grp_opt.setEnabled(
            not running and self._mode() in ("optimization", "opt_freq")
        )
        self.btn_run.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_save.setEnabled(not running and self._result is not None)
        self.btn_load.setEnabled(not running)
        self.progress_bar.setVisible(running)
        self._update_media_buttons()

    def _append_log(self, text: str):
        self.log_text.appendPlainText(text)

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def collect_settings(self, mol) -> dict:
        """Charge / multiplicity / model checks; raises ValueError."""
        if self.chk_auto_charge.isChecked():
            try:
                charge, mult = core.derive_charge_and_multiplicity(mol)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not derive charge/multiplicity: %s", exc)
                charge, mult = 0, 1
            # Show what is used, so a wrong perception is visible.
            self.spin_charge.setValue(charge)
            self.spin_multiplicity.setValue(mult)
        else:
            charge = self.spin_charge.value()
            mult = self.spin_multiplicity.value()
        backend = {name: combo.currentData() for name, combo in self.backend_combos.items()}
        backend["precision"] = core.resolve_precision(backend["precision"], self._mode())
        return {
            "mode": self._mode(),
            "model": self.combo_model.currentData(),
            "device": self.combo_device.currentText(),
            "charge": int(charge),
            "multiplicity": int(mult),
            "optimizer": self.combo_optimizer.currentText(),
            "fmax": float(self.spin_fmax.value()),
            "max_steps": int(self.spin_maxsteps.value()),
            "unchecked_xyz": core.is_unchecked_xyz(mol),
            "backend_options": backend,
        }

    def _on_run(self):
        if self._worker is not None:
            return
        # Put the editor's coordinates back before reading them.
        self.vibrations.stop()
        mol = self.context.current_mol
        try:
            numbers, positions = core.extract_numbers_positions(mol)
            settings = self.collect_settings(mol)
            model, notes = core.check_model(
                settings["model"], numbers, settings["charge"], settings["multiplicity"]
            )
        except ValueError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - a corrupt molecule must not crash the slot
            QMessageBox.critical(self, PLUGIN_NAME, f"Failed to read molecule: {exc}")
            return
        settings["model"] = model
        if settings["unchecked_xyz"] and self.chk_auto_charge.isChecked():
            # Without formal charges an ion would be run as a neutral molecule.
            used = f"charge {settings['charge']:+d} and multiplicity {settings['multiplicity']}"
            answer = QMessageBox.question(
                self, PLUGIN_NAME,
                "This molecule was loaded from XYZ without chemistry checks, so "
                f"its charge and spin are not known.\nRun with {used}?\n\n"
                "To use other values, choose No, untick 'Read charge and spin "
                "from the molecule' and set them.")
            if answer != QMessageBox.StandardButton.Yes:
                return
            notes = [*notes, f"Charge and spin not known from the XYZ file: used {used}."]

        self._symbols = [core.element_symbol(z) for z in numbers]
        self._run_mol = mol
        self._result = None
        self._settings = settings
        self._positions = positions
        for table in (self.tbl_steps, self.tbl_atoms):
            table.setRowCount(0)
        self.vibrations.clear()
        self.conv_plot.reset(settings["fmax"])
        self.summary.clear("Running...")
        self.log_text.clear()
        for note in notes:
            self._append_log(note)

        self._worker = CalculationWorker(numbers, positions, settings, parent=self)
        self._worker.log_message.connect(self._append_log)
        self._worker.step_update.connect(self._on_step_update)
        self._worker.result_ready.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._worker_stopped)
        self._update_enabled()
        self.lbl_status.setText("Running...")
        if settings["mode"] in ("optimization", "opt_freq"):
            self.tabs.setCurrentWidget(self.opt_tab)
        self._worker.start()

    def _on_cancel(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.lbl_status.setText("Cancelling...")
            self.btn_cancel.setEnabled(False)

    def _on_step_update(self, step: int, energy: float, fmax: float):
        row = self.tbl_steps.rowCount()
        self.tbl_steps.insertRow(row)
        self.tbl_steps.setItem(row, 0, QTableWidgetItem(str(step)))
        self.tbl_steps.setItem(row, 1, QTableWidgetItem(f"{energy:.6f}"))
        self.tbl_steps.setItem(row, 2, QTableWidgetItem(f"{fmax:.4f}"))
        self.tbl_steps.scrollToBottom()
        self.conv_plot.add_point(step, energy, fmax)
        self.lbl_status.setText(f"Step {step}  |  E = {energy:.6f} eV  |  Fmax = {fmax:.4f} eV/A")

    def _worker_stopped(self):
        self._worker = None
        self._update_enabled()

    def _on_failed(self, message: str):
        first = message.splitlines()[0] if message else ""
        self.lbl_status.setText(f"Stopped: {first}")
        self.summary.clear(f"Stopped: {first}" if first else "Stopped.",
                           "warn" if message == "Cancelled by user." else "bad")
        self._append_log(message)
        if message != "Cancelled by user.":
            QMessageBox.warning(self, PLUGIN_NAME, message)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    @staticmethod
    def summary_rows(r: dict):
        """The headline and rows shown in the summary panel."""
        headline = SummaryRow(
            "Energy", f"{r['energy_ev']:.6f} eV",
            f"{r['energy_hartree']:.8f} Eh, {r['energy_kcal_mol']:.3f} kcal/mol")
        options = ", ".join(f"{k} {v}" for k, v in (r.get("backend_options") or {}).items())
        rows = [
            SummaryRow("Model", str(r.get("model")), options),
            SummaryRow("Charge / mult.", f"{r.get('charge', 0):+d} / {r.get('multiplicity', 1)}"),
            SummaryRow("Max force", f"{r['max_force_ev_per_angstrom']:.4f} eV/A"),
            SummaryRow("RMS force", f"{r['rms_force_ev_per_angstrom']:.4f} eV/A"),
        ]
        if r.get("dipole_magnitude_debye") is not None:
            rows.append(SummaryRow("Dipole", f"{r['dipole_magnitude_debye']:.3f} D",
                                   "from charges"))
        if "converged" in r:
            rows.append(SummaryRow(
                "Optimization",
                f"{'converged' if r['converged'] else 'NOT converged'} in {r['steps']} steps",
                str(r.get("optimizer") or ""), "good" if r["converged"] else "warn"))
        if "frequencies_cm1" in r:
            n_imag = r["n_imaginary"]
            rows.append(SummaryRow(
                "Frequencies", f"{len(r['frequencies_cm1'])} modes, {n_imag} imaginary",
                f"{r.get('hessian_method')} Hessian", "warn" if n_imag else "good"))
            rows.append(SummaryRow("ZPE", f"{r['zpe_kcal_mol']:.3f} kcal/mol"))
            if (r.get("backend_options") or {}).get("precision") == "float32-high":
                rows.append(SummaryRow(
                    "Precision", "float32-high",
                    "orb-models recommends float32-highest for frequencies"))
            if not r.get("stationary", True):
                rows.append(SummaryRow(
                    "Warning", "not a stationary point",
                    "forces > 0.05 eV/A; optimize first for meaningful frequencies", "bad"))
        return headline, rows

    def format_summary(self, r: dict) -> str:
        headline, rows = self.summary_rows(r)
        return "\n".join([headline.text()] + [row.text() for row in rows])

    def _display(self, r: dict):
        """Fill the summary and every tab from a result (run or loaded)."""
        self._result = r
        if r.get("positions") is not None:
            self._positions = r["positions"]  # optimised geometry
        self.btn_save.setEnabled(self._worker is None)
        self.summary.set_result(*self.summary_rows(r))
        self._fill_atoms(r)
        fmaxes = r.get("fmaxes")
        if fmaxes and r.get("energies_ev"):
            self.conv_plot.reset(r.get("fmax_threshold"))
            self.tbl_steps.setRowCount(0)
            for step, (energy, fmax) in enumerate(zip(r["energies_ev"], fmaxes)):
                self._on_step_update(step, energy, fmax)
        if "frequencies_cm1" in r:
            self.vibrations.set_modes(
                r["frequencies_cm1"], r.get("normal_modes") or [], r.get("positions"),
                self._run_mol, r.get("ir_intensities_km_mol"))
            self.tabs.setCurrentWidget(self.vibrations)
        self._update_media_buttons()

    def _on_result(self, r: dict):
        applied = True
        if "converged" in r:
            applied = self._apply_positions(r["positions"])
        self._display(r)
        if not applied:
            return
        if "converged" in r:
            msg = (f"Optimization {'converged' if r['converged'] else 'stopped (not converged)'}"
                   f" in {r['steps']} steps. Coordinates updated.")
            self.lbl_status.setText(msg)
            self.context.show_status_message(f"{PLUGIN_NAME}: {msg}", 5000)
        else:
            self.lbl_status.setText("Done.")


    def showEvent(self, event):  # noqa: N802 - Qt API
        super().showEvent(event)
        if not self._sized:
            # Settings at their narrowest; the results get the rest.
            self._sized = True
            self.body.setSizes([self.settings_scroll.minimumWidth(),
                                max(1, self.body.width() - self.settings_scroll.minimumWidth())])

    # ------------------------------------------------------------------
    # Plots, GIF, saving and loading
    # ------------------------------------------------------------------

    def _update_media_buttons(self):
        tab = self.tabs.currentWidget()
        if tab is self.opt_tab:
            self.btn_save_plot.setEnabled(bool(self.conv_plot.steps))
        elif tab is self.vibrations:
            self.btn_save_plot.setEnabled(bool(self.vibrations.freqs))
        else:
            self.btn_save_plot.setEnabled(False)
        self.btn_save_gif.setEnabled(
            tab is self.vibrations and self.vibrations.current_mode() is not None)

    def save_plot(self):
        from . import media

        tab = self.tabs.currentWidget()
        if tab is self.opt_tab and self.conv_plot.steps:
            widget, name = self.conv_plot, "optimization"
            text = media.convergence_csv(self.conv_plot)
        elif tab is self.vibrations and self.vibrations.freqs:
            widget = self.vibrations.spectrum
            text = media.spectrum_csv(self.vibrations.freqs, self.vibrations.intensities)
            name = "spectrum"
        else:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save plot", f"{name}.png", media.PLOT_FILTERS)
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += {"SVG": ".svg", "CSV": ".csv"}.get((chosen or "PNG")[:3], ".png")
        try:
            path = media.save_plot(widget, path, text)
        except (OSError, ImportError) as exc:
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not save the plot:\n{exc}")
            return
        self.lbl_status.setText(f"Saved {os.path.basename(path)}.")

    def save_gif(self):
        from . import media

        panel = self.vibrations
        idx = panel.current_mode()
        problem = panel.animation_problem()
        if idx is None or problem is not None:
            QMessageBox.information(self, PLUGIN_NAME, problem or "Select a mode first.")
            return
        try:
            import PIL  # noqa: F401
        except ImportError:
            QMessageBox.warning(self, PLUGIN_NAME,
                                "Saving a GIF needs Pillow (pip install pillow).")
            return
        options = media.GifOptionsDialog(self)
        if options.exec() != QDialog.DialogCode.Accepted:
            return
        opts = options.options()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save GIF", f"mode{idx + 1}.gif", "GIF image (*.gif)")
        if not path:
            return
        if not path.lower().endswith(".gif"):
            path += ".gif"
        try:
            frames = media.capture_mode_frames(
                panel, FRAMES_PER_GIF, transparent=opts["transparent"])
            media.write_gif(frames, path, fps=opts["fps"],
                            transparent=opts["transparent"],
                            high_quality=opts["high_quality"])
        except Exception as exc:  # noqa: BLE001 - Qt slot; report, never crash the host
            logger.exception("Saving the GIF failed")
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not save the GIF:\n{exc}")
            return
        self.lbl_status.setText(f"Saved {os.path.basename(path)}.")

    def load_results(self):
        """Show a run saved with Save results (its JSON file)."""
        from . import export

        if self._worker is not None and self._worker.isRunning():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load results", "", f"{PLUGIN_NAME} results (*.json)")
        if not path:
            return
        try:
            doc = export.load_result_json(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not load the results:\n{exc}")
            return
        self._show_loaded(doc, os.path.basename(path))

    def _final_molblock(self) -> str:
        """The calculated molecule at the final geometry, for the JSON file."""
        from rdkit import Chem

        mol = self._run_mol
        if mol is None or self._positions is None or mol.GetNumAtoms() != len(self._positions):
            return ""
        try:
            copy = Chem.Mol(mol)
            conf = copy.GetConformer()
            for i, (x, y, z) in enumerate(self._positions):
                conf.SetAtomPosition(i, (float(x), float(y), float(z)))
            return Chem.MolToMolBlock(copy)
        except (ValueError, RuntimeError):
            return ""

    def _show_loaded(self, doc: dict, name: str = "", open_molecule: bool | None = None) -> bool:
        """Show a loaded run.

        ``open_molecule``: True puts the saved molecule into the editor,
        None asks when the editor holds a different molecule, False never
        replaces it.  Returns False when the user kept the open document.
        """
        from . import export

        self.vibrations.stop()
        result = doc["result"]
        symbols = list(doc.get("symbols") or [])
        saved = result.get("positions") or doc.get("positions_angstrom")

        def is_saved_molecule(mol):
            return (mol is not None and saved is not None
                    and [a.GetSymbol() for a in mol.GetAtoms()] == symbols
                    and export.same_bonds(mol, doc))

        mol = getattr(self.context, "current_mol", None)
        matches = is_saved_molecule(mol)
        if not matches and open_molecule is not False:
            if open_molecule is None:
                open_molecule = QMessageBox.question(
                    self, PLUGIN_NAME,
                    "The editor holds a different molecule.\nOpen the saved "
                    "molecule in the editor?") == QMessageBox.StandardButton.Yes
            saved_mol = export.molecule_from_doc(doc) if open_molecule else None
            if saved_mol is not None:
                if not self._open_in_editor(saved_mol):
                    self.lbl_status.setText("Loading cancelled.")
                    return False
                mol = getattr(self.context, "current_mol", None)
                matches = is_saved_molecule(mol)
        self._symbols = symbols
        self._settings = doc.get("settings") or None
        self._positions = doc.get("positions_angstrom")
        # The 3D view features (mode animation) work on the editor molecule
        # when it is the same molecule; offer to put the saved geometry in.
        self._run_mol = None
        note = ""
        if matches:
            self._run_mol = mol
            try:
                current = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
                moved = np.abs(current - np.asarray(saved, dtype=float)).max() > 1e-4
            except (ValueError, RuntimeError):
                moved = True
            if moved:
                answer = QMessageBox.question(
                    self, PLUGIN_NAME,
                    "The molecule in the editor matches the saved run but its "
                    "geometry differs.\nPut the saved geometry into the editor? "
                    "(Needed to animate the modes; it can be undone.)")
                if answer == QMessageBox.StandardButton.Yes:
                    if not self._apply_positions(saved):
                        note = " The saved geometry could not be applied."
                else:
                    note = " The editor keeps its geometry, so modes are not animated."
        else:
            note = (" The editor holds a different molecule, so the 3D view "
                    "features are off." if symbols else "")
        for table in (self.tbl_steps, self.tbl_atoms):
            table.setRowCount(0)
        self.conv_plot.reset()
        self.vibrations.clear()
        self._display(result)
        self.lbl_status.setText(f"Loaded {name}.{note}".replace("Loaded .", "Loaded."))
        return True

    def _open_in_editor(self, mol) -> bool:
        """Open ``mol`` as a new document; False if the user keeps the old one.

        Same steps as the host's own 3D loaders. Setting only the molecule
        would leave the old 2D drawing and file name in place, and the next
        save would write both structures into the old project.
        """
        mw = self.context.get_main_window()
        if mw is not None:
            if not mw.state_manager.check_unsaved_changes():
                return False
            mw.edit_actions_manager.clear_all(skip_check=True)
            # Keeps the host's RDKit optimization off, as for any such XYZ.
            mw.is_xyz_derived = core.is_unchecked_xyz(mol)
        self.context.current_mol = mol
        self.context.enter_3d_viewer_mode()
        self.context.reset_3d_camera()
        self.context.push_undo_checkpoint()
        return True

    def _confirm_overwrite(self, paths) -> bool:
        """Ask before replacing files the save dialog did not mention."""
        names = "\n".join(os.path.basename(p) for p in paths)
        return QMessageBox.question(
            self, PLUGIN_NAME, f"These files exist already:\n{names}\n\nReplace them?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def save_results(self):
        """Write the text report and the JSON file."""
        if self._result is None:
            return
        from . import PLUGIN_VERSION, export

        model = str(self._result.get("model", "calculator")).replace("-", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save results", f"{model}_results.txt", "Text report (*.txt)")
        if not path:
            return
        try:
            written = export.write_results(
                path, self._result, symbols=self._symbols, positions=self._positions,
                summary_text=self.format_summary(self._result), settings=self._settings,
                plugin_version=PLUGIN_VERSION, molblock=self._final_molblock(),
                confirm=self._confirm_overwrite)
        except (OSError, ValueError) as exc:
            logger.exception("Saving results failed")
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not save the results:\n{exc}")
            return
        if not written:
            return
        names = ", ".join(os.path.basename(p) for p in written)
        self.lbl_status.setText(f"Saved {names}.")

    def _fill_atoms(self, r: dict):
        forces = r.get("forces_ev_per_angstrom") or []
        charges = r.get("charges")
        self.tbl_atoms.setRowCount(len(forces))
        for i, f in enumerate(forces):
            sym = self._symbols[i] if i < len(self._symbols) else "?"
            q = f"{charges[i]:+.4f}" if charges else "-"
            self.tbl_atoms.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.tbl_atoms.setItem(i, 1, QTableWidgetItem(sym))
            self.tbl_atoms.setItem(i, 2, QTableWidgetItem(q))
            self.tbl_atoms.setItem(i, 3, QTableWidgetItem(f"{math.sqrt(sum(c * c for c in f)):.4f}"))

    def _apply_positions(self, new_positions) -> bool:
        """Write optimized coordinates back, as the xTB Optimizer does."""
        mol = self.context.current_mol
        # The run is asynchronous: if another molecule was loaded meanwhile,
        # SetAtomPosition would silently overwrite the wrong structure.
        if mol is None or mol is not self._run_mol or mol.GetNumAtoms() != len(new_positions):
            msg = ("The molecule changed while the calculation was running, so "
                   "the optimized coordinates were discarded.")
            self.lbl_status.setText(msg)
            self._append_log(msg)
            QMessageBox.warning(self, PLUGIN_NAME, msg)
            return False
        try:
            if any(len(p) != 3 or not all(math.isfinite(float(v)) for v in p)
                   for p in new_positions):
                raise ValueError("Optimizer returned invalid coordinates.")
            conf = mol.GetConformer()
            for i, (x, y, z) in enumerate(new_positions):
                conf.SetAtomPosition(i, (float(x), float(y), float(z)))
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.exception("Failed to apply optimized coordinates")
            self.lbl_status.setText(f"Error applying coordinates: {exc}")
            return False
        self.context.current_mol = mol
        self.context.refresh_3d_view()
        self.context.push_undo_checkpoint()
        return True

    # ------------------------------------------------------------------
    # Lifecycle (same contract as the xTB Optimizer)
    # ------------------------------------------------------------------

    def _may_close(self) -> bool:
        if not (self._worker and self._worker.isRunning()):
            return True
        reply = QMessageBox.question(
            self, PLUGIN_NAME, "A calculation is still running. Cancel and close?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return False
        self._on_cancel()
        if not self._worker.wait(5000):
            self.lbl_status.setText("Cancelling; close again when the calculation stops.")
            return False
        return True

    def done(self, result: int):
        """Every close route (Close, Esc, window X) arrives here."""
        if not self._may_close():
            return
        self.vibrations.shutdown()
        self.context.register_window("main_panel", None)
        super().done(result)


class _ScrollWheelGuard(QObject):
    """Sends the wheel to the scroll area unless the field has focus.

    Without it, scrolling the settings column changes whichever spin box
    or combo box passes under the mouse.
    """

    def __init__(self, scroll_area):
        super().__init__(scroll_area)
        self._scroll = scroll_area

    def eventFilter(self, obj, event):  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            QCoreApplication.sendEvent(self._scroll.viewport(), event)
            return True
        return False
