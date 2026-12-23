"""Vibrational modes: table, spectrum and animation in the 3D view.

Shared line for line by the AIMNet2 and OrbMol Calculators,
including the arrow-scale control from the Tblite Calculator.  The
animation follows the PySCF Calculator's FreqVisualizer: the selected
mode is played by drawing a displaced copy of the editor molecule, so
the molecule itself (what the host saves) never moves, and arrows show
the displacement while paused.  Unlike the PySCF version the modes
are only animated on the very molecule and geometry they were computed
for; anything else is refused with a note instead of being guessed.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from rdkit import Chem

from .plots import SpectrumPlot

logger = logging.getLogger(__name__)

ARROW_ACTOR = "calculator_mode_arrows"
FRAMES_PER_CYCLE = 20
POSITION_TOLERANCE = 1e-3  # A: geometry must be the computed one


def peak_normalised(modes) -> np.ndarray:
    """Scale each mode so its largest atomic displacement is 1 A."""
    modes = np.asarray(modes, dtype=float)
    if modes.ndim != 3 or modes.size == 0:
        return modes
    peak = np.linalg.norm(modes, axis=2).max(axis=1)
    peak[peak <= 0.0] = 1.0
    return modes / peak[:, None, None]


def format_frequency(f: float) -> str:
    return f"{abs(f):.1f}i" if f < 0 else f"{f:.1f}"


class VibrationPanel(QWidget):
    """Mode list + spectrum + animation controls."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.freqs: list[float] = []
        self.modes = np.zeros((0, 0, 3))
        self.intensities = None
        self._mol = None
        self._rest = None        # coordinates the modes belong to
        self._frame_mol = None   # displaced copy drawn while animating
        self._frame = 0
        self._arrows_shown = False
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._next_frame)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.lbl_note = QLabel()
        self.lbl_note.setWordWrap(True)
        self.lbl_note.setVisible(False)
        layout.addWidget(self.lbl_note)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Mode", "cm-1"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.currentCellChanged.connect(lambda row, *_: self._on_row(row))
        split.addWidget(self.table)
        self.spectrum = SpectrumPlot()
        self.spectrum.stickClicked.connect(
            lambda i: self.select_mode(self.spectrum.mode_for_stick(i)))
        split.addWidget(self.spectrum)
        split.setSizes([260, 400])
        layout.addWidget(split, 1)

        ctrl = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.setToolTip("Animate the selected mode in the 3D view.")
        self.btn_play.clicked.connect(self.toggle_play)
        ctrl.addWidget(self.btn_play)
        ctrl.addWidget(QLabel("Amplitude (A):"))
        self.spin_amp = QDoubleSpinBox()
        self.spin_amp.setRange(0.05, 2.0)
        self.spin_amp.setSingleStep(0.05)
        self.spin_amp.setValue(0.3)
        self.spin_amp.setToolTip("Largest atomic displacement in the animation.")
        ctrl.addWidget(self.spin_amp)
        self.chk_arrows = QCheckBox("Arrows")
        self.chk_arrows.setChecked(True)
        self.chk_arrows.setToolTip("Show the displacement of the selected mode "
                                   "while the animation is stopped.")
        self.chk_arrows.toggled.connect(lambda _on: self._show_arrows())
        ctrl.addWidget(self.chk_arrows)
        ctrl.addWidget(QLabel("Arrow scale:"))
        self.spin_arrow_scale = QDoubleSpinBox()
        self.spin_arrow_scale.setRange(0.1, 20.0)
        self.spin_arrow_scale.setSingleStep(0.5)
        self.spin_arrow_scale.setValue(2.0)
        self.spin_arrow_scale.setToolTip(
            "Arrow length relative to the animation amplitude.")
        self.spin_arrow_scale.valueChanged.connect(lambda _v: self._show_arrows())
        ctrl.addWidget(self.spin_arrow_scale)
        ctrl.addStretch()
        layout.addLayout(ctrl)
        self._update_controls()

    # -- data ------------------------------------------------------------

    def set_modes(self, freqs, modes, positions, mol, intensities=None):
        """Show a new set of modes computed at ``positions`` for ``mol``."""
        self.stop()
        self._clear_arrows()
        self.freqs = [float(f) for f in freqs]
        self.modes = peak_normalised(modes) if len(self.freqs) else np.zeros((0, 0, 3))
        self.intensities = (list(intensities)
                            if intensities is not None and len(intensities) == len(self.freqs)
                            else None)
        self._mol = mol
        self._rest = np.asarray(positions, dtype=float) if positions is not None else None

        headers = ["Mode", "cm-1"]
        if self.intensities is not None:
            headers.append("IR km/mol")
        self.table.blockSignals(True)
        self.table.clear()
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        tips = ("", "Harmonic frequency (cm-1); i marks an imaginary mode.",
                "Approximate IR intensity (km/mol) from the model's atomic charges.")
        for col in range(len(headers)):
            self.table.horizontalHeaderItem(col).setToolTip(tips[col])
        self.table.setRowCount(len(self.freqs))
        for i, f in enumerate(self.freqs):
            self.table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.table.setItem(i, 1, QTableWidgetItem(format_frequency(f)))
            if self.intensities is not None:
                v = self.intensities[i]
                self.table.setItem(i, 2, QTableWidgetItem("-" if v is None else f"{v:.1f}"))
        self.table.blockSignals(False)
        self.spectrum.set_spectrum(self.freqs, self.intensities)
        self._refresh_note()
        self._update_controls()

    def clear(self):
        self.set_modes([], [], None, None)

    def current_mode(self) -> int | None:
        row = self.table.currentRow()
        return row if 0 <= row < len(self.freqs) else None

    def select_mode(self, index: int):
        if 0 <= index < len(self.freqs):
            self.table.setCurrentCell(index, 0)

    # -- animation guards ------------------------------------------------

    def animation_problem(self) -> str | None:
        """Why the modes cannot be shown in the 3D view, or None."""
        if not self.freqs:
            return "No vibrational modes."
        mol = getattr(self.context, "current_mol", None)
        if mol is None or mol is not self._mol:
            return ("The editor holds a different molecule now, so the modes "
                    "cannot be animated. Run the calculation again to view them.")
        try:
            current = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
        except (AttributeError, RuntimeError, ValueError):
            return "The editor molecule has no 3D coordinates."
        if self._rest is None or current.shape != self._rest.shape:
            return ("The molecule in the editor has a different number of atoms "
                    "from the calculation, so the modes cannot be animated.")
        if self.modes.shape[1:] != current.shape:
            return "The modes do not match the molecule in the editor."
        if np.abs(current - self._rest).max() > POSITION_TOLERANCE:
            return ("The structure in the editor has moved since the calculation, "
                    "so the modes cannot be animated. Run it again to view them.")
        return None

    def _refresh_note(self):
        note = self.animation_problem() if self.freqs and not self.timer.isActive() else None
        self.lbl_note.setText(note or "")
        self.lbl_note.setVisible(bool(note))

    def _update_controls(self):
        ok = self.current_mode() is not None and self.animation_problem() is None
        self.btn_play.setEnabled(ok or self.timer.isActive())
        self.spin_amp.setEnabled(bool(self.freqs))
        self.chk_arrows.setEnabled(bool(self.freqs))
        self.spin_arrow_scale.setEnabled(bool(self.freqs))

    # -- 3D view ---------------------------------------------------------

    def _plotter(self):
        try:
            return getattr(self.context, "plotter", None)
        except Exception:  # noqa: BLE001 - host without a 3D view
            return None

    def _redraw(self, mol=None):
        draw = getattr(self.context, "draw_molecule_3d", None)
        try:
            if draw is not None:
                draw(self._mol if mol is None else mol)
            else:
                self.context.refresh_3d_view()
        except (AttributeError, RuntimeError) as exc:
            logger.warning("3D redraw skipped: %s", exc)

    def _set_positions(self, coords):
        conf = self._frame_mol.GetConformer()
        for i, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(i, (float(x), float(y), float(z)))

    def draw_displaced(self, idx: int, phase: float):
        """Draw mode ``idx`` at ``phase`` (radians) without moving the molecule."""
        if self._frame_mol is None:
            self._frame_mol = Chem.Mol(self._mol)
        self._set_positions(self._rest + self.modes[idx] * self.spin_amp.value()
                            * math.sin(phase))
        self._redraw(self._frame_mol)

    def draw_rest(self):
        """Draw the molecule itself again.

        Only while the editor still shows it; drawing it after the user
        loaded another one would replace their view.
        """
        self._frame_mol = None
        if getattr(self.context, "current_mol", None) is self._mol:
            self._redraw()

    def _clear_arrows(self):
        plotter = self._plotter()
        if plotter is not None and self._arrows_shown:
            try:
                plotter.remove_actor(ARROW_ACTOR)
                plotter.render()
            except (AttributeError, RuntimeError, ValueError) as exc:
                logger.warning("arrow removal skipped: %s", exc)
        self._arrows_shown = False

    def _show_arrows(self):
        self._clear_arrows()
        idx = self.current_mode()
        if (idx is None or self.timer.isActive() or not self.chk_arrows.isChecked()
                or self.animation_problem() is not None):
            return
        plotter = self._plotter()
        if plotter is None:
            return
        try:
            plotter.add_arrows(self._rest, self.modes[idx], mag=self.spin_amp.value() * self.spin_arrow_scale.value(),
                               color="lightgreen", name=ARROW_ACTOR,
                               show_scalar_bar=False)
            plotter.render()
            self._arrows_shown = True
        except (AttributeError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("arrows skipped: %s", exc)

    def _on_row(self, row: int):
        if self.timer.isActive():
            self._frame = 0
        self.spectrum.select_mode(row if 0 <= row < len(self.freqs) else None)
        self._refresh_note()
        self._update_controls()
        self._show_arrows()

    def toggle_play(self):
        if self.timer.isActive():
            self.stop()
        else:
            self.play()

    def play(self):
        if self.current_mode() is None or self.animation_problem() is not None:
            self._refresh_note()
            self._update_controls()
            return
        self._clear_arrows()
        self._frame_mol = None
        self._frame = 0
        self.timer.start()
        self.btn_play.setText("Stop")
        self._update_controls()

    def _next_frame(self):
        idx = self.current_mode()
        # Also stops when the molecule was replaced or edited meanwhile.
        if idx is None or self.animation_problem() is not None:
            self.stop()
            return
        self._frame += 1
        phase = 2 * math.pi * (self._frame % FRAMES_PER_CYCLE) / FRAMES_PER_CYCLE
        try:
            self.draw_displaced(idx, phase)
        except (AttributeError, RuntimeError, ValueError) as exc:
            logger.warning("animation stopped: %s", exc)
            self.stop()

    def stop(self):
        """Stop the animation and draw the molecule itself again."""
        was_running = self.timer.isActive()
        self.timer.stop()
        self.btn_play.setText("Play")
        if was_running and self._mol is not None:
            self.draw_rest()
        self._refresh_note()
        self._update_controls()
        if was_running:
            self._show_arrows()

    def shutdown(self):
        """Called when the dialog closes: no timer, no arrows left behind."""
        self.stop()
        self._clear_arrows()
