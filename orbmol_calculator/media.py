"""Saving what the dialog draws: plot images / CSV and a mode GIF.

Shared line for line by the AIMNet2 and OrbMol Calculators, following
the Tblite Calculator. Kept apart from plots.py and vibrations.py.
The GIF options follow the other MoleditPy analyzers (FPS, transparent
background, adaptive palette).
"""

from __future__ import annotations

import csv
import io
import logging
import math
import os

import numpy as np
from PySide6.QtCore import QPoint, QRectF, QSize
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QSpinBox,
)

logger = logging.getLogger(__name__)

PLOT_FILTERS = "PNG image (*.png);;SVG image (*.svg);;CSV data (*.csv)"


# --- plots --------------------------------------------------------------

def convergence_csv(plot) -> str:
    """Optimisation trace of a ConvergencePlot."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["step", "energy_eV", "energy_rel_kcal_mol", "fmax_eV_per_A"])
    for step, e, rel, f in zip(plot.steps, plot.energies_ev, plot.relative_kcal(), plot.fmaxes):
        w.writerow([step, f"{e:.8f}", f"{rel:.6f}", f"{f:.6f}"])
    return buf.getvalue()


def spectrum_csv(freqs, intensities=None) -> str:
    """Mode list with wavenumbers and, if known, IR intensities."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    has_ir = intensities is not None
    w.writerow(["mode", "wavenumber_cm-1"] + (["ir_km_mol"] if has_ir else []))
    for i, f in enumerate(freqs):
        row = [i + 1, f"{f:.4f}"]
        if has_ir:
            v = intensities[i]
            row.append("" if v is None else f"{v:.6f}")
        w.writerow(row)
    return buf.getvalue()


def save_widget_image(widget, path: str, scale: float = 2.0) -> None:
    """Render ``widget`` to PNG (at ``scale``) or SVG, by extension."""
    size = widget.size()
    if path.lower().endswith(".svg"):
        from PySide6.QtSvg import QSvgGenerator

        gen = QSvgGenerator()
        gen.setFileName(path)
        gen.setSize(size)
        gen.setViewBox(QRectF(0, 0, size.width(), size.height()))
        gen.setTitle(widget.windowTitle() or "Calculator plot")
        painter = QPainter(gen)
        painter.fillRect(QRectF(0, 0, size.width(), size.height()),
                         widget.palette().window())
        widget.render(painter, QPoint())
        painter.end()
        return
    pix = QPixmap(QSize(int(size.width() * scale), int(size.height() * scale)))
    pix.setDevicePixelRatio(scale)
    pix.fill(widget.palette().window().color())
    widget.render(pix)
    if not pix.save(path, "PNG"):
        raise OSError(f"Could not write {path}")


def save_plot(widget, path: str, csv_text: str) -> str:
    """Write the plot as an image or its data as CSV; return the path used."""
    root, ext = os.path.splitext(path)
    ext = ext.lower()
    if ext not in (".png", ".svg", ".csv"):
        path, ext = root + ".png", ".png"
    if ext == ".csv":
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(csv_text)
    else:
        save_widget_image(widget, path)
    return path


# --- GIF ----------------------------------------------------------------

class GifOptionsDialog(QDialog):
    """FPS / transparent background / high quality, as in the analyzers."""

    def __init__(self, parent=None, fps: int = 20):
        super().__init__(parent)
        self.setWindowTitle("Export GIF Settings")
        form = QFormLayout(self)
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(1, 60)
        self.spin_fps.setValue(fps)
        self.chk_transparent = QCheckBox()
        self.chk_transparent.setChecked(True)
        self.chk_hq = QCheckBox()
        self.chk_hq.setChecked(True)
        self.chk_hq.setToolTip("Build a palette per frame (smoother colours, larger file).")
        form.addRow("FPS:", self.spin_fps)
        form.addRow("Transparent Background:", self.chk_transparent)
        form.addRow("High Quality (Adaptive):", self.chk_hq)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def options(self) -> dict:
        return {"fps": self.spin_fps.value(),
                "transparent": self.chk_transparent.isChecked(),
                "high_quality": self.chk_hq.isChecked()}


def write_gif(frames, path: str, fps: int = 20, transparent: bool = True,
              high_quality: bool = True) -> None:
    """Write RGB / RGBA frames (H x W x 3|4 uint8 arrays) as a looping GIF."""
    from PIL import Image

    if not frames:
        raise ValueError("No frames to write.")
    images = []
    for arr in frames:
        img = Image.fromarray(np.asarray(arr, dtype=np.uint8))
        has_alpha = img.mode == "RGBA"
        if transparent and has_alpha:
            alpha = img.split()[3]
            if high_quality:
                pal = img.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE,
                                                 colors=255)
            else:
                pal = img.convert("RGB").quantize(colors=255)
            pal.paste(255, Image.eval(alpha, lambda a: 255 if a <= 128 else 0))
            pal.info["transparency"] = 255
            images.append(pal)
        else:
            rgb = img.convert("RGB")
            images.append(rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
                          if high_quality else rgb.quantize(colors=256))
    extra = {"transparency": 255} if transparent and images[0].info.get("transparency") == 255 else {}
    images[0].save(path, save_all=True, append_images=images[1:], optimize=False,
                   duration=max(1, int(1000 / fps)), loop=0, disposal=2, **extra)


def capture_mode_frames(panel, frames: int, transparent: bool = True):
    """Screenshots of the selected mode through one cycle.

    Moves the editor molecule like Play does and puts it back
    afterwards, whatever happens.
    """
    idx = panel.current_mode()
    problem = panel.animation_problem()
    if idx is None or problem is not None:
        raise ValueError(problem or "Select a mode first.")
    plotter = panel._plotter()
    if plotter is None:
        raise ValueError("There is no 3D view to capture.")
    panel.stop()
    panel._clear_arrows()
    mol = panel._mol
    saved = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    amp = panel.spin_amp.value()
    images = []
    try:
        for k in range(frames):
            phase = 2 * math.pi * k / frames
            panel._set_positions(saved + panel.modes[idx] * amp * math.sin(phase))
            panel._redraw()
            QApplication.processEvents()
            plotter.render()
            img = plotter.screenshot(transparent_background=transparent, return_img=True)
            if img is not None:
                images.append(np.asarray(img))
    finally:
        panel._set_positions(saved)
        panel._redraw()
        panel._show_arrows()
    return images
