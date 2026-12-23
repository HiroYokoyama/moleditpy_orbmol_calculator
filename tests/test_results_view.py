"""Results view: summary panel, plots and the vibration animation.

These widgets are shared line for line with the other calculator
plugins, so the tests only use what every copy has.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from rdkit import Chem
from rdkit.Chem import AllChem

from orbmol_calculator import plots, summary, vibrations


def _mol(smiles="O", seed=42):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


class FakePlotter:
    def __init__(self, fail=False):
        self.arrows = []
        self.removed = []
        self.renders = 0
        self.fail = fail

    def add_arrows(self, coords, vectors, **kw):
        if self.fail:
            raise RuntimeError("no render window")
        self.arrows.append((np.asarray(coords), np.asarray(vectors), kw))

    def remove_actor(self, name):
        if self.fail:
            raise RuntimeError("no render window")
        self.removed.append(name)

    def render(self):
        self.renders += 1


class ViewContext:
    """Just the 3D-view part of the PluginContext."""

    def __init__(self, mol, plotter=None, draw=True):
        self.current_mol = mol
        self.plotter = plotter
        self.drawn = []
        self.refreshed = 0
        if draw:
            self.draw_molecule_3d = lambda m: self.drawn.append(
                m.GetConformer().GetPositions().copy())

    def refresh_3d_view(self):
        self.refreshed += 1


def _paint(widget, size=(420, 260)):
    widget.resize(*size)
    widget.grab()  # runs paintEvent offscreen


# -- summary ---------------------------------------------------------------

def test_summary_rows_and_plain_text(qtbot):
    panel = summary.SummaryPanel()
    qtbot.addWidget(panel)
    assert panel.plain_text() == ""
    assert not panel.btn_copy.isEnabled()
    rows = [summary.SummaryRow("Model", "m", "opt"),
            summary.SummaryRow("Forces", "0.1 <eV/A>", tone="warn"),
            summary.SummaryRow("ZPE", "1.0 kcal/mol", tone="good")]
    panel.set_result(summary.SummaryRow("Energy", "-1.0 eV", "x Eh"), rows)
    assert panel.plain_text().splitlines() == [
        "Energy: -1.0 eV  (x Eh)", "Model: m  (opt)", "Forces: 0.1 <eV/A>",
        "ZPE: 1.0 kcal/mol"]
    assert [r.label for r in panel.rows()] == ["Model", "Forces", "ZPE"]
    assert panel.lbl_headline.text() == "-1.0 eV"
    assert panel.lbl_headline_detail.text() == "x Eh"
    _paint(panel)
    panel.copy_to_clipboard()
    assert QApplication.clipboard().text() == panel.plain_text()
    panel.clear("Stopped: boom", "bad")
    assert panel.plain_text() == "Stopped: boom"
    assert panel.rows() == []
    assert "#c62828" in panel.lbl_headline.styleSheet()
    panel.clear()
    assert panel.plain_text() == ""


def test_summary_rejects_unknown_tone():
    with pytest.raises(ValueError):
        summary.SummaryRow("a", "b", tone="loud")


# -- plots -----------------------------------------------------------------

@pytest.mark.parametrize("lo, hi", [(0, 1), (-3.2, 7.9), (1e-4, 3e-4), (0, 3500)])
def test_nice_ticks_cover_the_range(lo, hi):
    ticks = plots.nice_ticks(lo, hi)
    assert 2 <= len(ticks) <= 12
    assert ticks == sorted(ticks)
    assert lo - 1e-12 <= ticks[0] and ticks[-1] <= hi + 1e-12


def test_nice_ticks_degenerate():
    assert plots.nice_ticks(1.0, 1.0) == [1.0]
    assert plots.nice_ticks(float("nan"), 1.0) == []


@pytest.mark.parametrize("v, text", [(0, "0"), (12345.0, "1e+04"), (0.0001, "1e-04"),
                                     (250.0, "250"), (1.234, "1.23")])
def test_fmt(v, text):
    assert plots._fmt(v) == text


def test_convergence_plot(qtbot):
    conv = plots.ConvergencePlot()
    qtbot.addWidget(conv)
    _paint(conv, (420, 400))  # empty state
    conv.reset(0.01)
    assert conv.fmax.hlines and conv.fmax.hlines[0][0] == 0.01
    for step, (e, f) in enumerate([(-10.0, 1.0), (-10.5, 0.1), (-10.6, 0.005)]):
        conv.add_point(step, e, f)
    rel = conv.relative_kcal()
    assert rel[-1] == 0 and rel[0] == pytest.approx(0.6 * 23.0605, rel=1e-4)
    assert conv.energy.has_data() and conv.fmax.has_data()
    _paint(conv, (420, 400))
    conv.reset()
    assert conv.relative_kcal() == [] and not conv.fmax.hlines


def test_plot_single_point_and_flat_lines(qtbot):
    plot = plots.Plot("x", "y")
    qtbot.addWidget(plot)
    plot.set_line([1], [5.0])
    _paint(plot)
    plot.set_line([1, 2], [0.0, 0.0])
    plot.log_y = True
    _paint(plot)  # nothing positive on a log axis: drawn as empty
    assert plot.has_data()


def test_broadened_is_peak_normalised():
    xs, ys = plots.broadened([1000.0, 1600.0], [1.0, 0.5])
    assert len(xs) == len(ys) == 600
    assert max(ys) == pytest.approx(1.0)
    assert plots.broadened([-50.0], [1.0]) == ([], [])


def test_spectrum_with_intensities(qtbot):
    spec = plots.SpectrumPlot()
    qtbot.addWidget(spec)
    _paint(spec)  # empty
    spec.set_spectrum([-120.0, 1600.0, 3700.0], [None, 50.0, 100.0])
    assert spec.index_map == [1, 2]
    assert spec.sticks == ([1600.0, 3700.0], [0.5, 1.0])
    assert spec.lines and "intensity" in spec.ylabel
    spec.select_mode(2)
    assert spec.selected == 1
    spec.select_mode(0)  # the imaginary mode has no stick
    assert spec.selected is None
    assert spec.mode_for_stick(0) == 1
    spec.select_mode(1)
    _paint(spec)


def test_spectrum_without_intensities_and_click(qtbot):
    spec = plots.SpectrumPlot()
    qtbot.addWidget(spec)
    spec.set_spectrum([500.0, 1500.0, 3000.0])
    assert spec.sticks[1] == [1.0, 1.0, 1.0] and not spec.lines
    _paint(spec)
    to_px = spec._mapper()[0]
    hit = []
    spec.stickClicked.connect(hit.append)
    for x in (to_px(1500.0, 0).x(), 2.0):  # on a stick, then far away
        event = QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(x, 50),
                            QPointF(x, 50), Qt.MouseButton.LeftButton,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        spec.mousePressEvent(event)
    assert hit == [1]
    spec.set_spectrum([-10.0])
    assert not spec.has_data()


# -- vibrations ------------------------------------------------------------

def _water_modes(mol):
    n = mol.GetNumAtoms()
    rng = np.random.default_rng(0)
    return [rng.normal(size=(n, 3)) for _ in range(3)]


def _panel(qtbot, ctx, intensities=None, freqs=(1600.0, 3700.0, 3800.0)):
    panel = vibrations.VibrationPanel(ctx)
    qtbot.addWidget(panel)
    mol = ctx.current_mol
    pos = mol.GetConformer().GetPositions()
    panel.set_modes(list(freqs), _water_modes(mol), pos, mol, intensities)
    return panel


def test_helpers():
    modes = vibrations.peak_normalised([[[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]]])
    assert np.linalg.norm(modes[0], axis=1).max() == pytest.approx(1.0)
    assert vibrations.peak_normalised([[[0.0, 0.0, 0.0]]]).shape == (1, 1, 3)
    assert vibrations.format_frequency(-153.24) == "153.2i"
    assert vibrations.format_frequency(1600.04) == "1600.0"


def test_table_and_intensity_column(qtbot):
    ctx = ViewContext(_mol(), FakePlotter())
    panel = _panel(qtbot, ctx, intensities=[115.3, 33.0, None])
    assert panel.table.columnCount() == 3
    assert panel.table.item(0, 2).text() == "115.3"
    assert panel.table.item(2, 2).text() == "-"
    assert not not panel.lbl_note.isHidden() and panel.lbl_note.text() == ""
    panel.set_modes([1600.0], _water_modes(ctx.current_mol)[:1],
                    ctx.current_mol.GetConformer().GetPositions(), ctx.current_mol, [1.0, 2.0])
    assert panel.table.columnCount() == 2  # mismatched intensities are dropped
    panel.clear()
    assert panel.table.rowCount() == 0 and panel.animation_problem() == "No vibrational modes."


def test_select_shows_arrows_and_play_restores(qtbot):
    plotter = FakePlotter()
    ctx = ViewContext(_mol(), plotter)
    mol = ctx.current_mol
    start = mol.GetConformer().GetPositions().copy()
    panel = _panel(qtbot, ctx)
    assert not panel.btn_play.isEnabled()  # nothing selected yet
    panel.select_mode(1)
    assert panel.current_mode() == 1 and panel.spectrum.selected == 1
    assert plotter.arrows and plotter.arrows[-1][2]["name"] == vibrations.ARROW_ACTOR
    assert panel.btn_play.isEnabled()

    panel.toggle_play()
    assert panel.timer.isActive() and panel.btn_play.text() == "Stop"
    assert vibrations.ARROW_ACTOR in plotter.removed  # no arrows while moving
    for _ in range(5):
        panel._next_frame()
        # The host saves this molecule, so a frame must never reach it.
        assert np.allclose(mol.GetConformer().GetPositions(), start)
    assert ctx.drawn and np.abs(ctx.drawn[-1] - start).max() > 1e-3
    panel.select_mode(2)  # switching mode while playing restarts the cycle
    assert panel._frame == 0
    panel.toggle_play()
    assert not panel.timer.isActive() and panel.btn_play.text() == "Play"
    assert np.allclose(mol.GetConformer().GetPositions(), start)
    assert np.allclose(ctx.drawn[-1], start)

    panel.chk_arrows.setChecked(False)
    assert vibrations.ARROW_ACTOR in plotter.removed
    n = len(plotter.arrows)
    panel.chk_arrows.setChecked(True)
    assert len(plotter.arrows) == n + 1
    panel.shutdown()
    assert not panel._arrows_shown


def test_animation_stops_without_redrawing_a_replaced_molecule(qtbot):
    ctx = ViewContext(_mol(), FakePlotter())
    mol = ctx.current_mol
    start = mol.GetConformer().GetPositions().copy()
    panel = _panel(qtbot, ctx)
    panel.select_mode(0)
    panel.play()
    panel._next_frame()
    drawn = len(ctx.drawn)
    ctx.current_mol = _mol("CC")  # the user opened another molecule
    panel._next_frame()
    assert not panel.timer.isActive()
    assert len(ctx.drawn) == drawn  # the new molecule's view is left alone
    assert np.allclose(mol.GetConformer().GetPositions(), start)
    assert "different molecule" in panel.lbl_note.text()
    assert not panel.btn_play.isEnabled()


def test_atom_moved_while_playing_is_kept(qtbot):
    ctx = ViewContext(_mol(), FakePlotter())
    mol = ctx.current_mol
    panel = _panel(qtbot, ctx)
    panel.select_mode(0)
    panel.play()
    panel._next_frame()
    mol.GetConformer().SetAtomPosition(0, (5.0, 5.0, 5.0))
    panel._next_frame()
    assert not panel.timer.isActive() and "has moved" in panel.lbl_note.text()
    assert np.allclose(mol.GetConformer().GetPositions()[0], 5.0)
    assert np.allclose(ctx.drawn[-1][0], 5.0)


@pytest.mark.parametrize("change, expected", [
    ("other", "different molecule"),
    ("moved", "has moved"),
    ("atoms", "different number of atoms"),
    ("no_conformer", "no 3D coordinates"),
])
def test_animation_refused_with_a_note(qtbot, change, expected):
    ctx = ViewContext(_mol(), FakePlotter())
    panel = _panel(qtbot, ctx)
    if change == "other":
        ctx.current_mol = _mol("O")
    elif change == "moved":
        ctx.current_mol.GetConformer().SetAtomPosition(0, (5.0, 5.0, 5.0))
    elif change == "atoms":
        panel._rest = panel._rest[:2]
    else:
        ctx.current_mol.RemoveAllConformers()
    panel.select_mode(0)
    panel.play()
    assert not panel.timer.isActive()
    assert expected in panel.lbl_note.text() and not panel.lbl_note.isHidden()
    assert not any(a for a in ctx.plotter.arrows)


def test_modes_not_matching_the_molecule(qtbot):
    ctx = ViewContext(_mol(), FakePlotter())
    panel = vibrations.VibrationPanel(ctx)
    qtbot.addWidget(panel)
    mol = ctx.current_mol
    panel.set_modes([1000.0], [np.ones((2, 3))], mol.GetConformer().GetPositions(), mol)
    assert "do not match" in panel.animation_problem()


def test_without_plotter_or_draw(qtbot):
    ctx = ViewContext(_mol(), plotter=None, draw=False)
    panel = _panel(qtbot, ctx)
    panel.select_mode(0)
    panel.play()
    panel._next_frame()
    panel.stop()
    assert ctx.refreshed == 2  # falls back to refresh_3d_view
    panel.shutdown()


def test_plotter_errors_are_not_fatal(qtbot):
    ctx = ViewContext(_mol(), FakePlotter(fail=True))
    panel = _panel(qtbot, ctx)
    panel.select_mode(0)  # add_arrows raises: logged, no arrows
    assert not panel._arrows_shown
    panel._arrows_shown = True
    panel._clear_arrows()  # remove_actor raises: logged
    assert not panel._arrows_shown


def test_failed_frame_stops_the_animation(qtbot, monkeypatch):
    ctx = ViewContext(_mol(), FakePlotter())
    panel = _panel(qtbot, ctx)
    panel.select_mode(0)
    panel.play()

    def broken(_coords):
        raise RuntimeError("conformer gone")

    monkeypatch.setattr(panel, "_set_positions", broken)
    panel._next_frame()
    assert not panel.timer.isActive()


def test_stick_click_selects_the_mode(qtbot):
    ctx = ViewContext(_mol(), FakePlotter())
    panel = _panel(qtbot, ctx, freqs=(-80.0, 1600.0, 3700.0))
    panel.spectrum.stickClicked.emit(1)
    assert panel.current_mode() == 2
