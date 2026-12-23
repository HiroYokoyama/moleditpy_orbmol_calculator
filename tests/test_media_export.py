"""Save plot / Save GIF / Save+Load results, on the EMT stub calculator.

Shared by the AIMNet2 and OrbMol Calculators; the package is whichever
one this repository holds.
"""

import json
import os
import time
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from ase.calculators.emt import EMT
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget
from rdkit import Chem
from rdkit.Chem import AllChem

try:
    import aimnet2_calculator.gui as gui_mod
    from aimnet2_calculator import core, export, media
except ImportError:  # the OrbMol repository
    import orbmol_calculator.gui as gui_mod
    from orbmol_calculator import core, export, media

pytest.importorskip("ase")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def emt(monkeypatch):
    monkeypatch.setattr(core, "make_calculator",
                        lambda key, *, charge, multiplicity, device="auto", **o: EMT())


@pytest.fixture()
def boxes(monkeypatch):
    calls = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(gui_mod.QMessageBox, name,
                            staticmethod(lambda *a, **k: calls.append(a[2])))
    return calls


class Plotter:
    def __init__(self, ctx):
        self.ctx = ctx
        self.shots = []
        self.actors = {}

    def render(self):
        pass

    def screenshot(self, transparent_background=False, return_img=False):
        pos = self.ctx.drawn
        self.shots.append(pos.copy())
        img = np.zeros((24, 32, 4 if transparent_background else 3), dtype=np.uint8)
        img[..., 0] = int(abs(pos[1, 1]) * 100) % 255
        if transparent_background:
            img[:12, :, 3] = 255
        return img

    def add_arrows(self, *a, **k):
        self.actors[k.get("name")] = (a, k)

    def remove_actor(self, name):
        self.actors.pop(name, None)


class Context:
    def __init__(self, mol):
        self.current_mol = mol
        self._windows = {}
        self.plotter = Plotter(self)
        self.drawn = None
        self.window = None
        self.calls = []

    def get_main_window(self):
        return self.window

    def enter_3d_viewer_mode(self):
        self.calls.append("viewer")

    def reset_3d_camera(self):
        pass

    def get_window(self, name):
        return self._windows.get(name)

    def register_window(self, name, window):
        self._windows[name] = window

    def show_status_message(self, *a):
        pass

    def push_undo_checkpoint(self):
        self.calls.append("undo")

    def refresh_3d_view(self):
        self.draw_molecule_3d(self.current_mol)

    def draw_molecule_3d(self, mol):
        self.drawn = mol.GetConformer().GetPositions().copy()


class HostWindow(QWidget):
    """The parts of the main window that opening a document uses."""

    def __init__(self, ctx, may_replace):
        super().__init__()
        self.is_xyz_derived = None
        self.state_manager = types.SimpleNamespace(
            check_unsaved_changes=lambda: ctx.calls.append("ask") or may_replace)
        self.edit_actions_manager = types.SimpleNamespace(
            clear_all=lambda skip_check=False: ctx.calls.append("clear"))


def _water(seed=42):
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


def _opt_freq(app, mol):
    ctx = Context(mol)
    dialog = gui_mod.CalculatorDialog(ctx)
    dialog.combo_mode.setCurrentIndex(dialog.combo_mode.findData("opt_freq"))
    dialog.spin_fmax.setValue(0.001)
    dialog._on_run()
    end = time.time() + 60
    while dialog._worker is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert dialog._worker is None
    return dialog, ctx


def test_layout_wheel_guard_and_arrow_scale(app, boxes):
    dialog = gui_mod.CalculatorDialog(Context(_water()))
    # Settings left in a scroll area, results right.
    assert dialog.body.widget(0) is dialog.settings_scroll
    assert dialog.combo_mode.focusPolicy() is not None
    assert dialog._wheel_guard is not None
    # Arrow scale defaults to the old fixed factor of two.
    assert dialog.vibrations.spin_arrow_scale.value() == 2.0
    assert not dialog.btn_save.isEnabled()
    dialog.done(0)


def test_optimization_records_fmax_per_step(app, boxes):
    dialog, _ = _opt_freq(app, _water())
    result = dialog._result
    assert len(result["fmaxes"]) == len(result["energies_ev"]) > 1
    assert result["fmaxes"][-1] <= 0.001
    dialog.done(0)


def test_save_plot_png_svg_csv(app, boxes, tmp_path, monkeypatch):
    dialog, _ = _opt_freq(app, _water())
    dialog.resize(1100, 700)
    dialog.show()
    app.processEvents()
    for tab, name in ((dialog.opt_tab, "opt"), (dialog.vibrations, "ir")):
        dialog.tabs.setCurrentWidget(tab)
        assert dialog.btn_save_plot.isEnabled()
        for ext in ("png", "svg", "csv"):
            target = tmp_path / f"{name}.{ext}"
            monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                                lambda *a, t=target, **k: (str(t), ""))
            dialog.save_plot()
            assert target.stat().st_size > 40, target
    assert not boxes
    assert (tmp_path / "opt.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert b"<svg" in (tmp_path / "ir.svg").read_bytes()[:400]
    opt_rows = (tmp_path / "opt.csv").read_text().splitlines()
    assert opt_rows[0] == "step,energy_eV,energy_rel_kcal_mol,fmax_eV_per_A"
    assert len(opt_rows) - 1 == len(dialog._result["energies_ev"])
    ir_rows = (tmp_path / "ir.csv").read_text().splitlines()
    assert ir_rows[0].startswith("mode,wavenumber_cm-1") and len(ir_rows) == 4
    dialog.tabs.setCurrentWidget(dialog.tbl_atoms)
    assert not dialog.btn_save_plot.isEnabled()
    assert not dialog.btn_save_gif.isEnabled()
    dialog.done(0)


@pytest.mark.parametrize("transparent", [True, False])
def test_save_gif_one_cycle_and_atoms_put_back(app, boxes, tmp_path, monkeypatch,
                                               transparent):
    from PIL import Image

    mol = _water()
    dialog, ctx = _opt_freq(app, mol)
    dialog.tabs.setCurrentWidget(dialog.vibrations)
    dialog.vibrations.select_mode(0)
    assert dialog.btn_save_gif.isEnabled()
    before = mol.GetConformer().GetPositions().copy()

    class FakeOptions:
        def __init__(self, parent=None):
            pass

        def exec(self):
            return gui_mod.QDialog.DialogCode.Accepted

        def options(self):
            return {"fps": 20, "transparent": transparent, "high_quality": True}

    monkeypatch.setattr(media, "GifOptionsDialog", FakeOptions)
    target = tmp_path / "mode1.gif"
    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(target), ""))
    dialog.save_gif()
    assert not boxes
    with Image.open(target) as img:
        assert img.format == "GIF" and img.n_frames == gui_mod.FRAMES_PER_GIF
    assert len(ctx.plotter.shots) == gui_mod.FRAMES_PER_GIF
    np.testing.assert_allclose(mol.GetConformer().GetPositions(), before)
    dialog.done(0)


def test_save_and_load_results_round_trip(app, boxes, tmp_path, monkeypatch):
    dialog, _ = _opt_freq(app, _water())
    target = tmp_path / "run.txt"
    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(target), ""))
    dialog.save_results()
    assert not boxes
    # Plain extensions only: the report and the JSON.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.json", "run.txt"]
    report = (tmp_path / "run.txt").read_text()
    assert "Optimization steps" in report and "Vibrational frequencies" in report
    doc = json.loads((tmp_path / "run.json").read_text())
    assert doc["format"] == export.RESULT_FORMAT
    saved_freqs = dialog._result["frequencies_cm1"]
    saved_steps = len(dialog._result["energies_ev"])
    dialog.done(0)

    # Load into a dialog whose editor holds a different molecule; accept
    # opening the saved molecule.
    other = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMolecule(other, randomSeed=1)
    ctx = Context(other)
    loaded = gui_mod.CalculatorDialog(ctx)
    monkeypatch.setattr(gui_mod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(gui_mod.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(tmp_path / "run.json"), ""))
    loaded.load_results()
    assert not boxes
    assert [a.GetSymbol() for a in ctx.current_mol.GetAtoms()] == ["O", "H", "H"]
    assert loaded._result["frequencies_cm1"] == saved_freqs
    assert loaded.tbl_steps.rowCount() == saved_steps
    assert loaded.tbl_atoms.rowCount() == 3
    assert len(loaded.vibrations.freqs) == 3
    assert loaded.btn_save.isEnabled()
    loaded.done(0)


def test_load_rejects_other_files(app, boxes, tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "something_else"}))
    with pytest.raises(ValueError):
        export.load_result_json(str(bad))
    dialog = gui_mod.CalculatorDialog(Context(_water()))
    monkeypatch.setattr(gui_mod.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(bad), ""))
    dialog.load_results()
    assert boxes and "not a" in boxes[0]
    assert dialog._result is None
    dialog.done(0)


def _embedded(smiles, seed=42):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


def _saved_doc(app):
    """A finished run of water as Load results reads it."""
    dialog, _ = _opt_freq(app, _water())
    doc = json.loads(export.result_json(
        dialog._result, symbols=dialog._symbols, positions=dialog._positions,
        settings=dialog._settings, molblock=dialog._final_molblock()))
    dialog.done(0)
    return doc


@pytest.mark.parametrize("may_replace", [True, False])
def test_opening_the_saved_molecule_starts_a_new_document(app, boxes, may_replace):
    doc = _saved_doc(app)
    old = _embedded("C")
    ctx = Context(old)
    ctx.window = HostWindow(ctx, may_replace)
    dialog = gui_mod.CalculatorDialog(ctx)
    assert dialog._show_loaded(doc, "run", open_molecule=True) is may_replace
    if may_replace:
        assert ctx.calls == ["ask", "clear", "viewer", "undo"]
        assert ctx.current_mol.GetNumAtoms() == 3
        assert ctx.window.is_xyz_derived is False
    else:
        assert ctx.calls == ["ask"] and ctx.current_mol is old
        assert dialog._result is None and "cancelled" in dialog.lbl_status.text()
    dialog.done(0)


def test_loading_while_a_mode_plays_keeps_the_loaded_geometry(app, boxes, monkeypatch):
    doc = _saved_doc(app)
    dialog, ctx = _opt_freq(app, _water())
    dialog.vibrations.select_mode(0)
    dialog.vibrations.play()
    dialog.vibrations._next_frame()
    saved = np.asarray(doc["result"]["positions"]) + [1.0, 0.0, 0.0]
    doc["result"]["positions"] = saved.tolist()
    monkeypatch.setattr(gui_mod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    dialog._show_loaded(doc)
    assert not dialog.vibrations.timer.isActive()
    np.testing.assert_allclose(ctx.current_mol.GetConformer().GetPositions(), saved)
    np.testing.assert_allclose(ctx.drawn, saved)
    dialog.done(0)


def test_isomer_with_the_same_element_order_is_a_different_molecule(app, boxes, monkeypatch):
    ortho, meta = _embedded("Cc1c(C)cccc1"), _embedded("Cc1cc(C)ccc1")
    symbols = [a.GetSymbol() for a in ortho.GetAtoms()]
    assert symbols == [a.GetSymbol() for a in meta.GetAtoms()]
    before = meta.GetConformer().GetPositions().copy()
    doc = dict(_saved_doc(app), symbols=symbols, molblock=Chem.MolToMolBlock(ortho))
    doc["result"]["positions"] = ortho.GetConformer().GetPositions().tolist()
    asked = []
    monkeypatch.setattr(gui_mod.QMessageBox, "question", staticmethod(
        lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No))
    dialog = gui_mod.CalculatorDialog(Context(meta))
    dialog._show_loaded(doc)
    assert len(asked) == 1 and "different molecule" in asked[0]
    np.testing.assert_allclose(meta.GetConformer().GetPositions(), before)
    assert export.same_bonds(ortho, doc) and not export.same_bonds(meta, doc)
    dialog.done(0)


def test_save_asks_before_replacing_a_file_not_chosen(app, boxes, tmp_path, monkeypatch):
    dialog, _ = _opt_freq(app, _water())
    (tmp_path / "run.json").write_text("older run")
    (tmp_path / "run.txt").write_text("older report")  # the save dialog asks for this one
    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "run.txt"), ""))
    asked = []
    for answer in (QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes):
        monkeypatch.setattr(gui_mod.QMessageBox, "question", staticmethod(
            lambda *a, r=answer, **k: asked.append(a[2]) or r))
        dialog.save_results()
        replaced = answer == QMessageBox.StandardButton.Yes
        assert ((tmp_path / "run.json").read_bytes() != b"older run") == replaced
        assert ((tmp_path / "run.txt").read_bytes() != b"older report") == replaced
    assert len(asked) == 2 and "run.json" in asked[0] and "run.txt" not in asked[0]
    dialog.done(0)
