"""GUI tests: the dialog end to end on real PySide6 (offscreen).

Most tests swap the model for ASE's EMT calculator so they run fast and
offline; ``test_real_singlepoint`` uses the actual model weights.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from ase.calculators.emt import EMT
from PySide6.QtWidgets import QMessageBox
from rdkit import Chem
from rdkit.Chem import AllChem

import orbmol_calculator as plugin
from orbmol_calculator import core, gui

TIMEOUT = 120000


class FakeContext:
    def __init__(self, mol):
        self.current_mol = mol
        self._windows = {}
        self.status_messages = []
        self.menu = []
        self.refreshed = 0
        self.checkpoints = 0

    def get_main_window(self):
        return None

    def get_window(self, name):
        return self._windows.get(name)

    def register_window(self, name, window):
        self._windows[name] = window

    def show_status_message(self, text, timeout=0):
        self.status_messages.append(text)

    def refresh_3d_view(self):
        self.refreshed += 1

    def push_undo_checkpoint(self):
        self.checkpoints += 1

    def add_menu_action(self, path, callback):
        self.menu.append((path, callback))


def _mol(smiles, seed=42):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


@pytest.fixture
def emt(monkeypatch):
    """Replace the model with EMT and record what was asked for."""
    calls = []

    def fake(key, *, charge, multiplicity, device="auto", **options):
        calls.append(dict(key=key, charge=charge, multiplicity=multiplicity,
                          device=device, **options))
        return EMT()

    monkeypatch.setattr(core, "make_calculator", fake)
    return calls


@pytest.fixture
def warnings(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a[2]))
    return shown


def _run(qtbot, dialog):
    dialog._on_run()
    assert dialog._worker is not None
    # Waiting on worker.finished would race a worker that fails at once (it
    # can finish before the wait connects); the dialog clears _worker when
    # it handles finished, so wait on that instead.
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=TIMEOUT)


def _set_mode(dialog, mode):
    dialog.combo_mode.setCurrentIndex(dialog.combo_mode.findData(mode))


def test_dialog_lists_every_model_and_option(qtbot):
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    keys = [dialog.combo_model.itemData(i) for i in range(dialog.combo_model.count())]
    assert keys == [m.key for m in core.MODELS]
    assert dialog.combo_model.currentData() == core.DEFAULT_MODEL
    for name, _label, choices, _tip in core.BACKEND_OPTIONS:
        combo = dialog.backend_combos[name]
        assert combo.count() == len(choices)
    assert dialog.lbl_model_note.text()
    _set_mode(dialog, "singlepoint")
    assert not dialog.grp_opt.isEnabled()
    _set_mode(dialog, "optimization")
    assert dialog.grp_opt.isEnabled()
    dialog.chk_auto_charge.setChecked(False)
    assert dialog.spin_charge.isEnabled()


def test_singlepoint_with_stub(qtbot, emt, warnings):
    ctx = FakeContext(_mol("O"))
    dialog = gui.CalculatorDialog(ctx)
    qtbot.addWidget(dialog)
    dialog.backend_combos["precision"].setCurrentIndex(
        dialog.backend_combos["precision"].findData("float64"))
    _run(qtbot, dialog)
    assert emt[0]["key"] == "orbmol-v2" and emt[0]["precision"] == "float64"
    assert "Energy:" in dialog.summary.plain_text()
    assert dialog.tbl_atoms.rowCount() == 3
    assert dialog.tbl_atoms.item(0, 1).text() == "O"
    assert dialog.lbl_status.text() == "Done."
    assert ctx.checkpoints == 0  # a single point never moves atoms
    assert not warnings


def test_optimization_writes_coordinates_back(qtbot, emt, warnings):
    mol = _mol("O")
    before = mol.GetConformer().GetPositions().copy()
    ctx = FakeContext(mol)
    dialog = gui.CalculatorDialog(ctx)
    qtbot.addWidget(dialog)
    _set_mode(dialog, "optimization")
    dialog.spin_fmax.setValue(0.05)
    _run(qtbot, dialog)
    assert dialog.tbl_steps.rowCount() > 1
    assert "converged" in dialog.summary.plain_text()
    after = mol.GetConformer().GetPositions()
    assert abs(after - before).max() > 1e-3
    assert ctx.checkpoints == 1 and ctx.refreshed == 1
    assert ctx.status_messages and "Coordinates updated" in dialog.lbl_status.text()
    assert not warnings


def test_optimization_discarded_when_molecule_changes(qtbot, emt, warnings):
    mol = _mol("O")
    ctx = FakeContext(mol)
    dialog = gui.CalculatorDialog(ctx)
    qtbot.addWidget(dialog)
    _set_mode(dialog, "optimization")
    dialog._on_run()
    ctx.current_mol = _mol("CC")  # user loads another molecule meanwhile
    # Not waitSignal(finished): a short run can finish before it connects.
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=TIMEOUT)
    assert ctx.checkpoints == 0
    assert warnings and "discarded" in warnings[0]


def test_opt_freq_fills_frequency_table(qtbot, emt, warnings):
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    _set_mode(dialog, "opt_freq")
    dialog.spin_fmax.setValue(0.001)
    _run(qtbot, dialog)
    assert dialog.vibrations.table.rowCount() == 3
    text = dialog.summary.plain_text()
    assert "Frequencies: 3 modes" in text and "Optimization:" in text


def test_frequencies_name_the_recommended_precision(qtbot, emt, warnings):
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    _run(qtbot, dialog)
    assert emt[-1]["precision"] == "float32-high"
    _set_mode(dialog, "frequencies")
    _run(qtbot, dialog)
    assert emt[-1]["precision"] == "float32-highest"
    assert "recommends" not in dialog.summary.plain_text()
    combo = dialog.backend_combos["precision"]
    combo.setCurrentIndex(combo.findData("float32-high"))
    _run(qtbot, dialog)
    assert emt[-1]["precision"] == "float32-high"
    assert "recommends float32-highest" in dialog.summary.plain_text()


def test_frequencies_warn_away_from_minimum(qtbot, emt, warnings):
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    _set_mode(dialog, "frequencies")
    _run(qtbot, dialog)
    assert "not a stationary point" in dialog.summary.plain_text()


def test_open_shell_keeps_the_model(qtbot, emt, warnings):
    dialog = gui.CalculatorDialog(FakeContext(_mol("[CH3]")))
    qtbot.addWidget(dialog)
    _run(qtbot, dialog)
    assert emt[0]["key"] == "orbmol-v2" and emt[0]["multiplicity"] == 2
    assert dialog.spin_multiplicity.value() == 2


def test_check_model_notes_are_logged(qtbot, emt, warnings, monkeypatch):
    monkeypatch.setattr(core, "check_model", lambda key, *a: (key, ["a note"]))
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    _run(qtbot, dialog)
    assert "a note" in dialog.log_text.toPlainText()


def test_results_view_after_opt_freq(qtbot, emt, warnings):
    mol = _mol("O")
    ctx = FakeContext(mol)
    dialog = gui.CalculatorDialog(ctx)
    qtbot.addWidget(dialog)
    _set_mode(dialog, "opt_freq")
    dialog.spin_fmax.setValue(0.001)
    _run(qtbot, dialog)
    assert dialog.conv_plot.steps and len(dialog.conv_plot.steps) == dialog.tbl_steps.rowCount()
    assert dialog.conv_plot.threshold == pytest.approx(0.001)
    assert dialog.tabs.currentWidget() is dialog.vibrations
    rows = {row.label: row for row in dialog.summary.rows()}
    assert rows["Optimization"].tone == "good"
    assert dialog.summary.lbl_headline.text().endswith(" eV")
    # The modes belong to the optimized geometry now shown in the editor.
    panel = dialog.vibrations
    panel.select_mode(0)
    assert panel.animation_problem() is None
    optimized = mol.GetConformer().GetPositions().copy()
    panel.play()
    panel._next_frame()
    assert abs(mol.GetConformer().GetPositions() - optimized).max() < 1e-9
    dialog.done(0)  # closing stops the animation
    assert not panel.timer.isActive()
    assert abs(mol.GetConformer().GetPositions() - optimized).max() < 1e-9


def test_new_run_stops_the_animation_first(qtbot, emt, warnings):
    mol = _mol("O")
    dialog = gui.CalculatorDialog(FakeContext(mol))
    qtbot.addWidget(dialog)
    _set_mode(dialog, "frequencies")
    _run(qtbot, dialog)
    start = mol.GetConformer().GetPositions().copy()
    dialog.vibrations.select_mode(1)
    dialog.vibrations.play()
    dialog.vibrations._next_frame()
    _run(qtbot, dialog)  # reads the restored coordinates, not a frame
    assert abs(mol.GetConformer().GetPositions() - start).max() < 1e-9
    assert dialog.vibrations.table.rowCount() == 3


def test_failed_run_is_shown_in_the_summary(qtbot, emt, warnings, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(core, "run_singlepoint", boom)
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    _run(qtbot, dialog)
    assert "model exploded" in dialog.summary.plain_text()
    assert dialog.summary.rows() == []


def test_manual_charge_is_used(qtbot, emt, warnings):
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    dialog.chk_auto_charge.setChecked(False)
    dialog.spin_charge.setValue(-2)
    _run(qtbot, dialog)
    assert emt[0]["charge"] == -2


@pytest.mark.parametrize("mol, expected", [
    (None, "No molecule"),
    (Chem.MolFromSmiles("CCO"), "no 3D"),
    ("uranium", "does not support"),
])
def test_invalid_input_warns(qtbot, emt, warnings, mol, expected):
    if mol == "uranium":
        mol = Chem.MolFromSmiles("[U]")
        conf = Chem.Conformer(1)
        mol.AddConformer(conf)
    dialog = gui.CalculatorDialog(FakeContext(mol))
    qtbot.addWidget(dialog)
    dialog._on_run()
    assert dialog._worker is None and not emt
    assert expected in warnings[0]


def _nickel_carbonyl():
    """Ni-C-O as MoleditPy loads it from an XYZ file: no RDKit chemistry."""
    rw = Chem.RWMol()
    conf = Chem.Conformer(3)
    for i, (symbol, x) in enumerate((("Ni", 0.0), ("C", 1.7), ("O", 2.85))):
        rw.AddAtom(Chem.Atom(symbol))
        conf.SetAtomPosition(i, (x, 0.0, 0.0))
    rw.AddConformer(conf)
    rw.AddBond(0, 1, Chem.BondType.SINGLE)
    rw.AddBond(1, 2, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.SetIntProp("_xyz_skip_checks", 1)
    return mol


def _answer(monkeypatch, button):
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or button)
    return asked


def test_metal_complex_from_xyz_asks_for_the_charge(qtbot, emt, warnings, monkeypatch):
    dialog = gui.CalculatorDialog(FakeContext(_nickel_carbonyl()))
    qtbot.addWidget(dialog)
    asked = _answer(monkeypatch, QMessageBox.StandardButton.No)
    dialog._on_run()
    assert dialog._worker is None and not emt
    assert "charge +0 and multiplicity 1" in asked[0]

    asked = _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    _run(qtbot, dialog)
    assert len(asked) == 1 and not warnings
    assert (emt[0]["charge"], emt[0]["multiplicity"]) == (0, 1)
    assert "not known from the XYZ file" in dialog.log_text.toPlainText()


def test_charge_set_by_hand_is_not_asked_for(qtbot, emt, warnings, monkeypatch):
    dialog = gui.CalculatorDialog(FakeContext(_nickel_carbonyl()))
    qtbot.addWidget(dialog)
    asked = _answer(monkeypatch, QMessageBox.StandardButton.No)
    dialog.chk_auto_charge.setChecked(False)
    dialog.spin_charge.setValue(2)
    _run(qtbot, dialog)
    assert not asked and not warnings and emt[0]["charge"] == 2


def test_saved_metal_complex_can_be_run_again(qtbot, emt, warnings, monkeypatch):
    from orbmol_calculator import export

    dialog = gui.CalculatorDialog(FakeContext(_nickel_carbonyl()))
    qtbot.addWidget(dialog)
    _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    _run(qtbot, dialog)
    mol = export.molecule_from_doc({
        "molblock": dialog._final_molblock(), "settings": dialog._settings,
        "result": dialog._result})
    assert mol.GetNumBonds() == 2
    assert core.extract_numbers_positions(mol)[0] == [28, 6, 8]


def test_corrupt_molecule_reports_critical(qtbot, emt, warnings, monkeypatch):
    def boom(mol):
        raise RuntimeError("bad molecule")

    monkeypatch.setattr(core, "extract_numbers_positions", boom)
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    dialog._on_run()
    assert "Failed to read molecule" in warnings[0]


def test_missing_backend_reports_install_hint(qtbot, warnings, monkeypatch):
    def missing(*a, **k):
        raise ImportError("No module named 'orb_models'")

    monkeypatch.setattr(core, "make_calculator", missing)
    dialog = gui.CalculatorDialog(FakeContext(_mol("O")))
    qtbot.addWidget(dialog)
    _run(qtbot, dialog)
    assert core.INSTALL_HINT in warnings[0]
    assert dialog.lbl_status.text().startswith("Stopped: Missing dependency")


def test_cancel_and_close(qtbot, monkeypatch, warnings):
    import time

    class SlowEMT(EMT):
        def calculate(self, *a, **k):
            time.sleep(0.05)
            super().calculate(*a, **k)

    monkeypatch.setattr(core, "make_calculator", lambda *a, **k: SlowEMT())
    ctx = FakeContext(_mol("CCO"))
    dialog = gui.CalculatorDialog(ctx)
    qtbot.addWidget(dialog)
    _set_mode(dialog, "optimization")
    dialog.spin_fmax.setValue(1e-4)
    dialog._on_run()
    ctx.register_window("main_panel", dialog)

    # Refusing to close keeps the window and the run.
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.No)
    dialog.done(0)
    assert dialog._worker is not None and ctx.get_window("main_panel") is dialog

    # Agreeing cancels and waits for the worker.
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    worker = dialog._worker
    dialog.done(0)
    assert not worker.isRunning()
    assert ctx.get_window("main_panel") is None
    assert ctx.checkpoints == 0
    assert not warnings  # cancel is not reported as an error


def test_plugin_entry_points(qtbot, monkeypatch, warnings):
    ctx = FakeContext(_mol("O"))
    plugin.initialize(ctx)
    assert ctx.menu and ctx.menu[0][0] == "Extensions/OrbMol Calculator..."
    ctx.menu[0][1]()
    dialog = ctx.get_window("main_panel")
    assert isinstance(dialog, gui.CalculatorDialog)
    qtbot.addWidget(dialog)
    plugin.run(object())  # legacy entry raises the same window
    assert ctx.get_window("main_panel") is dialog

    empty = FakeContext(None)
    plugin.run_plugin(empty)
    assert "No molecule" in warnings[0]


def test_metadata():
    assert plugin.PLUGIN_NAME == gui.PLUGIN_NAME
    assert plugin.PLUGIN_VERSION
    assert "orb-models" in plugin.PLUGIN_DEPENDENCIES


@pytest.mark.real_model
def test_real_singlepoint(qtbot, warnings):
    pytest.importorskip("orb_models")
    dialog = gui.CalculatorDialog(FakeContext(_mol("CO")))
    qtbot.addWidget(dialog)
    _run(qtbot, dialog)
    if warnings and ("download" in warnings[0].lower() or "connect" in warnings[0].lower()):
        pytest.skip("model download failed")
    assert not warnings
    assert "Energy:" in dialog.summary.plain_text()
    assert dialog.tbl_atoms.rowCount() == 6
