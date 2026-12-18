"""Background worker for the OrbMol Calculator plugin."""

from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

from . import core

logger = logging.getLogger(__name__)

MODES = ("singlepoint", "optimization", "frequencies", "opt_freq")


class CalculationWorker(QThread):
    """Runs one calculation off the UI thread.

    Signals
    -------
    log_message(str)
    step_update(int, float, float)   step, energy (eV), max force (eV/A)
    result_ready(dict)               summarised result from :mod:`.core`
    failed(str)                      human-readable error (or "Cancelled by user.")
    """

    log_message = Signal(str)
    step_update = Signal(int, float, float)
    result_ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, numbers, positions, settings: dict, parent=None):
        super().__init__(parent)
        self._numbers = numbers
        self._positions = positions
        self._settings = settings
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def _should_stop(self) -> bool:
        return self._cancelled

    def _on_step(self, step, energy, fmax):
        self.step_update.emit(step, energy, fmax)
        self.log_message.emit(
            f"  Step {step:>4d}  E = {energy:>16.6f} eV  Fmax = {fmax:.4f} eV/A"
        )

    def run(self):
        s = self._settings
        try:
            mode = s["mode"]
            if mode not in MODES:
                raise ValueError(f"Unknown mode: {mode!r}")
            self.log_message.emit(
                f"Loading {core.BACKEND_NAME} model '{s['model']}' on {s['device']} "
                "(the first run downloads the weights)..."
            )
            calc = core.make_calculator(
                s["model"], charge=s["charge"], multiplicity=s["multiplicity"],
                device=s["device"], **s.get("backend_options", {}),
            )
            # Loading (and on the first run downloading) the model is the
            # slow part; a Cancel pressed meanwhile must not be ignored.
            if self._cancelled:
                raise core.CalculationCancelled("Cancelled by user.")
            common = dict(charge=s["charge"], multiplicity=s["multiplicity"])
            positions = self._positions

            if mode == "singlepoint":
                self.log_message.emit("Single point...")
                result = core.run_singlepoint(self._numbers, positions, calc, **common)
            else:
                result = None
                if mode in ("optimization", "opt_freq"):
                    self.log_message.emit(
                        f"Optimizing ({s['optimizer']}, fmax={s['fmax']} eV/A, "
                        f"max {s['max_steps']} steps)..."
                    )
                    result = core.run_optimization(
                        self._numbers, positions, calc,
                        fmax=s["fmax"], max_steps=s["max_steps"],
                        optimizer=s["optimizer"], on_step=self._on_step,
                        should_stop=self._should_stop, **common,
                    )
                    self.log_message.emit(
                        ("Converged" if result["converged"] else "Not converged")
                        + f" after {result['steps']} steps."
                    )
                    positions = result["positions"]
                if mode in ("frequencies", "opt_freq"):
                    if self._cancelled:
                        raise core.CalculationCancelled("Cancelled by user.")
                    self.log_message.emit("Computing harmonic frequencies...")
                    freq = core.run_frequencies(
                        self._numbers, positions, calc,
                        should_stop=self._should_stop, **common,
                    )
                    if result is not None:
                        freq.update({k: result[k] for k in (
                            "converged", "steps", "energies_ev", "fmaxes",
                            "optimizer", "fmax_threshold")})
                    freq["mode"] = mode
                    result = freq
            result["model"] = s["model"]
            result["device"] = s["device"]
            result["backend_options"] = dict(s.get("backend_options", {}))
            self.result_ready.emit(result)
        except core.CalculationCancelled:
            self.log_message.emit("Cancelled.")
            self.failed.emit("Cancelled by user.")
        except ImportError as exc:
            self.failed.emit(
                f"Missing dependency: {exc}\nInstall it in MoleditPy's environment:\n"
                f"  {core.INSTALL_HINT}"
            )
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            logger.exception("CalculationWorker: calculation failed")
            self.failed.emit(str(exc))
