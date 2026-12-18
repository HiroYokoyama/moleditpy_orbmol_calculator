"""Readable result summary shared by the calculator plugins.

The Tblite, AIMNet2 and OrbMol Calculators keep this file identical: each
dialog turns its own result into a headline and a list of rows, and this
widget lays them out.  Plain text (for copying, and for tests) comes from
the same rows, so what is shown and what is copied never disagree.
"""

from __future__ import annotations

import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# Row tones: plain, good news, needs attention, failed.
TONES = {"": None, "good": "#2e7d32", "warn": "#b26a00", "bad": "#c62828"}


class SummaryRow:
    """One labelled value; ``detail`` is shown smaller after the value."""

    __slots__ = ("label", "value", "detail", "tone")

    def __init__(self, label: str, value: str, detail: str = "", tone: str = ""):
        if tone not in TONES:
            raise ValueError(f"Unknown tone: {tone!r}")
        self.label = label
        self.value = value
        self.detail = detail
        self.tone = tone

    def text(self) -> str:
        return f"{self.label}: {self.value}" + (f"  ({self.detail})" if self.detail else "")


class SummaryPanel(QFrame):
    """Headline result on top, then a two-column grid of labelled values."""

    def __init__(self, placeholder: str = "Results will appear here...", parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._placeholder = placeholder
        self._headline: SummaryRow | None = None
        self._rows: list[SummaryRow] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        top = QHBoxLayout()
        self.lbl_headline_label = QLabel()
        self.lbl_headline_label.setStyleSheet("color: palette(mid);")
        top.addWidget(self.lbl_headline_label)
        top.addStretch()
        self.btn_copy = QPushButton("Copy")
        self.btn_copy.setToolTip("Copy the summary as plain text.")
        self.btn_copy.setEnabled(False)
        self.btn_copy.clicked.connect(self.copy_to_clipboard)
        top.addWidget(self.btn_copy)
        layout.addLayout(top)

        self.lbl_headline = QLabel()
        font = self.lbl_headline.font()
        font.setPointSizeF(font.pointSizeF() * 1.5)
        font.setBold(True)
        self.lbl_headline.setFont(font)
        self.lbl_headline.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.lbl_headline)
        self.lbl_headline_detail = QLabel()
        self.lbl_headline_detail.setStyleSheet("color: palette(mid);")
        self.lbl_headline_detail.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.lbl_headline_detail)

        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 4, 0, 0)
        self._grid.setHorizontalSpacing(16)
        self._grid.setVerticalSpacing(3)
        layout.addWidget(self._grid_host)
        layout.addStretch()
        self.clear()

    # -- content ---------------------------------------------------------

    def clear(self, message: str | None = None, tone: str = ""):
        """Empty the panel, showing ``message`` (or the placeholder)."""
        self._headline = None
        self._rows = []
        self.lbl_headline_label.setText("")
        self.lbl_headline.setText(message or self._placeholder)
        self.lbl_headline.setStyleSheet(self._tone_style(tone) if message else
                                        "color: palette(mid);")
        self.lbl_headline_detail.setText("")
        self.lbl_headline_detail.setVisible(False)
        self._rebuild_grid()
        self.btn_copy.setEnabled(bool(message))
        self._message = message or ""

    def set_result(self, headline: SummaryRow, rows):
        self._headline = headline
        self._rows = list(rows)
        self._message = ""
        self.lbl_headline_label.setText(headline.label)
        self.lbl_headline.setText(headline.value)
        self.lbl_headline.setStyleSheet(self._tone_style(headline.tone))
        self.lbl_headline_detail.setText(headline.detail)
        self.lbl_headline_detail.setVisible(bool(headline.detail))
        self._rebuild_grid()
        self.btn_copy.setEnabled(True)

    def rows(self) -> list[SummaryRow]:
        return list(self._rows)

    def plain_text(self) -> str:
        if self._headline is None:
            return self._message
        return "\n".join([self._headline.text()] + [r.text() for r in self._rows])

    def copy_to_clipboard(self):
        QApplication.clipboard().setText(self.plain_text())

    # -- layout ----------------------------------------------------------

    @staticmethod
    def _tone_style(tone: str) -> str:
        color = TONES.get(tone)
        return f"color: {color};" if color else ""

    def _rebuild_grid(self):
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        # Two label/value pairs per line keeps the panel short.
        for i, row in enumerate(self._rows):
            r, c = divmod(i, 2)
            name = QLabel(row.label)
            name.setStyleSheet("color: palette(mid);")
            text = html.escape(row.value) + (
                f"  <small>{html.escape(row.detail)}</small>" if row.detail else "")
            value = QLabel(text)
            # Wrap the detail under the value rather than cut it off when
            # the results column is narrow.
            value.setWordWrap(True)
            value.setToolTip(f"{row.value}  {row.detail}".strip())
            value.setTextFormat(Qt.TextFormat.RichText)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setStyleSheet(self._tone_style(row.tone))
            self._grid.addWidget(name, r, 2 * c)
            self._grid.addWidget(value, r, 2 * c + 1)
        self._grid.setColumnStretch(1, 1)
        self._grid.setColumnStretch(3, 1)
        self._grid_host.setVisible(bool(self._rows))
