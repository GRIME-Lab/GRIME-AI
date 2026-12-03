# SAGE/ui/propagate_panel.py
# Contributed by Blade Vision Systems, LLC.
"""
Test harness for cluster-driven SAM2 propagation.

Two deliberately separate actions:

  Preview points   run steps 1-6 only (classify clusters, place positives and
                   negatives, cull stale prompts) and draw the result. SAM2
                   does NOT run. If a propagated mask later looks wrong, this
                   is how you tell whether the prompts were bad or SAM2 was.

  Next frame /     place points, then run SAM2, and STAGE the result.
  Run next frames  Nothing is written to the COCO buffer until Accept is
                   pressed. An unattended run that commits fifty wrong masks
                   is worse than no automation at all.

Staged frames accumulate in a list; Accept commits the checked ones, Discard
throws the batch away.
"""
import os
import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QSlider,
    QCheckBox, QSpinBox, QDoubleSpinBox, QListWidget, QListWidgetItem,
    QGroupBox, QPlainTextEdit, QGridLayout,
)


class PropagatePanel(QGroupBox):
    """Drop-in panel. The owner supplies callables so this widget stays
    ignorant of MainWindow internals."""

    derive_requested = pyqtSignal()
    step_requested = pyqtSignal()
    run_requested = pyqtSignal(int)     # number of frames to run
    accept_requested = pyqtSignal(list)  # filenames to commit
    discard_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("Carry mask forward (experimental)", parent)
        col = QVBoxLayout(self)
        col.setSpacing(6)

        # --- thresholds -------------------------------------------------
        # These decide which clusters count as inside the mask, outside it, or
        # too ambiguous to prompt either way. The ambiguous band is where wet
        # sediment lands, so these are the knobs that matter most.
        self.sl_water = self._slider(col, "Target if inside mask ≥", 65,
            "A colour group counts as target, and gets positive points, when "
            "at least this share of it lies inside the confirmed mask.")
        self.sl_non = self._slider(col, "Background if inside mask ≤", 20,
            "A colour group counts as background, and gets negative points, "
            "when at most this share of it lies inside the confirmed mask. "
            "Groups between the two settings get no points, and SAM2 decides them.")

        SPIN_W = 64

        self.chk_banks = QCheckBox("Negatives on bordering areas")
        self.chk_banks.setChecked(True)
        self.chk_banks.setToolTip(
            "On: negative points also go on background areas that border the "
            "target on one side. Off: only on background areas the target "
            "surrounds. Surrounded areas always get points first.")
        self.spin_neg = QSpinBox()
        self.spin_neg.setRange(1, 40)
        self.spin_neg.setValue(12)
        self.spin_neg.setToolTip("Most negative points placed per frame.")
        self.spin_neg.setMaximumWidth(SPIN_W)

        self.spin_kin = QSpinBox()
        self.spin_kin.setRange(1, 12)
        self.spin_kin.setValue(4)
        self.spin_kin.setMaximumWidth(SPIN_W)
        self.spin_kin.setToolTip(
            "Colour groups fitted inside the mask, one per distinct look of the "
            "target (for example lit and shadowed). Too few and looks get "
            "merged; too many and the target starts claiming background colours.")
        self.spin_kout = QSpinBox()
        self.spin_kout.setRange(1, 16)
        self.spin_kout.setValue(6)
        self.spin_kout.setMaximumWidth(SPIN_W)
        self.spin_kout.setToolTip(
            "Colour groups fitted outside the mask, one per distinct look of "
            "the background.")

        self.chk_texture = QCheckBox("Use texture")
        self.chk_texture.setChecked(True)
        self.chk_texture.setToolTip(
            "Adds surface texture (smooth or grainy) to colour, so a target and "
            "a background of nearly the same colour can still be told apart.")
        self.spin_texw = QDoubleSpinBox()
        self.spin_texw.setRange(0.1, 5.0)
        self.spin_texw.setSingleStep(0.5)
        self.spin_texw.setDecimals(1)
        self.spin_texw.setValue(2.0)
        self.spin_texw.setMaximumWidth(SPIN_W)
        self.spin_texw.setToolTip(
            "How much texture counts relative to colour. Higher separates "
            "look-alike colours better but makes edges noisier.")
        # One control per row, label beside its control. A row holding two
        # labelled controls sets the panel's minimum width and pushes the
        # sidebar column out, squeezing the canvas.
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        grid.addWidget(self.chk_banks, 0, 0, 1, 2)
        grid.addWidget(QLabel("Max negative points:"), 1, 0)
        grid.addWidget(self.spin_neg, 1, 1)
        grid.addWidget(QLabel("Target colour groups:"), 2, 0)
        grid.addWidget(self.spin_kin, 2, 1)
        grid.addWidget(QLabel("Background colour groups:"), 3, 0)
        grid.addWidget(self.spin_kout, 3, 1)
        grid.addWidget(self.chk_texture, 4, 0, 1, 2)
        grid.addWidget(QLabel("Texture weight:"), 5, 0)
        grid.addWidget(self.spin_texw, 5, 1)
        grid.setColumnStretch(2, 1)
        col.addLayout(grid)

        # --- actions ----------------------------------------------------
        act = QHBoxLayout()
        self.btn_derive = QPushButton("Preview points")
        self.btn_derive.setToolTip(
            "Place the next frame's points and draw them, without running SAM2.")
        act.addWidget(self.btn_derive)

        self.btn_step = QPushButton("Next frame")
        self.btn_step.setToolTip("Place points, run SAM2, and stage the next frame.")
        act.addWidget(self.btn_step)
        col.addLayout(act)

        run = QHBoxLayout()
        run.addWidget(QLabel("Run next"))
        self.spin_n = QSpinBox()
        self.spin_n.setRange(2, 500)
        self.spin_n.setValue(10)
        run.addWidget(self.spin_n)
        run.addWidget(QLabel("frames"))
        self.btn_run = QPushButton("Run")
        self.btn_run.setToolTip("Do Next frame for this many frames in a row.")
        run.addWidget(self.btn_run)
        run.addStretch(1)
        col.addLayout(run)

        # --- staged results ---------------------------------------------
        # Accept / Discard sit ABOVE the list. They were below it, and as this
        # panel grew they ended up pushed off the bottom of the window -- the
        # only way to commit staged work was to shrink the window to scroll to
        # them. The two buttons that decide whether work is kept must not be
        # the first thing to disappear.
        self.lbl_staged = QLabel("Staged (nothing saved until accepted):")
        col.addWidget(self.lbl_staged)

        fin = QHBoxLayout()
        self.btn_accept = QPushButton("Accept checked")
        self.btn_discard = QPushButton("Discard all")
        for b in (self.btn_accept, self.btn_discard):
            b.setEnabled(False)
            b.setMinimumHeight(30)
            fin.addWidget(b)
        col.addLayout(fin)
        self.staged = QListWidget()
        self.staged.setMaximumHeight(110)
        self.staged.setToolTip(
            "Uncheck any frame whose mask is wrong before accepting.")
        col.addWidget(self.staged)

        # --- diagnostics -------------------------------------------------
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(80)
        self.log.setPlaceholderText("Point placement details appear here.")
        col.addWidget(self.log)

        # The staged list is the only part that should grow; everything else
        # keeps its natural height instead of the spare space being spread
        # evenly and leaving gaps between the rows.
        col.setStretch(col.indexOf(self.staged), 1)
        from PyQt5.QtWidgets import QSizePolicy
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.setMinimumWidth(0)

        self.btn_derive.clicked.connect(self.derive_requested)
        self.btn_step.clicked.connect(self.step_requested)
        self.btn_run.clicked.connect(lambda: self.run_requested.emit(self.spin_n.value()))
        self.btn_accept.clicked.connect(self._emit_accept)
        self.btn_discard.clicked.connect(self.discard_requested)

    # -------------------------------------------------------------
    def _slider(self, col, text, value, tip):
        row = QHBoxLayout()
        lab = QLabel(f"{text} {value}%")
        lab.setToolTip(tip)
        sl = QSlider(Qt.Horizontal)
        sl.setRange(0, 100)
        sl.setValue(value)
        sl.setToolTip(tip)
        sl.valueChanged.connect(lambda v: lab.setText(f"{text} {v}%"))
        row.addWidget(lab)
        row.addWidget(sl, 1)
        col.addLayout(row)
        return sl

    # -------------------------------------------------------------
    def params(self):
        return {
            "water_min": self.sl_water.value() / 100.0,
            "nonwater_max": self.sl_non.value() / 100.0,
            "include_banks": self.chk_banks.isChecked(),
            "max_neg": self.spin_neg.value(),
            "k_in": self.spin_kin.value(),
            "k_out": self.spin_kout.value(),
            "use_texture": self.chk_texture.isChecked(),
            "texture_weight": self.spin_texw.value(),
        }

    def log_line(self, text):
        """Append to the panel log and echo to stdout.

        The panel log is small and easy to miss; the console is where the
        rest of the run output already goes, so the two should agree.
        """
        self.log.appendPlainText(text)
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum())
        # flush=True: a native abort discards buffered stdio, which makes the
        # log stop short of the real crash site.
        print(f"[propagate] {text}", flush=True)

    def add_staged(self, filename, summary):
        it = QListWidgetItem(f"{filename}  —  {summary}")
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Checked)
        it.setData(Qt.UserRole, filename)
        self.staged.addItem(it)
        self.btn_accept.setEnabled(True)
        self.btn_discard.setEnabled(True)
        self._update_staged_label()

    def _update_staged_label(self):
        n = self.staged.count()
        if n:
            self.lbl_staged.setText(
                f"Staged: {n} frame(s) NOT SAVED — Accept or they are lost "
                f"when SAGE closes")
            self.btn_accept.setText(f"Accept checked ({n})")
        else:
            self.lbl_staged.setText("Staged (nothing saved until accepted):")
            self.btn_accept.setText("Accept checked")

    def clear_staged(self):
        self.staged.clear()
        self.btn_accept.setEnabled(False)
        self.btn_discard.setEnabled(False)
        self._update_staged_label()

    def _emit_accept(self):
        names = [self.staged.item(i).data(Qt.UserRole)
                 for i in range(self.staged.count())
                 if self.staged.item(i).checkState() == Qt.Checked]
        self.accept_requested.emit(names)
