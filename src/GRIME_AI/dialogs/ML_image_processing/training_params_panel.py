"""
training_params_panel.py

Builds the entire Training Parameters panel: wraps the parameters group box
in an Advanced / Guided QTabWidget, reflows the Advanced form into two
columns, and provides the Guided accordion.

  * Advanced — the existing flat form, untouched.
  * Guided   — an accordion of grouped, annotated sections aimed at first-time
               users. Each guided widget mirrors its Advanced counterpart and
               writes through immediately, so the Advanced widgets remain the
               single source of truth (train() and _collect_ui_values() read
               them unchanged).

Install with:

    from appcore.dialogs.ML_image_processing.training_params_panel import install_guided_panel
    install_guided_panel(self)   # self = TrainingTab, at the end of __init__

Sections 1-4 apply to every model. The model sections after them follow the
model selected on the Training tab (set_model): SAM2 shows the blob filter,
SegFormer its backbone, loss and LoRA settings, SegFormer -> SAM2 the
SegFormer section plus its prompt settings, YOLO its base weights. LoRA bias
and target modules stay Advanced-only.
"""

from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import Qt
from appcore.utils import theme
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QGroupBox, QLabel, QLineEdit,
    QScrollArea, QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget,
    QGridLayout, QTabWidget, QHBoxLayout, QRadioButton,
)


# ============================================================================
# ===                       PLAIN-LANGUAGE BLURBS                          ===
# ============================================================================
SECTION_BLURBS = {
    "basics": (
        "Name this training run and decide how long it trains. An epoch is one "
        "full pass through your training images; batch size is how many images "
        "are processed at once (larger is faster but uses more GPU memory — "
        "halve it if you run out)."
    ),
    "optimization": (
        "Training uses the AdamW optimizer — the modern standard for "
        "fine-tuning — automatically. The learning rate sets how big each "
        "adjustment to the model's weights is: too high and training goes "
        "haywire, too low and it crawls; 0.0001 is a safe starting point for "
        "fine-tuning. Weight decay gently nudges weights toward zero to "
        "discourage memorizing the training images."
    ),
    "schedule": (
        "The scheduler automatically shrinks the learning rate when validation "
        "loss stops improving — almost always worth keeping on. Early stopping "
        "quits training entirely when validation stops improving, saving time "
        "and preventing overfitting. Keep the scheduler's patience below the "
        "early-stopping patience, or training stops before the rate ever drops."
    ),
    "outputs": (
        "Validation overlays are images with the model's predicted mask drawn "
        "on top, so you can see how training is going. Checkpoints are model "
        "snapshots; only the best-scoring ones are kept and the rest are "
        "deleted to save disk."
    ),
    "blob": (
        "SAM2 can return small stray regions away from the target, such as "
        "glare or a wet rock. The blob filter removes regions that are far from "
        "where the target appeared in the training images. Computed measures that "
        "distance from your training images; Manual uses the radius you set."
    ),
    "segformer": (
        "SegFormer labels every pixel. A larger backbone is more accurate but "
        "slower and needs more GPU memory; b0 is a good start. Input size is the "
        "largest long side an image is given to SegFormer at; the aspect ratio is "
        "kept. Larger keeps more detail but uses more GPU memory. The loss function "
        "is what training minimizes; ce_dice suits most targets. LoRA trains a "
        "small set of added weights instead of the whole model: faster, smaller "
        "files, and less prone to overfitting a small training set."
    ),
    "cascade": (
        "SegFormer finds the target; points are then placed inside its mask, and "
        "SAM2 draws the boundary from those points. These settings control where "
        "the points go and which SAM2 regions are kept. They are saved in the "
        "model file and used unchanged when you segment. The two training settings "
        "make the training masks look like SegFormer's, so SAM2 learns from the "
        "kind of points it will get."
    ),
    "augmentation": (
        "Augmentation trains on altered copies of some images each epoch: mirrored, "
        "rotated, brighter or darker. It helps the model with conditions that are rare "
        "in the training images, such as shadows. The original images are still used. "
        "It is off by default because it lengthens SAM2 training: each augmented image "
        "is encoded again."
    ),
    "yolo": (
        "YOLO starts from pretrained base weights and is fine-tuned on your "
        "images. Press Refresh on the Advanced tab after adding weights files."
    ),
}

FIELD_HINTS = {
    "lineEdit_siteName": "A label for this run, so you can find its checkpoints later.",
    "spinBox_epochs": "Passes through the full training set. More isn't always better.",
    "spinBox_batchSize": "Images processed at once. Halve it if you run out of GPU memory.",
    "lineEdit_learningRates": "Comma-separated values train one run per rate.",
    "doubleSpinBox_weightDecay": "Mild regularization. 0.01 is a common default.",
    "checkBox_lrScheduler": "Lowers the rate when validation loss plateaus.",
    "doubleSpinBox_lrSchedulerFactor": "How much the rate shrinks (0.50 = cut in half).",
    "spinBox_lrSchedulerPatience": "Stalled epochs to wait before shrinking the rate.",
    "lineEdit_lrSchedulerMinLR": "The floor — the scheduler never goes below this.",
    "checkBox_earlyStopping": "Stop when validation stops improving.",
    "spinBox_patience": "Stalled epochs to wait before stopping.",
    "comboBox_validationOverlayMode": "When overlay images are written.",
    "spinBox_validationOverlayInterval": "Only used in \"Every N epochs\" mode.",
    "spinBox_validationOverlaySamples": "How many example images per overlay pass.",
    "spinBox_maxBestCheckpoints": "Best snapshots to keep; older/worse are deleted.",
    "spinBox_blobFilterRadius": "Distance in pixels; used when Manual is selected.",
    "comboBox_backboneSize": "b0 (smallest) to b5 (largest).",
    "spinBox_segformerInputSize": "Largest long side in pixels; aspect ratio kept, never enlarged.",
    "comboBox_lossFunction": "What training minimizes. ce_dice suits most targets.",
    "checkBox_useLoRA": "Off trains the whole model (full fine-tune).",
    "spinBox_loraRank": "Size of the added weights. 16 is a good start.",
    "spinBox_loraAlpha": "Strength of the added weights; usually 2 x rank.",
    "doubleSpinBox_loraDropout": "Regularization for the added weights.",
    "spinBox_cascadePositivePoints": "Most points placed inside the SegFormer mask.",
    "spinBox_cascadeNegativeBalance": "Points outside the mask for each point inside.",
    "doubleSpinBox_cascadeEdgeDistance": "How far inside the mask edge points must be.",
    "doubleSpinBox_cascadePointSpacing": "Smallest distance between two points.",
    "doubleSpinBox_cascadeMinRegion": "Smaller SegFormer regions get no points.",
    "spinBox_cascadeMinOverlap": "Keep a SAM2 region when this much is inside the SegFormer mask.",
    "doubleSpinBox_cascadeFlagIoU": "Images where SegFormer and SAM2 agree less are flagged for review.",
    "doubleSpinBox_cascadeDegradeAmount": "Training only: random shrink/grow of the training masks.",
    "spinBox_cascadeDropChance": "Training only: chance a smaller training region is removed.",
    "comboBox_yoloWeights": "Pretrained weights the fine-tune starts from.",
    "checkBox_useAugmentation": "Off by default; lengthens SAM2 training.",
    "spinBox_augmentationPercent": "Share of training images augmented, drawn anew each epoch.",
    "checkBox_augHorizontalFlip": "Mirror left to right, so channels are seen running both ways.",
    "checkBox_augVerticalFlip": "Upside down; a fixed camera never sees this.",
    "doubleSpinBox_augRotation": "Largest rotation, degrees either way.",
    "spinBox_augBrightness": "Largest brightness change either way; helps with shadows.",
    "spinBox_augContrast": "Largest contrast change either way.",
}

# Guided model sections shown for each training model (see set_model).
MODEL_SECTIONS = {
    "sam2": ("blob", "augmentation"),
    "segformer": ("segformer", "augmentation"),
    "cascade": ("segformer", "cascade", "augmentation"),
    "yolo": ("yolo",),
}
# Section titles without numbers; set_model numbers the model sections from 5.
MODEL_SECTION_TITLES = {
    "blob": "Blob filter",
    "segformer": "SegFormer",
    "cascade": "SegFormer \u2192 SAM2 prompts",
    "augmentation": "Augmentation",
    "yolo": "YOLO",
}
FIRST_MODEL_SECTION_NUMBER = 5


# ============================================================================
# ===                        WIDGET MIRRORING                              ===
# ============================================================================
class _Mirror(QtCore.QObject):
    """
    Creates a clone of an Advanced widget and keeps the pair in sync.
    The Advanced widget remains authoritative: guided edits write through
    immediately; Advanced edits (or config loads) refresh the guided clone.
    """

    changed = QtCore.pyqtSignal()

    def __init__(self, adv, parent=None):
        super().__init__(parent)
        self.adv = adv
        self._guard = False
        self.clone = self._make_clone(adv)
        self._connect(adv, self._on_adv_changed)
        self._connect(self.clone, self._on_clone_changed)

    # -- construction --------------------------------------------------------
    def _make_clone(self, adv):
        if isinstance(adv, QDoubleSpinBox):
            w = QDoubleSpinBox()
            w.setDecimals(adv.decimals())
            w.setRange(adv.minimum(), adv.maximum())
            w.setSingleStep(adv.singleStep())
            w.setSuffix(adv.suffix())
            w.setValue(adv.value())
        elif isinstance(adv, QSpinBox):
            w = QSpinBox()
            w.setRange(adv.minimum(), adv.maximum())
            w.setSingleStep(adv.singleStep())
            w.setSuffix(adv.suffix())
            w.setValue(adv.value())
        elif isinstance(adv, QComboBox):
            w = QComboBox()
            for i in range(adv.count()):
                w.addItem(adv.itemText(i))
            w.setCurrentIndex(adv.currentIndex())
        elif isinstance(adv, QCheckBox):
            w = QCheckBox()
            w.setChecked(adv.isChecked())
        elif isinstance(adv, QRadioButton):
            w = QRadioButton(adv.text())
            w.setChecked(adv.isChecked())
        elif isinstance(adv, QLineEdit):
            w = QLineEdit()
            w.setText(adv.text())
        else:
            raise TypeError(f"Unsupported widget type: {type(adv)}")
        w.setToolTip(adv.toolTip())
        return w

    # -- signal plumbing -----------------------------------------------------
    @staticmethod
    def _connect(w, slot):
        if isinstance(w, (QSpinBox, QDoubleSpinBox)):
            w.valueChanged.connect(slot)
        elif isinstance(w, QComboBox):
            w.currentIndexChanged.connect(slot)
        elif isinstance(w, (QCheckBox, QRadioButton)):
            w.toggled.connect(slot)
        elif isinstance(w, QLineEdit):
            w.textChanged.connect(slot)

    @staticmethod
    def _get(w):
        if isinstance(w, (QSpinBox, QDoubleSpinBox)):
            return w.value()
        if isinstance(w, QComboBox):
            return w.currentIndex()
        if isinstance(w, (QCheckBox, QRadioButton)):
            return w.isChecked()
        if isinstance(w, QLineEdit):
            return w.text()

    @staticmethod
    def _set(w, v):
        if isinstance(w, (QSpinBox, QDoubleSpinBox)):
            w.setValue(v)
        elif isinstance(w, QComboBox):
            w.setCurrentIndex(v)
        elif isinstance(w, (QCheckBox, QRadioButton)):
            w.setChecked(v)
        elif isinstance(w, QLineEdit):
            w.setText(v)

    def _copy(self, src, dst):
        if self._guard:
            return
        # The guard stops the copy from bouncing back. dst's signals are not blocked: a Guided edit must reach the
        # Advanced widget's own handlers (enabling the scheduler fields and the overlay interval).
        self._guard = True
        try:
            # A combo's items can change after the clone is made (the YOLO
            # weights list is refilled by Refresh); copy them before the index.
            if isinstance(src, QComboBox) and isinstance(dst, QComboBox):
                items = [src.itemText(i) for i in range(src.count())]
                if items != [dst.itemText(i) for i in range(dst.count())]:
                    dst.blockSignals(True)
                    dst.clear()
                    dst.addItems(items)
                    dst.blockSignals(False)
                dst.setEnabled(src.isEnabled() if src is self.adv else dst.isEnabled())
            self._set(dst, self._get(src))
        finally:
            self._guard = False
        self.changed.emit()

    def _on_adv_changed(self, *_):
        self._copy(self.adv, self.clone)

    def _on_clone_changed(self, *_):
        self._copy(self.clone, self.adv)


# ============================================================================
# ===                            ACCORDION                                 ===
# ============================================================================
class AccordionSection(QWidget):
    def __init__(self, title: str, content: QWidget, parent=None):
        super().__init__(parent)
        self.toggle = QToolButton(text=title, checkable=True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.RightArrow)
        self.toggle.setStyleSheet(
            "QToolButton { border: none; font-weight: bold; text-align: left; padding: 4px; }"
        )
        self.toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.summary = QLabel("")
        self.summary.setStyleSheet("color: gray; font-size: 8pt;")
        self.summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 6, 0)
        header.addWidget(self.toggle, 1)
        header.addWidget(self.summary, 0)

        self.content = content
        self.content.setVisible(False)

        frame = QtWidgets.QFrame()
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        flay = QVBoxLayout(frame)
        flay.setContentsMargins(0, 0, 0, 0)
        flay.setSpacing(0)
        head_w = QWidget()
        head_w.setLayout(header)
        flay.addWidget(head_w)
        flay.addWidget(self.content)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 2)
        lay.addWidget(frame)

        self.toggle.toggled.connect(self._on_toggled)

    def _on_toggled(self, checked: bool):
        self.toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self.content.setVisible(checked)

    def set_summary(self, text: str):
        self.summary.setText(text)


class Accordion(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._sections = []
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(4)
        self._lay.addStretch()

    def add_section(self, title: str, content: QWidget) -> AccordionSection:
        s = AccordionSection(title, content)
        s.toggle.toggled.connect(lambda c, s=s: c and self._collapse_others(s))
        self._sections.append(s)
        self._lay.insertWidget(self._lay.count() - 1, s)
        return s

    def _collapse_others(self, keep: AccordionSection):
        for s in self._sections:
            if s is not keep:
                s.toggle.setChecked(False)


# ============================================================================
# ===                       GUIDED PANEL                                   ===
# ============================================================================
class GuidedTrainingParamsPanel(QWidget):
    """Accordion of grouped, annotated mirrors of the Advanced widgets."""

    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self._mirrors = {}

        self.accordion = Accordion()

        self.sec_basics = self.accordion.add_section(
            "1.  Basics",
            self._build_section("basics", [
                ("Model name", "lineEdit_siteName"),
                ("Epochs", "spinBox_epochs"),
                ("Batch size", "spinBox_batchSize"),
            ], extra_top=self._gpu_status_row()))

        self.sec_opt = self.accordion.add_section(
            "2.  Optimization",
            self._build_section("optimization", [
                ("Learning rate(s)", "lineEdit_learningRates"),
                ("Weight decay", "doubleSpinBox_weightDecay"),
            ]))

        self.sec_sched = self.accordion.add_section(
            "3.  LR schedule && early stopping",
            self._build_section("schedule", [
                ("LR scheduler", "checkBox_lrScheduler"),
                ("Reduction factor", "doubleSpinBox_lrSchedulerFactor"),
                ("Scheduler patience", "spinBox_lrSchedulerPatience"),
                ("Minimum LR", "lineEdit_lrSchedulerMinLR"),
                ("Early stopping", "checkBox_earlyStopping"),
                ("Stopping patience", "spinBox_patience"),
            ]))

        self.sec_out = self.accordion.add_section(
            "4.  Outputs && checkpoints",
            self._build_section("outputs", [
                ("Validation overlays", "comboBox_validationOverlayMode"),
                ("Overlay interval", "spinBox_validationOverlayInterval"),
                ("Overlay samples", "spinBox_validationOverlaySamples"),
                ("Checkpoints to keep", "spinBox_maxBestCheckpoints"),
            ]))

        # ---- Model sections: shown for the selected model only (set_model) ----
        self.sec_blob = self.accordion.add_section(
            "5.  Blob filter",
            self._build_section("blob", [
                ("Radius", "spinBox_blobFilterRadius"),
                ("Radius from", ("radioButton_blobRadiusManual", "radioButton_blobRadiusComputed")),
            ]))

        self.sec_segformer = self.accordion.add_section(
            "5.  SegFormer",
            self._build_section("segformer", [
                ("Backbone size", "comboBox_backboneSize"),
                ("Input size (long side)", "spinBox_segformerInputSize"),
                ("Loss function", "comboBox_lossFunction"),
                ("Use LoRA", "checkBox_useLoRA"),
                ("LoRA rank", "spinBox_loraRank"),
                ("LoRA alpha", "spinBox_loraAlpha"),
                ("LoRA dropout", "doubleSpinBox_loraDropout"),
            ]))

        self.sec_cascade = self.accordion.add_section(
            "6.  SegFormer \u2192 SAM2 prompts",
            self._build_section("cascade", [
                ("Positive points", "spinBox_cascadePositivePoints"),
                ("Negatives per positive", "spinBox_cascadeNegativeBalance"),
                ("Distance from edge", "doubleSpinBox_cascadeEdgeDistance"),
                ("Point spacing", "doubleSpinBox_cascadePointSpacing"),
                ("Smallest region", "doubleSpinBox_cascadeMinRegion"),
                ("Keep SAM2 region if inside", "spinBox_cascadeMinOverlap"),
                ("Flag below agreement", "doubleSpinBox_cascadeFlagIoU"),
                ("Training mask shrink/grow", "doubleSpinBox_cascadeDegradeAmount"),
                ("Training region drop chance", "spinBox_cascadeDropChance"),
            ]))

        self.sec_yolo = self.accordion.add_section(
            "5.  YOLO",
            self._build_section("yolo", [
                ("Base weights", "comboBox_yoloWeights"),
            ]))

        self.sec_augmentation = self.accordion.add_section(
            "Augmentation",
            self._build_section("augmentation", [
                ("Use augmentation", "checkBox_useAugmentation"),
                ("Images augmented per epoch", "spinBox_augmentationPercent"),
                ("Horizontal flip", "checkBox_augHorizontalFlip"),
                ("Vertical flip", "checkBox_augVerticalFlip"),
                ("Rotation (\u00b1)", "doubleSpinBox_augRotation"),
                ("Brightness (\u00b1)", "spinBox_augBrightness"),
                ("Contrast (\u00b1)", "spinBox_augContrast"),
            ]))

        self._model_sections = {"blob": self.sec_blob, "segformer": self.sec_segformer,
                                "cascade": self.sec_cascade, "yolo": self.sec_yolo,
                                "augmentation": self.sec_augmentation}

        note = QLabel("Changes apply immediately and appear in the Advanced tab.")
        note.setStyleSheet("color: gray; font-size: 8pt;")

        scroll_body = QWidget()
        body_lay = QVBoxLayout(scroll_body)
        body_lay.setContentsMargins(6, 6, 6, 6)
        body_lay.addWidget(self.accordion)
        body_lay.addWidget(note)
        body_lay.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(scroll_body)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(scroll)

        # Conditional enables + summaries
        self._wire_conditionals()
        self._refresh_summaries()

        # Show the sections for the model selected now
        self.set_model(getattr(tab, "selected_training_model", "sam2"))

        # Open the first section by default
        self.sec_basics.toggle.setChecked(True)

    # ------------------------------------------------------------------------
    def set_model(self, model: str):
        """Show the model sections for `model` (Training tab selection); hide the rest."""
        order = MODEL_SECTIONS.get(str(model).lower(), ())
        shown = set(order)
        for key, section in self._model_sections.items():
            visible = key in shown
            if not visible:
                section.toggle.setChecked(False)
            section.setVisible(visible)
        # Number the shown model sections in order, after the four common ones.
        for n, key in enumerate(order, start=FIRST_MODEL_SECTION_NUMBER):
            section = self._model_sections.get(key)
            if section is not None:
                section.toggle.setText(f"{n}.  {MODEL_SECTION_TITLES[key]}")
        self._refresh_summaries()

    # ------------------------------------------------------------------------
    def _gpu_status_row(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 4)
        try:
            from appcore.ml_core import device_utils
            ok = device_utils.gpu_available()
            name = device_utils.gpu_name() if ok else None
        except Exception:
            ok, name = False, None
        if ok:
            lbl = QLabel(f"GPU: {name}  \u2713")
            theme.bind(lbl, "color: green; font-size: 8pt;", "color: #6CC070; font-size: 8pt;")
        else:
            lbl = QLabel("GPU: none detected  \u2717  (training requires a GPU)")
            theme.bind(lbl, "color: darkred; font-size: 8pt;", "color: #FF7B72; font-size: 8pt;")
        lay.addWidget(lbl)
        lay.addStretch()
        return w

    # ------------------------------------------------------------------------
    def _build_section(self, blurb_key: str, rows, extra_top: QWidget = None) -> QWidget:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(24, 4, 10, 10)
        lay.setSpacing(6)

        if extra_top is not None:
            lay.addWidget(extra_top)

        blurb = QLabel(SECTION_BLURBS[blurb_key])
        blurb.setWordWrap(True)
        theme.bind(blurb, "color: #444; font-size: 8pt;", "color: #C9CED4; font-size: 8pt;")
        lay.addWidget(blurb)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        for r, (label_text, adv_name) in enumerate(rows):
            if isinstance(adv_name, tuple):
                # A set of radio buttons on one row (same parent, so exclusive)
                holder = QWidget()
                hl = QHBoxLayout(holder)
                hl.setContentsMargins(0, 0, 0, 0)
                for name in adv_name:
                    adv = getattr(self.tab, name, None)
                    if adv is None:
                        continue
                    mirror = _Mirror(adv, parent=self)
                    mirror.changed.connect(self._refresh_summaries)
                    self._mirrors[name] = mirror
                    hl.addWidget(mirror.clone)
                hl.addStretch()
                grid.addWidget(QLabel(label_text + ":"), r, 0)
                grid.addWidget(holder, r, 1)
                continue
            adv = getattr(self.tab, adv_name, None)
            if adv is None:
                continue
            mirror = _Mirror(adv, parent=self)
            mirror.changed.connect(self._refresh_summaries)
            self._mirrors[adv_name] = mirror

            lbl = QLabel(label_text + ":")
            grid.addWidget(lbl, r, 0)
            grid.addWidget(mirror.clone, r, 1)

            hint = FIELD_HINTS.get(adv_name, "")
            if hint:
                h = QLabel(hint)
                h.setStyleSheet("color: gray; font-size: 8pt;")
                h.setWordWrap(True)
                grid.addWidget(h, r, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 2)
        lay.addLayout(grid)
        return content

    # ------------------------------------------------------------------------
    def _wire_conditionals(self):
        m = self._mirrors

        def sync_enables(*_):
            # Overlay interval only in "Every N epochs" mode
            if "comboBox_validationOverlayMode" in m and "spinBox_validationOverlayInterval" in m:
                every_n = "every n" in m["comboBox_validationOverlayMode"].clone.currentText().lower()
                m["spinBox_validationOverlayInterval"].clone.setEnabled(every_n)
            # Scheduler sub-fields track the scheduler checkbox
            if "checkBox_lrScheduler" in m:
                on = m["checkBox_lrScheduler"].clone.isChecked()
                for name in ("doubleSpinBox_lrSchedulerFactor",
                             "spinBox_lrSchedulerPatience",
                             "lineEdit_lrSchedulerMinLR"):
                    if name in m:
                        m[name].clone.setEnabled(on)
            # Stopping patience tracks early stopping
            if "checkBox_earlyStopping" in m and "spinBox_patience" in m:
                m["spinBox_patience"].clone.setEnabled(
                    m["checkBox_earlyStopping"].clone.isChecked())
            # LoRA rank/alpha/dropout track Use LoRA (off = full fine-tune)
            if "checkBox_useLoRA" in m:
                on = m["checkBox_useLoRA"].clone.isChecked()
                for name in ("spinBox_loraRank", "spinBox_loraAlpha", "doubleSpinBox_loraDropout"):
                    if name in m:
                        m[name].clone.setEnabled(on)
            # Augmentation settings track Use augmentation
            if "checkBox_useAugmentation" in m:
                on = m["checkBox_useAugmentation"].clone.isChecked()
                for name in ("spinBox_augmentationPercent", "checkBox_augHorizontalFlip",
                             "checkBox_augVerticalFlip", "doubleSpinBox_augRotation",
                             "spinBox_augBrightness", "spinBox_augContrast"):
                    if name in m:
                        m[name].clone.setEnabled(on)
            # Blob radius is used only in Manual mode
            if "radioButton_blobRadiusManual" in m and "spinBox_blobFilterRadius" in m:
                m["spinBox_blobFilterRadius"].clone.setEnabled(
                    m["radioButton_blobRadiusManual"].clone.isChecked())

        for mirror in m.values():
            mirror.changed.connect(sync_enables)
        sync_enables()

    # ------------------------------------------------------------------------
    def _refresh_summaries(self):
        t = self.tab
        try:
            self.sec_basics.set_summary(
                f"{t.lineEdit_siteName.text() or '(unnamed)'} \u00b7 "
                f"{t.spinBox_epochs.value()} epochs \u00b7 batch {t.spinBox_batchSize.value()}")
            self.sec_opt.set_summary(
                f"AdamW \u00b7 lr {t.lineEdit_learningRates.text()} \u00b7 "
                f"wd {t.doubleSpinBox_weightDecay.value():g}")
            sched = (f"on \u00d7{t.doubleSpinBox_lrSchedulerFactor.value():g}"
                     if t.checkBox_lrScheduler.isChecked() else "off")
            stop = (f"stop @{t.spinBox_patience.value()}"
                    if t.checkBox_earlyStopping.isChecked() else "no early stop")
            self.sec_sched.set_summary(f"scheduler {sched} \u00b7 {stop}")
            self.sec_out.set_summary(
                f"{t.comboBox_validationOverlayMode.currentText()} \u00b7 "
                f"keep {t.spinBox_maxBestCheckpoints.value()}")
            self.sec_blob.set_summary(
                "computed" if t.radioButton_blobRadiusComputed.isChecked()
                else f"manual \u00b7 {t.spinBox_blobFilterRadius.value()} px")
            lora = (f"LoRA r{t.spinBox_loraRank.value()}" if t.checkBox_useLoRA.isChecked()
                    else "full fine-tune")
            self.sec_segformer.set_summary(
                f"{t.comboBox_backboneSize.currentText()} \u00b7 "
                f"{t.spinBox_segformerInputSize.value()} px \u00b7 "
                f"{t.comboBox_lossFunction.currentText()} \u00b7 {lora}")
            self.sec_cascade.set_summary(
                f"{t.spinBox_cascadePositivePoints.value()} points \u00b7 "
                f"keep if {t.spinBox_cascadeMinOverlap.value()}% inside")
            self.sec_yolo.set_summary(t.comboBox_yoloWeights.currentText())
            self.sec_augmentation.set_summary(
                f"on \u00b7 {t.spinBox_augmentationPercent.value()}% of images"
                if t.checkBox_useAugmentation.isChecked() else "off")
        except Exception:
            pass


# ============================================================================
# ===                          INSTALLER                                   ===
# ============================================================================
def _reflow_two_columns(gb: QGroupBox) -> None:
    """
    Reflow the parameters QFormLayout into a two-column grid
    (label | field | label | field), halving the form's height so the
    widgets below it fit on screen. The existing widgets are reused —
    object names, signals, tooltips, and enabled-state wiring all survive.
    """
    old = gb.layout()
    if not isinstance(old, QtWidgets.QFormLayout):
        return

    pairs = []
    for r in range(old.rowCount()):
        li = old.itemAt(r, QtWidgets.QFormLayout.LabelRole)
        fi = old.itemAt(r, QtWidgets.QFormLayout.FieldRole)
        lw = li.widget() if li else None
        fw = fi.widget() if fi else None
        if lw is not None or fw is not None:
            pairs.append((lw, fw))

    while old.count():
        item = old.takeAt(0)
        w = item.widget()
        if w is not None:
            w.setParent(None)
    QWidget().setLayout(old)  # detach and discard the old layout

    grid = QGridLayout(gb)
    grid.setContentsMargins(8, 8, 8, 8)
    grid.setHorizontalSpacing(10)
    grid.setVerticalSpacing(5)
    for i, (lw, fw) in enumerate(pairs):
        row, col = divmod(i, 2)
        if lw is not None:
            grid.addWidget(lw, row, col * 3, Qt.AlignRight | Qt.AlignVCenter)
        if fw is not None:
            grid.addWidget(fw, row, col * 3 + 1, Qt.AlignLeft | Qt.AlignVCenter)
    # spacer column between the two halves, stretch on the far right
    grid.setColumnMinimumWidth(2, 18)
    grid.setColumnStretch(6, 1)


def install_guided_panel(tab) -> QTabWidget:
    """
    Replace tab.groupBox_trainingParameters with a group box containing an
    Advanced / Guided QTabWidget. The original group box (and every widget in
    it) is preserved inside the Advanced tab, so all existing attribute
    references, signals, and _collect_ui_values() keep working.
    """
    gb = tab.groupBox_trainingParameters
    lay, idx = tab._find_container_layout_and_index(gb)
    if lay is None:
        raise RuntimeError("Could not locate layout slot for groupBox_trainingParameters")

    # Pull the original group box out of its slot
    lay.takeAt(idx)
    gb.setParent(None)
    gb.setTitle("")  # title moves to the wrapper group box

    # Two-column reflow (mockup layout): halves the form height so the
    # Blob Filter below fits without scrolling.
    _reflow_two_columns(gb)

    tabs = QTabWidget()
    tabs.setObjectName("tabWidget_trainingParameters")

    # Advanced page scrolls vertically so a tall parameter form can compress
    # instead of pushing content off-screen. Blob Filter is moved INSIDE the
    # scroll page, directly under the parameters form — clipping is then
    # structurally impossible: worst case it scrolls, it can never be crushed.
    adv_body = QWidget()
    adv_lay = QVBoxLayout(adv_body)
    adv_lay.setContentsMargins(0, 0, 0, 0)
    adv_lay.setSpacing(4)
    adv_lay.addWidget(gb)

    # Below the parameters form, one row: Blob Filter (SAM2) or SegFormer -> SAM2
    # Prompts on the left (the training tab shows whichever applies to the
    # selected model), Augmentation on the right.
    lower_row = QHBoxLayout()
    lower_row.setContentsMargins(0, 0, 0, 0)
    lower_row.setSpacing(8)
    left_col = QVBoxLayout()
    left_col.setContentsMargins(0, 0, 0, 0)
    left_col.setSpacing(4)
    for _name in ("groupBox_blobFilter", "groupBox_cascadePrompts"):
        _gb = getattr(tab, _name, None)
        if _gb is None:
            continue
        _blay, _bidx = tab._find_container_layout_and_index(_gb)
        if _blay is not None:
            _blay.takeAt(_bidx)
            _gb.setParent(None)
            left_col.addWidget(_gb)
    left_col.addStretch()
    lower_row.addLayout(left_col, 1)
    _aug = getattr(tab, "groupBox_augmentation", None)
    if _aug is not None:
        _alay, _aidx = tab._find_container_layout_and_index(_aug)
        if _alay is not None:
            _alay.takeAt(_aidx)
            _aug.setParent(None)
            lower_row.addWidget(_aug, 1, Qt.AlignTop)
    adv_lay.addLayout(lower_row)
    adv_lay.addStretch()

    adv_scroll = QScrollArea()
    adv_scroll.setWidgetResizable(True)
    adv_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    adv_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    adv_scroll.setWidget(adv_body)
    # Request enough height for the full content (form + lower row) so the
    # dialog's size hint accounts for it and nothing is clipped. Bounded at
    # 430px so small screens can still open the dialog; beyond that the
    # scrollbar takes over.
    adv_scroll.setMinimumHeight(min(adv_body.sizeHint().height() + 4, 430))
    tabs.addTab(adv_scroll, "Advanced")

    guided = GuidedTrainingParamsPanel(tab)
    tabs.addTab(guided, "Guided")
    tab.guided_params_panel = guided

    wrapper = QGroupBox("Training Parameters")
    wrapper.setObjectName("groupBox_trainingParametersWrapper")
    wlay = QVBoxLayout(wrapper)
    wlay.setContentsMargins(2, 2, 2, 2)
    wlay.setSpacing(0)
    wlay.addWidget(tabs)

    lay.insertWidget(idx, wrapper)

    # First-run nicety: open Guided by default when the model name is still
    # the config template / empty; returning users land on Advanced.
    if not tab.lineEdit_siteName.text().strip():
        tabs.setCurrentIndex(1)

    return tabs
