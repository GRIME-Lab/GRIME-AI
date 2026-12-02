# SAGE/ui/cluster_filmstrip.py
# Contributed by Blade Vision Systems, LLC.
"""
Second filmstrip showing each frame's colour-cluster map.

This is an exploration surface, not a segmentation stage. It exists to answer
questions about the imagery before any prompt-derivation work is built on top
of clustering:

  - does water fall out as its own cluster, and at what K?
  - do cluster centres stay put frame to frame, or jump?
  - does Lab separate turbid water from wet sediment better than the alternatives?

Each cell shows the cluster map for one frame plus a thin bar of that frame's
cluster centres along the bottom edge. Scanning the centre bars across the strip
answers the frame-to-frame stability question visually.

Clustering runs on the thumbnail, not the full frame. At this stage the question
is whether structure exists at all, and a 128px-wide sample answers that for a
fraction of the cost.
"""
import os
import numpy as np
from PyQt5.QtCore import Qt, QTimer, QSize, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap, QImage, QPainter, QColor
from PyQt5.QtWidgets import (
    QListWidget, QListWidgetItem, QListView, QFrame, QWidget, QHBoxLayout,
    QVBoxLayout, QLabel, QComboBox, QSpinBox, QCheckBox,
)

from SAGE.ui.filmstrip import ROLE_NAME, _round_pixmap
from SAGE.ui.cluster_propagate import (kmeans, to_space, centers_to_rgb,
                                       COLOR_SPACES)

ROLE_CENTERS = Qt.UserRole + 10      # (K, 3) float array in the working space
ROLE_SHARES = Qt.UserRole + 11       # (K,) fraction of pixels per cluster

# Width in pixels the image is downsampled to before clustering.
CLUSTER_SAMPLE_W = 256

# ---------------------------------------------------------------------------
# K-means. Warm starting is the point: reusing the previous frame's centres
# keeps cluster identity stable frame to frame, so "cluster 3 was water last
# frame" means something. Without it, label assignment is arbitrary per frame
# and nothing downstream can track a cluster.
# ---------------------------------------------------------------------------
def cluster_image(path, space, k, init=None):
    """Cluster one image. Returns (label_map HxW, centers (k,3), shares (k,))
    or None if the image cannot be read."""
    img = QImage(path)
    if img.isNull():
        return None
    w = CLUSTER_SAMPLE_W
    h = max(1, int(img.height() * w / max(1, img.width())))
    # RGBA8888 rather than RGB888: 4 bytes per pixel means bytesPerLine is
    # always w*4 with no row padding, so the buffer reshapes cleanly. RGB888
    # rows get padded to a 32-bit boundary, which shears the image whenever
    # the width is not a multiple of 4.
    # Format_ARGB32 has a fixed in-memory byte order of B,G,R,A on little-
    # endian, so the channels can be indexed explicitly instead of trusting
    # that a byte-ordered format survived the source conversion. Getting this
    # wrong swaps R and B, which maps a blue sky onto the same region of
    # colour space as a tan sandbar and merges the two into one cluster.
    #
    # FastTransformation, not Smooth: box-averaging on the way down blends a
    # small feature with its surroundings, so a sandbar a fraction of a
    # percent of the frame loses its true colour before clustering ever sees
    # it. Nearest-neighbour keeps every sampled pixel a real scene colour.
    img = img.convertToFormat(QImage.Format_ARGB32).scaled(
        w, h, Qt.IgnoreAspectRatio, Qt.FastTransformation)

    ptr = img.constBits()
    ptr.setsize(img.byteCount())
    arr = np.frombuffer(ptr, np.uint8).reshape(img.height(),
                                               img.bytesPerLine() // 4, 4)
    bgra = arr[:, :w, :]
    rgb01 = bgra[..., [2, 1, 0]].astype(np.float64) / 255.0

    X = to_space(rgb01, space).reshape(-1, 3)
    labels, centers = kmeans(X, k, init=init)
    shares = np.bincount(labels, minlength=centers.shape[0]) / labels.size
    return labels.reshape(h, w), centers, shares


def cluster_array(rgb_uint8, space, k, init=None, sample_w=None):
    """Cluster an in-memory HxWx3 uint8 RGB array.

    Prefer this over cluster_image() anywhere the result has to line up with
    a mask. cluster_image() re-reads the file, so any preprocessing the app
    applies on load -- cropping a banner, resizing -- leaves the label grid
    describing a different picture than the mask does. The misalignment is
    silent and shifts the mask vertically, which is how sky ends up scored as
    target.

    Returns (labels HxW, centers, shares) on the SAMPLE grid, plus the scale
    factors needed to map sample coords back to the input array.
    """
    if rgb_uint8 is None or rgb_uint8.ndim != 3:
        return None
    H, W = rgb_uint8.shape[:2]
    w = int(sample_w or CLUSTER_SAMPLE_W)
    w = max(8, min(w, W))
    h = max(1, int(H * w / W))
    # Nearest-index subsample: no averaging, so a small feature keeps its own
    # colour instead of being blended into its surroundings.
    yi = (np.arange(h) * H // h).clip(0, H - 1)
    xi = (np.arange(w) * W // w).clip(0, W - 1)
    rgb01 = rgb_uint8[yi][:, xi][..., :3].astype(np.float64) / 255.0

    X = to_space(rgb01, space).reshape(-1, 3)
    labels, centers = kmeans(X, k, init=init)
    shares = np.bincount(labels, minlength=centers.shape[0]) / labels.size
    return labels.reshape(h, w), centers, shares, (W / w, H / h)


def render_cluster_map(labels, centers, space, out_w, out_h, smooth=True):
    """Paint each pixel its cluster's mean colour. Showing true cluster colour
    rather than an arbitrary palette means the strip reads as a posterised
    version of the scene, so it can be compared against the original strip
    directly."""
    rgb = (centers_to_rgb(centers, space) * 255).astype(np.uint8)
    h, w = labels.shape
    # Build RGBA so the stride is w*4 and every scanline is 32-bit aligned.
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = rgb[labels][..., ::-1]   # RGB -> BGR for ARGB32
    out[..., 3] = 255
    out = np.ascontiguousarray(out)
    # Bind the buffer to a name: QImage does not take ownership, and a
    # temporary would be free to be collected before .copy() runs.
    qi = QImage(out.data, w, h, w * 4, QImage.Format_ARGB32).copy()
    # Smooth scaling blends adjacent clusters into colours no cluster has,
    # which is fine at thumbnail size but misleading on the canvas. Fast
    # (nearest-neighbour) keeps every pixel a true cluster colour.
    mode = Qt.SmoothTransformation if smooth else Qt.FastTransformation
    return QPixmap.fromImage(qi).scaled(out_w, out_h, Qt.KeepAspectRatio, mode)


def paint_center_bar(pix, centers, shares, space, band_h=8):
    """Append a bar of cluster centres beneath the map, each segment's width
    proportional to that cluster's pixel share. Sorted by share so segment
    order does not jitter with label index."""
    rgb = (centers_to_rgb(centers, space) * 255).astype(np.uint8)
    order = np.argsort(-shares)
    out = QPixmap(pix.width(), pix.height() + band_h + 2)
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.drawPixmap(0, 0, pix)
    x = 0.0
    for j in order:
        seg = shares[j] * pix.width()
        p.fillRect(int(x), pix.height() + 2, max(1, int(round(seg))), band_h,
                   QColor(int(rgb[j][0]), int(rgb[j][1]), int(rgb[j][2])))
        x += seg
    p.end()
    return out


# ---------------------------------------------------------------------------
class ClusterFilmstrip(QListWidget):
    """Mirrors Filmstrip's geometry so the two strips line up cell for cell."""

    image_clicked = pyqtSignal(str)

    def __init__(self, parent=None, thumb_height=72, batch_size=4, batch_delay=60):
        super().__init__(parent)
        self.setObjectName("filmstrip")

        self._folder = ""
        self._pending = []
        self._batch_size = batch_size
        self._batch_delay = batch_delay
        self._load_token = 0
        self._cache = {}          # (name, space, k, warm) -> (pixmap, centers, shares)
        self._prev_centers = None  # warm-start seed, carried frame to frame

        self.space = COLOR_SPACES[0]
        self.k = 5
        self.warm_start = True

        icon_w = int(thumb_height * 16 / 9)
        self.setIconSize(QSize(icon_w, thumb_height + 10))
        self.setViewMode(QListView.IconMode)
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(False)
        self.setSpacing(2)
        self.setMovement(QListView.Static)
        self.setResizeMode(QListView.Adjust)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setFixedHeight(thumb_height + 38)

        self.itemClicked.connect(self._on_item_clicked)

    # -------------------------------------------------------------
    def populate(self, folder, names):
        self._folder = folder
        self.clear()
        self._load_token += 1
        token = self._load_token
        self._pending.clear()
        self._prev_centers = None

        for name in names:
            item = QListWidgetItem(QIcon(), "")
            item.setData(ROLE_NAME, name)
            item.setSizeHint(QSize(self.iconSize().width() + 6,
                                   self.iconSize().height() + 6))
            self.addItem(item)
            self._pending.append((item, os.path.join(folder, name), token))

        QTimer.singleShot(self._batch_delay, lambda: self._load_batch(token))

    # -------------------------------------------------------------
    def set_params(self, space=None, k=None, warm_start=None):
        """Re-cluster the whole strip under new settings."""
        if space is not None:
            self.space = space
        if k is not None:
            self.k = int(k)
        if warm_start is not None:
            self.warm_start = bool(warm_start)
        names = [self.item(i).data(ROLE_NAME) for i in range(self.count())]
        if names:
            self.populate(self._folder, names)

    # -------------------------------------------------------------
    def _load_batch(self, token):
        if token != self._load_token:
            return
        for _ in range(min(self._batch_size, len(self._pending))):
            item, path, tok = self._pending.pop(0)
            if tok != self._load_token or not os.path.exists(path):
                continue
            name = item.data(ROLE_NAME)
            key = (name, self.space, self.k, self.warm_start)
            hit = self._cache.get(key)
            if hit is None:
                init = self._prev_centers if self.warm_start else None
                res = cluster_image(path, self.space, self.k, init=init)
                if res is None:
                    continue
                labels, centers, shares = res
                pix = render_cluster_map(labels, centers, self.space,
                                         self.iconSize().width(),
                                         self.iconSize().height() - 10)
                pix = paint_center_bar(_round_pixmap(pix, 6), centers, shares,
                                       self.space)
                self._cache[key] = (pix, centers, shares)
            else:
                pix, centers, shares = hit
            if self.warm_start:
                self._prev_centers = centers
            item.setIcon(QIcon(pix))
            item.setData(ROLE_CENTERS, centers)
            item.setData(ROLE_SHARES, shares)
        if self._pending:
            QTimer.singleShot(self._batch_delay, lambda: self._load_batch(token))

    # -------------------------------------------------------------
    def select_name(self, name):
        for i in range(self.count()):
            if self.item(i).data(ROLE_NAME) == name:
                self.blockSignals(True)
                self.setCurrentRow(i)
                self.blockSignals(False)
                self.scrollToItem(self.item(i))
                return

    def _on_item_clicked(self, item):
        name = item.data(ROLE_NAME)
        if name:
            self.image_clicked.emit(name)

    # -------------------------------------------------------------
    def event(self, e):
        from PyQt5.QtCore import QEvent
        from PyQt5.QtWidgets import QToolTip
        if e.type() == QEvent.ToolTip:
            item = self.itemAt(e.pos())
            if item is None:
                QToolTip.hideText()
                return True
            name = item.data(ROLE_NAME) or ""
            centers = item.data(ROLE_CENTERS)
            shares = item.data(ROLE_SHARES)
            if centers is None:
                QToolTip.showText(e.globalPos(), name, self)
                return True
            lines = [name, f"{self.space}  K={self.k}"
                           f"{'  warm' if self.warm_start else '  cold'}"]
            order = np.argsort(-shares)
            for j in order:
                c = centers[j]
                lines.append(f"  {shares[j]*100:5.1f}%   "
                             f"({c[0]:6.1f}, {c[1]:6.1f}, {c[2]:6.1f})")
            QToolTip.showText(e.globalPos(), "\n".join(lines), self)
            return True
        return super().event(e)


# ---------------------------------------------------------------------------
class ClusterStripPanel(QWidget):
    """The cluster strip plus its controls, as one drop-in widget."""

    image_clicked = pyqtSignal(str)
    params_changed = pyqtSignal()   # colour space / K / warm-start changed

    def __init__(self, parent=None, thumb_height=72):
        super().__init__(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)

        row = QHBoxLayout()
        row.setContentsMargins(2, 0, 2, 0)
        row.setSpacing(8)

        row.addWidget(QLabel("Colour space:"))
        self.combo_space = QComboBox()
        self.combo_space.addItems(COLOR_SPACES)
        self.combo_space.setToolTip(
            "Colour space for the colour groups, here and in Carry mask "
            "forward. Lab keeps brightness separate, which helps tell apart "
            "look-alike colours.")
        row.addWidget(self.combo_space)

        row.addWidget(QLabel("Colour groups shown:"))
        self.spin_k = QSpinBox()
        self.spin_k.setRange(2, 12)
        self.spin_k.setValue(5)
        self.spin_k.setToolTip(
            "Number of colour groups shown in this strip. Display only; Carry "
            "mask forward uses its own Target and Background colour groups.")
        row.addWidget(self.spin_k)

        self.chk_warm = QCheckBox("Keep colours consistent")
        self.chk_warm.setChecked(True)
        self.chk_warm.setToolTip(
            "Start each frame's colour groups from the previous frame's, so "
            "group colours stay consistent across frames. Uncheck to group "
            "each frame on its own.")
        row.addWidget(self.chk_warm)

        row.addStretch(1)
        col.addLayout(row)

        self.strip = ClusterFilmstrip(parent=self, thumb_height=thumb_height)
        self.strip.image_clicked.connect(self.image_clicked)
        col.addWidget(self.strip)

        self.combo_space.currentTextChanged.connect(self._space_changed)
        self.spin_k.valueChanged.connect(self._k_changed)
        self.chk_warm.toggled.connect(self._warm_changed)

    def _space_changed(self, s):
        self.strip.set_params(space=s)
        self.params_changed.emit()

    def _k_changed(self, v):
        self.strip.set_params(k=v)
        self.params_changed.emit()

    def _warm_changed(self, b):
        self.strip.set_params(warm_start=b)
        self.params_changed.emit()

    def populate(self, folder, names):
        self.strip.populate(folder, names)

    def select_name(self, name):
        self.strip.select_name(name)
