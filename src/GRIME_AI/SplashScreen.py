#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Mar 6, 2022
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

import sys
import os
import subprocess
import tempfile

# ======================================================================================================================
# FADE MODES
# ======================================================================================================================
FADE_NONE   = 'none'    # image pops up instantly, glow starts immediately
FADE_SMOOTH = 'smooth'  # window opacity fades from 0 → 1, then glow starts
FADE_SNOW   = 'snow'    # random pixel blocks revealed gradually, then glow starts

# ======================================================================================================================
# ENVIRONMENT VARIABLES used to pass settings to the splash subprocess.
# App-neutral names: the child runs as a standalone script and has no package
# context, so it cannot derive them from app_identity before reading them.
# ======================================================================================================================
ENV_FADE_MODE = 'APP_SPLASH_FADE_MODE'
ENV_DONE_FILE = 'APP_SPLASH_DONE_FILE'
ENV_MESSAGE   = 'APP_SPLASH_MESSAGE'
ENV_LAYOUT    = 'APP_SPLASH_LAYOUT'
ENV_ICON      = 'APP_SPLASH_ICON'
ENV_TITLE     = 'APP_SPLASH_TITLE'

# ======================================================================================================================
# LAYOUTS
#   LAYOUT_IMAGE: the startup splash (one image with a glowing border).
#   LAYOUT_CARD:  a feature splash, e.g. ML Image Processing: icon on the left;
#                 logo, title, message and a moving progress bar on the right;
#                 the version line along the bottom.
# ======================================================================================================================
LAYOUT_IMAGE = 'image'
LAYOUT_CARD  = 'card'

# Card layout (pixels)
CARD_WIDTH         = 640
CARD_HEIGHT        = 360
CARD_FONT          = 'Arial'
CARD_TEXT_COLOR    = '#111111'
CARD_ACCENT_COLOR  = '#2F6FA3'   # top band and progress bar
CARD_BORDER_COLOR  = '#1F4F7A'
CARD_TRACK_COLOR   = '#D5E2EE'   # progress bar track
CARD_BAND_HEIGHT   = 6
CARD_MARGIN_X      = 36
CARD_MARGIN_TOP    = 28
CARD_ICON_SIZE     = 150
CARD_COLUMN_GAP    = 32
CARD_ROW_GAP       = 12
CARD_LOGO_HEIGHT   = 64
CARD_TITLE_PX      = 26
CARD_MESSAGE_PX    = 15
CARD_FOOTER_PX     = 12
CARD_FOOTER_MARGIN = 14
CARD_BAR_HEIGHT    = 6
CARD_BAR_FRACTION  = 0.4         # moving segment, as a share of the track
CARD_BAR_PERIOD_MS = 1600        # one sweep across the track
CARD_FRAME_MS      = 30          # animation timer

# Optional message (e.g. "Loading ML Image Processing..."), drawn in black on a
# strip added below the image, so it never covers the logo.
MESSAGE_FONT       = 'Arial'
MESSAGE_POINT_SIZE = 11
MESSAGE_PADDING_PX = 8

# ======================================================================================================================
# Run as __main__ to display the splash screen.
# argv[1] = image_path
# argv[2] = version_str (may be empty string)
# fade_mode and done_file communicated via environment variables — nothing extra in argv
# so Qt never renders stray text on the splash image.
# ======================================================================================================================
def _build_card_splash(logo_path, icon_path, title, message, footer, done_file='', on_done=None):
    """
    The LAYOUT_CARD splash window (a QApplication must exist). A missing icon or
    logo file leaves its space empty. When done_file appears the window closes
    and on_done() is called.
    """
    from PyQt5.QtWidgets import QApplication, QWidget
    from PyQt5.QtGui import QPixmap, QPainter, QFont, QColor, QPen
    from PyQt5.QtCore import Qt, QTimer, QRect, QRectF, QElapsedTimer

    icon = QPixmap(icon_path) if icon_path and os.path.exists(icon_path) else QPixmap()
    logo = QPixmap(logo_path) if logo_path and os.path.exists(logo_path) else QPixmap()

    def font(px, bold=False):
        f = QFont(CARD_FONT)
        f.setPixelSize(px)
        f.setBold(bold)
        return f

    class CardSplash(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SplashScreen)
            self.resize(CARD_WIDTH, CARD_HEIGHT)
            screen = QApplication.primaryScreen().geometry()
            self.move(screen.x() + (screen.width() - CARD_WIDTH) // 2,
                      screen.y() + (screen.height() - CARD_HEIGHT) // 2)
            self._clock = QElapsedTimer()
            self._clock.start()
            self._anim = QTimer(self)
            self._anim.timeout.connect(self.update)
            self._anim.start(CARD_FRAME_MS)
            self._done = QTimer(self)
            self._done.timeout.connect(self._check_done)
            self._done.start(100)

        def _check_done(self):
            if done_file and os.path.exists(done_file):
                self.close()
                if on_done:
                    on_done()

        def paintEvent(self, event):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            text = QColor(CARD_TEXT_COLOR)

            p.fillRect(self.rect(), Qt.white)
            p.fillRect(QRect(0, 0, CARD_WIDTH, CARD_BAND_HEIGHT), QColor(CARD_ACCENT_COLOR))
            p.setPen(QPen(QColor(CARD_BORDER_COLOR), 1))
            p.drawRect(QRect(0, 0, CARD_WIDTH - 1, CARD_HEIGHT - 1))

            # Footer (version line) along the bottom
            p.setFont(font(CARD_FOOTER_PX))
            footer_h = p.fontMetrics().height()
            footer_top = CARD_HEIGHT - CARD_FOOTER_MARGIN - footer_h
            if footer:
                p.setPen(text)
                p.drawText(QRect(CARD_MARGIN_X, footer_top, CARD_WIDTH - 2 * CARD_MARGIN_X, footer_h),
                           Qt.AlignLeft | Qt.AlignVCenter, footer)

            # Body: icon left, text column right, centered vertically
            body_top = CARD_BAND_HEIGHT + CARD_MARGIN_TOP
            body_h = footer_top - body_top
            col_x = CARD_MARGIN_X + CARD_ICON_SIZE + CARD_COLUMN_GAP
            col_w = CARD_WIDTH - CARD_MARGIN_X - col_x

            p.setFont(font(CARD_TITLE_PX, bold=True))
            title_h = p.fontMetrics().height()
            p.setFont(font(CARD_MESSAGE_PX))
            msg_rect = p.fontMetrics().boundingRect(QRect(0, 0, col_w, 1000), Qt.TextWordWrap, message or "")
            msg_h = msg_rect.height() if message else 0
            col_h = (CARD_LOGO_HEIGHT + CARD_ROW_GAP + title_h + CARD_ROW_GAP + msg_h
                     + CARD_ROW_GAP + CARD_BAR_HEIGHT)
            y = body_top + max(0, (body_h - col_h) // 2)

            if not icon.isNull():
                scaled = icon.scaled(CARD_ICON_SIZE, CARD_ICON_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                p.drawPixmap(CARD_MARGIN_X + (CARD_ICON_SIZE - scaled.width()) // 2,
                             body_top + (body_h - scaled.height()) // 2, scaled)

            if not logo.isNull():
                scaled = logo.scaledToHeight(CARD_LOGO_HEIGHT, Qt.SmoothTransformation)
                p.drawPixmap(col_x, y, scaled)
            y += CARD_LOGO_HEIGHT + CARD_ROW_GAP

            p.setPen(text)
            p.setFont(font(CARD_TITLE_PX, bold=True))
            p.drawText(QRect(col_x, y, col_w, title_h), Qt.AlignLeft | Qt.AlignVCenter, title or "")
            y += title_h + CARD_ROW_GAP

            if message:
                p.setFont(font(CARD_MESSAGE_PX))
                p.drawText(QRect(col_x, y, col_w, msg_h), Qt.AlignLeft | Qt.TextWordWrap, message)
                y += msg_h + CARD_ROW_GAP

            # Indeterminate progress bar: a segment sweeping across the track
            radius = CARD_BAR_HEIGHT / 2.0
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(CARD_TRACK_COLOR))
            p.drawRoundedRect(QRectF(col_x, y, col_w, CARD_BAR_HEIGHT), radius, radius)
            seg_w = col_w * CARD_BAR_FRACTION
            phase = (self._clock.elapsed() % CARD_BAR_PERIOD_MS) / CARD_BAR_PERIOD_MS
            seg_x = col_x - seg_w + phase * (col_w + seg_w)
            p.setClipRect(QRectF(col_x, y, col_w, CARD_BAR_HEIGHT))
            p.setBrush(QColor(CARD_ACCENT_COLOR))
            p.drawRoundedRect(QRectF(seg_x, y, seg_w, CARD_BAR_HEIGHT), radius, radius)
            p.end()

    return CardSplash()


if __name__ == '__main__' and os.environ.get(ENV_LAYOUT) == LAYOUT_CARD:
    _done_file = os.environ.get(ENV_DONE_FILE, '')
    if _done_file and os.path.exists(_done_file):
        sys.exit(0)
    from PyQt5.QtWidgets import QApplication
    _app = QApplication([sys.argv[0]])   # only script name — Qt sees no extra args
    _card = _build_card_splash(logo_path=sys.argv[1],
                               icon_path=os.environ.get(ENV_ICON, ''),
                               title=os.environ.get(ENV_TITLE, ''),
                               message=os.environ.get(ENV_MESSAGE, ''),
                               footer=sys.argv[2] if len(sys.argv) > 2 else '',
                               done_file=_done_file,
                               on_done=_app.quit)
    _card.show()
    _app.processEvents()
    sys.exit(_app.exec_())

if __name__ == '__main__':
    import math
    import random

    image_path  = sys.argv[1]
    version_str = sys.argv[2] if len(sys.argv) > 2 else ''

    fade_mode = os.environ.get(ENV_FADE_MODE, FADE_SMOOTH)
    done_file = os.environ.get(ENV_DONE_FILE, '')
    message   = os.environ.get(ENV_MESSAGE, '')

    # Already dismissed before this process got going (the caller finished
    # quickly): exit without flashing the splash on screen.
    if done_file and os.path.exists(done_file):
        sys.exit(0)

    from PyQt5.QtWidgets import QApplication, QWidget
    from PyQt5.QtGui import QPixmap, QPainter, QFont, QColor, QPen, QFontMetrics
    from PyQt5.QtCore import Qt, QTimer, QRect

    app = QApplication([sys.argv[0]])   # only script name — Qt sees no extra args

    pixmap = QPixmap(image_path)

    if version_str:
        painter = QPainter(pixmap)
        painter.setFont(QFont('Arial', 8))
        painter.setPen(Qt.black)
        painter.drawText(475, 220, version_str)
        painter.end()

    if message:
        # Extend the image with a strip in the image's own bottom-edge colour
        # and draw the message centred in it.
        font = QFont(MESSAGE_FONT, MESSAGE_POINT_SIZE)
        strip_h = QFontMetrics(font).height() + MESSAGE_PADDING_PX * 2
        img_w, img_h = pixmap.width(), pixmap.height()
        strip_colour = pixmap.toImage().pixelColor(img_w // 2, img_h - 1)
        extended = QPixmap(img_w, img_h + strip_h)
        extended.fill(strip_colour)
        painter = QPainter(extended)
        painter.drawPixmap(0, 0, pixmap)
        painter.setFont(font)
        painter.setPen(Qt.black)
        painter.drawText(QRect(0, img_h, img_w, strip_h), Qt.AlignCenter, message)
        painter.end()
        pixmap = extended

    BORDER = 16

    class SplashWidget(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SplashScreen)
            w = pixmap.width()  + BORDER * 2
            h = pixmap.height() + BORDER * 2
            self.resize(w, h)
            screen = QApplication.primaryScreen().geometry()
            self.move((screen.width() - w) // 2, (screen.height() - h) // 2)

            self._phase     = 0.0
            self._opacity   = 0.0   # used for both smooth fade and border alpha during fade
            self._fade_done = False

            # ------------------------------------------------------------------
            # FADE_NONE — instant
            # ------------------------------------------------------------------
            if fade_mode == FADE_NONE:
                self._opacity   = 1.0
                self._fade_done = True

            # ------------------------------------------------------------------
            # FADE_SMOOTH — opacity 0 → 1
            # ------------------------------------------------------------------
            elif fade_mode == FADE_SMOOTH:
                self.setWindowOpacity(0.0)
                self._fade_timer = QTimer(self)
                self._fade_timer.timeout.connect(self._smooth_tick)
                self._fade_timer.start(20)

            # ------------------------------------------------------------------
            # FADE_SNOW — random pixel block reveal
            # ------------------------------------------------------------------
            elif fade_mode == FADE_SNOW:
                self._block_size = 4
                cols = (pixmap.width()  + self._block_size - 1) // self._block_size
                rows = (pixmap.height() + self._block_size - 1) // self._block_size
                self._all_blocks = [(c, r) for r in range(rows) for c in range(cols)]
                random.shuffle(self._all_blocks)
                self._revealed   = set()
                self._batch_size = max(1, len(self._all_blocks) // 80)
                self._fade_timer = QTimer(self)
                self._fade_timer.timeout.connect(self._snow_tick)
                self._fade_timer.start(40)

            # Glow timer — runs always so phase is already moving during fade-in (no color jump)
            self._glow_timer = QTimer(self)
            self._glow_timer.timeout.connect(self._glow_tick)
            self._glow_timer.start(30)

            # Done polling
            self._done_timer = QTimer(self)
            self._done_timer.timeout.connect(self._check_done)
            self._done_timer.start(100)

        # ----------------------------------------------------------------------
        def _smooth_tick(self):
            self._opacity = min(1.0, self._opacity + 0.02)
            self.setWindowOpacity(self._opacity)
            if self._opacity >= 1.0:
                self._fade_timer.stop()
                self._fade_done = True

        # ----------------------------------------------------------------------
        def _snow_tick(self):
            # Ramp opacity proxy so border fades in with the snow
            self._opacity = min(1.0, len(self._revealed) / max(1, len(self._all_blocks)))
            start = len(self._revealed)
            end   = min(start + self._batch_size, len(self._all_blocks))
            for i in range(start, end):
                self._revealed.add(self._all_blocks[i])
            self.update()
            if len(self._revealed) >= len(self._all_blocks):
                self._fade_timer.stop()
                self._fade_done = True

        # ----------------------------------------------------------------------
        def _glow_tick(self):
            self._phase += 0.05
            self.update()

        # ----------------------------------------------------------------------
        def _check_done(self):
            if done_file and os.path.exists(done_file):
                self.close()
                app.quit()

        # ----------------------------------------------------------------------
        def _draw_border(self, painter, alpha_scale=1.0):
            """Draw the glow border, scaled by alpha_scale (0.0–1.0) for fade-in."""
            t     = (math.sin(self._phase) + 1.0) / 2.0  # always driven by phase, no jump
            r     = int(0  + t * 15)
            g     = int(30 + t * 120)
            b     = int(60 + t * 195)
            al    = int((130 + t * 125) * alpha_scale)
            color = QColor(r, g, b, al)
            for i in range(BORDER, 0, -1):
                fade = i / BORDER
                pen  = QPen(QColor(color.red(), color.green(), color.blue(),
                                   int(color.alpha() * fade)), 1.5)
                painter.setPen(pen)
                m = BORDER - i
                painter.drawRect(QRect(m, m, self.width() - m*2 - 1, self.height() - m*2 - 1))

        # ----------------------------------------------------------------------
        def paintEvent(self, event):
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)

            if fade_mode == FADE_SNOW and not self._fade_done:
                painter.fillRect(self.rect(), Qt.black)
                bs = self._block_size
                for (c, r) in self._revealed:
                    sx, sy = c * bs, r * bs
                    painter.drawPixmap(BORDER + sx, BORDER + sy, pixmap, sx, sy, bs, bs)
            else:
                painter.drawPixmap(BORDER, BORDER, pixmap)

            # Border always drawn — scales alpha by _opacity so it fades in with the image
            self._draw_border(painter, alpha_scale=self._opacity)

    splash = SplashWidget()
    splash.show()
    app.processEvents()
    sys.exit(app.exec_())


# ======================================================================================================================
#
# ======================================================================================================================
class SplashScreen:
    """
    Shows a splash screen in a completely separate subprocess.
    Call dismiss() when initialization is complete.

    Parameters
    ----------
    image_path : Absolute path to the splash image file.
    strVersion : Optional version string painted onto the image.
    fade_mode  : FADE_SMOOTH (default), FADE_NONE, or FADE_SNOW.
    message    : Optional message shown below the image.
    layout     : LAYOUT_IMAGE (default, the startup splash) or LAYOUT_CARD.
    icon_path  : LAYOUT_CARD only: icon shown on the left.
    title      : LAYOUT_CARD only: title above the message.
                 With LAYOUT_CARD, image_path is the logo and strVersion is
                 the line along the bottom.
    """

    def __init__(self, image_path: str = '', strVersion: str = '',
                 fade_mode: str = FADE_SMOOTH, delay: float = 2, pixmap=None,
                 message: str = '', layout: str = LAYOUT_IMAGE,
                 icon_path: str = '', title: str = ''):
        self._image_path  = image_path
        self._version_str = strVersion
        self._fade_mode   = fade_mode
        self._message     = message
        self._layout      = layout
        self._icon_path   = icon_path
        self._title       = title
        self._process     = None
        self._done_file   = None

    def show(self, mainWin=None):
        # Communicate fade_mode and done_file via environment — nothing extra in argv
        from .app_identity import APP_ID
        done_file = os.path.join(tempfile.gettempdir(),
                                 f'{APP_ID.lower()}_splash_{os.getpid()}.done')
        self._done_file = done_file

        env = os.environ.copy()
        env[ENV_FADE_MODE] = self._fade_mode
        env[ENV_DONE_FILE] = done_file
        env[ENV_MESSAGE]   = self._message
        env[ENV_LAYOUT]    = self._layout
        env[ENV_ICON]      = self._icon_path
        env[ENV_TITLE]     = self._title

        script = os.path.abspath(__file__)
        self._process = subprocess.Popen(
            [sys.executable, script,
             self._image_path,
             self._version_str],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    def dismiss(self):
        if self._done_file:
            try:
                open(self._done_file, 'w').close()
            except Exception:
                pass
        if self._process:
            try:
                self._process.wait(timeout=2)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._process = None
        if self._done_file:
            try:
                os.remove(self._done_file)
            except Exception:
                pass
            self._done_file = None

    def finish(self, mainWin=None):
        self.dismiss()
