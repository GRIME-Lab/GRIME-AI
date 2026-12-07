#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""SplashScreen.py: the splash screen, shown by a separate process until the application is ready. Starting it
(the image, version and settings handed to the process), dismissing it (done file written, the process waited for
or stopped, the done file removed), and the splash process itself: it does not appear when dismissed before it
starts, and it closes when dismissed, for each fade mode, with and without a version and a message.

The splash process runs for real (offscreen); starting it from the class is replaced with a stand-in.
"""
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest

import GRIME_AI.SplashScreen as ss

SCRIPT = ss.__file__


class FakeProcess:
    def __init__(self, args, env=None, **kwargs):
        self.args, self.env, self.kwargs = args, env, kwargs
        self.waited, self.killed = [], False
        self.hang = False
        FakeProcess.made.append(self)

    def wait(self, timeout=None):
        self.waited.append(timeout)
        if self.hang:
            raise subprocess.TimeoutExpired(self.args, timeout)

    def kill(self):
        self.killed = True


@pytest.fixture
def popen(monkeypatch, tmp_path):
    FakeProcess.made = []
    monkeypatch.setattr(ss.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(ss.tempfile, "gettempdir", lambda: str(tmp_path))
    return FakeProcess


def test_show_starts_the_splash_process(popen, tmp_path):
    s = ss.SplashScreen("C:/splash.png", "v1.2", fade_mode=ss.FADE_SNOW, message="Loading...")
    s.show()
    (p,) = popen.made
    assert p.args == [sys.executable, os.path.abspath(SCRIPT), "C:/splash.png", "v1.2"]
    assert p.env[ss.ENV_FADE_MODE] == "snow" and p.env[ss.ENV_MESSAGE] == "Loading..."
    assert p.env[ss.ENV_DONE_FILE] == s._done_file and os.path.dirname(s._done_file) == str(tmp_path)
    assert s._done_file.endswith(f"_splash_{os.getpid()}.done")
    assert p.kwargs == {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}


def test_dismiss(popen, tmp_path):
    s = ss.SplashScreen("splash.png")
    s.show()
    p, done = popen.made[0], s._done_file
    seen = []
    p.wait = lambda timeout=None: seen.append(os.path.exists(done))
    s.finish()
    assert seen == [True] and not os.path.exists(done)          # written for the process, then removed
    assert s._process is None and s._done_file is None
    s.dismiss()                                                    # a second dismiss does nothing


def test_dismiss_stops_a_process_that_does_not_close(popen):
    s = ss.SplashScreen("splash.png")
    s.show()
    p = popen.made[0]
    p.hang = True
    s.dismiss()
    assert p.waited == [2] and p.killed


def test_dismiss_survives_errors(popen, monkeypatch):
    s = ss.SplashScreen("splash.png")
    s.show()
    p = popen.made[0]
    p.hang = True

    def cannot_kill():
        raise OSError("gone")
    p.kill = cannot_kill
    s._done_file = os.path.join(s._done_file, "missing_folder", "x.done")      # cannot be written or removed
    s.dismiss()
    assert s._process is None and s._done_file is None


def test_dismiss_before_show(popen):
    s = ss.SplashScreen()
    s.dismiss()
    assert popen.made == []


# ---------------------------------------------------------------------------------------------------------------------
# The splash process itself
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def splash_image(tmp_path):
    path = tmp_path / "splash.png"
    image = np.full((60, 120, 3), 200, np.uint8)
    image[-1, :] = (40, 80, 120)
    cv2.imwrite(str(path), image)
    return str(path)


def run_splash(image, version, env_extra, dismiss_after=None, timeout=60):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", **env_extra)
    proc = subprocess.Popen([sys.executable, SCRIPT, image, version], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if dismiss_after is not None:
        def dismiss():
            time.sleep(dismiss_after)
            open(env_extra[ss.ENV_DONE_FILE], "w").close()
        threading.Thread(target=dismiss, daemon=True).start()
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail("the splash did not close when dismissed")
    return proc.returncode, err.decode(errors="replace")


def test_splash_not_shown_when_already_dismissed(splash_image, tmp_path):
    done = tmp_path / "already.done"
    done.write_text("")
    code, err = run_splash(splash_image, "", {ss.ENV_DONE_FILE: str(done)})
    assert code == 0 and "Traceback" not in err


@pytest.mark.parametrize("fade, version, message", [(ss.FADE_SMOOTH, "v1.0", ""),
                                                    (ss.FADE_SNOW, "", "Loading ML Image Processing..."),
                                                    (ss.FADE_NONE, "v2.0", "Loading...")])
def test_splash_closes_when_dismissed(splash_image, tmp_path, fade, version, message):
    done = tmp_path / f"{fade}.done"
    code, err = run_splash(splash_image, version, {ss.ENV_DONE_FILE: str(done), ss.ENV_FADE_MODE: fade,
                                                   ss.ENV_MESSAGE: message}, dismiss_after=1.5)
    assert code == 0 and "Traceback" not in err
