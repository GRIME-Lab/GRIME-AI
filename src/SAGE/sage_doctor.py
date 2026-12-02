# Contributed by Blade Vision Systems, LLC.
"""
sage_doctor.py — find out which SAGE files Python actually loads.

Run with the SAME interpreter that runs SAGE:

    <path to the environment>/python sage_doctor.py

No SAM2, no GUI, no torch. Imports only the four UI modules.
"""
import os
import sys
import time
from pathlib import Path

# Markers unique to the updated files. Absent = old version is loaded.
MARKERS = {
    "SAGE.ui.theme":       ["toolbarCaption", "seedPill", "def icon_color"],
    "SAGE.ui.sidebar":     ["_tool_buttons", "seedPill", "_swatch_icon"],
    "SAGE.ui.main_window": ["toolbarCaption"],
    "SAGE.ui.filmstrip":   ["refresh_theme"],
}

# Anti-markers: strings that exist ONLY in the old files.
ANTI = {
    "SAGE.ui.theme":       [],
    "SAGE.ui.sidebar":     ['QRadioButton("Grid")', '_ICON_COLOR = "#8a9099"'],
    # Anti-markers must match the OLD CODE ONLY. Bare hex like "#a6a6a6"
    # also matches the comment left where that code was removed, which
    # reports a false OLD FILE.
    "SAGE.ui.main_window": ['QLabel("  Mask Opacity: ")', "background: #a6a6a6"],
    "SAGE.ui.filmstrip":   ["color=QColor(46, 204, 113)"],
}


def main():
    here = Path(__file__).resolve().parent
    print("=" * 68)
    print("interpreter :", sys.executable)
    print("cwd         :", os.getcwd())
    print("this script :", here)
    print("=" * 68)

    # Let the script be dropped anywhere: add the dir containing the SAGE
    # package to sys.path if it is a parent of this file.
    for cand in [here, here.parent, here / "src", here.parent / "src"]:
        if (cand / "SAGE" / "__init__.py").exists() or (cand / "SAGE" / "ui").is_dir():
            sys.path.insert(0, str(cand))
            print("added to sys.path:", cand)
            break
    else:
        print("!! No SAGE package found near this script.")
        print("   Put sage_doctor.py next to your 'SAGE' folder (i.e. in src\\).")
        return 1

    print()
    import importlib.util
    bad = 0
    for mod, markers in MARKERS.items():
        # find_spec resolves the file Python WOULD load without executing it,
        # so a missing third-party dependency cannot mask the answer.
        try:
            spec = importlib.util.find_spec(mod)
        except Exception as e:
            print("[RESOLVE FAIL] %-22s %s: %s" % (mod, type(e).__name__, e))
            bad += 1
            continue
        if spec is None or not spec.origin:
            print("[NOT FOUND  ] %-22s" % mod)
            bad += 1
            continue

        path = Path(spec.origin).resolve()
        try:
            src = path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print("[UNREADABLE ] %-22s %s" % (mod, e))
            bad += 1
            continue

        missing = [k for k in markers if k not in src]
        stale = [k for k in ANTI.get(mod, []) if k in src]

        if missing or stale:
            verdict = "OLD FILE"
            bad += 1
        else:
            verdict = "updated  "

        print("[%s] %-22s" % (verdict, mod))
        print("    loaded from : %s" % path)
        print("    size / mtime: %d bytes / %s"
              % (path.stat().st_size,
                 time.strftime("%Y-%m-%d %H:%M:%S",
                               time.localtime(path.stat().st_mtime))))
        if missing:
            print("    MISSING new markers : %s" % ", ".join(missing))
        if stale:
            print("    STILL HAS old code  : %s" % ", ".join(stale))

        pyc_dir = path.parent / "__pycache__"
        if pyc_dir.is_dir():
            for pyc in pyc_dir.glob(path.stem + ".*.pyc"):
                if pyc.stat().st_mtime < path.stat().st_mtime:
                    print("    STALE BYTECODE      : %s" % pyc)
        print()

    print("=" * 68)
    if bad:
        print("RESULT: %d module(s) are NOT the updated version." % bad)
        print("The 'loaded from' paths above are the only ones that matter —")
        print("copy the new files to exactly those paths.")
    else:
        print("RESULT: all four modules are the updated versions.")
        print("If the UI still looks unchanged, the app was not restarted.")
    print("=" * 68)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
