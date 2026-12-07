#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/edge_detection/EdgeDetectionDlg.py: the Edge Detection dialog. The settings sent on open (Canny,
thresholds 150/50, kernels 3), each edge and feature method, kernel sizes kept to 3, 5 or 7, the Canny kernel
reaching the edge detector, the low threshold kept below the high one, changes sent only for the active method
family, and the sent settings being copies.

Runs offscreen; the main window is a stand-in that records what it receives.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

import GRIME_AI.dialogs.edge_detection.EdgeDetectionDlg as ed  # noqa: E402
from GRIME_AI.constants import edgeMethodsClass, featureMethodsClass  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.edges, self.features = [], []

    def edgeDetectionMethod(self, data):
        self.edges.append(data)

    def featureDetectionMethod(self, data):
        self.features.append(data)


@pytest.fixture
def dlg(qapp):
    main = MainWindow()
    d = ed.EdgeDetectionDlg(main)
    yield d
    main.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_settings_sent_on_open(dlg):
    edges = dlg.parent().edges
    assert len(edges) == 1
    e = edges[0]
    assert (e.method, e.selected, e.canny_threshold_high, e.canny_threshold_low, e.getCannyKernel(),
            e.sobelKernel) == (edgeMethodsClass.CANNY, True, 150, 50, 3, 3)
    assert dlg.returnFeatureData.orbMaxFeatures == 500 and dlg.spinBoxOrbMaxFeatures.maximum() == 20000


def test_canny_kernel_reaches_the_edge_detector(dlg):
    dlg.spinBoxCannyKernel.setValue(5)
    assert dlg.parent().edges[-1].getCannyKernel() == 5


@pytest.mark.parametrize("button, method", [("radioButtonSobelX", edgeMethodsClass.SOBEL_X),
                                            ("radioButtonSobelY", edgeMethodsClass.SOBEL_Y),
                                            ("radioButtonSobelXY", edgeMethodsClass.SOBEL_XY),
                                            ("radioButtonLaplacian", edgeMethodsClass.LAPLACIAN),
                                            ("radioButtonCanny", edgeMethodsClass.CANNY)])
def test_edge_methods(dlg, button, method):
    if button == "radioButtonCanny":
        dlg.radioButtonSobelX.click()
    getattr(dlg, button).click()
    e = dlg.parent().edges[-1]
    assert e.method == method and e.selected and not dlg.returnFeatureData.selected


@pytest.mark.parametrize("button, method", [("radioButtonSIFT", featureMethodsClass.SIFT),
                                            ("radioButtonORB", featureMethodsClass.ORB)])
def test_feature_methods(dlg, button, method):
    getattr(dlg, button).click()
    f = dlg.parent().features[-1]
    assert f.method == method and f.selected
    assert dlg.returnEdgeData.method == edgeMethodsClass.NONE and not dlg.returnEdgeData.selected


def test_kernel_sizes_kept_legal(dlg):
    dlg.spinBoxSobelKernel.setValue(7)
    assert dlg.parent().edges[-1].sobelKernel == 7
    dlg.spinBoxSobelKernel.setValue(4)
    assert dlg.spinBoxSobelKernel.value() in (3, 5) and dlg.parent().edges[-1].sobelKernel in (3, 5)
    dlg.spinBoxCannyKernel.setValue(6)
    assert dlg.spinBoxCannyKernel.value() in (5, 7)


def test_low_threshold_kept_below_high(dlg):
    dlg.spinBoxCannyLowThreshold.setValue(200)
    e = dlg.parent().edges[-1]
    assert (e.canny_threshold_high, e.canny_threshold_low) == (150, 149)
    assert dlg.spinBoxCannyLowThreshold.value() == 149
    dlg.spinBoxCannyHighThreshold.setValue(100)
    assert dlg.parent().edges[-1].canny_threshold_low == 99


def test_changes_sent_only_for_the_active_family(dlg):
    main = dlg.parent()
    dlg.radioButtonSIFT.click()
    n_edges = len(main.edges)
    dlg.spinBoxCannyHighThreshold.setValue(200)
    dlg.spinBoxCannyLowThreshold.setValue(20)
    dlg.spinBoxCannyKernel.setValue(7)
    dlg.spinBoxSobelKernel.setValue(5)
    assert len(main.edges) == n_edges
    dlg.spinBoxOrbMaxFeatures.setValue(800)
    assert main.features[-1].orbMaxFeatures == 800 and main.features[-1].method == featureMethodsClass.SIFT
    dlg.radioButtonCanny.click()
    n_features = len(main.features)
    dlg.spinBoxOrbMaxFeatures.setValue(900)
    assert len(main.features) == n_features and dlg.returnFeatureData.orbMaxFeatures == 900


def test_sent_settings_are_copies(dlg):
    sent = dlg.parent().edges[-1]
    sent.canny_threshold_high = 1
    assert dlg.returnEdgeData.canny_threshold_high == 150
    dlg.radioButtonORB.click()
    dlg.parent().features[-1].orbMaxFeatures = 1
    assert dlg.returnFeatureData.orbMaxFeatures == 500


def test_each_dialog_has_its_own_settings(qapp):
    a, b = MainWindow(), MainWindow()
    da, db = ed.EdgeDetectionDlg(a), ed.EdgeDetectionDlg(b)
    da.spinBoxCannyHighThreshold.setValue(220)
    assert db.returnEdgeData.canny_threshold_high == 150 and not b.edges[1:]
    for w in (a, b):
        w.deleteLater()


def test_cancel_closes(dlg):
    dlg.show()
    dlg.onCancel()
    assert not dlg.isVisible()
