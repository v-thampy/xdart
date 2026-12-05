"""RSM-FOURC-1230 P5 (rows M1-M4): the shared mask window's Keep only. His pick (2026-12-04): exact coordinates are
typed in the mask window, which writes the rectangle mask itself; pyFAI-drawmask stays for drawing. With Keep only
alone ("Save mask") no editor is launched; with the editor, everything outside the rectangle is added to the drawn
mask when the editor returns. Qualification and publication are run_mask's own. Rows frozen before the writer."""
from __future__ import annotations

import os
import time
from pathlib import Path
from threading import Event

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pyqtgraph.Qt import QtWidgets

from xdart.gui.tabs.scattering import experiment_authoring as authoring
from xdart.gui.tabs.scattering.experiment_authoring import prepare_mask_request, run_mask
from xdart.gui.tabs.scattering.operation_values import OperationIdentity, OperationTerminalStatus
from xrd_tools.io.image import load_mask
from tests.xdart.scattering.test_p3_make_mask_operation import _binary, _install_process, _tiff

SHAPE = (60, 80)
KEEP = (10, 50, 5, -5)  # rows 10..49, columns 5..74: Python slice bounds, as his notebook's roi


@pytest.fixture
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _outside(shape=SHAPE, keep=KEEP):
    inside = np.zeros(shape, dtype=bool)
    inside[keep[0]:keep[1], keep[2]:keep[3]] = True
    return ~inside


def _source(tmp_path: Path) -> Path:
    return _tiff(tmp_path / "frame.tiff", np.arange(SHAPE[0] * SHAPE[1], dtype=np.uint32).reshape(SHAPE))


def _run(request):
    terminal = run_mask(request, OperationIdentity(1), Event(), lambda *_value: None, lambda _identity: True)
    assert authoring.mask_terminal_result_valid(terminal, request), terminal
    return terminal


def _no_binary(tmp_path: Path, monkeypatch) -> None:
    """No pyFAI-drawmask beside the interpreter or on PATH (resolve_mask_executable() finds none)."""
    folder = tmp_path / "nobin"
    folder.mkdir(exist_ok=True)
    interpreter = folder / "python"
    interpreter.write_text("fixture")
    interpreter.chmod(0o700)
    monkeypatch.setattr(authoring.sys, "executable", str(interpreter))
    monkeypatch.setenv("PATH", str(folder))
    assert authoring.resolve_mask_executable() is None


@pytest.mark.parametrize("drawmask", ["installed", "absent"])
def test_keep_only_alone_publishes_the_exact_rectangle_without_the_editor(tmp_path, monkeypatch, drawmask):
    """M2 (run_mask): the rectangle is the mask (1 outside, 0 inside), qualified and published as an edited mask is,
    and pyFAI-drawmask never runs. Save mask needs no pyFAI-drawmask: it is admitted and published when none is
    installed (parent: prepare_mask_request refuses "pyFAI-drawmask is unavailable on PATH." for every request)."""
    (_binary if drawmask == "installed" else _no_binary)(tmp_path, monkeypatch)
    calls = _install_process(monkeypatch, np.ones(SHAPE, dtype=bool))
    request = prepare_mask_request(str(_source(tmp_path)), keep_only=KEEP, draw=False)  # parent: no keep_only
    terminal = _run(request)
    assert terminal.status is OperationTerminalStatus.RETURNED and terminal.payload.published, terminal
    assert calls == []
    np.testing.assert_array_equal(load_mask(request.final_path), _outside())


def test_keep_only_with_the_editor_adds_the_outside_to_what_was_drawn(tmp_path, monkeypatch):
    """M3 (run_mask): the editor draws one pixel inside the rectangle and one outside it; the published mask is the
    drawn mask OR everything outside the rectangle."""
    _binary(tmp_path, monkeypatch)
    drawn = np.zeros(SHAPE, dtype=np.uint8)
    drawn[20, 30] = 1
    drawn[2, 3] = 1
    calls = _install_process(monkeypatch, drawn)
    request = prepare_mask_request(str(_source(tmp_path)), keep_only=KEEP)  # parent: no keep_only
    terminal = _run(request)
    assert terminal.status is OperationTerminalStatus.RETURNED and terminal.payload.published, terminal
    assert len(calls) == 1
    np.testing.assert_array_equal(load_mask(request.final_path), (drawn != 0) | _outside())


@pytest.mark.parametrize("keep", [(50, 10, 5, -5), (10, 10, 5, -5), (10, 61, 5, -5), (-61, 50, 5, -5),
                                  (10, 50, 80, 81)])
def test_a_reversed_empty_or_out_of_frame_keep_only_publishes_nothing(tmp_path, monkeypatch, keep):
    """M4 (run_mask): Keep only is checked against the staged frame's shape (60 x 80 here); an empty, reversed or
    out-of-frame rectangle returns a failure naming Keep only, and nothing is published."""
    _binary(tmp_path, monkeypatch)
    calls = _install_process(monkeypatch, np.ones(SHAPE, dtype=bool))
    request = prepare_mask_request(str(_source(tmp_path)), keep_only=keep, draw=False)  # parent: no keep_only
    terminal = run_mask(request, OperationIdentity(1), Event(), lambda *_value: None, lambda _identity: True)
    assert terminal.status is not OperationTerminalStatus.RETURNED
    assert "Keep only" in (terminal.diagnostic or ""), terminal
    assert calls == [] and not Path(request.final_path).exists()


@pytest.mark.parametrize("keep", [(10, 50, 5), (10, 50, 5, -5, 1), (10.0, 50, 5, -5), ("10", 50, 5, -5),
                                  (True, 50, 5, -5)])
def test_a_malformed_keep_only_is_refused_before_anything_runs(tmp_path, monkeypatch, keep):
    """M4 (request): Keep only is four exact integers or absent; the refusal names it."""
    _binary(tmp_path, monkeypatch)
    source = str(_source(tmp_path))
    request = prepare_mask_request(source, keep_only=KEEP, draw=False)  # parent: no keep_only
    assert (request.keep_only, request.draw) == (KEEP, False)
    with pytest.raises((TypeError, ValueError), match="Keep only"):
        prepare_mask_request(source, keep_only=keep, draw=False)


def _dialog(tmp_path: Path, monkeypatch, *, drawmask_available=True):
    from xdart.gui.tabs.calibration.mask import MaskDialog
    (_binary if drawmask_available else _no_binary)(tmp_path, monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    dialog = MaskDialog(project)
    dialog.set_source_path(str(_source(tmp_path)))
    return dialog


def _wait_idle(qapp, dialog, seconds=60):
    deadline = time.monotonic() + seconds
    while dialog.active() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    for _ in range(5):
        dialog._poll()
        qapp.processEvents()


def test_the_mask_window_offers_keep_only_with_a_tooltip_and_save_mask(qapp, tmp_path, monkeypatch):
    """M1: the parent's window has Image, Frame, "Open mask editor" and "Cancel" (shots/08); the shared window gains a
    Keep only row with a tooltip and a "Save mask" button, enabled only while Keep only holds a rectangle."""
    dialog = _dialog(tmp_path, monkeypatch)
    try:
        labels = [widget.text() for widget in dialog.findChildren(QtWidgets.QLabel) if widget.text()]
        buttons = [widget.text() for widget in dialog.findChildren(QtWidgets.QPushButton)]
        assert "Keep only" in labels and "Save mask" in buttons, (labels, buttons)  # parent: neither
        assert {"Image", "Frame"} <= set(labels) and {"Open mask editor", "Cancel"} <= set(buttons)
        assert dialog.keep_only.toolTip() and dialog.save_mask.toolTip()
        assert not dialog.save_mask.isEnabled()
        dialog.keep_only.setText("10, 50, 5, -5")
        qapp.processEvents()
        assert dialog.save_mask.isEnabled()
    finally:
        dialog.shutdown()
        dialog.deleteLater()


@pytest.mark.parametrize("drawmask_available", [True, False], ids=["installed", "absent"])
def test_save_mask_publishes_the_rectangle_and_hands_it_back(qapp, tmp_path, monkeypatch, drawmask_available):
    """M2 (window): Keep only "10, 50, 5, -5", then Save mask: the window stages the frame as it does for the editor,
    publishes the rectangle mask beside it and emits maskSaved with its path; the editor never runs."""
    calls = _install_process(monkeypatch, np.ones(SHAPE, dtype=bool))
    dialog = _dialog(tmp_path, monkeypatch, drawmask_available=drawmask_available)
    saved = []
    dialog.maskSaved.connect(saved.append)
    try:
        dialog.keep_only.setText("10, 50, 5, -5")  # parent: no keep_only
        dialog.save_mask.click()
        _wait_idle(qapp, dialog)
        assert len(saved) == 1, dialog.status.text()
        assert Path(saved[0]).name.endswith("-mask.edf") and calls == []
        np.testing.assert_array_equal(load_mask(saved[0]), _outside())
    finally:
        dialog.shutdown()
        dialog.deleteLater()


@pytest.mark.parametrize("text", ["10, 50", "a, b, c, d", "10, 50, 5, -5, 1", "10.5, 50, 5, -5"])
def test_a_malformed_keep_only_in_the_window_is_refused_and_writes_nothing(qapp, tmp_path, monkeypatch, text):
    """M4 (window): a Keep only that is not four integers leaves Save mask disabled and says why."""
    dialog = _dialog(tmp_path, monkeypatch)
    try:
        dialog.keep_only.setText(text)  # parent: no keep_only
        qapp.processEvents()
        assert not dialog.save_mask.isEnabled()
        assert "Keep only" in dialog.status.text(), dialog.status.text()
        assert not (tmp_path / "project" / "xdart_calibration").exists()
    finally:
        dialog.shutdown()
        dialog.deleteLater()
