"""RUN-METADATA-IN-MEMORY: the Metadata window fills during a Run, running or paused, from the frame records the Run
holds, and never opens the file the Run writes (maintainer, 2026-10-25: "say why it's empty for now, but i want to
revisit this"; on the design, "okay add to ledger for post 1.2.5"). After the Run, the table read from the file is the
same. Real Live Runs through the production page, executor and buttons over TIFF + .txt frames."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

import xrd_tools.analysis.scan_operations as scan_operations
from tests.xdart.scattering.test_browse_reference_rings_run import _directory, _page, _pump
from tests.xdart.scattering.test_energy_scan_append_grid import _frame
from tests.xdart.scattering.test_live_qualify_refusal_run import _labels
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal
from tests.xdart.scattering.test_predicted_ring_overlays import qapp  # noqa: F401
from xdart.gui.tabs.scattering.state_machine import RunPhase
from xdart.gui.tabs.scattering.workspace_shell import ScatteringWorkspaceShell


@pytest.fixture
def file_reads(monkeypatch):
    """Each source a metadata table reads, through the table's one file-read owner (``_snapshot``)."""
    reads, real = [], scan_operations._snapshot

    def snapshot(spec, **kwargs):
        reads.append(str(spec.uri))
        return real(spec, **kwargs)
    monkeypatch.setattr(scan_operations, "_snapshot", snapshot)
    return reads


def _shown(dialog):
    source = dialog._adopted_source
    return None if source is None else source.table


def _rows(table):
    def cell(value):
        return None if value is None or isinstance(value, float) and math.isnan(value) else value
    return (table.labels, [(column.name, column.kind) for column in table.columns],
            [[cell(value) for value in (column.numeric.tolist() if column.numeric is not None else column.text)]
             for column in table.columns],
            table.selected_scanned_positioner)


def _column(table, name):
    return next(column for column in table.columns if column.name == name).numeric.tolist()


def _start_live(qapp, page, observed, raw, labels):
    shell = page.findChild(ScatteringWorkspaceShell)
    shell.run_controls.startButton.click()
    for index in labels:
        _frame(raw, "grow", index, 16.0)
    assert _pump(qapp, lambda: set(_labels(observed, "grow")) >= set(labels)
                 and page._context_controller.navigation.current is not None), page._notice_text
    assert page._lifecycle.phase is RunPhase.RUNNING
    return shell


def _stop(qapp, page, observed, shell):
    shell.run_controls.stopButton.click()
    assert _pump(qapp, lambda: any(event.kind in _TERMINAL for event in observed)
                 and page._lifecycle.phase is RunPhase.IDLE), page._notice_text


def test_metadata_during_a_live_run_is_read_from_memory_and_matches_the_saved_table(qapp, tmp_path, file_reads):
    raw = tmp_path / "raw"
    with _page(qapp, _directory(tmp_path, live=True, output_mode="Append")) as (page, _view, observed):
        shell = _start_live(qapp, page, observed, raw, (1, 2, 3))
        assert shell.browser.metadata.isEnabled()
        shell.browser.metadata.click()
        dialog = page._metadata_dialog
        memory = _shown(dialog)
        assert dialog.table.rowCount() == 3 and memory is not None and memory.labels == (1, 2, 3)
        assert _column(memory, "I0") == [1.0, 2.0, 3.0]
        assert dialog.status.text() == (
            "Read from the Run's memory: 3 frames so far. Press Metadata again to add later frames.")
        assert file_reads == [] and page._metadata_result is None
        dialog.plot_button.click()  # the shared Plot Metadata owner takes the same rows
        assert page._metadata_plot_dialog is not None and page._metadata_plot_dialog._positioner_names == [None]

        shell.run_controls.startButton.click()  # Pause
        assert _pump(qapp, lambda: page._lifecycle.phase is RunPhase.PAUSED), page._notice_text
        shell.browser.metadata.click()
        assert _shown(dialog) is not None and _shown(dialog).labels == (1, 2, 3)
        assert dialog.status.text().startswith("Read from the Run's memory: 3 frames so far.")
        assert file_reads == []

        _stop(qapp, page, observed, shell)
        shell.browser.metadata.click()
        assert _pump(qapp, lambda: _shown(dialog) is not None and _shown(dialog).receipt is not None), (
            dialog.status.text())
        saved = _shown(dialog)
        assert file_reads == [str(tmp_path / "processed" / "grow_int1d.nexus")]
        assert _rows(saved) == _rows(memory)


def test_an_appending_run_shows_the_frames_it_holds_and_says_the_rest_show_after_it(qapp, tmp_path, file_reads):
    raw = tmp_path / "raw"
    intent = _directory(tmp_path, live=False, output_mode="Append")
    for index in (1, 2):
        _frame(raw, "grow", index, 16.0)
    executor, identity, events = _run_to_terminal(intent, request_value=9921)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"]
    with _page(qapp, replace(intent, live_mode=True)) as (page, _view, observed):
        shell = _start_live(qapp, page, observed, raw, (3,))
        shell.browser.metadata.click()
        dialog = page._metadata_dialog
        assert _shown(dialog) is not None and _shown(dialog).labels == (3,)
        assert dialog.status.text() == (
            "Read from the Run's memory: 1 frame of 3. The other 2 show after the Run stops; then press Metadata "
            "again.")
        assert file_reads == []
        _stop(qapp, page, observed, shell)
