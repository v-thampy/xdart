"""RUN-METADATA-IN-MEMORY: the Metadata window fills during a Run, running or paused, from the frame records the Run
holds, and never opens the file the Run writes (maintainer, 2026-10-25: "say why it's empty for now, but i want to
revisit this"; on the design, "okay add to ledger for post 1.2.5"). After the Run, the table read from the file is the
same. Real Live Runs through the production page, executor and buttons over TIFF + .txt frames."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from weakref import ref

import numpy as np
import pytest

import xrd_tools.analysis.scan_operations as scan_operations
from tests.xdart.scattering.test_browse_reference_rings_run import _directory, _page, _pump
from tests.xdart.scattering.test_e6_norm_producers import _display
from tests.xdart.scattering.test_energy_scan_append_grid import _frame
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal
from tests.xdart.scattering.test_predicted_ring_overlays import qapp  # noqa: F401
from xdart.gui.tabs.scattering.display_values import StandardEventKind
from xdart.gui.tabs.scattering.state_machine import RunPhase
from xdart.gui.tabs.scattering.workspace_shell import ScatteringWorkspaceShell
from xrd_tools.corrections.grazing import Footprint, GICorrections
from xrd_tools.core import Axis, FrameRecord, FrameView
from xrd_tools.session.run_configuration import GIIntent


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


def _rows(table, *, include_gi=True):
    def cell(value):
        return None if value is None or isinstance(value, float) and math.isnan(value) else value
    columns = [column for column in table.columns if include_gi or not column.name.startswith("GI ")]
    return (table.labels, [(column.name, column.kind) for column in columns],
            [[cell(value) for value in (column.numeric.tolist() if column.numeric is not None else column.text)]
             for column in columns],
            table.selected_scanned_positioner)


def _column(table, name):
    return next(column for column in table.columns if column.name == name).numeric.tolist()


def _start_live(qapp, page, observed, raw, labels, *, stem="grow", suffix="int1d"):
    shell = page.findChild(ScatteringWorkspaceShell)
    shell.run_controls.startButton.click()
    for index in labels:
        _frame(raw, "grow", index, 16.0)
    def seen():
        return {event.frame_key.local_frame_label for event in observed
                if event.kind is StandardEventKind.FRAME_READY
                and Path(event.artifact).name == f"{stem}_{suffix}.nexus"}

    assert _pump(qapp, lambda: seen() >= set(labels)
                 and page._context_controller.navigation.current is not None), page._notice_text
    assert page._lifecycle.phase is RunPhase.RUNNING
    return shell


def _stop(qapp, page, observed, shell):
    shell.run_controls.stopButton.click()
    assert _pump(qapp, lambda: any(event.kind in _TERMINAL for event in observed)
                 and page._lifecycle.phase is RunPhase.IDLE), page._notice_text


@pytest.mark.parametrize(("mode", "corrected"), (("Int 1D", False), ("Int 1D", True), ("Int 2D", False)))
def test_metadata_during_a_live_run_is_read_from_memory_and_matches_the_saved_table(qapp, tmp_path, file_reads,
                                                                                   mode, corrected):
    raw = tmp_path / "raw"
    intent = _directory(tmp_path, live=True, output_mode="Append", mode=mode,
                        unit="q_A^-1" if corrected else "2th_deg")
    if corrected:
        intent.gi = GIIntent(enabled=True, th_val=0.2)
        intent.gi_corrections = GICorrections(footprint=Footprint("unbounded"))
    stem = "grow_gi" if corrected else "grow"
    suffix = "int2d" if mode == "Int 2D" else "int1d"
    with _page(qapp, intent) as (page, _view, observed):
        shell = _start_live(qapp, page, observed, raw, (1, 2, 3), stem=stem, suffix=suffix)
        assert shell.browser.metadata.isEnabled()
        shell.browser.metadata.click()
        dialog = page._metadata_dialog
        memory = _shown(dialog)
        assert dialog.table.rowCount() == 3 and memory is not None and memory.labels == (1, 2, 3)
        assert _column(memory, "I0") == [1.0, 2.0, 3.0]
        assert not any(column.name.startswith("GI ") for column in memory.columns)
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
        assert file_reads == [str(tmp_path / "processed" / f"{stem}_{suffix}.nexus")]
        if corrected:
            assert _column(saved, "GI footprint") == pytest.approx([1 / math.sin(math.radians(0.2))] * 3)
        assert _rows(saved, include_gi=not corrected) == _rows(memory)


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
            "Read from the Run's memory: 1 frame so far. After the Run stops, press Metadata again to see "
            "2 other listed frames.")
        assert file_reads == []
        _stop(qapp, page, observed, shell)


@pytest.mark.parametrize(("one_d", "two_d"), ((True, False), (False, True), (True, True)))
def test_metadata_snapshot_survives_record_replacement_without_pinning_result_arrays(one_d, two_d):
    display, owner = _display()
    axis = Axis("q", "A^-1", values=np.array([0., 1.]))

    def record(value):
        profile = {"axis_1d": axis, "intensity_1d": np.ones(2)} if one_d else {}
        map_ = {"axis_2d_x": axis, "axis_2d_y": axis, "intensity_2d": np.ones((2, 2))} if two_d else {}
        view = FrameView(2, metadata_raw={"I0": value}, **profile, **map_)
        result = FrameRecord.from_view(view)
        if one_d and two_d:
            # Exercise the historical first-1D precedence with independently produced modes.
            result = result.with_result_2d(result.active_mode_2d,
                                           replace(result.view_2d(), metadata_raw={"I0": 99.}))
        return result

    held = owner.records.upsert(record(4.), persisted=True)
    payload = ref(held.view_1d().intensity_1d if one_d else held.view_2d().intensity_2d)
    del held
    rows = display.resident_frame_metadata(str(owner.artifact))
    owner.records.upsert(record(5.), persisted=True)
    assert payload() is None
    assert rows == ((2, {"I0": 4.}),)
    assert display.resident_frame_metadata(str(owner.artifact)) == ((2, {"I0": 5.}),)
