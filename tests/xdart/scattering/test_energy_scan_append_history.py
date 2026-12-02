"""ENERGY-SCAN-APPEND-HISTORY: an Append saves, for each frame its output already holds, the energy that frame was
reduced and published at.

A Live Run grows a scan at its first point's energy (maintainer, 2026-10-25: "It's fine to stick with the energy of the
first point if the scan parameters are not known"), so its later frames are reduced and published at that energy, not
at the one their metadata records. A later finite Append reads every frame's metadata again, and its energy map used
to list those frames at their recorded energy, though their rows were not reduced again. Reintegrate reads that map
into its plan, and ring snapshots read it too. Real Runs over real TIFF + .txt scans."""
from __future__ import annotations

import json
from dataclasses import replace

import h5py
import pytest

from tests.xdart.scattering.test_energy_scan_append_grid import _frame, _stack, reduced_at  # noqa: F401 (fixture)
from tests.xdart.scattering.test_live_already_processed import _intent
from tests.xdart.scattering.test_live_qualify_refusal_run import _labels, _said, _settle, _stop, _wait
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal, _start
from xdart.gui.tabs.scattering.adapters.run_executor import StandardRunExecutor


def _unit(tmp_path, raw, *, live, unit):
    intent = _intent(tmp_path, raw, live=live)
    return replace(intent, bai_1d_args={**intent.bai_1d_args, "unit": unit})


def _selection(tmp_path, stem="grow"):
    with h5py.File(tmp_path / "processed" / f"{stem}_int1d.nexus", "r") as handle:
        node = handle.get("entry/reduction/config/energy_selection")
        return None if node is None else json.loads(node[()])


def _energies(selection):
    return dict(zip(selection.get("frame_labels", ()), selection.get("frame_energies_eV", ())))


def _grow_live(tmp_path, raw, unit, batches, request_value):
    """A Live Append Run over the first batch of (label, keV) frames, written before it starts, that then sees each
    later batch in its own poll, and stops."""
    for index, energy in batches[0]:
        _frame(raw, "grow", index, energy)
    executor = StandardRunExecutor(join_timeout=2.)
    identity = _start(executor, _unit(tmp_path, raw, live=True, unit=unit), request_value=request_value)
    events = []
    try:
        _wait(executor, events, lambda values, label=batches[0][-1][0]: label in _labels(values, "grow") or any(
            event.kind in _TERMINAL for event in values), 20.)
        for batch in batches[1:]:
            for index, energy in batch:
                _frame(raw, "grow", index, energy)
            last = batch[-1][0]
            _wait(executor, events, lambda values, label=last: label in _labels(values, "grow") or _said(
                values, "grow_int1d.nexus stopped growing") or any(event.kind in _TERMINAL for event in values), 20.)
        _settle(executor, events, .5)
    finally:
        terminal = _stop(executor, identity, events)
    assert [kind for kind, _detail in terminal] == ["STOPPED"], terminal


def _append(tmp_path, raw, unit, request_value):
    executor, identity, events = _run_to_terminal(_unit(tmp_path, raw, live=False, unit=unit),
                                                  request_value=request_value)
    executor.close(identity)
    terminals = [event for event in events if event.kind in _TERMINAL]
    assert [event.kind.name for event in terminals] == ["FINISHED"], terminals
    return terminals[0]


def test_a_finite_append_keeps_the_energy_its_live_frames_were_reduced_at_in_two_theta(tmp_path):
    """The ledger's case: a Live 2θ Run starts with a 16 keV frame and grows two 17 keV frames at 16 keV; a finite
    Append of a fourth frame lists the held frames at 16 keV and the new one at its own 17 keV."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _grow_live(tmp_path, raw, "2th_deg", [[(1, 16.0)], [(2, 17.0), (3, 17.0)]], 9881)
    live = _selection(tmp_path)
    assert _stack(tmp_path)[0] == (1, 2, 3)
    assert "frame_energies_eV" not in live and live["energy_eV"] == pytest.approx(16000.0, abs=1e-6), live
    _frame(raw, "grow", 4, 17.0)
    terminal = _append(tmp_path, raw, "2th_deg", 9882)
    assert terminal.rebuilt == (), terminal.rebuilt
    assert _stack(tmp_path)[0] == (1, 2, 3, 4)
    selection = _selection(tmp_path)
    assert _energies(selection) == pytest.approx({1: 16000.0, 2: 16000.0, 3: 16000.0, 4: 17000.0}, abs=1e-6), (
        selection)
    assert selection["energy_eV"] == pytest.approx(16000.0, abs=1e-6), selection


def test_a_finite_append_inside_a_q_scans_span_keeps_a_live_grown_frames_energy(tmp_path, reduced_at):
    """In q: a Live Run sees three frames (16.0, 16.1, 16.2 keV) in its first poll and grows a fourth (16.1 keV) at the
    first point's 16.0 keV, on the first grid; a finite Append of a fifth inside that span reuses the grid, and its
    map lists every frame at the energy its row was reduced at, the fourth at 16.0 keV."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _grow_live(tmp_path, raw, "q_A^-1", [[(1, 16.0), (2, 16.1), (3, 16.2)], [(4, 16.1)]], 9891)
    assert _stack(tmp_path)[0] == (1, 2, 3, 4)
    live = _energies(_selection(tmp_path))
    assert live == pytest.approx({1: 16000.0, 2: 16100.0, 3: 16200.0}, abs=1e-6), live
    _frame(raw, "grow", 5, 16.1)
    terminal = _append(tmp_path, raw, "q_A^-1", 9892)
    assert terminal.rebuilt == (), terminal.rebuilt
    assert _stack(tmp_path)[0] == (1, 2, 3, 4, 5)
    assert dict(reduced_at) == pytest.approx({1: 16000.0, 2: 16100.0, 3: 16200.0, 4: 16000.0, 5: 16100.0}, abs=1e-3)
    assert _energies(_selection(tmp_path)) == pytest.approx(dict(reduced_at), abs=1e-3)


def test_a_finite_append_checks_the_size_of_the_energy_map_it_will_save(tmp_path, monkeypatch):
    """The history can need more bytes than the newly read energy map. Refuse before publishing any new rows."""
    from xrd_tools.core import provenance
    from xrd_tools.core.energy import keep_held_frame_energies

    raw = tmp_path / "raw"
    raw.mkdir()
    first = 16.000120000000003
    _grow_live(tmp_path, raw, "2th_deg", [[(1, first)], [(2, 17.0), (3, 17.0)]], 9901)
    path = tmp_path / "processed" / "grow_int1d.nexus"
    original = path.read_bytes()
    saved = _selection(tmp_path)
    _frame(raw, "grow", 4, 17.0)

    # A reference run gives the fresh binding. Keep the production encoding and ceiling check,
    # and use a smaller limit for this setting so a few frames can cross the boundary.
    reference = tmp_path / "reference"
    reference.mkdir()
    _append(reference, raw, "2th_deg", 9902)
    fresh = _selection(reference)
    rewritten = keep_held_frame_energies(fresh, saved, (1, 2, 3))
    cap = len(provenance._config_json(fresh).encode("utf-8"))
    assert len(provenance._config_json(rewritten).encode("utf-8")) > cap
    ceiling = provenance._config_ceiling
    monkeypatch.setattr(provenance, "_config_ceiling", lambda name: cap if name == "energy_selection" else ceiling(name))

    executor, identity, events = _run_to_terminal(_unit(tmp_path, raw, live=False, unit="2th_deg"),
                                                  request_value=9903)
    executor.close(identity)
    terminal, = (event for event in events if event.kind in _TERMINAL)
    notices = " ".join([terminal.detail, *terminal.warnings])
    assert "an energy scan of 4 frames cannot be saved" in notices, (terminal, notices)
    assert path.read_bytes() == original
