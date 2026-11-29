"""GI-APPEND-AXIS (codex/DESIGN-GI-APPEND-AXES.md, signed off 2026-11-28): a GI Append reuses its output's saved grid.

Pre-existing on 0b3cd71a: an Append re-scouts the grown scan's first and last labels, so a repeated first angle
refreezes an automatic axis and the new rows cannot join the saved stack. The rows drive the real Int Run
(StandardRunExecutor) over a TIFF directory with txt sidecars.
"""
from __future__ import annotations

from pathlib import Path

import fabio
import h5py
import numpy as np
import pytest

from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal
from xrd_tools.session.run_configuration import GIIntent, RunIntent
from xrd_tools.sources.selection import DirectorySourceSpec

Q_IP_WINDOW = (-2.0, 2.0)  # an authored orthogonal window: kept as requested, never rebound
SHAPE = (195, 487)


def _poni(tmp_path: Path) -> Path:
    path = tmp_path / "cal.poni"
    path.write_text("poni_version: 2\nDetector: Pilatus100k\nDetector_config: {}\nDistance: 0.15\nPoni1: 0.012\n"
                    "Poni2: 0.04\nRot1: 0.0\nRot2: 0.0\nRot3: 0.0\nWavelength: 1.0e-10\n")
    return path


def _frame(raw: Path, stem: str, k: int, *, theta: float, energy_kev: float) -> None:
    # the txt sidecar's Motors section is one line of comma-separated pairs
    (raw / f"{stem}_{k:04d}.txt").write_text(
        f"# Counters\nI0 = {1000 + k}\n# Motors\nth = {theta}, energy = {energy_kev}\n"
        "User: energy, time: Mon Jan 15 10:30:00 2024  # Temp\n")
    rng = np.random.default_rng(k + 31 * len(stem))
    target = raw / f"{stem}_{k:04d}.tif"
    partial = target.with_suffix(".part")
    fabio.tifimage.TifImage(data=(rng.poisson(60, SHAPE) + 5).astype(np.uint16)).write(str(partial))
    partial.replace(target)


def _intent(tmp_path: Path, raw: Path, *, mode: str, mode_1d: str = "q_oop", npt: int = 40,
            window: tuple | None = Q_IP_WINDOW, bins_2d: tuple[int, int] = (30, 24)) -> RunIntent:
    one = {"npt": npt, "method": "numpy", **({} if window is None else {"radial_range": window})}
    return RunIntent(
        source_spec=DirectorySourceSpec(raw, suffixes=(".tif",), metadata_format="txt"),
        poni_file=str(_poni(tmp_path)), project_root=str(raw), save_path=str(tmp_path / "processed"),
        output_mode=mode, processing_mode="Int 1D", live_mode=False, max_cores=1,
        bai_1d_args=one,
        bai_2d_args={"npt_rad": bins_2d[0], "npt_azim": bins_2d[1], "method": "numpy"},
        gi=GIIntent(enabled=True, incidence_motor="th", mode_1d=mode_1d, mode_2d="qip_qoop"))


def _run(tmp_path, raw, *, mode, request, mode_1d="q_oop"):
    executor, identity, events = _run_to_terminal(_intent(tmp_path, raw, mode=mode, mode_1d=mode_1d),
                                                  request_value=request)
    executor.close(identity)
    return [event.kind.name for event in events if event.kind in _TERMINAL], events


def _said(events) -> str:
    return " ".join(str(getattr(event, "detail", "") or "") for event in events)


def _saved(path: Path):
    with h5py.File(path, "r") as handle:
        group = handle["entry/integrated_1d"]
        return (tuple(int(v) for v in group["frame_index"][()]), bytes(np.asarray(group["axis_1"][()]).tobytes()),
                str(group["axis_1"].attrs["units"]), np.asarray(group["intensity"][()]),
                handle["entry/reduction/config/bai_1d_args"][()])


def test_a1_an_append_of_a_repeated_angle_joins_the_saved_q_oop_grid(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)
    terminal, events = _run(tmp_path, raw, mode="Overwrite", request=101)
    assert terminal == ["FINISHED"], _said(events)
    output = sorted((tmp_path / "processed").rglob("scanA*int1d*.nexus"))[0]
    labels, axis, units, rows, _args = _saved(output)
    decoded: list[str] = []
    real_open = fabio.open

    def counting_open(path, *args, **kwargs):
        decoded.append(Path(str(path)).name)
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr(fabio, "open", counting_open)
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)  # the first angle again ...
    (raw / "scanA_0002.tif").write_bytes((raw / "scanA_0000.tif").read_bytes())  # ... and the first frame's image
    terminal, events = _run(tmp_path, raw, mode="Append", request=102)
    assert terminal == ["FINISHED"], _said(events)
    grown, grown_axis, grown_units, grown_rows, _args = _saved(output)
    assert grown[:2] == labels and len(grown) == 3
    assert (grown_axis, grown_units) == (axis, units)
    np.testing.assert_array_equal(grown_rows[:2], rows)
    # only the new frame's image is decoded: no scout of a saved frame, no first-image bootstrap
    assert [name for name in decoded if name.endswith(".tif")] == ["scanA_0002.tif"], decoded
    # the same image at the same pose on the saved effective grid reproduces the first frame's row
    np.testing.assert_allclose(grown_rows[2], rows[0], rtol=1e-6, equal_nan=True)


def _maps(path: Path) -> dict[str, tuple]:
    with h5py.File(path, "r") as handle:
        out = {}
        for name in ("integrated_1d", "integrated_2d", "integrated_2d/q_chi"):
            group = handle[f"entry/{name}"]
            axes = tuple(bytes(np.asarray(group[axis][()]).tobytes()) for axis in ("axis_1", "axis_2") if axis in group)
            out[name] = (tuple(int(v) for v in group["frame_index"][()]), axes, np.asarray(group["intensity"][()]))
        return out


def _two_d_intent(tmp_path, raw, *, mode, bins_2d=(30, 24)):
    intent = _intent(tmp_path, raw, mode=mode, bins_2d=bins_2d)
    intent.processing_mode = "Int 2D"
    intent.bai_2d_args = {**intent.bai_2d_args, "gi_companion_modes_2d": ["q_chi"]}  # unequal axes: 30 x 24
    return intent


@pytest.mark.parametrize("bins_2d", [(30, 24), (1000, 360)])
def test_a3_a_2d_primary_and_its_companion_append_on_their_own_saved_grids(tmp_path, bins_2d):
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)
    executor, identity, events = _run_to_terminal(_two_d_intent(tmp_path, raw, mode="Overwrite", bins_2d=bins_2d),
                                                  request_value=103)
    executor.close(identity)
    assert [e.kind.name for e in events if e.kind in _TERMINAL] == ["FINISHED"], _said(events)
    output = sorted((tmp_path / "processed").rglob("scanA*int2d*.nexus"))[0]
    before = _maps(output)
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
    (raw / "scanA_0002.tif").write_bytes((raw / "scanA_0000.tif").read_bytes())
    executor, identity, events = _run_to_terminal(_two_d_intent(tmp_path, raw, mode="Append", bins_2d=bins_2d),
                                                  request_value=104)
    executor.close(identity)
    assert [e.kind.name for e in events if e.kind in _TERMINAL] == ["FINISHED"], _said(events)
    after = _maps(output)
    for name, (labels, axes, rows) in before.items():
        grown_labels, grown_axes, grown_rows = after[name]
        assert grown_labels[:2] == labels and len(grown_labels) == 3, name
        assert grown_axes == axes, name  # 1-D, the qip-qoop pair and the q-chi pair, each its own grid
        np.testing.assert_array_equal(grown_rows[:2], rows, err_msg=name)
        np.testing.assert_allclose(grown_rows[2], rows[0], rtol=1e-6, equal_nan=True, err_msg=name)


def test_a5_a_saved_grid_that_does_not_reproduce_its_axes_refuses_before_writing(tmp_path):
    import json
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)
    assert _run(tmp_path, raw, mode="Overwrite", request=105)[0] == ["FINISHED"]
    output = sorted((tmp_path / "processed").rglob("scanA*int1d*.nexus"))[0]
    with h5py.File(output, "r+") as handle:  # the same bin count, a range its axis does not come from
        node = handle["entry/reduction/config/bai_1d_args"]
        args = json.loads(node[()])
        args["azimuth_range"] = [args["azimuth_range"][0] + 0.01, args["azimuth_range"][1]]
        del handle["entry/reduction/config/bai_1d_args"]
        handle["entry/reduction/config"].create_dataset("bai_1d_args", data=json.dumps(args, sort_keys=True))
    damaged = output.read_bytes()
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
    _terminal, events = _run(tmp_path, raw, mode="Append", request=106)
    said = _said(events) + " ".join(w for e in events for w in (getattr(e, "warnings", ()) or ()))
    assert "could not verify the saved grazing-incidence grid for q_oop" in said, said
    assert output.read_bytes() == damaged


def _notices(events) -> str:
    return " ".join(str(getattr(event, "detail", "") or "") for event in events
                    if getattr(getattr(event, "kind", None), "name", "") == "CONTEXT_READY")


def test_a4_a_wider_pose_appends_on_the_saved_grid_and_says_what_it_clips(tmp_path):
    """His legacy coverage policy (2026-11-28, "Append, report clipping (Rec.)"): a new frame whose pose reaches beyond
    the saved automatic grid appends on it, and the Run says which mode and frame it clips; a repeated pose says
    nothing. The exit angle follows the incidence almost one for one (q_oop barely moves with it on this detector)."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)
    assert _run(tmp_path, raw, mode="Overwrite", request=107, mode_1d="exit_angle")[0] == ["FINISHED"]
    output = sorted((tmp_path / "processed").rglob("scanA*int1d*.nexus"))[0]
    labels, axis, units, rows, _args = _saved(output)
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)  # a repeated pose: within the saved grid
    terminal, events = _run(tmp_path, raw, mode="Append", request=108, mode_1d="exit_angle")
    assert terminal == ["FINISHED"] and "reach beyond" not in _notices(events), _notices(events)
    _frame(raw, "scanA", 3, theta=2.0, energy_kev=10.0)  # wider than the saved endpoints
    terminal, events = _run(tmp_path, raw, mode="Append", request=109, mode_1d="exit_angle")
    assert terminal == ["FINISHED"], _said(events)
    notice = _notices(events)
    assert "frame 4 reach beyond the saved exit_angle grid" in notice and "Overwrite" in notice, notice
    grown, grown_axis, grown_units, grown_rows, _args = _saved(output)
    assert len(grown) == 4 and (grown_axis, grown_units) == (axis, units)
    np.testing.assert_array_equal(grown_rows[:2], rows)


def test_a8_a_same_projection_reintegrate_keeps_the_saved_grid(tmp_path, monkeypatch):
    """A Run over theta 0.25, 0.5, 0.25 freezes on its endpoints (0.25 and 0.25); Reintegrate's own scouts take the
    incidence extrema (0.25 and 0.5) and would pick another grid. A same-projection replay keeps the saved one."""
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan, run_reintegrate_successor
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.25, 0.5, 0.25)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    assert _run(tmp_path, raw, mode="Overwrite", request=110)[0] == ["FINISHED"]
    output = sorted((tmp_path / "processed").rglob("scanA*int1d*.nexus"))[0]
    labels, axis, units, rows, _args = _saved(output)
    intent = _intent(tmp_path, raw, mode="Overwrite")
    result = run_reintegrate_successor(ReintegrateSuccessorPlan.from_artifact(
        output, entry="entry", dimension="1d", source_root=str(raw),
        expected_target_snapshot=capture_target_snapshot(output), expected_labels=labels,
        preparation=ScatteringWorkspace._reintegrate_preparation(intent, "1d")))
    assert result.disposition == "COMMITTED", result
    replayed, replayed_axis, replayed_units, replayed_rows, _args = _saved(Path(result.output_artifact))
    assert replayed == labels and (replayed_axis, replayed_units) == (axis, units)
    np.testing.assert_allclose(replayed_rows, rows, rtol=1e-6, equal_nan=True)


def test_a2_a_single_scan_append_and_a_live_resume_use_the_saved_grid(tmp_path, monkeypatch):
    """A2: the same adoption for a single TIFF series (not a directory) and for a Live Run that resumes on an output
    already on disk: the new frames publish on the saved grid; no saved frame is scouted or decoded."""
    from dataclasses import replace
    from xdart.gui.tabs.scattering.adapters.run_executor import StandardRunExecutor
    from tests.xdart.scattering.test_live_qualify_refusal_run import _stop, _terminal, _wait
    from tests.xdart.scattering.test_p1b_output_graph import _start
    from xrd_tools.sources.selection import image_series_spec
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)

    def single(mode):
        return replace(_intent(tmp_path, raw, mode=mode),
                       source_spec=image_series_spec(raw / "scanA_0000.tif", metadata_format="txt"))
    executor, identity, events = _run_to_terminal(single("Overwrite"), request_value=111)
    executor.close(identity)
    assert [e.kind.name for e in events if e.kind in _TERMINAL] == ["FINISHED"], _said(events)
    output = sorted((tmp_path / "processed").rglob("scanA*int1d*.nexus"))[0]
    labels, axis, units, rows, _args = _saved(output)
    decoded: list[str] = []
    real_open = fabio.open

    def counting_open(path, *args, **kwargs):
        decoded.append(Path(str(path)).name)
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr(fabio, "open", counting_open)
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
    executor, identity, events = _run_to_terminal(single("Append"), request_value=112)
    executor.close(identity)
    assert [e.kind.name for e in events if e.kind in _TERMINAL] == ["FINISHED"], _said(events)
    grown, grown_axis, grown_units, _rows, _args = _saved(output)
    assert len(grown) == 3 and (grown_axis, grown_units) == (axis, units)
    assert [name for name in decoded if name.endswith(".tif")] == ["scanA_0002.tif"], decoded
    # a Live Run resuming on that output: its next frame lands on the same saved grid
    decoded.clear()
    live = single("Append")
    live.live_mode = True
    executor = StandardRunExecutor(join_timeout=2.0)
    identity = _start(executor, live, request_value=113)
    events = []
    try:
        _frame(raw, "scanA", 3, theta=0.5, energy_kev=10.0)
        _wait(executor, events, lambda values: len(_saved(output)[0]) == 4 or _terminal(values))
    finally:
        _stop(executor, identity, events)
    resumed, resumed_axis, resumed_units, _rows, _args = _saved(output)
    assert len(resumed) == 4 and (resumed_axis, resumed_units) == (axis, units)
    assert "scanA_0000.tif" not in decoded and "scanA_0001.tif" not in decoded, decoded


@pytest.mark.parametrize("mode_1d", ["q_oop", "q_ip", "q_total", "chi_gi"])
def test_a1_his_1d_modes_append_on_a_2000_bin_automatic_grid(tmp_path, mode_1d):
    """Every GI 1-D mode on an automatic output axis at a realistic bin count (q_total takes the radial fast path, its
    axis in the standard q unit): the repeated pose's row equals the first frame's, on the saved grid."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)

    def run(mode, request):
        executor, identity, events = _run_to_terminal(
            _intent(tmp_path, raw, mode=mode, mode_1d=mode_1d, npt=2000, window=None), request_value=request)
        executor.close(identity)
        return [event.kind.name for event in events if event.kind in _TERMINAL], events
    terminal, events = run("Overwrite", 121)
    assert terminal == ["FINISHED"], _said(events)
    output = sorted((tmp_path / "processed").rglob("scanA*int1d*.nexus"))[0]
    labels, axis, units, rows, _args = _saved(output)
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
    (raw / "scanA_0002.tif").write_bytes((raw / "scanA_0000.tif").read_bytes())
    terminal, events = run("Append", 122)
    assert terminal == ["FINISHED"], _said(events)
    grown, grown_axis, grown_units, grown_rows, _args = _saved(output)
    assert len(grown) == 3 and (grown_axis, grown_units) == (axis, units)
    np.testing.assert_allclose(grown_rows[2], rows[0], rtol=1e-6, equal_nan=True)
