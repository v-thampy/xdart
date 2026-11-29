"""GI-CORRECTIONS-1222 2b-3, I8: Notebook and marimo exports of a corrected Int Run replay it through the real
``run_int_replay``: the authored intent travels in the exported file, each scan binds its own acquisition energy, and
the replay's optics, record and numbers equal the GUI Run's. Int 1-D (XYE) keeps its corrected numbers (no record).

Every row starts from the exported file's own embedded configuration, as the Int page exports it (its workflow
recipe dumps the authored intent, ``page.py`` ``WorkflowRecipe("int", dump_run_intent_profile(...))``).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.xdart.scattering.test_gi_corrections_run import _frame, _poni, _spec
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal
from xrd_tools.session.run_configuration import GIIntent, RunIntent
from xrd_tools.sources.selection import DirectorySourceSpec

THETAS = (0.15, 0.2, 0.25)


def _intent(tmp_path: Path, raw: Path, spec, *, processing_mode: str) -> RunIntent:
    # q_oop on automatic ranges: the GI freeze sets the grid from the frames, so an equal grid shows an equal freeze
    return RunIntent(
        source_spec=DirectorySourceSpec(raw, suffixes=(".tif",), metadata_format="txt"),
        poni_file=str(_poni(tmp_path)), project_root=str(raw), save_path=str(tmp_path / "processed"),
        output_mode="Overwrite", processing_mode=processing_mode, live_mode=False, max_cores=1,
        bai_1d_args={"npt": 40, "method": "numpy", "unit": "q_A^-1"},
        bai_2d_args={"npt_rad": 30, "npt_azim": 24, "method": "numpy"},
        gi=GIIntent(enabled=True, incidence_motor="th", mode_1d="q_oop", mode_2d="qip_qoop"),
        **({} if spec is None else {"gi_corrections": spec}))


def _gui_run(tmp_path: Path, raw: Path, intent: RunIntent) -> None:
    executor, identity, events = _run_to_terminal(intent, request_value=1)
    executor.close(identity)
    terminal = [event for event in events if event.kind in _TERMINAL][-1]
    assert terminal.kind.name == "FINISHED", [getattr(event, "detail", None) for event in events][-6:]


def _exported_replay(intent: RunIntent, raw: Path, form: str, tmp_path: Path):
    """Render the page's export, take the configuration the file embeds, and run it as that file would."""
    from xrd_tools.notebooks.workflow import WorkflowRecipe, run_workflow
    from xrd_tools.notebooks.workflow_render import render_workflow_notebook
    from xrd_tools.session.run_intent_profile import dump_run_intent_profile
    recipe = WorkflowRecipe("int", json.loads(dump_run_intent_profile(intent)))  # as the Int page exports
    document = render_workflow_notebook(recipe, format=form, data_root=str(raw), name="replay")
    output_root = raw / "replay_outputs"
    if form == "jupyter":
        cells = [cell["source"] for cell in json.loads(document)["cells"] if cell["cell_type"] == "code"]
        namespace = {"NOTEBOOK_HEADLESS": True}
        exec(cells[0], namespace)  # the configuration cell: the recipe the file embeds
        namespace["RUN_PROCESSING"], namespace["OUTPUT_ROOT"] = True, output_root
        exec(cells[1], namespace)
        return namespace["outputs"], namespace["CONFIGURATION"]
    path = tmp_path / "replay_export.py"
    path.write_text(document)
    spec = importlib.util.spec_from_file_location("gi_replay_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, definitions = module.app.run()
    edited = json.loads(definitions["configuration_editor"].value)  # the marimo editor's text is what it runs
    requested = WorkflowRecipe(definitions["recipe"].mode, edited)
    return run_workflow(requested, data_root=definitions["data_root_editor"].value,
                        output_root=output_root), edited


def _series(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate(THETAS):
        _frame(raw, "scan", k, theta=theta, energy_kev=10.0)
    return raw


@pytest.mark.parametrize("form", ["jupyter", "marimo"])
def test_i8_an_exported_notebook_replays_the_corrected_run(tmp_path, form):
    from xrd_tools.corrections.grazing import GICorrections
    from xrd_tools.io import open_scan
    from xrd_tools.io.gi_record import GI_APPLIED_ATTR, read_gi_record
    raw = _series(tmp_path)
    intent = _intent(tmp_path, raw, _spec(), processing_mode="Int 1D")
    _gui_run(tmp_path, raw, intent)
    (gui,) = sorted((tmp_path / "processed").rglob("*.nexus"))
    outputs, configuration = _exported_replay(intent, raw, form, tmp_path)
    assert GICorrections.from_dict(configuration["intent"]["gi_corrections"]) == _spec()  # the authored spec
    (replay,) = outputs
    with h5py.File(gui, "r") as a, h5py.File(replay, "r") as b:
        first, second = read_gi_record(a["entry"]), read_gi_record(b["entry"])
        # the admitted optics: the scan's own 10 keV binding, equal facts frame for frame
        assert first.spec == second.spec and first.spec.film.reference_energy_eV == pytest.approx(10000.0)
        assert first.labels == second.labels == (1, 2, 3)
        for column in first.columns:
            np.testing.assert_array_equal(first.columns[column], second.columns[column], err_msg=column)
        assert a["entry/integrated_1d"].attrs[GI_APPLIED_ATTR] == b["entry/integrated_1d"].attrs[GI_APPLIED_ATTR]
    expected, actual = open_scan(gui), open_scan(replay)
    assert tuple(expected.frame_indices) == tuple(actual.frame_indices) == (1, 2, 3)
    for label in expected.frame_indices:
        one, two = expected.get_1d(label), actual.get_1d(label)
        np.testing.assert_array_equal(one.q, two.q)  # the same frozen grid
        np.testing.assert_array_equal(one.intensity, two.intensity)


def test_i8_an_xye_replay_keeps_the_corrected_numbers(tmp_path):
    raw = _series(tmp_path)
    corrected = _intent(tmp_path, raw, _spec(), processing_mode="Int 1D (XYE)")
    _gui_run(tmp_path, raw, corrected)
    gui = sorted((tmp_path / "processed").rglob("*.xye"))
    assert len(gui) == len(THETAS)
    outputs, _ = _exported_replay(corrected, raw, "jupyter", tmp_path)
    replay = sorted(outputs)
    # paired by frame: the replay names its files after the scan (iqoop_scan_0001.xye), the Run after its GI family
    # (iqoop_scan_gi_0001.xye); the naming is not correction science
    assert [path.name[-8:] for path in replay] == [path.name[-8:] for path in gui] == ["0001.xye", "0002.xye", "0003.xye"]
    assert not list((raw / "replay_outputs").rglob("*.nexus"))  # XYE has no record
    for one, two in zip(gui, replay):
        np.testing.assert_array_equal(np.loadtxt(one), np.loadtxt(two))
    # and the numbers are the corrected ones: an uncorrected XYE Run of the same frames differs
    (tmp_path / "plain").mkdir()
    plain = _intent(tmp_path / "plain", raw, None, processing_mode="Int 1D (XYE)")
    _gui_run(tmp_path / "plain", raw, plain)
    uncorrected = sorted((tmp_path / "plain" / "processed").rglob("*.xye"))
    assert [path.name for path in uncorrected] == [path.name for path in gui]  # two GUI Runs name alike
    assert not np.allclose(np.loadtxt(gui[0])[:, 1], np.loadtxt(uncorrected[0])[:, 1], rtol=1e-3)
