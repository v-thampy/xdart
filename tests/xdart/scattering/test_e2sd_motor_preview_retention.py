from __future__ import annotations

import time

from fabio.tifimage import TifImage
import numpy as np
from pyqtgraph.Qt import QtWidgets
import pytest

from xdart.gui.tabs.scattering.contracts import (
    SourceObservation,
    SourceObservationRequest,
    SourceObservationStatus,
)
from xdart.gui.tabs.scattering.adapters.source import FilesystemSourceAdapter
from xdart.gui.tabs.scattering.controls_projection import GI_MOTOR, SAVE_PATH
from xdart.gui.tabs.scattering.coordinator import ScatteringCoordinator
from xdart.gui.tabs.scattering.page import ScatteringWorkspace
from xdart.gui.tabs.scattering.source_metadata import image_metadata_motor_names
from xdart.gui.tabs.scattering.workspace_shell import ScatteringWorkspaceShell
from xdart.gui.widgets.controls_panel import FormRow
from xrd_tools.session.intent_store import RunIntentStore
from xrd_tools.session.run_configuration import GIIntent, RunIntent
from xrd_tools.sources.selection import DirectorySourceSpec


class MotorSource:
    def __init__(self) -> None:
        self.knowledge: SourceObservation | None = None

    def observe(self, request: SourceObservationRequest) -> SourceObservation:
        return SourceObservation(
            request.observation_id,
            request.intent_revision,
            request.source,
            SourceObservationStatus.AVAILABLE,
            "raw",
            True,
            True,
            direct_child_count=1,
            candidate_fingerprint="one-candidate",
        )

    def preview_motors(
        self, request: SourceObservationRequest
    ) -> SourceObservation:
        return SourceObservation(
            request.observation_id,
            request.intent_revision,
            request.source,
            SourceObservationStatus.AVAILABLE,
            "raw",
            True,
            True,
            direct_child_count=1,
            gi_motor_choices=("halpha",),
            candidate_fingerprint="one-candidate",
        )

    def cancel_observation(self, _observation_id: int) -> None:
        return

    def publish_motor_knowledge(
        self, observation: SourceObservation
    ) -> None:
        self.knowledge = observation

    def project_motor_knowledge(
        self, source, candidate_fingerprint=None
    ):
        knowledge = self.knowledge
        if knowledge is None or knowledge.source != source:
            return None
        if (
            candidate_fingerprint is not None
            and knowledge.candidate_fingerprint != candidate_fingerprint
        ):
            return None
        return knowledge


def _shell(page: ScatteringWorkspace) -> ScatteringWorkspaceShell:
    shell = page.findChild(ScatteringWorkspaceShell)
    assert shell is not None
    return shell


def _choices(page: ScatteringWorkspace) -> tuple[str, ...]:
    state = _shell(page).controls.projection
    assert state is not None
    return next(field.choices for field in state.fields if field.path == GI_MOTOR)


def _motor_editor(page: ScatteringWorkspace) -> QtWidgets.QComboBox:
    row = next(
        row
        for row in _shell(page).controls.findChildren(FormRow)
        if row.path == GI_MOTOR
    )
    return row.editor


def _visible_choices(page: ScatteringWorkspace) -> tuple[str, ...]:
    editor = _motor_editor(page)
    return tuple(editor.itemText(index) for index in range(editor.count()))


def _wait(app: QtWidgets.QApplication, predicate) -> None:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("page operation did not settle")


def test_motor_preview_survives_unrelated_valid_edit(tmp_path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    source = DirectorySourceSpec(tmp_path / "raw", suffixes=(".nxs",))
    run_store = RunIntentStore(
        RunIntent(
            source_spec=source,
            save_path=str(tmp_path / "processed"),
            gi=GIIntent(enabled=True),
        )
    )
    page = ScatteringWorkspace(
        intents=run_store,
        lifecycle=ScatteringCoordinator(),
        sources=MotorSource(),
    )
    try:
        _wait(
            app,
            lambda: not page._source_selection.observing
            and _choices(page) == ("Manual", "halpha"),
        )
        # The mounted editor must reconcile to the projected source vocabulary;
        # keeping construction-time choices would leave a discovered motor
        # selectable in state but absent from the actual dropdown.
        assert _visible_choices(page) == ("Manual", "halpha")
        _shell(page).controls.fieldValueChanged.emit(
            SAVE_PATH, str(tmp_path / "processed-two")
        )
        assert _choices(page) == ("Manual", "halpha")
        assert _visible_choices(page) == ("Manual", "halpha")
    finally:
        page.close_workspace()


def test_source_change_synchronously_drops_prior_motor_knowledge(
    tmp_path,
) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    first = DirectorySourceSpec(tmp_path / "first", suffixes=(".nxs",))
    second = DirectorySourceSpec(tmp_path / "second", suffixes=(".nxs",))
    page = ScatteringWorkspace(
        intents=RunIntentStore(RunIntent(
            source_spec=first,
            gi=GIIntent(enabled=True),
        )),
        lifecycle=ScatteringCoordinator(),
        sources=MotorSource(),
    )
    try:
        _wait(
            app,
            lambda: not page._source_selection.observing
            and _choices(page) == ("Manual", "halpha"),
        )
        page.select_source(second)
        assert _choices(page) == ("Manual",)
        assert _visible_choices(page) == ("Manual",)
        assert page._intents.snapshot().thaw().gi.incidence_motor == "Manual"
    finally:
        page.close_workspace()


def test_source_owner_never_projects_knowledge_for_another_source(
    tmp_path,
) -> None:
    first = DirectorySourceSpec(tmp_path / "first", suffixes=(".nxs",))
    second = DirectorySourceSpec(tmp_path / "second", suffixes=(".nxs",))
    adapter = FilesystemSourceAdapter()
    adapter.publish_motor_knowledge(
        SourceObservation(
            1,
            0,
            first,
            SourceObservationStatus.AVAILABLE,
            "first",
            True,
            True,
            gi_motor_choices=("halpha",),
            candidate_fingerprint="first-fingerprint",
        )
    )

    assert adapter.project_motor_knowledge(second) is None


@pytest.mark.parametrize("recursive", (False, True))
def test_finite_folder_offers_each_observed_motor_without_an_automatic_choice(
    tmp_path, recursive,
) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    raw = tmp_path / "raw"
    raw.mkdir()
    second = raw / "nested" if recursive else raw
    second.mkdir(exist_ok=True)
    for directory, name, motor in ((raw, "first", "th"), (second, "second", "halpha")):
        image = directory / f"{name}_0001.tif"
        TifImage(data=np.ones((8, 8), dtype=np.uint16)).write(str(image))
        image.with_suffix(".txt").write_text(
            f"# Counters\nI0 = 1\n# Motors\n{motor} = 0.2\n"
            "User: energy, time: Mon Jan 15 10:30:00 2024  # Temp\n"
        )
        assert motor in image_metadata_motor_names(image, "txt")

    source = DirectorySourceSpec(
        raw, recursive=recursive, suffixes=(".tif",), metadata_format="txt",
    )
    intents = RunIntentStore(RunIntent(
        source_spec=source, gi=GIIntent(enabled=True),
    ))
    page = ScatteringWorkspace(
        intents=intents, lifecycle=ScatteringCoordinator(),
        sources=FilesystemSourceAdapter(),
    )

    def preview_settled() -> bool:
        observation = page._source_selection.observation
        return (not page._source_selection.observing and observation is not None
                and observation.gi_motor_choices is not None)

    try:
        _wait(app, preview_settled)
        assert {"Manual", "th", "halpha"} <= set(_visible_choices(page))
        assert intents.snapshot().thaw().gi.incidence_motor == "Manual"

        _motor_editor(page).textActivated.emit("th")
        _wait(app, lambda: intents.snapshot().thaw().gi.incidence_motor == "th")
        page._request_observation(intents.snapshot())
        _wait(app, preview_settled)
        assert _motor_editor(page).currentText() == "th"
        assert {"Manual", "th", "halpha"} <= set(_visible_choices(page))
    finally:
        page.close_workspace()
