"""Shared file pickers, including SPEC filename visibility and content validation."""
from pathlib import Path

import pytest
from pyqtgraph.Qt import QtWidgets

from xdart.gui.widgets import file_dialogs
from xdart.gui.widgets.file_dialogs import ANY_FILTER, NEXUS_FILTER, browse_spec
from tests.xdart.pages.test_stitch_page import _dispose


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize("many", (True, False))
@pytest.mark.parametrize("action", ("valid", "invalid", "cancel"))
def test_spec_picker_filters_real_directory_and_preserves_picks(qapp, tmp_path, monkeypatch, many, action):
    from pyqtgraph.Qt import QtCore
    from xdart.utils.browse import last_browse_dir

    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    folder = tmp_path / "beamline"
    folder.mkdir()
    visible = {"direct_beam", "one.spec", "two.SPEC", "three.SpEc", "bad_spec", "folder.txt"}
    for name in visible - {"folder.txt", "bad_spec"}:
        (folder / name).write_text(f"#F {name}\n#E 1\n#S 1 ascan del 0 1 1 1\n")
    (folder / "bad_spec").write_text("not SPEC\n")
    (folder / "folder.txt").mkdir()
    for name in ("image.tif", "image.raw", "notes.txt", "geometry.json", "one.spec.txt", "image.h5"):
        (folder / name).write_text("#F misleading content\n")
    errors, warnings = [], []
    ticks = [0]
    timer = QtCore.QTimer()

    def drive():
        ticks[0] += 1
        dialog = QtWidgets.QApplication.activeModalWidget()
        if isinstance(dialog, QtWidgets.QMessageBox):
            warnings.append(dialog.text())
            dialog.accept()
            return
        if not isinstance(dialog, QtWidgets.QFileDialog):
            return
        view = dialog.findChild(QtWidgets.QListView, "listView")
        names = ({view.model().index(row, 0, view.rootIndex()).data()
                  for row in range(view.model().rowCount(view.rootIndex()))} if view else set())
        if not names and ticks[0] < 200:
            return  # QFileSystemModel populates asynchronously.
        try:
            assert names == visible
            assert Path(dialog.directory().absolutePath()) == folder  # Qt spells C:/ on Windows
            assert dialog.fileMode() == (QtWidgets.QFileDialog.ExistingFiles if many
                                         else QtWidgets.QFileDialog.ExistingFile)
            if action == "cancel":
                dialog.reject()
            else:
                names_to_pick = (["direct_beam", "two.SPEC"] if many else ["three.SpEc"]) if action == "valid" else ["bad_spec"]
                dialog.findChild(QtWidgets.QLineEdit, "fileNameEdit").setText(
                    " ".join(f'"{name}"' for name in names_to_pick))
                dialog.accept()
        except BaseException as exc:
            errors.append(exc)
            dialog.reject()

    timer.timeout.connect(drive)
    timer.start(20)
    try:
        picked = browse_spec(None, "Choose SPEC files", many=many, current=str(folder), fallback="/unused")
    finally:
        timer.stop()
    if errors:
        raise errors[0]
    if action == "valid":
        expected = [folder / name for name in (["direct_beam", "two.SPEC"] if many else ["three.SpEc"])]
        assert [Path(path) for path in picked] == expected
        assert Path(last_browse_dir()) == folder and not warnings
    elif action == "invalid":
        assert picked == [] and warnings == ["Not a SPEC file, so not added: bad_spec"]
        assert Path(last_browse_dir()) == folder  # retain the existing picked-path rule
    else:
        assert picked == [] and last_browse_dir() == "" and not warnings


def _drive_spec_picker(step, *, limit_s=90.0):
    """Call ``step(dialog)`` every 20 ms while the SPEC picker is open; ``step`` closes it. Returns the longest gap
    between ticks (how long the event loop stalled) and keeps the first error for the caller to raise."""
    import time

    from pyqtgraph.Qt import QtCore

    state = {"start": time.perf_counter(), "last": None, "stall": 0.0, "errors": []}

    def tick():
        now = time.perf_counter()
        if state["last"] is not None:
            state["stall"] = max(state["stall"], now - state["last"])
        state["last"] = now
        dialog = QtWidgets.QApplication.activeModalWidget()
        if not isinstance(dialog, QtWidgets.QFileDialog):
            return
        try:
            if now - state["start"] > limit_s:
                raise AssertionError(f"the SPEC picker did not finish within {limit_s} s")
            step(dialog)
        except BaseException as exc:
            state["errors"].append(exc)
            dialog.reject()

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(20)
    return timer, state


def _shown_names(dialog):
    view = dialog.findChild(QtWidgets.QListView, "listView")
    model, root = view.model(), view.rootIndex()
    return {model.index(row, 0, root).data() for row in range(model.rowCount(root))}


def test_spec_picker_types_files_by_name_without_reading_them(qapp, tmp_path, monkeypatch):
    """SPEC-PICKER-FREEZE-1228: Qt's default file type reads the start of every file whose extension it does not
    know (the .pdi beside each beamline image), on the GUI thread. The picker types files by name alone."""
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    folder = tmp_path / "images"
    folder.mkdir()
    (folder / "a.pdi").write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    (folder / "b.pdi").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(32))
    (folder / "scan").write_text("#F scan\n#E 1\n#S 1 ascan del 0 1 1 1\n")
    types = {}

    def step(dialog):
        model = dialog.findChild(QtWidgets.QFileSystemModel)
        root = model.index(dialog.directory().absolutePath())
        rows = {model.index(row, 0, root).data(): model.index(row, 2, root).data() for row in range(model.rowCount(root))}
        if len(rows) == 3 and all(rows.values()):
            types.update(rows)
            dialog.reject()

    timer, state = _drive_spec_picker(step)
    try:
        assert browse_spec(None, "Choose SPEC files", current=str(folder)) == []
    finally:
        timer.stop()
    if state["errors"]:
        raise state["errors"][0]
    assert types["a.pdi"] == types["b.pdi"]  # one name pattern, one type: neither file's content was read


def test_spec_picker_goes_up_from_a_big_image_folder(qapp, tmp_path, monkeypatch):
    """SPEC-PICKER-FREEZE-1228: the picker opens in a folder of thousands of .raw/.pdi pairs (the shared rule starts
    in the last pick), and going up at once, while it still lists, shows and picks the parent's SPEC file."""
    import time

    from pyqtgraph.Qt import QtCore

    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    beamline = tmp_path / "beamline"
    images = beamline / "images"
    images.mkdir(parents=True)
    pairs = 5000
    for index in range(pairs):
        (images / f"scan1_{index:05d}.raw").write_bytes(bytes(64))
        (images / f"scan1_{index:05d}.pdi").write_text("All Counters;\n")
    (beamline / "scan1").write_text("#F scan1\n#E 1\n#S 1 ascan del 0 1 1 1\n")
    went_up = {}

    def step(dialog):
        if not went_up:
            went_up["at"] = time.perf_counter()
            dialog.findChild(QtWidgets.QToolButton, "toParentButton").click()
        elif _shown_names(dialog) >= {"images", "scan1"}:
            went_up.setdefault("listed", time.perf_counter())
            dialog.findChild(QtWidgets.QLineEdit, "fileNameEdit").setText("scan1")
            dialog.accept()

    timer, state = _drive_spec_picker(step)
    try:
        picked = browse_spec(None, "Choose SPEC files", many=True, current=str(images))
    finally:
        timer.stop()
    if state["errors"]:
        raise state["errors"][0]
    QtCore.QMimeDatabase().mimeTypeForFile(QtCore.QFileInfo(str(images / "scan1_00000.pdi")))  # loads the database
    started = time.perf_counter()  # what Qt's default type costs here: it reads every .pdi
    sniffed = [QtCore.QMimeDatabase().mimeTypeForFile(QtCore.QFileInfo(str(path))) for path in images.glob("*.pdi")]
    print(f"SPEC picker, {2 * pairs} files: parent listed {went_up['listed'] - went_up['at']:.2f} s after going up; "
          f"longest stall {state['stall']:.2f} s; Qt's default type for {len(sniffed)} .pdi files "
          f"{time.perf_counter() - started:.2f} s")
    assert [Path(path) for path in picked] == [beamline / "scan1"]  # Qt spells C:/ on Windows


@pytest.mark.parametrize("held", ("file", "empty", "folder", "missing", "relative", "home"))
def test_spec_picker_opens_beside_the_spec_file_its_field_holds(qapp, tmp_path, monkeypatch, held):
    """SPEC-PICKER-FREEZE-1228 (maintainer, 2026-12-03, "Change it in 1.2.28"): when the SPEC field holds a file,
    the SPEC picker opens in that file's folder, not in the last folder picked (often a big images folder).
    Otherwise, a bare relative name included, the shared rule stands: the last pick first."""
    import os

    from xdart.utils.browse import remember_browse_path

    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    beamline = tmp_path / "beamline"
    images = beamline / "images"
    images.mkdir(parents=True)
    (beamline / "scan1").write_text("#F scan1\n#E 1\n#S 1 ascan del 0 1 1 1\n")
    remember_browse_path(str(images))  # the images folder was the last pick
    monkeypatch.chdir(beamline)  # "relative" names a file that exists from here
    if held == "home":
        monkeypatch.setenv("USERPROFILE" if os.name == "nt" else "HOME", str(tmp_path))
    current = {"file": beamline / "scan1", "empty": "", "folder": beamline, "missing": beamline / "gone",
               "relative": "scan1", "home": "~/beamline/scan1"}[held]
    opened = []

    def step(dialog):
        opened.append(Path(dialog.directory().absolutePath()))  # Qt spells C:/ on Windows
        dialog.reject()

    timer, state = _drive_spec_picker(step)
    try:
        assert browse_spec(None, "Choose SPEC files", current=str(current), fallback=str(beamline)) == []
    finally:
        timer.stop()
    if state["errors"]:
        raise state["errors"][0]
    assert opened == [beamline if held in {"file", "home"} else images]


@pytest.mark.parametrize("field", ("spec_path", "ub_spec_path"))
@pytest.mark.parametrize("held", ("source/scan", "./scan"), ids=("subfolder", "explicit-dot"))
def test_rsm_spec_picker_resolves_the_field_relative_to_the_project(qapp, tmp_path, monkeypatch, field, held):
    from tests.xdart.pages.test_rsm_page import _close
    from xdart.gui.pages.services import empty_host_services
    from xdart.gui.tabs.rsm.page import RSMPage
    from xdart.utils.browse import remember_browse_path

    class Status:
        def show(self, text, timeout_ms=0):
            pass

    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    project = tmp_path / "project"
    cwd = tmp_path / "working"
    for root in (project, cwd):
        scan = root / held
        scan.parent.mkdir(parents=True)
        scan.write_text("#F scan\n#E 1\n#S 1 ascan del 0 1 1 1\n")
    images = tmp_path / "images"
    images.mkdir()
    explicit_dot = held == "./scan"
    monkeypatch.chdir(project if explicit_dot else cwd)
    page = RSMPage(empty_host_services(Status()))
    opened = []

    def step(dialog):
        opened.append(Path(dialog.directory().absolutePath()))
        dialog.reject()

    try:
        page.set_field("project_root", "." if explicit_dot else str(project))
        page.set_field("source_kind", "Spec")
        if field == "spec_path":
            page.set_sources((held, str(cwd / held)))
        else:
            page.set_field("ub_from", "A SPEC scan's")
            page.set_field(field, held)
        remember_browse_path(images)
        timer, state = _drive_spec_picker(step)
        try:
            page._rows[field].browse_button.click()
        finally:
            timer.stop()
        if state["errors"]:
            raise state["errors"][0]
        assert opened == [(project / held).parent]
    finally:
        _close(page, qapp)


def test_stitch_spec_sources_use_the_spec_picker_and_keep_every_pick(qapp, tmp_path, monkeypatch):
    from xdart.gui.pages.services import empty_host_services
    from xdart.gui.tabs.stitch.page import StitchPage

    class Status:
        def show(self, text, timeout_ms=0):
            pass
    calls = []
    picks = [str(tmp_path / "one"), str(tmp_path / "two")]
    monkeypatch.setattr(file_dialogs, "browse_spec", lambda *a, **k: calls.append(("spec", k)) or picks)
    monkeypatch.setattr(file_dialogs, "browse", lambda *a, **k: calls.append(("any", k)) or picks)
    page = StitchPage(empty_host_services(Status()))
    try:
        page.set_field("source_kind", "Spec")
        page._browse("spec_path")
        assert calls[-1][0] == "spec" and page._source_paths == tuple(picks)  # both files kept
        page.set_field("source_kind", "NeXus")
        page._browse("spec_path")
        kind, options = calls[-1]
        assert kind == "any" and options["file_filter"] == NEXUS_FILTER
    finally:
        _dispose(page, qapp)


def test_calibration_source_fields_pick_spec_or_nexus_by_their_source_type(qapp, tmp_path, monkeypatch):
    from xdart.gui.tabs.calibration.dialog import CalibrationContext, CalibrationDialog
    calls = []
    monkeypatch.setattr(file_dialogs, "browse_spec", lambda *a, **k: calls.append("spec") or [])
    monkeypatch.setattr(file_dialogs, "browse", lambda *a, **k: calls.append(k.get("file_filter")) or [])
    dialog = CalibrationDialog(CalibrationContext('Stitch', tmp_path))
    try:
        def click(key):
            dialog._rows[key][1].findChild(QtWidgets.QAbstractButton).click()
            return calls[-1]
        for key, combo, spec_kind, nexus_kind in (("source", dialog.source_kind, "spec", "nexus_stack"),
                                                  ("beam_source", dialog.beam_source_kind, "spec_series", "nexus")):
            combo.setCurrentIndex(combo.findData(spec_kind))
            assert click(key) == "spec"
            combo.setCurrentIndex(combo.findData(nexus_kind))
            assert click(key) == NEXUS_FILTER
    finally:
        dialog.close()
        dialog.deleteLater()


def test_the_save_mode_offers_its_name_in_the_last_folder_and_remembers_only_a_pick(qapp, tmp_path, monkeypatch):
    """`file_dialogs.browse(save=True)`: the shared rule's start folder with the default file name (an absolute
    default, a managed location, is offered as it is); a pick is remembered as the last folder, a cancel
    remembers nothing (Codex's Stitch/Int reuse audit R5)."""
    from xdart.utils.browse import last_browse_dir, remember_browse_path
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))  # this test's own last folder
    last, other = tmp_path / "last", tmp_path / "other"
    last.mkdir()
    other.mkdir()
    remember_browse_path(last)
    offered, answer = [], [""]

    def save(parent, title, start, file_filter):
        offered.append((title, start, file_filter))
        return answer[0], file_filter
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(save))
    assert file_dialogs.browse(None, "Save it", save=True, default_name="a.json") == []  # cancelled
    assert offered[-1] == ("Save it", str(last / "a.json"), ANY_FILTER) and last_browse_dir() == str(last)
    managed = str(other / "managed.json")
    answer[0] = managed
    assert file_dialogs.browse(None, "Save it", save=True, default_name=managed) == [managed]
    assert offered[-1][1] == managed and last_browse_dir() == str(other)


def test_every_stitch_and_rsm_chooser_goes_through_the_shared_rule(qapp, tmp_path, monkeypatch):
    """Codex's Stitch/Int reuse audit R5: the mask's frame chooser, the calibration save, Stitch's settings and
    RSM's Output called Qt's dialog directly, so a pick never became the shared last folder and the mask chooser
    had no file types. Through ``file_dialogs`` each remembers its pick, and a cancel changes nothing. RSM's Save
    Path is a folder chooser since NEXT-1210-RESPONSIVENESS C-6."""
    from xdart.gui.pages.services import empty_host_services
    from xdart.gui.tabs.rsm.page import RSMPage
    from xdart.gui.tabs.calibration.dialog import CalibrationContext, CalibrationDialog
    from xdart.gui.tabs.calibration.mask import MaskDialog
    from xdart.gui.tabs.stitch.page import StitchPage
    from xdart.utils.browse import last_browse_dir

    class Status:
        def show(self, text, timeout_ms=0):
            pass
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))  # no last folder yet
    asked, answer = [], [""]

    def dialog(kind):
        def static(parent, title, start, file_filter=""):
            asked.append((kind, title, start, file_filter))
            return answer[0], file_filter
        return staticmethod(static)
    for kind in ("getSaveFileName", "getOpenFileName"):
        monkeypatch.setattr(QtWidgets.QFileDialog, kind, dialog(kind))

    def folder(parent, title, start, *options):
        asked.append(("getExistingDirectory", title, start, ""))
        return answer[0]
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(folder))
    picked = tmp_path / "picked"
    picked.mkdir()
    (tmp_path / "calibration").mkdir()
    mask = MaskDialog(tmp_path)
    calibration = CalibrationDialog(CalibrationContext('Stitch', tmp_path))
    page = StitchPage(empty_host_services(Status()))
    rsm = RSMPage(empty_host_services(Status()))
    try:
        mask._choose()  # cancelled: no source, no folder remembered
        assert asked[-1][0] == "getOpenFileName" and asked[-1][3] == file_dialogs.DETECTOR_SOURCE_FILTER
        assert mask._source is None and last_browse_dir() == ""
        assert calibration._save_path() is None and asked[-1][2] == str(calibration._default_name(False))
        assert page._choose_settings_path("save", str(tmp_path)) is None
        assert asked[-1][1:] == ("Save Stitch settings", str(tmp_path), file_dialogs.SETTINGS_FILTER)
        old = tmp_path / "old"
        old.mkdir()
        rsm.set_field("output_path", str(old))
        rsm._browse("output_path")
        assert rsm._value("output_path") == str(old)  # a cancel changes nothing
        assert asked[-1][:3] == ("getExistingDirectory", "Choose processed-data folder", str(old))  # no last yet
        answer[0] = str(picked)
        rsm._browse("output_path")
        assert rsm._value("output_path") == answer[0] and last_browse_dir() == str(picked)
        answer[0] = str(picked / "settings.json")
        assert page._choose_settings_path("load", "") == answer[0] and asked[-1][0] == "getOpenFileName"
        saved = tmp_path / "calibration" / "geometry.json"
        answer[0] = str(saved)
        assert calibration._save_path() == saved.resolve() and last_browse_dir() == str(saved.parent)
    finally:
        for widget in (mask, calibration):
            widget.close()
            widget.deleteLater()
        _dispose(page, qapp)
        rsm.close_page()
        rsm.deleteLater()


def test_ask_opens_the_dialog_as_given_and_remembers_nothing(qapp, tmp_path, monkeypatch):
    """`file_dialogs.ask` is the one place a dialog opens (Codex's Stitch/Int reuse audit R5): the start folder
    and filter exactly as given, [] when cancelled, and no last folder remembered. `browse` keeps the shared
    rule around it."""
    from xdart.utils.browse import last_browse_dir, remember_browse_path
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    last = tmp_path / "last"
    last.mkdir()
    remember_browse_path(last)
    asked, answer = [], [str(tmp_path / "picked.tif")]

    def open_file(parent, title, start, file_filter):
        asked.append(("open", title, start, file_filter))
        return answer[0], file_filter

    def folder(parent, title, start):
        asked.append(("folder", title, start))
        return answer[0]
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", staticmethod(open_file))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(folder))
    assert file_dialogs.ask(None, "Pick", start="/given", file_filter=NEXUS_FILTER) == answer
    assert asked[-1] == ("open", "Pick", "/given", NEXUS_FILTER) and last_browse_dir() == str(last)
    assert file_dialogs.ask(None, "Folder", start="/given", folder=True) == answer
    assert asked[-1] == ("folder", "Folder", "/given")
    answer[0] = ""
    assert file_dialogs.ask(None, "Pick", start="/given") == [] and last_browse_dir() == str(last)


def test_ints_own_choosers_open_through_the_shared_dialog_owner(qapp, monkeypatch):
    """Int's workspace choosers (Controls paths, standalone Calibrate / Make Mask sources, the Live source) open
    their dialogs through `file_dialogs.ask`, with their own titles, the page's start folder and their own
    filters as before. The page keeps the Browse rule itself, so they remember nothing."""
    from xdart.gui.pages import scattering_workspace as workspace
    from xdart.gui.tabs.scattering.controls_projection import (
        BACKGROUND_DIRECTORY, BACKGROUND_FILE, MASK_FILE, PONI_FILE, PROJECT_ROOT, SAVE_PATH, SOURCE_DIRECTORY,
    )
    from xrd_tools.sources.selection import DirectorySourceSpec
    asked = []

    def ask(parent, title, **options):
        asked.append((title, options))
        return ["/picked/frame.tif"]
    monkeypatch.setattr(file_dialogs, "ask", ask)
    paths = workspace._control_path_chooser(None)
    for path in (PROJECT_ROOT, SOURCE_DIRECTORY, BACKGROUND_DIRECTORY):
        assert paths(path, "", "/start") == "/picked/frame.tif"
        assert asked[-1] == ("Choose folder", {"start": "/start", "folder": True})
    assert paths(SAVE_PATH, "", "/start") == "/picked/frame.tif"
    assert asked[-1] == ("Choose processed-data folder", {"start": "/start", "folder": True})
    for path, title, file_filter in ((BACKGROUND_FILE, "Choose Background detector image",
                                      file_dialogs.BACKGROUND_IMAGE_FILTER),
                                     (PONI_FILE, "Choose PONI calibration", file_dialogs.PONI_FILTER),
                                     (MASK_FILE, "Choose detector mask", file_dialogs.MASK_FILTER)):
        assert paths(path, "", "/start") == "/picked/frame.tif"
        assert asked[-1] == (title, {"start": "/start", "file_filter": file_filter})
    sources = workspace._authoring_source_chooser(None)
    assert sources("poni", "/start") == "/picked/frame.tif"
    assert asked[-1][0] == "Choose calibration source image" and asked[-1][1]["start"] == "/start"
    assert sources("mask", "/start") == "/picked/frame.tif"  # a TIFF: no HDF frame dialog
    assert asked[-1] == ("Choose TIFF or HDF5/NeXus source for mask", {
        "start": "/start", "file_filter": "Mask sources (*.tif *.tiff *.h5 *.hdf5 *.nxs *.nexus)"})
    live = workspace._source_selection_chooser(None)
    chosen = live(None, "Image Directory", "/start")
    assert type(chosen) is DirectorySourceSpec and str(chosen.root) == "/picked/frame.tif"
    assert asked[-1] == ("Choose image directory", {"start": "/start", "folder": True})
    live(None, "Single Image", "/start")
    assert asked[-1][0] == "Choose one detector image" and asked[-1][1]["start"] == "/start"
    assert len(asked) == 11  # all seven of the module's dialog call sites, each through the owner
