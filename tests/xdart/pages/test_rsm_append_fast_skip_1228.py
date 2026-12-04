"""RSM-APPEND-FAST-SKIP-1228 (the maintainer, 2026-12-02: "I chose a spec file in RSM and selected All for the scan
numbers. There were a hundred or so scans in there and a number of them had been processed. This was in append mode.
It took a good while before it started processing the unprocessed scans. This was on the beamline Windows machine
with a network drive"; his pick "A and B in 1.2.28").

A: one preflight lists each image folder once and reads each frame's header once; the scan search and its UB lookups
read the SPEC file once. B: in a finite Append Run of several RSMs, an RSM already gridded is decided from the Run's
one listing and its own record, with no source opened (his rule, 2026-10-23: "the idea of append is to quickly skip
over already processed scans/frames").
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import pytest

from tests.xdart.pages.test_rsm_page import (  # noqa: F401
    _canonical_partner, _close, _page, _spec_file, _wait, _with_source, qapp)

_FRAMES = 6


def _source(root, scans, frames=_FRAMES):
    """One SPEC file of ``scans`` with ``frames`` points each and their images (the RSM page rows' member: eta
    scanned, the other circles fixed), and the canonical calibration."""
    import tifffile
    _canonical_partner(root)
    images = root / "source" / "images"
    images.mkdir(parents=True)
    texts = []
    for scan in scans:
        rows = "".join(f"{scan - 1 + index / frames:.4f} {index + 1} {10 + index} 101\n" for index in range(frames))
        texts.append(f"#S {scan} ascan eta {scan - 1} {scan} {frames - 1} 1\n#D Mon Jan 15 10:30:00 2024\n"
                     f"#P0 13000.007 {9 + scan} 20 30 40 50\n#G3 1 0 0 0 1 0 0 0 1\n#N 4\n"
                     f"#L eta  Seconds  Seconds  foil status\n{rows}")
        for label in range(frames):
            tifffile.imwrite(images / f"RSM_synth_scan{scan}_{label:04d}.tif",
                             np.full((195, 487), 9 + scan + label, dtype=np.uint16))
    _spec_file(root / "source" / "RSM_synth", texts)
    return images


class _Reads:
    """Image-folder listings (a ``glob`` or ``os.scandir`` of the folder) and detector header reads, per image
    file."""

    def __init__(self, monkeypatch, folder):
        import xrd_tools.io.image as image
        self.folder = os.path.normcase(os.path.realpath(folder))
        self.listings, self.headers = 0, {}
        real_glob, real_scandir, real_layout = Path.glob, os.scandir, image.read_detector_image_layout

        def ours(path):
            return os.path.normcase(os.path.realpath(os.fspath(path))) == self.folder

        def glob(path, *args, **kwargs):
            if ours(path):
                self.listings += 1
            return real_glob(path, *args, **kwargs)

        def scandir(path=".", *args, **kwargs):
            if ours(path):
                self.listings += 1
            return real_scandir(path, *args, **kwargs)

        def layout(path, *args, **kwargs):
            name = Path(path).name
            self.headers[name] = self.headers.get(name, 0) + 1
            return real_layout(path, *args, **kwargs)
        monkeypatch.setattr(Path, "glob", glob)
        monkeypatch.setattr(os, "scandir", scandir)
        monkeypatch.setattr(image, "read_detector_image_layout", layout)

    def reset(self):
        self.listings, self.headers = 0, {}


def test_a_preflight_lists_the_image_folder_once_and_reads_each_header_once(qapp, tmp_path, monkeypatch):
    """A: before 1.2.28 each of a preflight's four metadata-table snapshots and its requalify listed the folder and
    read every header (five of each per scan); one preflight now shares one listing."""
    from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
    images = _source(tmp_path, (1,))
    page = _page(qapp)
    try:
        _with_source(page, tmp_path, scans="1")
        form = page._with_calibration_expectations(page.build_form())
        reads = _Reads(monkeypatch, images)
        prepare_rsm_tool_v2(form)
        assert reads.listings == 1
        assert sorted(reads.headers) == [f"RSM_synth_scan1_{label:04d}.tif" for label in range(_FRAMES)]
        assert set(reads.headers.values()) == {1}
    finally:
        _close(page, qapp)


def test_a_the_scan_search_and_its_ub_lookups_read_the_spec_file_once(qapp, tmp_path, monkeypatch):
    """A: the search and every scan's UB lookup share one SPEC capture (before 1.2.28, each scan's ``#G3`` lookup
    parsed the whole SPEC file again: a hundred parses of a hundred-scan file on a share)."""
    import xrd_tools.io.spec as spec
    from xdart.gui.tabs.rsm import page as rsm_page
    _source(tmp_path, (1, 2, 3, 4))
    page = _page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2,3,4")
        selection, options, queue = page._resolution_request()
        parsed = []  # a scope parses its own copy of the file (``xdart-spec-*``); outside a scope, the file itself
        real = spec.SpecFile

        def counted(path, *args, **kwargs):
            parsed.append(Path(str(path)).name)
            return real(path, *args, **kwargs)
        monkeypatch.setattr(spec, "SpecFile", counted)
        groups, _skipped, ubs, _places, _refused = rsm_page._resolve_rsm_groups(
            (selection, options, queue), threading.Event(), lambda *args: None)
        assert len(groups) == 4 and len(ubs) == 4 and all(ub is not None for ub in ubs)
        assert len(parsed) == 1, parsed
    finally:
        _close(page, qapp)


# ── B: an RSM already gridded, decided from the Run's listing and its record ──

def _spec_text(scan, rows):
    lines = "".join(f"{scan - 1 + index / _FRAMES:.4f} {index + 1} {10 + index} 101\n" for index in range(rows))
    return (f"#S {scan} ascan eta {scan - 1} {scan} {_FRAMES - 1} 1\n#D Mon Jan 15 10:30:00 2024\n"
            f"#P0 13000.007 {9 + scan} 20 30 40 50\n#G3 1 0 0 0 1 0 0 0 1\n#N 4\n"
            f"#L eta  Seconds  Seconds  foil status\n{lines}")


def _write_scans(root, counts, ext=".raw"):
    """The SPEC file and images for ``counts``: scan -> (SPEC rows, images); images already written are kept, so a
    scan that grows keeps its earlier files (their sizes and times). ``.raw`` (one frame a file, the beamline's: only
    such images are found from their names) unless ``ext`` says ``.tif``."""
    import tifffile
    images = root / "source" / "images"
    if not images.exists():
        _canonical_partner(root)
        images.mkdir(parents=True)
    for scan, (_rows, count) in counts.items():
        for label in range(count):
            path = images / f"RSM_synth_scan{scan}_{label:04d}{ext}"
            if path.exists():
                continue
            frame = np.full((195, 487), 9 + scan + label, dtype=np.uint16)
            if ext == ".raw":
                frame.tofile(path)
            else:
                tifffile.imwrite(path, frame)
    _spec_file(root / "source" / "RSM_synth", [_spec_text(scan, rows) for scan, (rows, _count) in counts.items()])
    return images


def _counted_page(qapp):
    """The page with a preflight that records each output it prepares (the owner's runner)."""
    from xdart.gui.tools import rsm_owner
    from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
    prepared = []

    def runner(form, **kwargs):
        prepared.append(Path(form.output_path).name)
        return prepare_rsm_tool_v2(form, **kwargs)
    return _page(qapp, owner=rsm_owner.RSMToolOwner.v2(preflight_runner=runner)), prepared


def _run(page, qapp, seconds=300):
    from tests.xdart.pages.test_rsm_page import _wait
    label = page.run_bar.readinessLabel
    page.begin_run()
    _wait(page, qapp, lambda: not page.active() and (label.full_text().startswith(("Saved", "Up to date"))),
          seconds=seconds)
    return label.full_text()


def _all_scans(page):
    page.set_field("scan_mode", "All Scans")
    page.resolve_source()


def _outputs(*scans):
    """The output names the preflight is given, as the form spells them: normcased (lower case on Windows)."""
    return [os.path.normcase(f"source-RSM_synth-{scan}_rsm.nexus") for scan in scans]


def _searched(root, form, selection, entries):
    """The check's listing and each member's image names as the Run's search finds them (page
    ``_resolve_rsm_groups_once``): keyed by the member's image folder, and found in the SPEC file's own spelling. The
    form's spelling is normcased, lower case on Windows, where SPEC discovery (case-sensitive) would find no image."""
    from types import SimpleNamespace

    from xrd_tools.analysis.rsm_append import rsm_append_found_names
    from xrd_tools.io.image import shared_image_listings
    folders = {os.fspath(Path(form.members[0].image_dir)): entries}
    spelled = SimpleNamespace(members=tuple(SimpleNamespace(path=root / "source" / "RSM_synth") for _ in form.members))
    with shared_image_listings(folder_entries=folders):
        return folders, rsm_append_found_names(form.members, selection, planned=spelled)


def _slot(root, scan):
    return root / "xdart_processed_data" / f"source-RSM_synth-{scan}_rsm.nexus"


def _revision(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def test_b_append_decides_gridded_rsms_from_the_listing_and_their_records(qapp, tmp_path, monkeypatch, caplog):
    """His scenario in small: a SPEC file whose first scans are gridded, then All in Append. The first gridded RSM
    takes the full check (it sets the reference settings); every later one is decided from the Run's listing and its
    record: no preflight and no header read. The new scans are found, prepared and gridded as before."""
    import logging
    images = _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 7)})
    page, prepared = _counted_page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2,3,4")
        assert _run(page, qapp).startswith("Saved 4 of 4 RSMs")
        kept = {scan: _revision(_slot(tmp_path, scan)) for scan in range(1, 5)}
        _all_scans(page)
        prepared.clear()
        reads = _Reads(monkeypatch, images)
        caplog.set_level(logging.INFO, logger="xdart.gui.tabs.rsm.page")
        assert _run(page, qapp) == "Saved 2 of 6 RSMs · 4 already gridded with these settings, skipped"
        assert prepared == _outputs(1, 5, 6)
        assert not [name for name in reads.headers if name.startswith(("RSM_synth_scan2_", "RSM_synth_scan3_",
                                                                       "RSM_synth_scan4_"))]
        # the first gridded RSM, with no reference yet, is found again in full and prepared: its headers twice
        assert {count for name, count in reads.headers.items() if name.startswith("RSM_synth_scan1_")} == {2}
        assert {scan: _revision(_slot(tmp_path, scan)) for scan in range(1, 5)} == kept
        assert any(record.getMessage() == "[RSM-APPEND] 3 checked from the listing, 1 checked in full "
                   "(no reference yet 1) · 4 of 6 RSMs had an output, 4 found from their image names"
                   for record in caplog.records)
        # every scan gridded: the Run lists the image folder once, and only the first RSM's preflight lists it again
        prepared.clear()
        reads.reset()
        caplog.clear()
        assert _run(page, qapp) == "Saved 0 of 6 RSMs · 6 already gridded with these settings, skipped"
        assert prepared == _outputs(1)
        assert reads.listings == 3  # the Run's search, then the first RSM's own search and preflight
        assert sorted(reads.headers) == [f"RSM_synth_scan1_{label:04d}.raw" for label in range(_FRAMES)]
        assert any(record.getMessage() == "[RSM-APPEND] 5 checked from the listing, 1 checked in full "
                   "(no reference yet 1) · 6 of 6 RSMs had an output, 6 found from their image names"
                   for record in caplog.records)
        assert page._capture_run_workflow().mode == "rsm"  # verified fast groups remain exportable
    finally:
        _close(page, qapp)


def test_b_a_changed_setting_grids_every_rsm_again(qapp, tmp_path):
    _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 4)})
    page, prepared = _counted_page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2,3")
        assert _run(page, qapp).startswith("Saved 3 of 3 RSMs")
        page.set_field("grid_h", 32)
        prepared.clear()
        assert _run(page, qapp).startswith("Saved 3 of 3 RSMs")
        assert len(prepared) == 3
    finally:
        _close(page, qapp)


def test_b_a_scan_gridded_while_it_ran_is_gridded_again_once_it_grew(qapp, tmp_path):
    """The last scan was gridded while it was still running (four of its six points). Once it has grown it is
    gridded again; the others are skipped. (A scan with more images than SPEC points is refused by its preflight,
    so no record holds an image no frame used.)"""
    counts = {scan: (_FRAMES, _FRAMES) for scan in range(1, 4)}
    _write_scans(tmp_path, {**counts, 4: (4, 4)})
    page, prepared = _counted_page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2,3,4")
        assert _run(page, qapp).startswith("Saved 4 of 4 RSMs")
        _write_scans(tmp_path, {**counts, 4: (_FRAMES, _FRAMES)})
        before = _revision(_slot(tmp_path, 4))
        page.resolve_source()
        prepared.clear()
        assert _run(page, qapp) == "Saved 1 of 4 RSMs · 3 already gridded with these settings, skipped"
        assert prepared == _outputs(1, 4)
        assert _revision(_slot(tmp_path, 4)) != before
    finally:
        _close(page, qapp)


def test_b_replace_grids_every_rsm(qapp, tmp_path):
    _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 4)})
    page, prepared = _counted_page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2,3")
        assert _run(page, qapp).startswith("Saved 3 of 3 RSMs")
        page.run_bar.writeModeButton.click()
        assert page.run_bar.write_mode() == "Overwrite"
        prepared.clear()
        assert _run(page, qapp).startswith("Saved 3 of 3 RSMs")
        assert len(prepared) == 3
    finally:
        _close(page, qapp)


def test_b_a_scan_whose_images_are_not_its_points_is_found_in_full(qapp, tmp_path, monkeypatch):
    """Only a scan whose image count is its SPEC point count (times its stored images per point) is built from its
    names: one still recording, or one whose grouping would be asked about, is found as before."""
    from xrd_tools.analysis.rsm_values import rsm_member_groups
    from xrd_tools.io.image import shared_image_listings
    from xrd_tools.sources.point_images import PointImagesRequired
    images = _write_scans(tmp_path, {1: (_FRAMES, _FRAMES), 2: (_FRAMES + 1, _FRAMES), 3: (_FRAMES, _FRAMES),
                                     4: (_FRAMES // 2, _FRAMES)})
    page = _page(qapp)
    try:
        def search(scans):
            _with_source(page, tmp_path, scans=scans)
            selection, options, _queue = page._resolution_request(outputs=False)
            reads.reset()  # the page's own reads as the Source was set are not the search's
            with shared_image_listings(folder_entries=True):
                return rsm_member_groups(selection, **options, collect_refusals=True, listed=lambda group: True)

        reads = _Reads(monkeypatch, images)
        groups, skipped, _places, refused, flags, _planned = search("1,2,3")
        assert [(group[0].scan, flag) for group, flag in zip(groups, flags)] == [("1.1", True), ("3.1", True)]
        # scan 2, 7 points and 6 images, was searched in full and refused as before (its images were read)
        assert [place for place, _group, _reason in refused] == [1] and not skipped
        assert any(name.startswith("RSM_synth_scan2_") for name in reads.headers)
        assert not any(name.startswith(("RSM_synth_scan1_", "RSM_synth_scan3_")) for name in reads.headers)
        with pytest.raises(PointImagesRequired) as asked:  # 6 images for 3 points: asked about, as before
            search("1,3,4")
        assert [detection.source_spec.options["scan"].split(".")[0] for detection in asked.value.pending] == ["4"]
    finally:
        monkeypatch.undo()
        _close(page, qapp)


def test_b_a_grouped_scan_with_its_stored_choice_is_decided_from_the_listing(qapp, tmp_path, caplog):
    """Several images per point: a scan gridded with its confirmed grouping (two images a point, averaged) is decided
    from the listing at the next Append, as a scan of one image a point is; the grouping question is not asked again
    and its output stays as it was."""
    import logging

    from pyqtgraph.Qt import QtCore, QtWidgets
    from xdart.gui.tabs.scattering.point_images_editor import PointImagesDialog
    _write_scans(tmp_path, {1: (_FRAMES, _FRAMES), 2: (_FRAMES, _FRAMES), 3: (_FRAMES, 2 * _FRAMES),
                            4: (_FRAMES, 2 * _FRAMES)})
    page, prepared = _counted_page(qapp)
    asked = []
    timer = QtCore.QTimer()

    def answer():
        dialog = qapp.activeModalWidget()
        if isinstance(dialog, PointImagesDialog) and dialog not in asked:
            asked.append(dialog)
            dialog.apply_remaining.editor.setChecked(True)
            dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    timer.timeout.connect(answer)
    timer.start(5)
    try:
        _with_source(page, tmp_path, scans="1,2")
        page.set_field("scan", "1,2,3")  # found by the Run's own search, which asks about scan 3's grouping
        assert _run(page, qapp).startswith("Saved 3 of 3 RSMs")
        assert len(asked) == 1
        assert [(scan, policy.images_per_point) for _uri, scan, policy in page.point_images.choices] == [("3.1", 2)]
        kept = _revision(_slot(tmp_path, 3))
        page.set_field("scan_mode", "All Scans")
        asked.clear()
        prepared.clear()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="xdart.gui.tabs.rsm.page"):
            assert _run(page, qapp) == "Saved 1 of 4 RSMs · 3 already gridded with these settings, skipped"
        assert any(record.getMessage() == "[RSM-APPEND] 2 checked from the listing, 1 checked in full "
                   "(no reference yet 1) · 3 of 4 RSMs had an output, 3 found from their image names"
                   for record in caplog.records), [record.getMessage() for record in caplog.records]
        assert prepared == _outputs(1, 4)
        assert _revision(_slot(tmp_path, 3)) == kept
        # a different grouping choice for that scan is not its record: the member differs
        from dataclasses import replace

        from xrd_tools.analysis.rsm_append import rsm_append_listed_current, rsm_append_settings
        from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
        forms = [page._with_calibration_expectations(form) for form in page.build_forms()]
        reference = rsm_append_settings(prepare_rsm_tool_v2(forms[0]).request.provenance)
        images = tmp_path / "source" / "images"
        with os.scandir(images) as listing:
            entries = {entry.name: entry for entry in listing}

        def check(form):
            selection = page._resolution_request()[0]
            folders, names = _searched(tmp_path, form, selection, entries)
            return rsm_append_listed_current(form, selection=selection, reference=reference, folders=folders,
                                             names=names)
        grouped = forms[2]
        assert check(grouped) is None
        member = grouped.members[0]
        regrouped = replace(member, point_images={**dict(member.point_images), "operation": "difference"})
        assert check(replace(grouped, members=(regrouped,))) == "member"
    finally:
        timer.stop()
        _close(page, qapp)


def test_b_tiff_scans_are_found_in_full(qapp, tmp_path):
    """A TIFF file may hold several frames, so its count says nothing about the scan's points: TIFF scans are found by
    the full search even when their output exists (Codex event 1)."""
    from xrd_tools.analysis.rsm_values import rsm_member_groups
    from xrd_tools.io.image import shared_image_listings
    _write_scans(tmp_path, {1: (_FRAMES, _FRAMES), 2: (_FRAMES, _FRAMES)}, ext=".tif")
    page = _page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2")
        selection, options, _queue = page._resolution_request(outputs=False)
        with shared_image_listings(folder_entries=True):
            found = rsm_member_groups(selection, **options, collect_refusals=True, listed=lambda group: True)
        assert len(found[0]) == 2 and found[4] == (False, False)
    finally:
        _close(page, qapp)


def test_b_a_single_rsm_is_found_in_full(qapp, tmp_path, monkeypatch):
    """One RSM is not a queue: its Append Run finds it with the full search and its preflight decides, as before (a form
    found from names alone is never prepared)."""
    images = _write_scans(tmp_path, {1: (_FRAMES, _FRAMES)})
    page, prepared = _counted_page(qapp)
    try:
        _with_source(page, tmp_path, scans="1")
        assert _run(page, qapp).startswith("Saved")
        kept = _revision(_slot(tmp_path, 1))
        prepared.clear()
        reads = _Reads(monkeypatch, images)
        assert _run(page, qapp).startswith("Up to date")
        assert prepared == _outputs(1)
        assert {count for count in reads.headers.values()} == {2}  # the full search's read, then the preflight's
        assert _revision(_slot(tmp_path, 1)) == kept
    finally:
        _close(page, qapp)


@pytest.mark.parametrize("turns_before", [0, 1])
def test_b_a_shared_calibration_changed_mid_queue_stops_the_queue(qapp, tmp_path, turns_before):
    """The queue's fast turns re-stat the files every RSM shares, against their state when the reference was made. A
    calibration rewritten after the reference (before the first fast turn, or after one) is seen at the next turn:
    that RSM is found again in full and its preflight refuses the changed calibration, which stops the queue as
    1.2.27 did; no later RSM is decided against the old calibration (Codex event 1)."""
    from xdart.gui.pages.operation_owner import SingleWorkerOwner
    from xdart.gui.tabs.rsm import page as rsm_page
    import tests.core.test_rsm_calibration_geometry as geometry
    _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 5)})
    checks = []

    def worker(arguments, cancel, progress):
        if type(arguments) is not rsm_page._AppendCheck:
            return rsm_page._resolve_rsm_groups(arguments, cancel, progress)
        if len(checks) == turns_before:  # the calibration partner is rewritten after the reference was made
            authored = geometry.authored_surface_calibration
            try:
                geometry.authored_surface_calibration = lambda **values: authored(**{**values, "distance_m": 1.1})
                geometry._canonical_partner(tmp_path)
            finally:
                geometry.authored_surface_calibration = authored
        found = rsm_page._resolve_rsm_groups(arguments, cancel, progress)
        checks.append(found[0])
        return found
    page = _page(qapp, resolver=SingleWorkerOwner(worker))
    try:
        _with_source(page, tmp_path, scans="1,2,3,4")
        assert _run(page, qapp).startswith("Saved 4 of 4 RSMs")
        kept = {scan: _revision(_slot(tmp_path, scan)) for scan in range(1, 5)}
        label = page.run_bar.readinessLabel
        page.begin_run()
        _wait(page, qapp, lambda: not page.active() and page._job_total == 0 and page._resolving is None
              and not page._owner.busy, seconds=120)
        assert checks == [None] * turns_before + ["shared file"]  # earlier turns skipped; the next sees the change
        assert "RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH" in label.full_text() + label.toolTip(), label.full_text()
        assert {scan: _revision(_slot(tmp_path, scan)) for scan in range(1, 5)} == kept
    finally:
        _close(page, qapp)


@pytest.mark.parametrize("restore_mtime", [False, True])
def test_b_a_mask_rewritten_mid_queue_is_seen(qapp, tmp_path, caplog, restore_mtime):
    """The Mask File is one of the queue's shared files: rewritten after the reference was made, the next fast turn
    sees it and that RSM takes its full path; no RSM is decided from the listing against the old mask."""
    from xdart.gui.pages.operation_owner import SingleWorkerOwner
    from xdart.gui.tabs.rsm import page as rsm_page
    _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 5)})
    mask = tmp_path / "mask.npy"
    np.save(mask, np.zeros((195, 487), dtype=bool))
    checks, shared = [], []

    def worker(arguments, cancel, progress):
        if type(arguments) is not rsm_page._AppendCheck:
            return rsm_page._resolve_rsm_groups(arguments, cancel, progress)
        if not checks:
            shared.append(arguments.shared_paths)
            masked = np.zeros((195, 487), dtype=bool)
            masked[0, 0] = True
            if restore_mtime:
                previous = mask.stat()
                replacement = mask.with_name("replacement.npy")
                np.save(replacement, masked)
                os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
                os.replace(replacement, mask)
                assert _revision(mask)[1:] == (previous.st_size, previous.st_mtime_ns)
            else:
                np.save(mask, masked)
        found = rsm_page._resolve_rsm_groups(arguments, cancel, progress)
        checks.append(found[0])
        return found
    page = _page(qapp, resolver=SingleWorkerOwner(worker))
    try:
        _with_source(page, tmp_path, scans="1,2,3,4")
        page.set_field("mask_path", str(mask))
        assert _run(page, qapp).startswith("Saved 4 of 4 RSMs")
        label = page.run_bar.readinessLabel
        import logging
        caplog.set_level(logging.DEBUG, logger="xdart.gui.tabs.rsm.page")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active() and page._job_total == 0 and page._resolving is None
              and not page._owner.busy, seconds=120)
        assert shared, (label.full_text(), [r.getMessage() for r in caplog.records if "RSM-APPEND" in r.getMessage()])
        assert os.fspath(mask) in shared[0]
        assert checks[0] == "shared file" and None not in checks, (checks, label.full_text())
    finally:
        _close(page, qapp)


def test_b_does_not_bind_old_preflight_to_a_replaced_calibration(qapp, tmp_path):
    from xdart.gui.tools.rsm_owner import RSMToolOwner
    from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2

    _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 4)})
    partner = tmp_path / "calibration" / "rsm_canonical.xu.json"
    change = threading.Event()

    def runner(form, **kwargs):
        prepared = prepare_rsm_tool_v2(form, **kwargs)
        if change.is_set():
            change.clear()
            assert prepared.output_current
            partner.write_bytes(partner.read_bytes() + b"\n")
        return prepared

    page = _page(qapp, owner=RSMToolOwner.v2(preflight_runner=runner))
    try:
        _with_source(page, tmp_path, scans="1,2,3")
        assert _run(page, qapp).startswith("Saved 3 of 3 RSMs")
        change.set()
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        label = page.run_bar.readinessLabel
        assert "RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH" in label.full_text() + label.toolTip()
    finally:
        _close(page, qapp)


def test_b_checks_a_separate_spec_selected_as_the_shared_ub(qapp, tmp_path):
    from xdart.gui.pages.operation_owner import SingleWorkerOwner
    from xdart.gui.tabs.rsm import page as rsm_page

    _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 4)})
    spec = tmp_path / "source" / "override"
    _spec_file(spec, [_spec_text(1, _FRAMES)])
    checks = []

    def worker(arguments, cancel, progress):
        if type(arguments) is not rsm_page._AppendCheck:
            return rsm_page._resolve_rsm_groups(arguments, cancel, progress)
        if not checks:
            spec.write_text(spec.read_text(encoding="utf-8").replace("#G3 1 0 0 0 1 0 0 0 1\n", ""), encoding="utf-8",
                            newline="\n")  # SPEC's own line ends, on Windows too
        result = rsm_page._resolve_rsm_groups(arguments, cancel, progress)
        checks.append(result[0])
        return result

    page = _page(qapp, resolver=SingleWorkerOwner(worker))
    try:
        _with_source(page, tmp_path, scans="1,2,3")
        page.set_field("ub_from", "A SPEC scan's")
        page.set_field("ub_spec_path", str(spec))
        page.set_field("ub_scan", "1")
        assert _run(page, qapp).startswith("Saved 3 of 3 RSMs")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        label = page.run_bar.readinessLabel
        assert checks == ["shared file"]
        assert "RSM_UB_MISSING" in label.full_text() + label.toolTip()
    finally:
        _close(page, qapp)


def test_b_a_listed_scan_refused_on_refind_cannot_be_exported(qapp, tmp_path):
    images = _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 3)})
    page = _page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2")
        assert _run(page, qapp).startswith("Saved 2 of 2 RSMs")
        assert page._capture_run_workflow().mode == "rsm"
        (images / "RSM_synth_scan2_0000.raw").write_bytes(b"short RAW")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        label = page.run_bar.readinessLabel
        assert "Refused" in label.full_text() + label.toolTip()
        with pytest.raises(ValueError, match="Preview.*before exporting"):
            page._capture_run_workflow()
    finally:
        _close(page, qapp)


def test_b_queue_total_includes_a_refused_source_group(qapp, tmp_path, caplog):
    import logging

    _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 3)})
    page = _page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2")
        assert _run(page, qapp).startswith("Saved 2 of 2 RSMs")
        page.set_field("scan", "1,2,3")  # two current outputs and a missing typed scan
        caplog.set_level(logging.INFO, logger="xdart.gui.tabs.rsm.page")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        status = page.run_bar.readinessLabel.full_text()
        assert status.startswith("Saved 0 of 3 RSMs · 2 already gridded with these settings, skipped · Refused:")
        assert any("2 of 3 RSMs had an output, 2 found from their image names" in record.getMessage()
                   for record in caplog.records)
    finally:
        _close(page, qapp)


def test_b_uses_discovery_spelling_after_the_member_path_is_case_normalized(qapp, tmp_path, monkeypatch):
    from xdart.gui.tabs.rsm import page as rsm_page
    from xrd_tools.analysis import rsm_values

    _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in range(1, 3)})
    page = _page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2")
        assert _run(page, qapp).startswith("Saved 2 of 2 RSMs")
        selection, options, queue = page._resolution_request()
        absolute = rsm_values._absolute_path

        def normalize_form_path(path, name):
            value = absolute(path, name)
            return value.lower() if Path(value).name == "RSM_synth" else value

        # Model just the Win32 form normalization. SPEC discovery, its catalog and the resolver are real.
        monkeypatch.setattr(rsm_values, "_absolute_path", normalize_form_path)
        groups, *_other, listing = rsm_page._resolve_rsm_groups(
            (selection, options, queue, True), threading.Event(), lambda *_args: None)
        flags, _folders, names, *_ = listing
        assert flags == (True, True)
        assert all(Path(group[0].spec_path).name == "rsm_synth" for group in groups)
        assert names == tuple((tuple(f"RSM_synth_scan{scan}_{point:04d}.raw" for point in range(_FRAMES)),)
                              for scan in (1, 2))
    finally:
        _close(page, qapp)


def test_b_the_listing_check_names_what_changed(qapp, tmp_path):
    """The check itself (``rsm_append_listed_current``) on real records: current when nothing changed, and the first
    reason otherwise."""
    from dataclasses import replace

    from xrd_tools.analysis.rsm_append import rsm_append_listed_current, rsm_append_settings
    from xrd_tools.analysis.rsm_values import RSMFrameSelector, prepare_rsm_tool_v2
    images = _write_scans(tmp_path, {scan: (_FRAMES, _FRAMES) for scan in (1, 2)})
    page = _page(qapp)
    try:
        _with_source(page, tmp_path, scans="1,2")
        assert _run(page, qapp).startswith("Saved 2 of 2 RSMs")
        first, second = (page._with_calibration_expectations(form) for form in page.build_forms())
        selection = page._resolution_request()[0]
        reference = rsm_append_settings(prepare_rsm_tool_v2(first).request.provenance)
        assert rsm_append_settings(prepare_rsm_tool_v2(second).request.provenance) == reference

        def check(form=second, settings=reference, names=None):
            with os.scandir(images) as listing:
                entries = {entry.name: entry for entry in listing}
            folders, searched = _searched(tmp_path, form, selection, entries)
            return rsm_append_listed_current(form, selection=selection, reference=settings, folders=folders,
                                             names=searched if names is None else names)
        assert check() is None
        # the search's names must be the stored images exactly: none found (a stem spelled otherwise) is a miss
        assert check(names=((),)) == "removed"
        page.set_field("grid_h", 32)
        changed = page._with_calibration_expectations(page.build_forms()[1])
        assert check(settings=rsm_append_settings(prepare_rsm_tool_v2(changed).request.provenance)) == "settings"
        member = replace(second.members[0], frame_selector=RSMFrameSelector(1, None, 1))
        assert check(form=replace(second, members=(member,))) in {"member", "frame range"}
        assert check(form=replace(second, output_path=tmp_path / "xdart_processed_data" / "none_rsm.nexus",
                                  output_family=None)) == "record"
        image = images / "RSM_synth_scan2_0003.raw"
        stat = image.stat()
        os.utime(image, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        assert check() == "changed"
        os.utime(image, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert check() is None
        extra = images / "RSM_synth_scan2_0006.raw"
        extra.write_bytes(image.read_bytes())
        assert check() == "new image"
        extra.unlink()
        image.rename(images / "moved.raw")
        assert check() == "removed"
        image.with_name("moved.raw").rename(image)
        assert check() is None
        # the calibration's content changed at the same path (its distance): the settings differ
        import tests.core.test_rsm_calibration_geometry as geometry
        page.set_field("grid_h", 16)
        authored = geometry.authored_surface_calibration
        try:
            geometry.authored_surface_calibration = lambda **values: authored(**{**values, "distance_m": 1.1})
            assert geometry._canonical_partner(tmp_path) == page._value("geometry_path")
        finally:
            geometry.authored_surface_calibration = authored
        from xdart.gui.tabs.rsm.page import _read_calibration_selection
        page._set_calibration_result(_read_calibration_selection(page._calibration_request()))  # selected again
        recalibrated = page._with_calibration_expectations(page.build_forms()[1])
        assert check(settings=rsm_append_settings(prepare_rsm_tool_v2(recalibrated).request.provenance)) == "settings"
        # the output as the full preparation admits it: a symbolic link at its slot is not a record
        output = Path(second.output_path)
        moved = output.with_name("moved.nexus")
        output.rename(moved)
        try:
            output.symlink_to(moved)
        except (OSError, NotImplementedError):  # a host that refuses symbolic links can hold no such slot
            moved.rename(output)
        else:
            try:
                assert check() == "record"
            finally:
                output.unlink()
                moved.rename(output)
        assert check() is None
        # an envelope whose plan fingerprint is not its record's own
        import xrd_tools.io.analysis_artifact as artifact
        real = artifact.rsm_record_identity
        try:
            artifact.rsm_record_identity = lambda path: ("0" * 64, real(path)[1])
            assert check() == "record"
        finally:
            artifact.rsm_record_identity = real
    finally:
        _close(page, qapp)
