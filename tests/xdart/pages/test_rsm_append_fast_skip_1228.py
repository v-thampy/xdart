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

from tests.xdart.pages.test_rsm_page import _canonical_partner, _close, _page, _spec_file, _with_source, qapp  # noqa: F401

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
