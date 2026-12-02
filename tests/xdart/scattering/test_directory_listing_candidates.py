"""The Folder listing gives rglob's candidates without asking about every file (NEXT-1215-SHARE-LOOKUPS).

``_directory_matching_paths`` used ``rglob`` plus ``Path.is_file()`` for every entry, one stat each, sidecars included;
it now filters names first and asks the listing's own entries. The reference below is the 1.2.14 algorithm without its
one-level bound, run over the same tree in both modes: Include subdirectories reaches every level (maintainer,
2026-12-01: "It should go all the way down. The one level down limit was only for calculating the number of
images")."""
import os
from pathlib import Path
import sys

import pytest

from xdart.gui.tabs.scattering import output_preflight
from xdart.gui.tabs.scattering.adapters.source import FilesystemSourceAdapter
from xdart.gui.tabs.scattering.contracts import SourceObservationRequest
from xrd_tools.sources.directory_session import DirectoryIndexSession
from xrd_tools.sources.selection import DirectorySourceSpec


def _reference(source, skip=()):
    """1.2.14's ``_directory_matching_paths`` without its one-level bound, verbatim but for the cancel check."""
    root = Path(source.root).expanduser().absolute()
    suffixes = tuple(str(value).casefold() for value in source.suffixes)
    name_ok = output_preflight.compile_filter(source.name_filter)
    iterator = root.rglob("*") if source.recursive else root.iterdir()
    paths = []
    for path in iterator:
        if not path.is_file():
            continue
        if skip and output_preflight._under_skipped(path, skip):
            continue
        low = path.name.casefold()
        suffix = next((value for value in suffixes if low.endswith(value)), "")
        if suffixes and not suffix:
            continue
        stem = path.name[:-len(suffix)] if suffix else path.name
        if name_ok(stem):
            paths.append(path.absolute())
    return tuple(sorted(dict.fromkeys(paths)))


def _tree(tmp_path):
    root = tmp_path / "samples"
    (root / "scanA").mkdir(parents=True)
    (root / "scanA" / "deeper").mkdir()
    (root / "processed").mkdir()
    (root / "a.tif").write_bytes(b"x")
    (root / "a.txt").write_text("x")
    (root / "B.TIF").write_bytes(b"x")
    (root / ".hidden.tif").write_bytes(b"x")
    (root / "folder.tif").mkdir()
    (root / "scanA" / "c.tif").write_bytes(b"x")
    (root / "scanA" / "c.txt").write_text("x")
    (root / "scanA" / "deeper" / "d.tif").write_bytes(b"x")
    (root / "processed" / "e.tif").write_bytes(b"x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f.tif").write_bytes(b"x")
    links = True
    try:
        (root / "linked_folder").symlink_to(outside, target_is_directory=True)
        (root / "linked_file.tif").symlink_to(outside / "f.tif")
        (root / "dangling.tif").symlink_to(tmp_path / "missing.tif")
    except OSError:
        links = False
    return root, links


@pytest.mark.parametrize("recursive", (True, False))
@pytest.mark.parametrize("name_filter", (None, "a", "c"))
def test_the_listing_keeps_the_candidates_rglob_found(tmp_path, recursive, name_filter):
    root, links = _tree(tmp_path)
    source = DirectorySourceSpec(root, recursive=recursive, suffixes=(".tif",), name_filter=name_filter)
    skip = (os.path.normcase(os.path.abspath(root / "processed")),)
    for skipped in ((), skip):
        found = output_preflight._directory_matching_paths(source, cancelled=lambda: False, skip=skipped)
        assert found == _reference(source, skipped)
    found = output_preflight._directory_matching_paths(source, cancelled=lambda: False)
    if name_filter is None:
        assert (root / "a.tif") in found and (root / "B.TIF") in found and (root / "folder.tif") not in found
        assert ((root / "scanA" / "c.tif") in found) is recursive
        assert ((root / "scanA" / "deeper" / "d.tif") in found) is recursive  # every level, not one
        if links:
            assert (root / "linked_file.tif") in found and (root / "dangling.tif") not in found
            assert (root / "linked_folder" / "f.tif") not in found


def test_a_missing_folder_lists_nothing_recursively_and_raises_otherwise(tmp_path):
    missing = tmp_path / "nowhere"
    recursive = DirectorySourceSpec(missing, recursive=True, suffixes=(".tif",))
    assert output_preflight._directory_matching_paths(recursive, cancelled=lambda: False) == _reference(recursive)
    flat = DirectorySourceSpec(missing, recursive=False, suffixes=(".tif",))
    with pytest.raises(FileNotFoundError):
        _reference(flat)
    with pytest.raises(FileNotFoundError):
        output_preflight._directory_matching_paths(flat, cancelled=lambda: False)


@pytest.mark.skipif(os.name != "posix" or sys.version_info >= (3, 14),
                    reason="requires POSIX search permissions and pathlib 3.13's error policy")
def test_the_listing_reports_an_unreadable_matching_file(tmp_path):
    root = tmp_path / "samples"
    root.mkdir()
    inaccessible = tmp_path / "inaccessible"
    inaccessible.mkdir()
    image = inaccessible / "image.tif"
    image.write_bytes(b"data")
    (root / "image.tif").symlink_to(image)
    source = DirectorySourceSpec(root, recursive=True, suffixes=(".tif",))
    inaccessible.chmod(0o600)
    try:
        if os.access(image, os.F_OK):
            pytest.skip("the current user can traverse a directory without search permission")
        with pytest.raises(PermissionError):
            _reference(source)
        with pytest.raises(PermissionError):
            output_preflight._directory_matching_paths(source, cancelled=lambda: False)
    finally:
        inaccessible.chmod(0o700)



def test_a_cancelled_recursive_listing_does_not_read_the_remaining_siblings(tmp_path, monkeypatch):
    root = tmp_path / "samples"
    for name in ("a", "b", "c"):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "frame.tif").write_bytes(b"frame")
    source = DirectorySourceSpec(root, recursive=True, suffixes=(".tif",))
    opened = []
    scandir = os.scandir

    def cancel_during_first_child(path):
        opened.append(Path(path))
        return scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", cancel_during_first_child)
        with pytest.raises(RuntimeError, match="admission cancelled"):
            output_preflight._directory_matching_paths(source, cancelled=lambda: len(opened) > 1)
    assert len(opened) == 2
    assert opened[0] == root and opened[1].parent == root



def test_only_real_directories_are_scanned_counted_and_watched(tmp_path):
    root = tmp_path / "samples"
    (root / "real").mkdir(parents=True)
    frame = root / "real" / "frame.tif"
    frame.write_bytes(b"frame")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "alias_frame.tif").write_bytes(b"outside the selected root")
    alias = root / "alias"
    try:
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(outside), str(alias))
        else:
            alias.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"folder aliases unavailable: {error}")

    source = DirectorySourceSpec(root, recursive=True, suffixes=(".tif",))
    session = DirectoryIndexSession(probe_candidates=False)
    try:
        assert output_preflight._directory_matching_paths(source, cancelled=lambda: False) == (frame,)
        observation = FilesystemSourceAdapter().observe(SourceObservationRequest(137, 0, source))
        assert observation.one_level_file_count == 1
        session.configure(root, recursive=True, suffixes=(".tif",))
        session.defer_listing(())
        listed = session.observe(refresh=True)
        assert tuple(candidate.path for candidate in listed.discovered_snapshot.candidates) == (frame,)

        original = outside.stat()
        # Change only the target's identity; root and the real child are unchanged.
        os.utime(outside, ns=(original.st_atime_ns, original.st_mtime_ns + 100_000_000_000))
        session.observe(refresh=True)
        assert session.listing_deferred
    finally:
        session.close()
        if sys.platform == "win32":
            alias.rmdir()
