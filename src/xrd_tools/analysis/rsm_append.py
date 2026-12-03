"""RSM-APPEND-FAST-SKIP-1228: an RSM already gridded, decided from a Run's one listing and its committed record.

The maintainer, 2026-10-23: "the idea of append is to quickly skip over already processed scans/frames ... If a frame
has already been processed that means the image data as well as the metadata if any were already verified. It seems
wasteful to recheck that". In an RSM Append Run of several RSMs, one whose output exists is found from its image names
alone, and at its turn its record is compared:

- its settings with a reference: the planned provenance of a full preflight in the same Run (every RSM of a Run shares
  the page's settings), the per-scan fields left out of both (``rsm_append_settings``);
- its members by their form fingerprints (SPEC file, scan, image folder and stem, frame range, shape, decoder, angle
  mapping, images-per-point choice);
- its images by the Run's listing: names, sizes and modification times, as the record keeps them;
- its output as the full preparation admits it (inside the Project, no symbolic link, a previous RSM result, the
  envelope's plan fingerprint the record's own);
- the shared files the queue's reference read (calibration and its partner, mask, dark, flat), by their size and
  modification time at each turn (``rsm_append_file_revisions``).

Only ``.raw`` images (one frame a file) are found from their names, and an RSM that misses is found again by the full
search before its preflight: a form found from names alone is never prepared or gridded (Codex event 1).

The scan's metadata is not read again: motor readings, energy, its own UB, its Q extent. A SPEC file only grows, and
a scan gridded while it ran shows more images now than its record holds. Anything else, or any doubt, takes the full
preflight and Append's own check (``rsm_output_current``).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

#: Per-scan fields. Two RSMs of one Run with the same settings differ only in these (and in Auto's grid bounds, the
#: plan's fingerprint, and their members' per-scan fields below): a diff of two scans' records, one Run, energies and
#: UBs apart.
_PER_SCAN = frozenset({"members", "source_group", "output"})
_PER_SCAN_GRID = frozenset({"bounds", "fingerprint"})  # a manual range stays: ``grid_range``
_PER_SCAN_PLAN = frozenset({"fingerprint"})
_PER_SCAN_MEMBER = frozenset({
    "contributions", "dependency_files", "fingerprint", "module_source_fingerprint", "source_fingerprint",
    "primary_revision", "table_fingerprint", "member_form_fingerprint", "member_q_bounds", "energy_eV",
    "coordinate_matrix", "ordinal", "source_scan", "source_relative_path",
})
# a scan's own grouping choice (several images per point): compared per member through ``member_form_fingerprint``,
# which holds it, so a grouped scan and a plain one of the same Run share their settings
_PER_SCAN_SOURCE_OPTIONS = frozenset({"scan", "image_stem", "point_images"})
_PER_SCAN_BINDING = frozenset({"member_ordinal"})


def _without(value, keys):
    return {key: item for key, item in value.items() if key not in keys} if type(value) is dict else value


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=True)


def rsm_append_settings(provenance) -> str:
    """The settings an RSM provenance (a record's, or a preflight's planned one) holds, as canonical JSON: the
    provenance without its per-scan fields, each distinct member's settings once. ValueError: not an RSM provenance."""
    try:
        provenance = json.loads(json.dumps(provenance))  # a planned provenance's tuples as a record's lists
    except (TypeError, ValueError) as error:
        raise ValueError("an RSM provenance is JSON") from error
    if type(provenance) is not dict or type(provenance.get("members")) is not list or not provenance["members"]:
        raise ValueError("an RSM provenance has members")
    top = _without(provenance, _PER_SCAN)
    top["common_grid"] = _without(top.get("common_grid"), _PER_SCAN_GRID)
    top["plan"] = _without(top.get("plan"), _PER_SCAN_PLAN)
    members = set()
    for member in provenance["members"]:
        if type(member) is not dict:
            raise ValueError("an RSM provenance member is a mapping")
        kept = _without(member, _PER_SCAN_MEMBER)
        kept["source_options"] = _without(kept.get("source_options"), _PER_SCAN_SOURCE_OPTIONS)
        kept["geometry_binding"] = _without(kept.get("geometry_binding"), _PER_SCAN_BINDING)
        members.add(_canonical(kept))
    return _canonical([top, sorted(members)])


def rsm_append_found_names(members, selection) -> tuple[tuple[str, ...], ...]:
    """Each SPEC member's image file names as the Run's search found them (call it inside that search's listing scope:
    its folders are not listed again), for ``rsm_append_listed_current``."""
    from xrd_tools.sources.spec import find_spec_image_files
    found = []
    for member in members:
        folder, options = _member_folder(member, selection)
        files = find_spec_image_files(folder, Path(member.spec_path).stem, member.scan, options.get("image_stem"))
        found.append(tuple(path.name for path in files))
    return tuple(found)


def _member_folder(member, selection):
    """The member's image folder and source options as the Run's search plans them (names only, nothing read)."""
    from xrd_tools.analysis.stitch_sources import PlannedStitchMember, planned_member_source
    from xrd_tools.core.scan import SourceKind
    spec = planned_member_source(selection, {}, PlannedStitchMember(Path(member.spec_path), member.scan,
                                                                    SourceKind.SPEC))
    return os.fspath(Path(spec.options["image_dir"])), spec.options


def rsm_append_listed_current(form, *, selection, reference, folders, names=None) -> str | None:
    """None when ``form``'s output already holds its RSM as the Run's listing and the output's record show it, with no
    source opened; else the first reason, a word for the log: record, settings, members, member, frame range,
    unlisted, unused image, new image, removed, changed.

    ``selection``: the Run's Stitch source selection (its image folder and stem rule). ``reference``: the settings of a
    full preflight in the same Run (``rsm_append_settings``), or None before there is one. ``folders``: the Run's one
    listing, {folder: {name: ``os.DirEntry``}}. ``names``: each member's image names as the search found them
    (``rsm_append_found_names``); None finds them again from ``folders``."""
    from xrd_tools.analysis.rsm_values import RSMFrameSelector, RSMScanMemberForm

    if reference is None:
        return "settings"
    identity = _admitted_record(form)
    if identity is None:
        return "record"
    try:
        provenance = json.loads(identity[1])
        stored_members = provenance["members"]
        settings = rsm_append_settings(provenance)
        if identity[0] != provenance["plan"]["fingerprint"]:  # the envelope and its record disagree
            return "record"
    except (ValueError, KeyError, TypeError):
        return "record"
    if settings != reference:
        return "settings"
    if type(stored_members) is not list or len(stored_members) != len(form.members):
        return "members"
    if names is not None and len(names) != len(form.members):
        return "members"
    for ordinal, (stored, member) in enumerate(zip(stored_members, form.members)):
        if type(member) is not RSMScanMemberForm or type(stored) is not dict:
            return "member"
        if stored.get("member_form_fingerprint") != member.fingerprint:
            return "member"
        if member.frame_selector != RSMFrameSelector():
            return "frame range"
        reason = _images_unchanged(stored, member, Path(form.project_root), selection, folders,
                                   None if names is None else names[ordinal])
        if reason is not None:
            return reason
    return None


def _admitted_record(form):
    """The output's (plan fingerprint, provenance) when the full preparation would admit its target (inside the
    resolved Project, not a symbolic link, a previous RSM result: ``prepare_rsm_tool_v2``), else None."""
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused, _inside_project
    from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, analysis_output_refusal, rsm_record_identity
    try:
        project = Path(form.project_root).resolve(strict=True)
        target = project / _inside_project(form.output_path, project, "output")
    except (OSError, RSMToolPreflightRefused):
        return None
    if Path(form.output_path).is_symlink() or not target.is_file() or target.is_symlink():
        return None
    if analysis_output_refusal(target, AnalysisArtifactKind.RSM) is not None:
        return None
    return rsm_record_identity(target)


def rsm_append_shared_files(form, provenance, setup=None) -> tuple[str, ...]:
    """The files every RSM of a queue shares and its full preparation reads: the calibration setup's bound files
    (``setup``, the page's accepted one), the geometry asset or partner the provenance names, and the mask, dark and
    flat files. Absolute and sorted."""
    project = Path(form.project_root)
    found = {os.fspath(Path(path)) for path, _digest in (getattr(setup, "bindings", None) or ())}
    asset = provenance.get("asset") if type(provenance) is dict else None
    for key in ("lexical_relative_path", "resolved_relative_path"):
        value = asset.get(key) if type(asset) is dict else None
        if type(value) is str and value:
            found.add(os.fspath(project / value))
    locator = getattr(form.geometry_asset, "locator", None)
    if locator:
        found.add(os.fspath(project / locator))
    for name in ("mask_path", "dark_path", "flat_path"):
        value = getattr(form.corrections, name, None)
        if value:
            found.add(os.fspath(project / value))
    return tuple(sorted(found))


def rsm_append_file_revisions(paths) -> tuple:
    """Each path's (size, modification time) now: "absent" for one that is not there (a calibration setup binds the
    companions it looked for and did not find, so their absence is part of its identity), None for one that cannot be
    read (the page then makes no reference: no fast turn). A fast turn compares them with the ones its queue's
    reference saw."""
    revisions = []
    for path in paths:
        try:
            state = os.stat(path)
        except (FileNotFoundError, NotADirectoryError):
            revisions.append("absent")
            continue
        except OSError:
            revisions.append(None)
            continue
        revisions.append((state.st_size, state.st_mtime_ns))
    return tuple(revisions)


def _used_files(contributions):
    """The file ordinals a member's frames read: each contribution's own and its constituents' (several images per
    point), exactly as Append's own check counts them (``stitch_operation._manifest_currency_projection``)."""
    used = set()
    for contribution in contributions if type(contributions) is list else ():
        if type(contribution) is not dict:
            continue
        ordinal = contribution.get("file_ordinal")
        if type(ordinal) is int:
            used.add(ordinal)
        for field in ("constituents", "point_raw_locators"):
            locators = contribution.get(field, ())
            for locator in (locators if type(locators) is list else ()):
                if type(locator) is dict and type(locator.get("file_ordinal")) is int:
                    used.add(locator["file_ordinal"])
    return used


def _images_unchanged(stored, member, project, selection, folders, found):
    """None when the member's images are the record's: the scan's listed images are exactly its stored images, each
    stored image was used by a frame, and each has its stored size and modification time in the listing."""
    from xrd_tools.io.image import shared_image_listings

    folder, _options = _member_folder(member, selection)
    member_folder = os.fspath(Path(member.image_dir))
    entries = folders.get(member_folder)
    if entries is None or not _same_path(folder, member_folder):
        return "unlisted"
    if found is None:
        with shared_image_listings(folder_entries={folder: entries}):  # the Run's listing: no folder is listed again
            (found,) = rsm_append_found_names((member,), selection)
    try:
        primary = stored["source_relative_path"]
        images = {}
        for index, dependency in enumerate(stored["dependency_files"]):
            if dependency["relative_path"] == primary:
                continue
            path = project / Path(dependency["relative_path"])
            if not _same_path(os.fspath(path.parent), member_folder):
                return "unlisted"
            images[os.path.normcase(path.name)] = (index, dependency["revision"], path.name)
        used = _used_files(stored["contributions"])
    except (KeyError, TypeError, AttributeError):
        return "record"
    if {index for index, _revision, _name in images.values()} != used:
        return "unused image"
    listed_names = {os.path.normcase(name) for name in found}
    if not listed_names <= set(images):
        return "new image"
    if listed_names != set(images):  # a stored image the scan's listing no longer holds (or holds none at all)
        return "removed"
    folded = None  # the listing by case-folded name, built only when an exact name is missing
    for name, (_index, revision, spelled) in images.items():
        entry = entries.get(spelled)
        if entry is None:
            if folded is None:
                folded = {os.path.normcase(listed): value for listed, value in entries.items()}
            entry = folded.get(name)
        try:
            state = None if entry is None else entry.stat()  # on Windows the listing's own size and time
        except OSError:
            state = None
        if state is None:
            return "removed"
        try:
            if (state.st_size, state.st_mtime_ns) != (revision[3], revision[4]):
                return "changed"
        except (IndexError, TypeError):
            return "record"
    return None


def _same_path(first, second) -> bool:
    """Two spellings of one folder, compared as the file system names them (case-blind on Windows)."""
    return os.path.normcase(os.path.normpath(first)) == os.path.normcase(os.path.normpath(second))


__all__ = ["rsm_append_file_revisions", "rsm_append_found_names", "rsm_append_listed_current", "rsm_append_settings",
           "rsm_append_shared_files"]
