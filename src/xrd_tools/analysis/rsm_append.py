"""RSM-APPEND-FAST-SKIP-1228: an RSM already gridded, decided from a Run's one listing and its committed record.

The maintainer, 2026-10-23: "the idea of append is to quickly skip over already processed scans/frames ... If a frame
has already been processed that means the image data as well as the metadata if any were already verified. It seems
wasteful to recheck that". In an RSM Append Run of several RSMs, one whose output exists is found from its image names
alone, and at its turn its record is compared:

- its settings with a reference: the planned provenance of a full preflight in the same Run (every RSM of a Run shares
  the page's settings), the per-scan fields left out of both (``rsm_append_settings``);
- its members by their form fingerprints (SPEC file, scan, image folder and stem, frame range, shape, decoder, angle
  mapping, images-per-point choice);
- its images by the Run's listing: names, sizes and modification times, as the record keeps them.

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
_PER_SCAN_SOURCE_OPTIONS = frozenset({"scan", "image_stem"})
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


def rsm_append_listed_current(form, *, selection, reference, folders) -> str | None:
    """None when ``form``'s output already holds its RSM as the Run's listing and the output's record show it, with no
    source opened; else the first reason, a word for the log: record, settings, members, member, frame range,
    unlisted, unused image, new image, removed, changed.

    ``selection``: the Run's Stitch source selection (its image folder and stem rule). ``reference``: the settings of a
    full preflight in the same Run (``rsm_append_settings``), or None before there is one. ``folders``: the Run's one
    listing, {folder: {name: ``os.DirEntry``}}."""
    from xrd_tools.analysis.rsm_values import RSMFrameSelector, RSMScanMemberForm
    from xrd_tools.io.analysis_artifact import rsm_record_identity

    if reference is None:
        return "settings"
    identity = rsm_record_identity(form.output_path)
    if identity is None:
        return "record"
    try:
        provenance = json.loads(identity[1])
        stored_members = provenance["members"]
        settings = rsm_append_settings(provenance)
    except (ValueError, KeyError, TypeError):
        return "record"
    if settings != reference:
        return "settings"
    if type(stored_members) is not list or len(stored_members) != len(form.members):
        return "members"
    for stored, member in zip(stored_members, form.members):
        if type(member) is not RSMScanMemberForm or type(stored) is not dict:
            return "member"
        if stored.get("member_form_fingerprint") != member.fingerprint:
            return "member"
        if member.frame_selector != RSMFrameSelector():
            return "frame range"
        reason = _images_unchanged(stored, member, Path(form.project_root), selection, folders)
        if reason is not None:
            return reason
    return None


def _images_unchanged(stored, member, project, selection, folders):
    """None when the member's images are the record's: the scan's listed images are exactly its stored images, each
    stored image was used by a frame, and each has its stored size and modification time in the listing."""
    from xrd_tools.analysis.stitch_sources import PlannedStitchMember, planned_member_source
    from xrd_tools.core.scan import SourceKind
    from xrd_tools.io.image import shared_image_listings
    from xrd_tools.sources.spec import find_spec_image_files

    spec = planned_member_source(selection, {}, PlannedStitchMember(Path(member.spec_path), member.scan,
                                                                    SourceKind.SPEC))
    folder = os.fspath(Path(spec.options["image_dir"]))
    entries = folders.get(folder)
    if entries is None or folder != os.fspath(Path(member.image_dir)):
        return "unlisted"
    with shared_image_listings(folder_entries={folder: entries}):  # the Run's listing: no folder is listed again
        files = find_spec_image_files(folder, Path(member.spec_path).stem, member.scan, spec.options.get("image_stem"))
    try:
        primary = stored["source_relative_path"]
        images = {}
        for index, dependency in enumerate(stored["dependency_files"]):
            if dependency["relative_path"] == primary:
                continue
            path = project / Path(dependency["relative_path"])
            if os.path.normcase(os.fspath(path.parent)) != os.path.normcase(folder):
                return "unlisted"
            images[os.path.normcase(path.name)] = (index, dependency["revision"])
        used = {contribution["file_ordinal"] for contribution in stored["contributions"]}
    except (KeyError, TypeError):
        return "record"
    if {index for index, _revision in images.values()} != used:
        return "unused image"
    if not {os.path.normcase(path.name) for path in files} <= set(images):
        return "new image"
    listed = {os.path.normcase(name): entry for name, entry in entries.items()}
    for name, (_index, revision) in images.items():
        entry = listed.get(name)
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


__all__ = ["rsm_append_listed_current", "rsm_append_settings"]
