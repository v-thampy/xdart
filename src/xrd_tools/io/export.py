"""
Data export helpers for integrated diffraction results.
"""

from __future__ import annotations

import logging
from io import StringIO
import os
from pathlib import Path
import stat
from uuid import uuid4

import h5py
import numpy as np

logger = logging.getLogger(__name__)


def write_exports_atomically(parts) -> None:
    """Prepare all export files, then replace each destination atomically.

    New files use ordinary 0666-and-umask permissions without changing the process
    umask; replacements retain the destination's mode. This is not a multi-file
    transaction. Scientific NeXus publication has its own writer.
    """
    prepared = []
    try:
        for path, content in parts:
            path = Path(path)
            try:
                mode = stat.S_IMODE(path.stat().st_mode)
            except FileNotFoundError:
                mode = None
            temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o666)
            prepared.append((temporary, path))
            with os.fdopen(descriptor, 'wb') as stream:
                if mode is not None:
                    os.chmod(temporary, mode)
                stream.write(content.encode('utf-8') if isinstance(content, str) else content)
                stream.flush()
                os.fsync(stream.fileno())
        for temporary, path in prepared:
            os.replace(temporary, path)
    finally:
        for temporary, _path in prepared:
            temporary.unlink(missing_ok=True)


def _as_path(path: Path | str) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _as_1d_array(data: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}")
    return arr


def _default_sigma(ydata: np.ndarray) -> np.ndarray:
    return np.sqrt(np.abs(ydata))


def _replace_dataset(group: h5py.Group, name: str, data: np.ndarray) -> None:
    if name in group:
        del group[name]
    group.create_dataset(name, data=data)


def read_xye(
    path: Path | str,
    *,
    strict: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Read a ``.xye`` file (tab- or space-delimited, 2 or 3 columns).

    ``strict`` (NEXT-128-PEAK-FIT, the background-template loader) refuses a file without data rows or with other
    than two or three columns (ValueError), rather than reading the first three columns of any table.

    Returns
    -------
    xdata : ndarray
        X-axis values.
    ydata : ndarray
        Intensity values.
    sigma : ndarray or None
        Error column, if present.
    """
    if strict:
        data = np.loadtxt(_as_path(path), ndmin=2)
        columns = data.shape[1] if data.size else 0
        if columns not in (2, 3):
            raise ValueError(f"an .xye file holds two or three columns; this one holds {columns}")
        return data[:, 0], data[:, 1], data[:, 2] if columns == 3 else None
    data = np.loadtxt(_as_path(path))
    if data.ndim == 1:
        # single row
        data = data.reshape(1, -1)
    xdata = data[:, 0]
    ydata = data[:, 1]
    sigma = data[:, 2] if data.shape[1] > 2 else None
    return xdata, ydata, sigma


def write_xye(
    path: Path | str,
    xdata: np.ndarray | list[float],
    ydata: np.ndarray | list[float],
    variance: np.ndarray | list[float] | None = None,
    *,
    atomic: bool = False,
    header: str = "",
) -> None:
    """
    Write 1D data to ``.xye`` format.

    Parameters
    ----------
    path : Path or str
        Output file path.
    xdata : ndarray or list of float
        X-axis values (e.g. 2theta or q).
    ydata : ndarray or list of float
        Intensity values.
    variance : ndarray or list of float, optional
        Error or variance-like column to write as the third column. If omitted,
        ``sqrt(abs(ydata))`` is used for compatibility with existing notebooks.
    atomic : bool, optional
        Prepare and atomically replace the companion through the shared export writer.
    header : str, optional
        Text written first as ``# ``-prefixed comment lines (one per line of text);
        the default writes none, so the file holds only the three columns.
    """
    out_path = _as_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x = _as_1d_array(xdata)
    y = _as_1d_array(ydata)
    sigma = _default_sigma(y) if variance is None else _as_1d_array(variance)

    if x.shape != y.shape or sigma.shape != x.shape:
        raise ValueError("xdata, ydata, and variance must have matching shapes")

    # %.9g, not numpy's default %.18e.  18 significant digits is more than
    # float64 carries and far more than the measurement has; 9 is comfortably
    # beyond any XRD precision.  Formatting is 89% of the XYE write cost and
    # XYE is about a third of a long Run's wall clock, so this is -39% on the
    # format and cuts a 3621-frame run's XYE from roughly 543 MB to 237 MB.
    stream = StringIO() if atomic else out_path
    np.savetxt(
        stream,
        np.column_stack((x, y, sigma)),
        delimiter="\t",
        fmt="%.9g",
        header=header,
    )
    if atomic:
        write_exports_atomically(((out_path, stream.getvalue()),))


def write_stitch_xye(payload, *, project_root: Path | None = None) -> Path:
    """Export the strictly admitted Stitch profile beside its scientific artifact, and each saved GI
    cut (q_ip, q_oop) beside it under its own unit's prefix; return the profile's companion.

    Every companion is checked before any is written. They are then written in that order, each
    atomically, and the first failure raises, so earlier ones may already be updated: this is not a
    multi-file transaction. A GI companion's header names its cut and labels its third column, Int's
    sqrt(abs(I)) compatibility estimate when the cut carries no sigma. A Run or Append owner
    can supply its resolved Project root to keep companion destinations inside that Project."""
    import json
    from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, AnalysisArtifactPayload, _stat_revision
    from xrd_tools.io.output_safety import check_output_not_source
    from xrd_tools.io.read import resolve_source_master
    from xrd_tools.session.display_logic import xye_prefix_for_unit

    if type(payload) is not AnalysisArtifactPayload or payload.kind not in {
            AnalysisArtifactKind.STITCH_1D, AnalysisArtifactKind.STITCH_2D}:
        raise TypeError("XYE export requires a saved Stitch result")
    profile = payload if payload.kind is AnalysisArtifactKind.STITCH_1D else payload.profile
    if profile is None:
        raise ValueError("saved Stitch result has no independent 1D profile")
    nexus = Path(payload.inspection.path)
    unit = payload.native_unit if profile is payload else dict(profile.axis_units)["q"]
    companions = [(nexus.with_name(f"{xye_prefix_for_unit(unit)}_{nexus.stem}.xye"), profile, "")]
    # An ASCII header: readers decode with the system encoding (cp1252 on Windows).
    source = nexus.name.encode("ascii", "backslashreplace").decode("ascii")
    for mode, cut in payload.gi:  # the saved cuts, in GI_MODES order
        cut_unit = dict(cut.axis_units)["q"]
        sigma = ("estimated as sqrt(abs(intensity)) for compatibility, not a propagated uncertainty"
                 if cut.sigma is None else "supplied with the saved result")
        companions.append((nexus.with_name(f"{xye_prefix_for_unit(cut_unit)}_{nexus.stem}.xye"), cut,
                           f"xdart Stitch GI cut {mode} saved in {source}\n"
                           f"columns: {mode} ({cut_unit}), intensity, sigma\nsigma: {sigma}"))
    if len({target for target, _values, _header in companions}) != len(companions):
        raise ValueError("Stitch XYE companions would overwrite one another")
    inputs = {nexus}
    if payload.inspection.frame_manifest_json is not None:
        manifest = json.loads(payload.inspection.frame_manifest_json)
        for record in manifest["records"]:
            for source in record.get("source_constituents", (record,)):
                path = resolve_source_master(source["source_path"], scan_file=nexus,
                                             source_base=manifest["source_base"])
                if path is not None:
                    inputs.add(path)
    for target, _values, _header in companions:
        check_output_not_source(target, input_files=inputs)
        if target.is_symlink():
            raise ValueError(f"XYE companion {target.name} cannot replace a symbolic link")
    if project_root is not None and (
            not nexus.parent.resolve(strict=True).is_relative_to(project_root)
            or not nexus.resolve(strict=True).is_relative_to(project_root)):
        raise ValueError(f"Stitch result {nexus.name} and its XYE destination must resolve inside the selected Project")
    if _stat_revision(nexus.stat()) != payload.inspection.storage_revision:
        raise ValueError(f"Stitch result {nexus.name} changed before XYE export")
    for target, values, header in companions:
        write_xye(target, dict(values.axes)["q"], values.intensity, values.sigma, atomic=True, header=header)
    return companions[0][0]


def write_h5(
    path: Path | str,
    frame: int | str,
    q: np.ndarray | list[float],
    intensity: np.ndarray | list[float],
    iqchi: np.ndarray,
    q_2d: np.ndarray | list[float],
    chi: np.ndarray | list[float],
) -> None:
    """
    Write per-frame integration results to a generic ``.h5``/``.hdf5`` file.

    The output layout matches the workflow described in ``CLAUDE.md`` and the
    existing experimental notebooks: each frame is stored in a group named by
    ``frame`` and contains datasets ``q``, ``I``, ``IQChi``, ``Q``, and ``Chi``.
    It is not the current processed NeXus schema and therefore refuses NeXus
    suffixes; use :class:`xrd_tools.reduction.NexusSink` for ``.nexus`` output.

    Parameters
    ----------
    path : Path or str
        Output HDF5 file path.
    frame : int or str
        Frame index or label used as the group name.
    q : ndarray or list of float
        1D radial axis for the integrated profile.
    intensity : ndarray or list of float
        1D integrated intensity.
    iqchi : np.ndarray
        2D cake intensity array.
    q_2d : ndarray or list of float
        Radial axis associated with ``iqchi``.
    chi : ndarray or list of float
        Azimuthal axis associated with ``iqchi``.
    """
    out_path = _as_path(path)
    if out_path.suffix.casefold() not in {".h5", ".hdf5"}:
        raise ValueError(
            "generic HDF5 export target must end in .h5 or .hdf5; "
            "use NexusSink for current .nexus output"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    q_arr = _as_1d_array(q)
    intensity_arr = _as_1d_array(intensity)
    iqchi_arr = np.asarray(iqchi, dtype=float)
    q2_arr = _as_1d_array(q_2d)
    chi_arr = _as_1d_array(chi)

    if q_arr.shape != intensity_arr.shape:
        raise ValueError("q and intensity must have matching shapes")
    if iqchi_arr.ndim != 2:
        raise ValueError(f"iqchi must be 2D, got shape {iqchi_arr.shape}")

    with h5py.File(out_path, "a") as h5file:
        frame_group = h5file.require_group(str(frame))
        _replace_dataset(frame_group, "q", q_arr)
        _replace_dataset(frame_group, "I", intensity_arr)
        _replace_dataset(frame_group, "IQChi", iqchi_arr)
        _replace_dataset(frame_group, "Q", q2_arr)
        _replace_dataset(frame_group, "Chi", chi_arr)

    logger.debug("Wrote integrated data to %s [frame=%s]", out_path, frame)


__all__ = ["write_h5", "write_xye", "write_stitch_xye"]
