# -*- coding: utf-8 -*-
"""File-dialog filters and the Browse rule every page shares.

A dialog normally opens in the directory of the last successful pick, then the
field's own folder, then the page's fallback (the Project folder). The SPEC
picker first tries the folder of an existing file held in its field. A pick is
remembered for the next dialog (:mod:`xdart.utils.browse`).
Int and Stitch offer the same file types for the same kinds of input. A save
offers its default file name in the starting folder.
"""
from __future__ import annotations

from xdart.utils.browse import browse_start_dir, remember_browse_path

PONI_FILTER = "PONI files (*.poni);;All files (*)"
MASK_FILTER = "Detector masks (*.edf *.npy)"
#: A dark or flat field (Int Advanced and Stitch Advanced).
CORRECTION_FILTER = "Detector images (*.npy *.edf *.tif *.tiff *.cbf);;All files (*)"
BACKGROUND_IMAGE_FILTER = "Detector images (*.tif *.tiff *.cbf *.edf *.img *.mar3450 *.raw)"
#: A Stitch calibration: a PONI or a goniometer / XU calibration JSON.
CALIBRATION_FILTER = "Calibrations (*.poni *.json);;All files (*)"
NEXUS_FILTER = "NeXus / HDF5 (*.nexus *.nxs *.h5 *.hdf5);;All files (*)"
#: A fit's background template (NEXT-128-PEAK-FIT): a processed NeXus result or an .xye file.
BACKGROUND_TEMPLATE_FILTER = ("Background templates (*.nxs *.nexus *.h5 *.hdf5 *.xye);;NeXus / HDF5 (*.nxs "
                              "*.nexus *.h5 *.hdf5);;XYE (*.xye);;All files (*)")
#: An original detector frame to draw a mask on: an image file, or a raw NeXus / Eiger master.
DETECTOR_SOURCE_FILTER = ("Detector images and raw NeXus (*.tif *.tiff *.cbf *.edf *.img *.mar3450 *.raw "
                          "*.nxs *.h5 *.hdf5);;All files (*)")
#: A page's saved settings (Stitch's File ▸ Save / Load Settings).
SETTINGS_FILTER = "Settings (*.json);;All files (*)"
ANY_FILTER = "All files (*)"


def export_name(result: str, tool: str, extension: str) -> str:
    """A portable result/tool name for the shared export save dialogs."""
    import re
    from pathlib import Path
    stem = re.sub(r'[^\w.-]+', '_', Path(result).stem).strip('._') or 'result'
    return f'{stem}_{tool}{extension}'


def _restore_parent(parent) -> None:
    """Return to the surviving window that opened a blocking picker, without showing a hidden parent."""
    from pyqtgraph.Qt import QtWidgets

    if parent is not None:
        try:
            window = parent.window()
            if window.isVisible() and QtWidgets.QApplication.activeModalWidget() in (None, window):
                window.raise_()
                window.activateWindow()
        except RuntimeError:  # The parent may have been deleted during the nested chooser loop.
            pass


def ask(parent, title: str, *, start: str = "", folder: bool = False, many: bool = False,
        save: bool = False, file_filter: str = ANY_FILTER) -> list[str]:
    """The one place a file dialog opens (Codex's Stitch/Int reuse audit R5): ask for a folder, a file or
    files, or (``save``) a file to write, starting in ``start`` exactly as given; [] when cancelled.
    Nothing is remembered: :func:`browse` applies the shared Browse rule around it, and a caller that
    keeps that rule itself (Int's workspace seeds from ``browse_start_dir`` and remembers a pick only
    once it is accepted) calls this. A pick on a share a drive letter maps is spelled with that drive,
    as Explorer gives it (the Windows dialog returns ``\\\\server\\share\\...``; maintainer, 2026-10-26:
    "they should point to the same path in xdart", his pick "Drive letter, X:\\...")."""
    from pyqtgraph.Qt import QtWidgets
    from xrd_tools.io.mapped_drives import as_mapped_drive

    try:
        if save:
            chosen, _filter = QtWidgets.QFileDialog.getSaveFileName(parent, title, start, file_filter)
            return [as_mapped_drive(chosen)] if chosen else []
        if folder:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(parent, title, start)
            return [as_mapped_drive(chosen)] if chosen else []
        if many:
            picks, _filter = QtWidgets.QFileDialog.getOpenFileNames(parent, title, start, file_filter)
            return [as_mapped_drive(pick) for pick in picks or ()]
        chosen, _filter = QtWidgets.QFileDialog.getOpenFileName(parent, title, start, file_filter)
        return [as_mapped_drive(chosen)] if chosen else []
    finally:
        # Native pickers can activate the main window instead of the modeless window that opened them.
        _restore_parent(parent)


def browse(parent, title: str, *, folder: bool = False, many: bool = False, save: bool = False,
           file_filter: str = ANY_FILTER, current: str = "", fallback: str = "",
           default_name: str = "") -> list[str]:
    """Ask for a folder, a file or files, or (``save``) a file to write; return the picks ([] when
    cancelled, and nothing is remembered then).

    A save offers ``default_name`` in the start folder. An absolute ``default_name`` is offered as it
    is: a managed location the caller then checks (Stitch's calibration save, inside its Project).
    """
    from os.path import isabs, join

    start = browse_start_dir(current, fallback=fallback)
    if save:
        offered = (default_name if isabs(default_name or "")
                   else join(start, default_name) if start and default_name else default_name or start)
        picks = ask(parent, title, start=offered, save=True, file_filter=file_filter)
    else:
        picks = ask(parent, title, start=start, folder=folder, many=many, file_filter=file_filter)
    if picks:
        remember_browse_path(picks[0])
    return picks


def save_later(parent, title: str, *, file_filter=ANY_FILTER, opts=None, on_selected) -> object:
    """A Save dialog that stays open beside ``parent`` (non-modal, owned by it) and calls ``on_selected(path)``
    once a file is chosen; nothing is called when it is cancelled. The plots' shared Export dialog asks for its
    file this way (:mod:`xdart.gui.widgets.plot_export`). It is pyqtgraph's own Save dialog, started and remembered
    by the shared Browse rule. ``file_filter`` is one filter or a list of them; ``opts`` ride on the dialog for the
    exporter's own completion. Deleting ``parent`` retires the dialog.
    """
    from pyqtgraph.Qt import QtWidgets
    from pyqtgraph.widgets.FileDialog import FileDialog

    dialog = FileDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setFileMode(QtWidgets.QFileDialog.FileMode.AnyFile)
    dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
    if isinstance(file_filter, str):
        dialog.setNameFilter(file_filter)
    elif file_filter:
        dialog.setNameFilters(list(file_filter))
    start = browse_start_dir()
    if start:
        dialog.setDirectory(start)
    dialog.opts = dict(opts or {})

    def chosen(path):
        remember_browse_path(path)
        on_selected(path)

    dialog.fileSelected.connect(chosen)
    dialog.finished.connect(dialog.deleteLater)  # chosen or cancelled, it retires: none accumulate under parent
    dialog.show()
    return dialog


#: The type the SPEC picker gives a file it does not list: one with an extension other than .spec (any case).
_NOT_SPEC = "Not a SPEC file"
_SPEC_ICONS = []  # the SPEC picker's one icon provider, kept for the process: a closing dialog's model may still ask it


def _spec_icons():
    """Types every listed entry by its name and gives it a cached icon (SPEC-PICKER-FREEZE-1228).

    Qt's default provider can read file contents to identify an unknown extension, such as the .pdi beside each
    beamline image. Those reads happen on the GUI thread and can delay navigation in large image folders. The type
    also carries the picker's filter, so its proxy filters in Qt without Python per row.
    """
    if not _SPEC_ICONS:
        from pathlib import PurePath

        from pyqtgraph.Qt import QtCore, QtWidgets

        Kind = QtWidgets.QFileIconProvider.IconType

        class SpecIcons(QtWidgets.QFileIconProvider):
            def icon(self, entry):
                if isinstance(entry, QtCore.QFileInfo):
                    entry = Kind.Drive if entry.isRoot() else Kind.Folder if entry.isDir() else Kind.File
                return super().icon(entry)

            def type(self, info):
                if info.isDir():
                    return "Folder"
                return "SPEC file" if PurePath(info.fileName()).suffix.lower() in ("", ".spec") else _NOT_SPEC

        _SPEC_ICONS.append(SpecIcons())
    return _SPEC_ICONS[0]


def browse_spec(parent, title: str, *, many: bool = False, current: str = "",
                fallback: str = "") -> list[str]:
    """Show folders, extensionless files and case-insensitive .spec files; validate picked content.

    SPEC alone uses Qt's widget dialog because native wildcard filters cannot express extensionless
    files without also listing other extensions. The picker starts beside an existing file held in
    its field when the file's folder is available. Otherwise it uses the shared Browse start rule.
    The icon provider avoids MIME content reads and per-file shell icon lookups during listing.
    """
    from pathlib import Path

    from pyqtgraph.Qt import QtCore, QtWidgets

    from xrd_tools.io.spec import is_spec_file

    start = browse_start_dir(current, fallback=fallback, field_file_first=True)
    dialog = QtWidgets.QFileDialog(parent, title, start)
    dialog.setOption(QtWidgets.QFileDialog.DontUseNativeDialog, True)
    dialog.setFileMode(QtWidgets.QFileDialog.ExistingFiles if many else QtWidgets.QFileDialog.ExistingFile)
    dialog.setIconProvider(_spec_icons())
    listed = QtCore.QSortFilterProxyModel(dialog)
    # QFileSystemModel's Type column. Only what the provider marks is hidden: the dialog types the start folder's
    # parents with Qt's own provider before this one is set ("Drive", "File Folder"), and they stay listed.
    listed.setFilterKeyColumn(2)
    listed.setFilterRegularExpression(QtCore.QRegularExpression(f"^(?!{_NOT_SPEC}$)"))
    dialog.setProxyModel(listed)
    try:
        picks = dialog.selectedFiles() if dialog.exec() == QtWidgets.QDialog.Accepted else []
    finally:
        dialog.deleteLater()
        _restore_parent(parent)
    if picks:
        remember_browse_path(picks[0])
    refused = [path for path in picks if not is_spec_file(path)]
    if refused:
        names = ", ".join(Path(path).name for path in refused[:5]) + (" …" if len(refused) > 5 else "")
        QtWidgets.QMessageBox.warning(parent, title, f"Not a SPEC file, so not added: {names}")
    return [path for path in picks if path not in refused]


__all__ = [
    "ANY_FILTER", "BACKGROUND_IMAGE_FILTER", "CALIBRATION_FILTER", "CORRECTION_FILTER",
    "DETECTOR_SOURCE_FILTER", "MASK_FILTER", "NEXUS_FILTER", "PONI_FILTER", "SETTINGS_FILTER",
    "ask", "browse", "browse_spec", "save_later",
]
