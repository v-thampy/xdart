"""Shared mask authoring on an exact original detector frame."""
import logging
from pathlib import Path

from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.pages.operation_owner import SingleWorkerOwner, OperationTerminalStatus
from xdart.gui.pages.values import PageCleanup
from xdart.gui.widgets.controls_panel import FormRow

_LOG = logging.getLogger(__name__)
_FRAME_NOTE = "The selected original frame opens in detector coordinates. The mask follows the processing orientation when used."
_KEEP_ONLY_FIELDS = (
    "Keep only needs four comma-separated integers in the order row start, row stop, column start, column stop."
)


class MaskDialog(QtWidgets.QDialog):
    maskSaved = QtCore.Signal(str)

    def __init__(self, project_root, *, source=None, rotation=0, reader_options=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Make detector mask")
        self.resize(570, 225)
        self._project_root = str(project_root)
        self._source = source
        self._reader_options = dict(reader_options or ({} if source is None else source.options.get("read_image_kwargs", {})))
        self._rotation = int(rotation)
        self._closing = False
        self._worker = SingleWorkerOwner(self._run)
        self._identity = None
        layout = QtWidgets.QVBoxLayout(self)
        # Int's rows (Codex Stitch/Int reuse audit R3): the image, chosen with its 📁 and shown by name, and
        # the frame, a whole number from 0
        self._image_row = FormRow(label="Image", path=("Mask", "image"),
                                  value="" if source is None else str(source.uri), browse=True)
        self.source_label = self._image_row.editor
        self.source_label.setReadOnly(True)
        self.source_label.setToolTip("The original detector image or raw NeXus file the mask is drawn on.")
        self.choose = self._image_row.browse_button
        self._image_row.browseRequested.connect(lambda _path: self._choose())
        layout.addWidget(self._image_row)
        self._frame_row = FormRow(label="Frame", path=("Mask", "frame"), value="0", kind="int", minimum=0)
        self.frame = self._frame_row.editor
        layout.addWidget(self._frame_row)
        self._keep_only_row = FormRow(label="Keep only", path=("Mask", "keep_only"), value="")
        self._keep_only_row.set_purpose_tooltip(
            "Optional rectangle in the order row start, row stop, column start, column stop. "
            "Indices are zero-based. Stops are exclusive. Negative indices count from the end."
        )
        self.keep_only = self._keep_only_row.editor
        layout.addWidget(self._keep_only_row)
        self.status = QtWidgets.QLabel(_FRAME_NOTE)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QtWidgets.QHBoxLayout()
        self.launch = QtWidgets.QPushButton("Open mask editor")
        self.launch.clicked.connect(lambda: self.begin())
        self.save_mask = QtWidgets.QPushButton("Save mask")
        self.save_mask.setToolTip("Save the Keep only rectangle as a mask without opening the mask editor.")
        self.save_mask.clicked.connect(lambda: self.begin(draw=False))
        self.save_mask.setEnabled(False)
        self.keep_only.textChanged.connect(self._keep_only_changed)
        self.cancel = QtWidgets.QPushButton("Cancel")
        self.cancel.clicked.connect(self.close)
        buttons.addWidget(self.launch)
        buttons.addWidget(self.save_mask)
        buttons.addWidget(self.cancel)
        layout.addLayout(buttons)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._poll)

    def set_source_path(self, selected):
        from xrd_tools.core.scan import SourceSpec, SourceKind
        from xrd_tools.sources.registry import guess_source_kind
        kind = guess_source_kind(selected)
        if kind not in {SourceKind.IMAGE_FILE, SourceKind.NEXUS_STACK, SourceKind.EIGER_MASTER}:
            raise ValueError("Choose an original detector image or raw NeXus file")
        options = {key: value for key, value in self._reader_options.items()
                   if key in {"detector_shape", "detector", "raw_dtype", "raw_header_skip"}} if kind is SourceKind.IMAGE_FILE else {}
        self._source = SourceSpec(selected, kind, options=options)
        self.source_label.setText(str(selected))

    def _choose(self):
        from xdart.gui.widgets import file_dialogs
        picks = file_dialogs.browse(self, "Choose original detector image",
                                    file_filter=file_dialogs.DETECTOR_SOURCE_FILTER,
                                    current=str(getattr(self._source, "uri", "") or ""),
                                    fallback=str(self._project_root or ""))
        selected = picks[0] if picks else ""
        if selected:
            try:
                self.set_source_path(selected)
            except (TypeError, ValueError, OSError) as error:
                self.status.setText(str(error))

    @staticmethod
    def _run(request, cancelled, publish):
        import hashlib

        import tifffile

        from xrd_tools.io.image import read_image
        from xrd_tools.integrate.stitch_calibration import capture_calibration_frames
        from xdart.gui.tabs.scattering.contracts import SourceFileState
        from xdart.gui.tabs.scattering.experiment_authoring import (
            prepare_mask_request, run_mask, mask_leftover_warning, mask_terminal_result_valid,
        )
        from xdart.gui.tabs.scattering.operation_values import OperationIdentity
        source, frame, folder, _rotation, *mask_options = request
        keep_only, draw = mask_options if mask_options else (None, True)
        publish("Preparing mask image", 0, 1)
        rows = capture_calibration_frames(source, (frame,), folder, rotation=0, motor_names=())
        if cancelled.is_set():
            return None
        # The calibration capture writes float64 EDF. The exact-frame mask
        # authoring path accepts TIFF, and tifffile preserves all float64 pixels.
        captured = rows[0]
        image = Path(captured.image_path)
        before = SourceFileState.capture(image)
        pixels = read_image(image, preserve_dtype=True, exact_frame=True)
        with image.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (SourceFileState.capture(image) != before or digest != captured.image_sha256
                or pixels.shape != captured.shape):
            raise ValueError("The prepared mask frame changed before authoring")
        mask_image = image.with_suffix(".tiff")
        with mask_image.open("xb") as stream:
            tifffile.imwrite(stream, pixels, photometric="minisblack", metadata=None)
        del pixels
        mask_request = prepare_mask_request(str(mask_image), keep_only=keep_only, draw=draw)
        terminal = run_mask(mask_request, OperationIdentity(1), cancelled,
                            lambda *_args: None, lambda _identity: not cancelled.is_set())
        if not mask_terminal_result_valid(terminal, mask_request):
            raise ValueError("Mask editor did not return a qualified saved mask")
        if terminal.status.value == "cancelled":
            return None
        if terminal.status.value != "returned":
            raise ValueError(terminal.diagnostic or "Mask was not saved")
        return terminal.payload.request.final_path, mask_leftover_warning(terminal.payload)

    def _keep_only_indices(self):
        text = self.keep_only.text().strip()
        if not text:
            return None
        fields = text.split(",")
        if len(fields) != 4:
            raise ValueError(_KEEP_ONLY_FIELDS)
        try:
            return tuple(int(field) for field in fields)
        except ValueError as error:
            raise ValueError(_KEEP_ONLY_FIELDS) from error

    def _keep_only_changed(self):
        available = not self._closing and not self._worker.busy
        self._keep_only_row.setEnabled(available)
        try:
            keep_only = self._keep_only_indices()
        except ValueError as error:
            self.status.setText(str(error))
            self.launch.setEnabled(False)
            self.save_mask.setEnabled(False)
            return
        self.launch.setEnabled(available)
        self.save_mask.setEnabled(available and keep_only is not None)
        if self.status.text() == _KEEP_ONLY_FIELDS:
            self.status.setText(_FRAME_NOTE)

    def begin(self, *, draw=True):
        if self._worker.busy or self._closing:
            return
        try:
            keep_only = self._keep_only_indices()
        except ValueError as error:
            self.status.setText(str(error))
            return
        if not draw and keep_only is None:
            self.status.setText(_KEEP_ONLY_FIELDS)
            return
        if self._source is None or not self._project_root:
            self.status.setText("Choose a Project folder and an original detector image first.")
            return
        refusal = self._frame_row.refusal()
        if refusal:
            self.status.setText(f"Frame: {refusal}")
            return
        folder = str(Path(self._project_root) / "xdart_calibration" / "masks")
        frame = int(str(self._frame_row.current_value()).strip() or 0)
        request = (self._source, frame, folder, self._rotation, keep_only, draw)
        self._identity = self._worker.begin(request)
        if self._identity is not None:
            self._keep_only_changed()
            self.choose.setEnabled(False)
            self.frame.setEnabled(False)
            self.status.setText("Preparing original detector image…")
            self._timer.start()

    def _poll(self):
        update = self._worker.poll(self._identity)
        if update is None:
            if self._closing and self._worker.close().status is PageCleanup.CLEAN:
                self._timer.stop()
                super().close()
            return
        if update.progress is not None:
            self.status.setText(update.progress.stage)
        elif update.terminal is not None:
            self._timer.stop()
            self._keep_only_changed()
            self.choose.setEnabled(not self._closing)
            self.frame.setEnabled(not self._closing)
            terminal = update.terminal
            if terminal.status is OperationTerminalStatus.RETURNED and terminal.payload:
                path, warning = terminal.payload
                if warning:
                    _LOG.warning("Temporary folder left behind: %s", warning)
                self.status.setText(f"Saved: {path}" + (f"\n\n{warning}" if warning else ""))
                self.maskSaved.emit(path)
            else:
                self.status.setText(terminal.failure_message or "Mask editor closed without a saved mask")
            if self._closing:
                self.close()

    def active(self):
        return self._worker.busy

    def shutdown(self):
        self._closing = True
        receipt = self._worker.close()
        if receipt.status is PageCleanup.CLEAN:
            self._timer.stop()
        return receipt

    def closeEvent(self, event):
        receipt = self.shutdown()
        if receipt.status is PageCleanup.PENDING:
            self.status.setText("Closing mask editor…")
            self._timer.start()
            event.ignore()
        else:
            event.accept()
