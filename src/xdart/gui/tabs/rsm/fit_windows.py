"""RSM native axis lineouts in the same Peak Fit window used by Int and Stitch."""
from pathlib import Path

import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.analysis.snapshot_fit_host import FitTarget, SnapshotFitHost
from xdart.gui.pages.values import CloseReceipt, PageCleanup
from xdart.gui.widgets.controls_panel import FormRow, SectionCard
from xrd_tools.analysis.fit_snapshot import FitInputKey
from xrd_tools.analysis.fit_sources import rsm_brightest_spot, rsm_lineout_snapshot
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, AnalysisArtifactPayload
from xrd_tools.notebooks.inputs import SourceReference

#: the lineout's own sentence after Fit all's words, which say what it fits ("Fit all (12)", "Fit 3 selected":
#: ``fit_scope.fit_all_words``, FIT-ALL-SELECTION-1230)
LINEOUT_BATCH_DETAIL = ("Each result's lineout is read along this axis, through this point and at these widths, and "
                        "fitted with these settings; the trend follows its values against the result order, a scan "
                        "column or a typed value.")


class RSMLineoutWindow(QtWidgets.QDialog):
    """Select a native axis, through point and full bandwidths; extraction/fit runs on the shared host worker.

    Batch availability is chosen before the first ``show_result``; a later
    ``configure_batch`` updates its provider and project root. The provider
    receives immutable selection pairs and returns cheap FitTargets.
    Batch is unavailable until the page explicitly supplies that capability.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setModal(False)
        self.setObjectName('rsmLineoutWindow')
        self.setWindowTitle('RSM Lineout Fit')
        self._layout = QtWidgets.QVBoxLayout(self)
        # the lineout's rows head the fit's options column once the fit is mounted (RSM-FIT-WINDOWS-UI-1229 A2, his
        # "doesn't have to span the full width … the plots should take up the full height"), so the window holds
        # only the fit; a short title, so the column keeps its width, and the rest in its tooltip
        self.card = SectionCard('Recorded volume', self, collapsible=False)
        self.card.set_purpose_tooltip('A native lineout of the recorded linear volume: the voxel mean over ± full '
                                      "width / 2 across the other axes. The RSM main view's Set BG is not applied.")
        self.card.hide()  # until the fit's options column takes it
        self.rows = {}
        self._payload, self._name, self._generation = None, '', 0
        #: the shown result's brightest spot (native coordinates), found on the fit worker; None until then
        self._spot = None
        self.host = self.fit_dialog = None
        self._batch_provider, self._source_root = None, None
        #: the page's Fit all words (``words()``: the button's text and tip, FIT-ALL-SELECTION-1230), None: none
        self._batch_words = None
        #: the page's typed values, shared by its fit windows (item 11), applied when the host is built
        self._typed_store = None
        # the fit's display gets the width Int's own Peak Fit gives it (G3): no margins of this window's own
        self._layout.setContentsMargins(0, 0, 0, 0)

    def configure_batch(self, provider, source_root=None, words=None):
        if self.host is not None and (provider is None) != (self.host.batch is None):
            raise RuntimeError('Batch availability is chosen before the first show_result')
        changed = source_root != self._source_root
        self._batch_provider, self._source_root = provider, source_root
        self._batch_words = None if provider is None else words
        if self.host is not None:
            self.host.batch = None if provider is None else self.batch
            self.host.batch_words = self._batch_words
            self.host.refresh_batch_words()
            self.host.source_root = source_root
            self.fit_dialog.export_actions.source_root = source_root
            if changed:  # a held Fit all keeps its rows and its admitted Project (R1-F1, R2-F3)
                self._generation += 1
                self.host.forget_input()
                if self._payload is not None:
                    self._read()

    def _mount_host(self):
        if self.host is not None:
            return
        self.host = SnapshotFitHost('peak', self, current=self.current, scope=self.scope,
            batch=None if self._batch_provider is None else self.batch, source_root=self._source_root,
            batch_words=self._batch_words)
        if self._typed_store is not None:
            self.host.use_typed_store(self._typed_store)
        self.fit_dialog = self.host.dialog
        self.fit_dialog.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.fit_dialog.finished.connect(self.close)
        self._layout.addWidget(self.fit_dialog, 1)
        # the first card of the options column; it locks with the others while a Fit all runs (A2)
        self.fit_dialog.split.add_card(self.card, at=0)
        self.card.show()
        self.fit_dialog.split.open(self)  # the shared tool-window opening size (G3)

    def use_typed_store(self, store):
        """Share the page's typed values (one store for its fit windows, NEXT-1212-RSM-FITTING item 11)."""
        self._typed_store = store
        if self.host is not None:
            self.host.use_typed_store(store)

    def refresh_batch_words(self):
        """The page's highlight or list changed: Fit all says what it now fits (FIT-ALL-SELECTION-1230)."""
        if self.host is not None:
            self.host.refresh_batch_words()

    def show_result(self, name, payload):
        if type(payload) is not AnalysisArtifactPayload or payload.kind is not AnalysisArtifactKind.RSM:
            raise TypeError('lineout fitting requires an admitted RSM AnalysisArtifactPayload')
        if payload is self._payload and str(name) == self._name:
            return
        if self.host is not None:  # another result shown: a held Fit all keeps its rows (R2-F3)
            self.host.forget_input()
        self._payload, self._name = payload, str(name)
        self._spot = None
        self._generation += 1
        self.setWindowTitle(f'RSM Lineout Fit — {Path(str(name)).name}')
        names = tuple(name for name, _axis in payload.axes)
        if tuple(name[7:] for name in self.rows if name.startswith('center_')) != names:
            self.card.clear_rows()
            self.rows = {'axis': FormRow(label='Along axis', path=('lineout', 'axis'),
                                        value=names[0], kind='combo', choices=names)}
            self.rows['axis'].set_purpose_tooltip('The native axis the lineout runs along; the others are averaged '
                                                  'over their full widths')
            for axis in names:
                self.rows[f'center_{axis}'] = FormRow(label=f'Through {axis}', path=('lineout', f'center_{axis}'), value='')
                self.rows[f'center_{axis}'].set_purpose_tooltip(
                    f'The point the lineout passes through, in native {axis}; empty: the brightest spot')
                self.rows[f'width_{axis}'] = FormRow(label=f'Full width {axis}', path=('lineout', f'width_{axis}'), value='')
                self.rows[f'width_{axis}'].set_purpose_tooltip(
                    f'The full width averaged across {axis} (voxels within ± width / 2 of the point); empty: 3 bins; '
                    '0: a bin centre must match the point exactly')
            for row in self.rows.values():
                self.card.add_row(row)
                row.valueChanged.connect(self._edited)
                row.draftChanged.connect(self._draft_changed)
        self._show_defaults()
        self._mount_host()
        self._read()

    def _read(self):
        """Read the lineout, once its brightest spot is known: it is found on the fit worker first (a large volume takes
        a while), and the lineout is read after it."""
        if self._spot is not None:
            self.host.follow_input()
            return
        payload, generation = self._payload, self._generation
        self.host.prepare(lambda: rsm_brightest_spot(payload),
                          lambda spot: self._spot_found(payload, generation, spot), 'Finding the brightest spot…')

    def _spot_found(self, payload, generation, spot):
        if payload is not self._payload or generation != self._generation:
            return
        self._spot = tuple(float(values[index]) for (_name, values), index in zip(payload.axes, spot))
        self._show_defaults()
        self.host.follow_input()

    def _widths(self):
        """Each axis's default full width: three of its median steps (item 6, his "Brightest spot, 3-bin box")."""
        return tuple(3.0 * float(np.median(np.diff(values))) if len(values) > 1 else 0.0
                     for _name, values in self._payload.axes)

    def _show_defaults(self):
        """The empty rows' placeholders: the brightest spot (once found) and three bins."""
        for index, ((axis, _values), width) in enumerate(zip(self._payload.axes, self._widths())):
            centre = 'finding…' if self._spot is None else f'{self._spot[index]:.6g}'
            self.rows[f'center_{axis}'].editor.setPlaceholderText(f'Auto: brightest spot ({centre})')
            self.rows[f'width_{axis}'].editor.setPlaceholderText(f'Auto: 3 bins ({width:.6g})')

    def selection(self):
        if self._payload is None:
            raise ValueError('FIT_INPUT_UNAVAILABLE: select an RSM result')
        centre, width = [], []
        for index, ((name, _axis), default) in enumerate(zip(self._payload.axes, self._widths())):
            text = self.rows[f'center_{name}'].editor.text().strip()
            if not text and self._spot is None:
                raise ValueError('FIT_INPUT_LOADING: finding the brightest spot')
            centre.append(float(text) if text else self._spot[index])
            text = self.rows[f'width_{name}'].editor.text().strip()
            width.append(float(text) if text else default)
        if not np.isfinite((*centre, *width)).all() or any(value < 0 for value in width):
            raise ValueError('FIT_LINEOUT_INVALID: finite native points and nonnegative full bandwidths required')
        return (('axis', self.rows['axis'].current_value()), ('centre', tuple(centre)),
                ('width', tuple(width)), ('meaning', 'axis_lineout'))

    def current(self):
        if self._payload is None:
            return None
        payload, selection = self._payload, self.selection()
        path = self._name if Path(self._name).is_absolute() else payload.inspection.path
        key = FitInputKey(self._name, path, payload.result_fingerprint,
                          self._generation, selection=selection)
        values = dict(selection)
        reference = SourceReference(path, 'rsm_lineout', self._name,
            payload.result_fingerprint, payload.inspection.request_fingerprint,
            selection=selection[:3], original_path=path)
        return FitTarget(self._name, lambda: rsm_lineout_snapshot(payload, key, axis=values['axis'],
                         centre=values['centre'], width=values['width']), reference=reference)

    def scope(self):
        return None if self._payload is None else (
            self._name, self._payload.result_fingerprint, self.selection(), self._generation,
            tuple(target.label for target in self.batch()))

    def batch(self):
        return () if self._batch_provider is None else tuple(self._batch_provider(self.selection()))

    def _edited(self, *_args):
        if self.host is not None and self._payload is not None:  # a crop edit: a held Fit all keeps its rows (R2-F3)
            self.host.forget_input()
            self._read()

    def _draft_changed(self, *_args):
        if self.host is not None:
            self.host.forget_input()
            if self._payload is not None and self._spot is None:
                self._read()  # the brightest spot is still wanted

    @property
    def computing(self):
        return self.host is not None and self.host.computing

    def active(self):
        return self.host is not None and (self.computing or self.host.owner.running is not None)

    def release(self):
        self._payload = None
        self._generation += 1
        if self.host is not None:
            self.host.invalidate()

    def shutdown(self):
        self.release()
        return CloseReceipt(PageCleanup.CLEAN) if self.host is None else self.host.shutdown()

    def hideEvent(self, event):
        if not event.spontaneous():
            self.release()
        super().hideEvent(event)


__all__ = ['RSMLineoutWindow']
