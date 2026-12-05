"""Native RSM plane and box fits (NEXT-1212-RSM-FITTING) on Int's shared fit host, controls, scientific view, trend and
results table.

The window is a ``SnapshotFitHost`` window (its ``FitRunSurface``) with a region ``FitKind``: Fit current, Fit all with
Pause and Stop, the trend's typed values, Save CSV and the notebook exports are the host's, as in Int's Peak Fit; the
window owns its box (Start at the brightest spot or at the RSM page's Main view), its seeds and its comparison panels.
Only admitted RSM payloads enter it, every fit and every brightest-spot search of a whole volume runs on the host's
worker, and display Log never enters a request.
"""
import math
from pathlib import Path

import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.analysis.fit_export import FitExportActions
from xdart.gui.analysis.peak_fit_dialog import (
    FIT_ALL, FIT_CURRENT, STOP_TIP, pause_button, show_run, show_run_paused, show_run_stopping,
)
from xdart.gui.analysis.snapshot_fit_host import FitKind, FitTarget, SnapshotFitHost
from xdart.gui.tabs.scattering.advanced_editor import AdvancedDialog
from xdart.gui.tabs.scattering.results_table import ResultsTable
from xdart.gui.tabs.scattering.scientific_view import ScientificView
from xdart.gui.tabs.scattering.shell_values import (
    AxisProjection, KeyedImageProjection, KeyedPanelsProjection, RectRegion, ShellCommandKind,
)
from xdart.gui.tabs.scattering.tool_window import ToolWindowSplit
from xdart.gui.tabs.scattering.trend_view import TrendView
from xdart.gui.widgets.controls_panel import FormRow, RangeRow, SectionCard
from xdart.gui.widgets.retained_dialog import RetainedDialogKeyPolicy
from xrd_tools.analysis.fit_snapshot import FitInputKey
from xrd_tools.analysis.fit_sources import brightest_spot, rsm_brightest_spot, rsm_region_snapshot
from xrd_tools.analysis.fitting.region import CENTRE_AT_BOX_EDGE, MAX_POINTS
from xrd_tools.help_topics import diagnostic_words, next_step
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, AnalysisArtifactPayload
from xrd_tools.notebooks.inputs import SourceReference
from xrd_tools.notebooks.recipe import region_analyzer, region_fit_input
from xrd_tools.session.display_logic import PanelKey, PanelRole


_KEYS = tuple(PanelKey(PanelRole.SLICE_2D, name) for name in ('data', 'model', 'residual'))
#: data beside model, the residual below (item 7, his "Crowded panels"): each panel wide enough to read
_LAYOUT = ((_KEYS[0], _KEYS[1]), (_KEYS[2],))
_HEADERS = ('Parameter', 'Value', 'StdErr', 'Unit')
#: where the box starts (his "can i switch between the two if needed?")
BRIGHTEST, MAIN_VIEW = 'Brightest spot', 'Main view'
#: the profiles both windows fit (his "3-D profiles"), as the choice shows them and as a recipe records them
_PROFILES = (('Gaussian', 'gaussian'), ('Lorentzian²', 'lorentzian2'), ('pseudo-Voigt', 'pseudovoigt'))
#: scipy's words for a solve that stopped at its evaluation budget (FIT_EVALUATION_LIMIT)
_EVALUATION_LIMIT = 'maximum number of function evaluations'
_BATCH_TIP = ("Fit every result the RSM page lists at this box, each starting from the shown fit (else from these "
              "seeds); the trend plots each result against its place or its typed value.")
_BATCH_WAITS = "Fit all fits the RSM page's listed results: open this window from the RSM page to list them."
_STATUS_TIP = "Region fit status: the box loaded, a refusal with its next step, and the fit's result."


def _inside(values, low, high):
    """The bins of ``values`` within [low, high], as ``rsm_region_snapshot`` selects them."""
    values = np.asarray(values)
    return np.flatnonzero((values >= low) & (values <= high))


def _shrunk(counts, limit=MAX_POINTS):
    """``counts`` scaled down together until their product is within ``limit`` (each at least two)."""
    counts = [int(count) for count in counts]
    total = math.prod(counts)
    if total <= limit:
        return tuple(counts)
    scale = (limit / total) ** (1 / len(counts))
    shrunk = [max(2, int(count * scale)) for count in counts]
    while math.prod(shrunk) > limit and max(shrunk) > 2:
        shrunk[shrunk.index(max(shrunk))] -= 1
    return tuple(shrunk)


def _cube(sizes, limit=MAX_POINTS):
    """The largest box of equal counts within ``limit``, each at most its axis's size (item 5: 46³ in 3-D)."""
    side = max(sizes)
    while side > 2 and math.prod(min(size, side) for size in sizes) > limit:
        side -= 1
    return tuple(min(size, side) for size in sizes)


def _about(centre, count, size):
    """The first and last of ``count`` bins about bin ``centre``, clipped to the axis and extended to the other side at
    an edge."""
    # half below and half above the centre bin, an even count's extra bin below (``count // 2`` below an integer
    # centre); never Python's round, whose half-to-even moves the box a bin with the centre's parity
    first = int(np.clip(math.floor(centre - count / 2 + 0.5), 0, size - count))
    return first, first + count - 1


def _explained(message):
    """``message`` with its leading code's next step (item 9), once."""
    message = str(message)
    step = next_step(message.split(':', 1)[0].strip())
    return f'{message}\n{step}' if step and step not in message else message


class _RegionKind(FitKind):
    """A region window's fits on the shared host (item 10): the public region analyzer and its input conversion, one
    with the notebook's replay, on the worker; the window's comparison panels, parameter rows and status on the GUI
    thread."""

    def __init__(self, ndim):
        self.tool = f'region{ndim}d'

    def analyzer(self, settings, cancel, sequential):
        return region_analyzer(self.tool, settings, cancel_token=cancel)

    def prepare(self, snapshot):
        return region_fit_input(self.tool, snapshot)

    def drawable(self, outcome):
        return getattr(getattr(outcome, 'result', None), 'payload', None) is not None

    def settings(self, host, action):
        return host.dialog.run_settings(action)

    def batch_export(self, host, settings):
        # a region run's notebook replays the run: its settings are the run's, seeds from the shown fit (B4)
        return settings

    def show_trace(self, host):
        host.dialog.show_input()

    def show_fitted_input(self, host, snapshot):
        """Nothing before the fit: ``draw`` shows a running Fit all's input with its fit."""

    def draw(self, host, outcome):
        host.dialog.paint(outcome)

    def show_rows(self, host, result):
        host.dialog.show_parameters(result)

    def show_details(self, host, result):
        host.dialog.show_parameters(result)

    def outcome_status(self, outcome):
        """A fit's status (item 9): a refusal or an unconverged solve leads with its code and next step; a fit without
        the result's metric says which values are missing and how to get them."""
        payload = getattr(getattr(outcome, 'result', None), 'payload', None)
        if payload is None:
            return _explained(outcome.message or 'Fit refused')
        diagnostics = payload.diagnostics
        message = str(diagnostics.message or '')
        if not diagnostics.success and _EVALUATION_LIMIT in message:
            return f'FIT_EVALUATION_LIMIT: {message}\n{next_step("FIT_EVALUATION_LIMIT")}'
        uncertainty = str(diagnostics.uncertainty or '')
        if uncertainty.startswith(CENTRE_AT_BOX_EDGE):  # told apart from other parameters at a bound
            return f'{uncertainty}.\n{next_step(CENTRE_AT_BOX_EDGE)}'
        text = 'Fit complete' if outcome.ok else f'Fit did not converge: {message}'
        reason = str(payload.physical_reason or '')
        if reason:
            code = reason.split(':', 1)[0].strip()
            words = diagnostic_words(code)
            text += f'. {code}: {words}' if words != code else f'. {reason}'
        return text

    def explain(self, message):
        return _explained(message)


class RegionFitWindow(RetainedDialogKeyPolicy, QtWidgets.QDialog):
    """A 2-D (plane) or 3-D (box) region fit on the shared fit host. Its RSM page gives it the admitted result
    (``show_result``), its Main view (``set_main_view``) and its result list for Fit all (``configure_batch``)."""

    def __init__(self, parent=None, ndim=2):
        if ndim not in (2, 3):
            raise ValueError('a region fit is 2-D or 3-D')
        super().__init__(parent)
        self.ndim = ndim
        self.setModal(False)
        self.setObjectName(f'region{ndim}DFitWindow')
        self.setWindowTitle(f'{ndim}-D Region Fit')
        self._payload, self._name, self._generation = None, '', 0
        #: the shown result's brightest voxel (indices), found on the worker; whether the box is set for the result
        self._spot, self._ready = None, False
        #: the RSM page's Main view: ({axis: (low, high)}, its slice indices or None, the result it shows or None)
        self._main_view = None
        #: what the last Main view set here (``_main_key``): an unchanged view (a slice step on another axis, a
        #: repeated presentation) leaves the box, any edit of it and the shown fit as they are
        self._applied_main = None
        #: what the page sent during a Fit all ('batch': its results and Project; 'result': the result it shows),
        #: taken once the run ends: a browse or a Project edit never drops a running Fit all
        self._pending = {}
        #: what the status says of the box as it is loaded (a Main view shrunk to the cap)
        self._note = ''
        self._display_index = -1
        self._log_scale, self._color_map = False, 'Default'
        self._running = False
        #: a Fit all's seeds, frozen from the shown fit when it started (his "From the current fit")
        self._run_seeds = None
        self._crop_spot_cache = (None, None)
        self._batch_provider = None
        #: the host's Source card: a region window has none
        self.source_row = None
        self.rows, self.range_rows, self.seed_rows = {}, {}, []
        outer = QtWidgets.QVBoxLayout(self)
        self.split = ToolWindowSplit(self, name=f'region{ndim}dFit')
        self._build_options()
        self._build_displays()
        outer.addWidget(self.split, 1)
        actions = QtWidgets.QHBoxLayout()
        actions.setSpacing(7)
        self.advanced_btn = QtWidgets.QPushButton('Advanced…')
        self.advanced_btn.setToolTip("Each component's starting centre, FWHM and height (native coordinates); empty: "
                                     "from the data.")
        self.advanced_btn.clicked.connect(self.advanced.show)
        self.fit_button = self.fit_btn = QtWidgets.QPushButton(FIT_CURRENT)
        self.fit_button.setObjectName(f'region{ndim}dFitGo')
        self.fit_button.setToolTip('Fit the box of the shown result with these settings.')
        self.fit_button.clicked.connect(self.fit)
        self.batch_btn = QtWidgets.QPushButton(FIT_ALL)
        self.batch_btn.clicked.connect(self._batch_clicked)
        self.pause_btn = pause_button(self)
        for button in (self.advanced_btn, self.fit_button, self.batch_btn):
            button.setAutoDefault(False)
        actions.addWidget(self.advanced_btn)
        actions.addStretch(1)
        actions.addWidget(self.fit_button)
        actions.addWidget(self.pause_btn)
        actions.addWidget(self.batch_btn)
        outer.addLayout(actions)
        self.status = QtWidgets.QLabel('')
        self.status.setObjectName(f'region{ndim}dFitStatus')
        self.status.setWordWrap(True)
        self.status.setToolTip(_STATUS_TIP)
        outer.addWidget(self.status)
        self.trend.messageChanged.connect(self.status.setText)
        self.export_actions = FitExportActions(self, tool=f'region{ndim}d', snapshot=lambda: self.host.snapshot,
                                               settings=self.export_settings)
        self.host = SnapshotFitHost(f'region{ndim}d', self, current=self.current, scope=self.scope, dialog=self,
                                    adapter=_RegionKind(ndim), trend_columns=True)
        self.export_actions.export = self.host._export
        self.trend.save.clicked.disconnect()
        self.trend.save.clicked.connect(self.host._choose_csv)
        self._sync_batch_button()
        self.split.open(self)
        # the options keep their width as the window grows and the panels take the rest (G1: each plot at least 250 px
        # wide at his 1400 px; growing both halves gave the data and model plots 193 px)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)

    # ---- layout ----

    def _build_options(self):
        card = self.card = SectionCard(f'{self.ndim}-D Region Fit — recorded volume', collapsible=False)
        card.set_purpose_tooltip("The box fitted, where it starts and the model, in the native coordinates of the "
                                 "recorded linear volume; the RSM main view's Set BG is not applied.")
        card.set_help_topic('region-fit.box')
        self._add('start', FormRow(label='Start at', path=('region', 'start'), value=BRIGHTEST, kind='combo',
                                   choices=(BRIGHTEST, MAIN_VIEW)), 'region-fit.start',
                  "Brightest spot: the box about the result's brightest spot. Main view: the box and slice the RSM "
                  "page shows (shrunk about its centre to the point cap when larger).")
        plane_tip = ("The axis normal to the fitted plane; Slice index chooses the plane." if self.ndim == 2 else
                     "The axis normal to the slice the panels show (presentation only: the fit is the whole box).")
        self._add('plane', FormRow(label='Plane normal', path=('region', 'plane'), value='', kind='combo',
                                   choices=()), 'region-fit.box', plane_tip)
        if self.ndim == 2:
            self._add('index', FormRow(label='Slice index', path=('region', 'index'), value='0', kind='int',
                                       minimum=0), 'region-fit.box',
                      "The bin along the plane normal that the plane is cut at (from 0).")
        # the box's rows, one per axis, as the shown result names them (``_build_axes``)
        self._box = QtWidgets.QWidget()
        self._box_layout = QtWidgets.QVBoxLayout(self._box)
        self._box_layout.setContentsMargins(0, 0, 0, 0)
        self._box_layout.setSpacing(5)
        card.add_row(self._box)
        self._add('components', FormRow(label='Components', path=('region', 'components'), value='1', kind='int',
                                        minimum=1, maximum=3), 'region-fit.components',
                  "How many peaks the box holds (one to three); each after the first needs its centre under "
                  "Advanced….")
        self._add('profile', FormRow(label='Profile', path=('region', 'profile'), value='gaussian', kind='combo',
                                     choices=tuple(value for _label, value in _PROFILES),
                                     choice_labels={value: label for label, value in _PROFILES}),
                  'region-fit.profile', "Each peak's shape: Gaussian, Lorentzian² (a squared Lorentzian, for short-"
                  "range order) or pseudo-Voigt.")
        self._add('background', FormRow(label='Background', path=('region', 'background'), value='linear',
                                        kind='combo', choices=('linear', 'constant', 'none')),
                  'region-fit.background', "The background under the peaks: a plane (linear), a constant, or none.")
        self._add('use_uncertainties', FormRow(label='Use uncertainties', path=('region', 'use_uncertainties'),
                                               value=False, kind='bool'), 'region-fit.weighting',
                  "Weight each voxel by the result's recorded uncertainty; off: every voxel counts equally.")
        self.split.add_card(card)
        self.batch_card = SectionCard('Fit all', collapsible=False)
        self.batch_card.set_purpose_tooltip("What Fit all plots each listed result against in the trend.")
        self.batch_card.set_help_topic('region-fit.batch')
        self.split.add_card(self.batch_card)
        self.advanced = AdvancedDialog(self, title=f'Advanced — {self.ndim}-D Region Fit',
                                       object_name=f'region{self.ndim}dFitAdvanced')
        for component in range(3):
            rows = tuple(FormRow(label=label, path=('region', f'p{component + 1}_{name}'), value='')
                         for name, label in (('center', 'Native centre'), ('fwhm', 'Initial FWHM'),
                                             ('height', 'Initial height')))
            tips = (f"Component p{component + 1}'s starting centre, one native coordinate per fitted axis"
                    + ("; empty: the brightest spot in the box" if not component else " (required)"),
                    f"Component p{component + 1}'s starting FWHM along each fitted axis; empty: from the data",
                    f"Component p{component + 1}'s starting height; empty: from the data")
            for row, tip in zip(rows, tips):
                row.set_purpose_tooltip(tip)
                row.set_help_topic('region-fit.components', button=True)
                row.valueChanged.connect(lambda *_args: self._input_changed())
                row.draftChanged.connect(self._draft_changed)
            self.advanced.add_group(f'Component p{component + 1}', rows)
            self.seed_rows.append(rows)
        self.seed_rows[0][0].editor.setPlaceholderText('Auto: the brightest spot in the box')

    def _add(self, name, row, topic, tip):
        row.set_purpose_tooltip(tip)
        row.set_help_topic(topic, button=True)
        self.card.add_row(row)
        self.rows[name] = row
        if isinstance(row.editor, QtWidgets.QComboBox):
            # programmatic picks too (a page or a test choosing Main view): the window follows any change of its own
            # choices; the row's own commit is for a user's pick only
            row.editor.currentIndexChanged.connect(lambda _index, name=name: self._option_changed(name))
        else:
            row.valueChanged.connect(lambda *_args, name=name: self._option_changed(name))
            row.draftChanged.connect(self._draft_changed)
        return row

    def _build_displays(self):
        self.view = ScientificView()
        self.view.setObjectName(f'region{self.ndim}dFitView')
        self.view.set_hidden_tools('norm', 'background', 'raw', 'raw_pane', 'slice', 'phases')
        self.view.commandRequested.connect(self._view_command)
        self.view.keyedRegionChanged.connect(self._region_changed)
        self.split.add_display(self.view, 1)
        # item 8: the results table and the trend in the options column, under the card, so the panels take the
        # window's whole height (G1 at 1400 x 1000: 275 x 290 px each, against 347 x 150 under the view); a run
        # leaves them usable (the mid-run Save CSV)
        self.table = ResultsTable(_HEADERS, None, name=f'region{self.ndim}dFitTable', max_height=160)
        self.trend = TrendView(None, name=f'region{self.ndim}dFitTrend', x_label='Result',
                               x_name='result', save_title='Save region fit parameters',
                               save_name='region_fit_params.csv')
        self.split.add_card(self.table, locks=False)
        self.split.add_card(self.trend, locks=False)

    def _build_axes(self, payload):
        """The plane choices and one box row per axis, for ``payload``'s axes."""
        names = tuple(name for name, _values in payload.axes)
        editor = self.rows['plane'].editor
        if tuple(editor.itemText(i) for i in range(editor.count())) != names:
            current = editor.currentText()
            editor.blockSignals(True)
            editor.clear()
            editor.addItems(names)
            editor.setCurrentText(current if current in names else names[-1])
            editor.blockSignals(False)
        if tuple(self.range_rows) != names:
            for row in self.range_rows.values():
                self._box_layout.removeWidget(row)
                row.deleteLater()
            self.range_rows = {}
            for name in names:
                row = RangeRow(label=f'{name} range', low={'path': ('region', 'box', name, 'low'), 'value': ''},
                               high={'path': ('region', 'box', name, 'high'), 'value': ''}, display_significant=6)
                row.set_help_topic('region-fit.box', button=True)
                row.valueChanged.connect(lambda *_args: self._input_changed())
                row.draftChanged.connect(self._draft_changed)
                self._box_layout.addWidget(row)
                self.range_rows[name] = row
            self.split.align_labels()
        for name, values in payload.axes:
            self.range_rows[name].set_values(float(np.min(values)), float(np.max(values)))
        self._sync_plane()

    def _sync_plane(self):
        """A plane's normal takes no range (its Slice index cuts the plane); every other axis does."""
        plane = self._plane()
        for name, row in self.range_rows.items():
            normal = self.ndim == 2 and name == plane
            row.setEnabled(not normal)
            row.set_purpose_tooltip(
                f"The plane's normal: Slice index cuts the plane, so this range is not used." if normal else
                f"The native {name} range of the box: every bin within it is fitted (shown to six significant digits; "
                "an unedited bound keeps its exact value).")

    # ---- the box ----

    def _plane(self):
        return self.rows['plane'].current_value()

    def _start(self):
        return self.rows['start'].current_value()

    def _fitted_names(self):
        names = [name for name, _values in self._payload.axes]
        return names if self.ndim == 3 else [name for name in names if name != self._plane()]

    def _set_index(self, index):
        self.rows['index'].editor.setText(str(int(index)))

    def _find_spot(self):
        """Find the shown result's brightest spot on the worker, then set the box about it and read it."""
        payload, generation = self._payload, self._generation
        self.host.prepare(lambda: rsm_brightest_spot(payload),
                          lambda spot: self._spot_found(payload, generation, spot), 'Finding the brightest spot…')

    def _spot_found(self, payload, generation, spot):
        if payload is not self._payload or generation != self._generation or self._start() != BRIGHTEST:
            return
        self._spot = tuple(int(index) for index in spot)
        self._apply_start()
        self.host.follow_input()

    def _apply_start(self):
        """Set the box (and a plane's slice) from Start at (item 5, his "Brightest spot, 3-bin box" and "can i switch
        between the two if needed?"): about the brightest spot, the whole plane, or the largest cube within the point
        cap; or the Main view's box and slice, shrunk about its centre to the cap and said so."""
        payload = self._payload
        names = [name for name, _values in payload.axes]
        coordinates = {name: np.asarray(values, dtype=float) for name, values in payload.axes}
        bounds = {name: (float(np.min(values)), float(np.max(values))) for name, values in coordinates.items()}
        fitted, note = self._fitted_names(), ''
        if self._start() == MAIN_VIEW:
            view, indices, result = self._main_view if self._main_view is not None else ({}, None, None)
            if result is not None and result != self._name:  # the page's view of another result
                view, indices = {}, None
            if not view:
                note = 'Main view: the RSM page has shown no view yet, so the box is the whole volume.'
            for name, (low, high) in view.items():
                if name in bounds:
                    bounds[name] = (float(low), float(high))
            if self.ndim == 2 and indices is not None:
                self._set_index(indices[names.index(self._plane())])
            counts = [_inside(coordinates[name], *bounds[name]).size for name in fitted]
            if math.prod(counts) > MAX_POINTS and min(counts) >= 2:
                shrunk = _shrunk(counts)
                for name, count in zip(fitted, shrunk):
                    kept = _inside(coordinates[name], *bounds[name])
                    first, last = _about((kept[0] + kept[-1]) / 2, count, coordinates[name].size)
                    bounds[name] = tuple(sorted((float(coordinates[name][first]), float(coordinates[name][last]))))
                note = (f"Main view: the RSM page's box holds {math.prod(counts):,} points, over the {MAX_POINTS:,} a "
                        f"region fit takes, so it is shrunk about its centre to {' × '.join(map(str, shrunk))} bins.")
        else:
            spot = dict(zip(names, self._spot))
            if self.ndim == 2:
                self._set_index(spot[self._plane()])
            sizes = [coordinates[name].size for name in fitted]
            box = _cube(sizes)
            if self.ndim == 2 and math.prod(sizes) <= MAX_POINTS:
                box = tuple(sizes)  # a plane within the cap is fitted whole
            elif self.ndim == 2:
                note = (f"Brightest spot: the plane holds {math.prod(sizes):,} points, over the {MAX_POINTS:,} a "
                        f"region fit takes, so the box is {' × '.join(map(str, box))} bins about the spot.")
            for name, count in zip(fitted, box):
                first, last = _about(spot[name], count, coordinates[name].size)
                bounds[name] = tuple(sorted((float(coordinates[name][first]), float(coordinates[name][last]))))
        for name in names:
            self.range_rows[name].set_values(*bounds[name])
        self._note, self._ready, self._display_index = note, True, -1
        self._applied_main = self._main_key(self._main_view) if self._start() == MAIN_VIEW else None

    def _main_key(self, main_view):
        """What ``main_view`` sets in this window: its box and a plane's own slice index (a 3-D box takes no index),
        for the result shown; None for no view or another result's."""
        if main_view is None or self._payload is None:
            return None
        view, indices, result = main_view
        if result is not None and result != self._name:
            return None
        index = None
        if self.ndim == 2 and indices is not None:
            index = indices[[name for name, _values in self._payload.axes].index(self._plane())]
        return tuple(sorted(view.items())), index

    def _follow_main_view(self):
        """A window on Main view takes a changed Main view of the result it shows."""
        result = None if self._main_view is None else self._main_view[2]
        if (self._payload is not None and self._start() == MAIN_VIEW and result in (None, self._name)
                and self._main_key(self._main_view) != self._applied_main):
            self._apply_start()
            self._input_changed()

    def set_main_view(self, bounds, indices=None, result=None):
        """The RSM page's Main view: its box ``((axis, (low, high)), ...)``, its slices' ``indices`` (one per axis; a
        plane takes its normal's) and the result it shows (None: whichever this window shows). A window on Main view
        showing that result follows a change of it; during a Fit all, once the run ends."""
        self._main_view = ({str(name): (float(low), float(high)) for name, (low, high) in bounds},
                           None if indices is None else tuple(int(index) for index in indices),
                           None if result is None else str(result))
        if not self._running:
            self._follow_main_view()

    def selection(self):
        """The box (every axis's native bounds) and, for a plane, its normal and the normal's coordinate at Slice index:
        a recipe replays the plane by that coordinate, so another result's grid takes its own nearest plane."""
        if self._payload is None:
            raise ValueError('FIT_INPUT_UNAVAILABLE: select an RSM result')
        if not self._ready:
            raise ValueError('FIT_INPUT_LOADING: finding the brightest spot')
        bounds = []
        for name, row in self.range_rows.items():
            try:
                low, high = (float(text) for text in row.values())
            except ValueError:
                low = high = math.nan
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f'FIT_REGION_BOUNDS_INVALID: enter two increasing finite {name} bounds')
            bounds.append((name, (low, high)))
        selection = (('bounds', tuple(bounds)),)
        if self.ndim == 2:
            plane = self._plane()
            axis = dict(self._payload.axes)[plane]
            text = self.rows['index'].editor.text().strip()
            try:
                index = int(text)
            except ValueError:
                index = -1
            if not 0 <= index < len(axis):
                raise ValueError(f'FIT_SLICE_INDEX_INVALID: {plane} has bins 0 to {len(axis) - 1}, not {text or "none"}.'
                                 f'\n{next_step("FIT_SLICE_INDEX_INVALID")}')
            selection += (('plane', plane), ('coordinate', float(axis[index])))
        return selection

    def _admission(self, selection):
        """Why the box cannot be fitted ('' : it can), said with its counts and next step (item 9)."""
        bounds = dict(dict(selection)['bounds'])
        coordinates = dict(self._payload.axes)
        fitted = self._fitted_names()
        counts = [_inside(coordinates[name], *bounds[name]).size for name in fitted]
        for name, count in zip(fitted, counts):
            if count < 2:
                return (f'FIT_REGION_EMPTY: the box holds {count} {name} bin{"" if count == 1 else "s"}; a region fit '
                        f'needs at least two along each axis.\n{next_step("FIT_REGION_EMPTY")}')
        total = math.prod(counts)
        if total > MAX_POINTS:
            shrunk = _shrunk(counts)
            return (f"FIT_REGION_POINT_LIMIT: the box holds {total:,} points ({' × '.join(map(str, counts))}); a region "
                    f"fit takes at most {MAX_POINTS:,}. Narrow it about its centre to about "
                    f"{' × '.join(map(str, shrunk))} bins ({math.prod(shrunk):,} points).\n"
                    f'{next_step("FIT_REGION_POINT_LIMIT")}')
        return ''

    def _crop_spot(self):
        """The brightest spot inside the box (item 5: a Main view box that misses the result's brightest spot seeds at
        its own), in native coordinates; computed once per box."""
        selection = self.selection()
        key = (self._generation, selection)
        if self._crop_spot_cache[0] == key:
            return self._crop_spot_cache[1]
        chosen = dict(selection)
        bounds = dict(chosen['bounds'])
        axes = list(self._payload.axes)
        slices, kept = [slice(None)] * len(axes), []
        for position, (name, values) in enumerate(axes):
            values = np.asarray(values, dtype=float)
            if name == chosen.get('plane'):
                slices[position] = int(np.argmin(np.abs(values - chosen['coordinate'])))
                continue
            found = _inside(values, *bounds[name])
            if not found.size:
                raise ValueError(f'FIT_REGION_EMPTY: no {name} bin lies in the box.\n{next_step("FIT_REGION_EMPTY")}')
            slices[position] = slice(int(found[0]), int(found[-1]) + 1)
            kept.append((values, int(found[0])))
        crop = np.asarray(self._payload.intensity[tuple(slices)], dtype=float)
        spot = tuple(float(values[first + index]) for (values, first), index in zip(kept, brightest_spot(crop)))
        self._crop_spot_cache = (key, spot)
        return spot

    # ---- settings ----

    def fit_settings(self):
        return {'background': self.rows['background'].current_value(),
                'profile': self.rows['profile'].current_value(),
                'use_uncertainties': bool(self.rows['use_uncertainties'].current_value())}

    @staticmethod
    def _numbers(text, names, what, component):
        try:
            values = tuple(float(part) for part in str(text).replace(',', ' ').split())
        except ValueError:
            values = ()
        if len(values) != len(names) or not np.isfinite(values).all():
            raise ValueError(f'FIT_SEED_INVALID: enter the {what} of p{component + 1} as {len(names)} finite native '
                             f'coordinates ({", ".join(names)})')
        return values

    def _seeds(self):
        """The seeds these rows give, ``(id, centre, FWHMs or None, height or None)`` each; the first centre, when
        empty, the brightest spot in the box with its FWHM from the data (item 5)."""
        names = self._fitted_names()
        try:
            count = int(self.rows['components'].editor.text())
        except ValueError:
            count = 0
        if not 1 <= count <= 3:
            raise ValueError('FIT_COMPONENT_LIMIT: use one to three components')
        seeds = []
        for component, (centre_row, fwhm_row, height_row) in enumerate(self.seed_rows[:count]):
            text = centre_row.editor.text().strip()
            if text:
                centre = self._numbers(text, names, 'centre', component)
            elif component:
                raise ValueError(f'FIT_SEED_REQUIRED: enter the native centre of p{component + 1} under Advanced…')
            else:
                centre = self._crop_spot()
            text = fwhm_row.editor.text().strip()
            fwhm = self._numbers(text, names, 'FWHM', component) if text else None
            text = height_row.editor.text().strip()
            height = None
            if text:
                try:
                    height = float(text)
                except ValueError:
                    height = math.nan
                if not math.isfinite(height):
                    raise ValueError(f'FIT_SEED_INVALID: enter the height of p{component + 1} as a finite number')
            seeds.append((f'p{component + 1}', centre, fwhm, height))
        return tuple(seeds)

    def _shown_seeds(self):
        """Seeds from the shown fit (his "From the current fit"): each component's fitted centre and FWHMs, its height
        from each result's own data; None when no usable fit is shown."""
        shown, names = self.outcome, self._fitted_names() if self._payload is not None else ()
        if shown is None:
            return None
        seeds = []
        for number, component in enumerate(shown.components, 1):
            try:
                centre = tuple(float(item.value) for item in component.center)
                fwhm = tuple(float(item.value) for item in component.central_fwhm)
            except (TypeError, ValueError):
                return None
            if len(centre) != len(names) or not np.isfinite(centre).all():
                return None
            usable = len(fwhm) == len(names) and np.isfinite(fwhm).all() and min(fwhm) > 0
            seeds.append((str(getattr(component, 'id', f'p{number}')), centre, fwhm if usable else None, None))
        return tuple(seeds)

    def run_settings(self, action):
        """The host's settings for ``action`` (its ``FitKind.settings``): the options and the seeds, a running Fit all's
        those it started from."""
        settings = self.fit_settings()
        seeds = self._run_seeds if action == 'batch' and self._run_seeds is not None else self._seeds()
        settings['seeds'] = tuple(seeds)
        return tuple(sorted(settings.items()))

    def export_settings(self):
        return dict(self.run_settings('export'))

    # ---- the host's input ----

    def current(self):
        if self._payload is None:
            return None
        selection = self.selection()
        refusal = self._admission(selection)
        if refusal:
            raise ValueError(refusal)
        payload = self._payload
        path = self._name if Path(self._name).is_absolute() else payload.inspection.path
        key = FitInputKey(self._name, path, payload.result_fingerprint, self._generation, selection=selection)
        reference = SourceReference(path, 'rsm_region', self._name, payload.result_fingerprint,
                                    payload.inspection.request_fingerprint, selection=selection, original_path=path)
        chosen = dict(selection)
        return FitTarget(self._name, lambda: rsm_region_snapshot(payload, key, bounds=chosen['bounds'],
                         plane=chosen.get('plane'), coordinate=chosen.get('coordinate')), reference=reference)

    def scope(self):
        return None if self._payload is None else (
            self._name, self._payload.result_fingerprint, self.selection(), self._generation,
            tuple(target.label for target in self.batch()))

    def batch(self):
        return () if self._batch_provider is None else tuple(self._batch_provider(self.selection()))

    def use_typed_store(self, store):
        """Share the page's typed values (one store for its fit windows, item 11)."""
        self.host.use_typed_store(store)

    def configure_batch(self, provider, source_root=None):
        """The RSM page's results for Fit all (``provider(selection)`` returns cheap ``FitTarget``s, None: no Fit all)
        and its Project, the notebooks' data root. During a Fit all, taken once the run ends."""
        if self._running:
            self._pending['batch'] = (provider, source_root)
            return
        changed = source_root != self.host.source_root
        self._batch_provider = provider
        self.host.batch = None if provider is None else self.batch
        self.source_root = source_root
        self._sync_batch_button()
        if changed and self._ready:  # a held Fit all keeps its rows and its admitted Project (R1-F1, R2-F3)
            self._input_changed()

    @property
    def source_root(self):
        return self.host.source_root

    @source_root.setter
    def source_root(self, value):
        self.host.source_root = value
        self.export_actions.source_root = value

    def show_result(self, name, payload):
        if type(payload) is not AnalysisArtifactPayload or payload.kind is not AnalysisArtifactKind.RSM:
            raise TypeError('region fitting requires an admitted RSM AnalysisArtifactPayload')
        if payload is self._payload and str(name) == self._name:
            self._pending.pop('result', None)
            return
        if self._running:  # a running Fit all goes on; the window moves to the page's result when it ends
            self._pending['result'] = (name, payload)
            return
        self.host.forget_input()  # another result: a held Fit all keeps its rows (R2-F3)
        self._payload, self._name = payload, str(name)
        self._generation += 1
        self._spot, self._ready, self._note, self._display_index = None, False, '', -1
        self.setWindowTitle(f'{self.ndim}-D Region Fit — {Path(str(name)).name}')
        self._build_axes(payload)
        if self._start() == MAIN_VIEW:
            self._apply_start()
            self.host.follow_input()
        else:
            self._find_spot()

    @property
    def outcome(self):
        """The fit shown (a ``RegionFitOutcome``), or None."""
        shown = self.host.shown_outcome
        return None if shown is None else getattr(shown.result, 'payload', None)

    @property
    def computing(self):
        return self.host.computing

    def active(self):
        return self.host.computing or self.host.owner.running is not None

    def fit(self):
        self.host._action('fit', None)

    def export_to(self, path):
        """Export the notebook now: a held Fit all run's, else the current box's (scripts and tests; the buttons
        export on the worker)."""
        try:
            written = self.host.export_to(path)
        except (ValueError, OSError) as error:
            self.status.setText(_explained(error))
            return None
        self.status.setText(f'Exported {written}')
        return written

    def export_csv(self, path):
        self.host.export_csv(path)

    # ---- edits ----

    def _option_changed(self, name):
        if name == 'start':
            self._start_changed()
            return
        if self._payload is None:
            return
        if name == 'plane':
            self._sync_plane()
            if self.ndim == 3:  # presentation only: the fit and its input stay
                self._display_index = -1
                self._repaint()
                return
            if self._ready and self._start() == BRIGHTEST and self._spot is not None:
                names = [axis for axis, _values in self._payload.axes]
                self._set_index(self._spot[names.index(self._plane())])
            elif self._ready and self._main_view is not None and self._main_view[1] is not None:
                names = [axis for axis, _values in self._payload.axes]
                self._set_index(self._main_view[1][names.index(self._plane())])
        self._input_changed()

    def _start_changed(self):
        if self._payload is None:
            return
        self._note = ''
        if self._start() == BRIGHTEST and self._spot is None:
            self.host.forget_input()
            self._ready = False
            self._find_spot()
            return
        self._apply_start()
        self._input_changed()

    def _input_changed(self):
        """The box, the slice or a setting changed: the shown fit goes (a held Fit all keeps its rows, R2-F3) and the
        box is read again."""
        if self._payload is None or not self._ready:
            return
        self.host.forget_input()
        self.host.follow_input()

    def _draft_changed(self, *_args):
        if self._payload is not None and self._ready:
            self.host.forget_input()

    def _region_changed(self, _key, region):
        """The rectangle dragged on the data panel (R2-F5): its bounds become the box rows' exact values."""
        if region is None or self.ndim != 2 or self._running or self._payload is None:
            return
        for name, bounds in ((region.x_axis[0], region.x), (region.y_axis[0], region.y)):
            if name in self.range_rows:
                self.range_rows[name].set_values(*bounds)
        self._input_changed()

    def _view_command(self, command):
        if command.kind is ShellCommandKind.SET_PANEL_INDEX and self.ndim == 3:
            self._display_index = int(command.value)
        elif command.kind is ShellCommandKind.SET_LOG_SCALE:
            self._log_scale = bool(command.value)
        elif command.kind is ShellCommandKind.SET_COLOR_MAP:
            self._color_map = str(command.value)
        else:
            return
        self._repaint()

    # ---- the run surface (FitRunSurface) ----

    def _batch_clicked(self):
        if not self._running:  # Fit all starts from the shown fit (his "From the current fit"), else these seeds
            self._run_seeds = self._shown_seeds()
        self.host._batch()

    def _sync_batch_button(self):
        if self._running:
            self.batch_btn.setEnabled(not getattr(self, '_stopping', False))
            self.batch_btn.setToolTip(STOP_TIP)
            return
        available = self._batch_provider is not None
        self.batch_btn.setEnabled(available)
        self.batch_btn.setToolTip(_BATCH_TIP if available else _BATCH_WAITS)

    def _lock_inputs(self, locked):
        """A Fit all keeps the box it admitted (R2-F5): the rectangle and the seeds are locked with the options."""
        self.view.set_regions_locked(locked)
        for rows in self.seed_rows:
            for row in rows:
                row.setEnabled(not locked)

    def set_batch_running(self, running):
        self._running = bool(running)
        self.fit_button.setEnabled(not running)
        show_run(self, running, self._lock_inputs)
        self._sync_batch_button()
        if not running:  # after the host has held the run's rows and receipt
            QtCore.QTimer.singleShot(0, self, self._take_pending)

    def _take_pending(self):
        """What the page sent during a Fit all: its results and Project, then the result it shows, else its Main view."""
        if self._running:
            return
        batch, result = self._pending.pop('batch', None), self._pending.pop('result', None)
        if batch is not None:
            self.configure_batch(*batch)
        if result is not None:
            self.show_result(*result)
        else:
            self._follow_main_view()

    def set_batch_progress(self, done, total):
        self.status.setText(f'Fitting all results… {done}/{total}')

    def set_batch_paused(self, paused):
        show_run_paused(self, paused)

    def set_batch_stopping(self):
        show_run_stopping(self)

    def fit_refusal(self):
        try:
            return self._admission(self.selection())
        except ValueError as error:
            return str(error)

    def add_batch_row(self, row):
        self.batch_card.add_row(row)

    def clear_input(self):
        self.view.clear_keyed()
        self.table.clear_rows()
        self._display_index = -1

    # ---- display ----

    def show_input(self):
        """The box as read, before any fit: the data panel, and what the status says of the box."""
        snapshot = self.host.snapshot
        self.fit_button.setEnabled(not self._running)
        if snapshot is None:
            return
        self.paint(None)
        shape = ' × '.join(str(axis.values.size) for axis in snapshot.axes)
        self.status.setText(self._note or f'{Path(snapshot.key.result_identity).name}: {shape} bins in the box. Fit '
                                          'current fits them.')

    def _default_slice(self, snapshot, normal):
        """A box's slice through its first seed, else its middle."""
        values = np.asarray(snapshot.axes[normal].values, dtype=float)
        try:
            centre = self._seeds()[0][1]
            value = centre[self._fitted_names().index(snapshot.axes[normal].name)]
        except (ValueError, IndexError, TypeError):
            return values.size // 2
        return int(np.argmin(np.abs(values - value)))

    def paint(self, outcome):
        """The data, model and residual panels of the input shown and ``outcome`` (an ``AnalysisOutcome``; None: the
        data alone), a box's slice along its plane normal at the navigated index; a plane's rectangle on its data."""
        snapshot = self.host.snapshot
        if snapshot is None:
            return
        result = None if outcome is None else getattr(getattr(outcome, 'result', None), 'payload', None)
        values = np.asarray(snapshot.values, dtype=float)
        if self.ndim == 3:
            names = [axis.name for axis in snapshot.axes]
            plane = self._plane() if self._plane() in names else names[-1]
            normal = names.index(plane)
            if not 0 <= self._display_index < values.shape[normal]:
                self._display_index = self._default_slice(snapshot, normal)
            index = self._display_index
            axes = tuple(axis for position, axis in enumerate(snapshot.axes) if position != normal)
            data = np.take(values, index, axis=normal)
            comparison = None if result is None else result.comparison_slice(values, plane, index)
            captions = tuple(f'{value:.6g}' for value in snapshot.axes[normal].values)
        else:
            index, captions, axes, data = 0, (), snapshot.axes, values
            comparison = None if result is None else result.comparison(values)
        blank = np.full(data.shape, np.nan)
        images = ((comparison.data, comparison.model, comparison.residual) if comparison is not None
                  else (data, blank, blank))
        panels = tuple(KeyedImageProjection(key, key.instance.title(), np.asarray(image).T,
            AxisProjection(axes[0].values, axes[0].name, axes[0].unit),
            AxisProjection(axes[1].values, axes[1].name, axes[1].unit), index, captions,
            navigation=self.ndim == 3, presentation='signed' if key is _KEYS[2] else 'shared')
            for key, image in zip(_KEYS, images))
        self.view.reconcile_keyed(KeyedPanelsProjection(_LAYOUT, panels,
            title=Path(snapshot.key.result_identity).name, log_scale=self._log_scale, color_map=self._color_map,
            share_axis=True))
        if self.ndim == 2:
            x, y = snapshot.axes
            bounds = dict(dict(snapshot.key.selection).get('bounds', ()))
            if x.name in bounds and y.name in bounds:
                self.view.set_keyed_region(_KEYS[0], RectRegion(tuple(bounds[x.name]), tuple(bounds[y.name]),
                                                               (x.name, x.unit), (y.name, y.unit)))

    def _repaint(self):
        if self.host.snapshot is not None:
            self.paint(self.host.shown_outcome)

    def show_parameters(self, result):
        """The fit's parameters (value, standard error, unit), as its CSV names them: S/B, ξ and Q widths included."""
        payload = getattr(result, 'payload', None)
        if payload is None:
            self.table.clear_rows()
            return
        values, units = payload.flat_params(), payload.flat_units()
        self.table.show_rows(_HEADERS, tuple((name, value, values.get(f'{name}_err'), units.get(name, ''))
                                             for name, value in values.items() if not name.endswith('_err')))

    # ---- lifetime ----

    def release(self):
        self._pending.clear()
        self._payload, self._spot, self._ready = None, None, False
        self._generation += 1
        self.advanced.hide()
        self.host.invalidate()

    def shutdown(self):
        self.release()
        return self.host.shutdown()

    def hideEvent(self, event):
        if not event.spontaneous():
            self.release()
        super().hideEvent(event)


__all__ = ['BRIGHTEST', 'MAIN_VIEW', 'RegionFitWindow']
