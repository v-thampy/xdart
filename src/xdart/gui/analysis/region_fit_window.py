"""Native RSM plane and box fits (NEXT-1212-RSM-FITTING) on Int's shared fit host, controls, scientific view, trend and
results table.

The window is a ``SnapshotFitHost`` window (its ``FitRunSurface``) with a region ``FitKind``: Fit current, Fit all with
Pause and Stop, the trend's typed values, Save CSV and the notebook exports are the host's, as in Int's Peak Fit; the
window owns its box (Start at the brightest spot or at the RSM page's Main view), its seeds and its comparison panels.
Only admitted RSM payloads enter it, every fit and every brightest-spot search of a whole volume runs on the host's
worker, and display Log never enters a request.
"""
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.analysis.fit_export import FitExportActions, next_fit_note, strip_next_fit_note
from xdart.gui.analysis.fit_scope import RULE, fit_all_words
from xdart.gui.analysis.peak_fit_dialog import (
    FIT_ALL, FIT_CURRENT, STOP_TIP, pause_button, show_run, show_run_paused, show_run_stopping,
)
from xdart.gui.analysis.snapshot_fit_host import FitKind, FitTarget, SnapshotFitHost
from xdart.gui.pages.operation_owner import OperationCancelled
from xdart.gui.pages.values import PageCleanup
from xdart.gui.tabs.scattering.advanced_editor import AdvancedDialog
from xdart.gui.tabs.scattering.results_table import ResultsTable
from xdart.gui.tabs.scattering.scientific_view import ScientificView
from xdart.gui.tabs.scattering.shell_values import (
    AxisProjection, KeyedImageProjection, KeyedPanelsProjection, RectRegion, ShellCommandKind,
)
from xdart.gui.tabs.scattering.tool_window import ToolWindowSplit
from xdart.gui.tabs.scattering.trend_view import TrendView
from xdart.gui.tabs.scattering.volume_view import VolumeComparison, opengl_available
from xdart.gui.widgets.controls_panel import FormRow, RangeRow, SectionCard
from xdart.gui.widgets.context_help import bind_topic
from xdart.gui.widgets.latest_request import LatestRequestOwner
from xdart.gui.widgets.retained_dialog import RetainedDialogKeyPolicy
from xrd_tools.analysis.fit_snapshot import FitInputKey
from xrd_tools.analysis.fit_sources import brightest_spot, rsm_brightest_spot, rsm_region_snapshot
from xrd_tools.analysis.fitting.region import CENTRE_AT_BOX_EDGE, MAX_POINTS
from xrd_tools.help_topics import diagnostic_words, next_step
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, AnalysisArtifactPayload, read_analysis_artifact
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
#: the Fit all button's own sentence after the RSM page's words, which say what it fits ("Fit all (12)", "Fit 3
#: selected": ``fit_scope.fit_all_words``, FIT-ALL-SELECTION-1230, his pick "Your rule + count (Recommended)")
BATCH_DETAIL = ("Each result is fitted at this box, starting from the shown fit when it matches the current result "
                "and box, or these seeds otherwise. The box applies by coordinate to every result. The trend plots "
                "each result against its place or its typed value.")
#: why a window with no RSM page has nothing to fit
_BATCH_WAITS = "Open this window from the RSM page to list them."
#: Stop's tip while Fit current runs (his pick "Lock box while fitting": "a Stop button ends it early")
_STOP_FIT_TIP = "Stop Fit current now: the box, the options and any fit shown before it stay."
#: the status while Fit current runs and after Stop (the same pick: "the message shows how long it has run")
_FIT_RUNNING = 'Fitting for {elapsed}. Stop ends the fit.'
_FIT_STOPPED = 'Fit stopped after {elapsed}.'
#: the notebook buttons' tip while Fit current runs: an export would replace the fit on the shared worker
_EXPORT_WAITS = 'Export waits until Fit current ends or you press Stop.'
_STATUS_TIP = "Region fit status: the box loaded, a refusal with its next step, and the fit's result."
#: the 3D Viewer's fit side with no fit shown (D1)
_NO_FIT = "No fit shown: Fit current draws the fitted model on its box here."
#: the fit side while the data it is placed on is read
_MODEL_WAITS = "The fitted model draws in the box once the data is read."
_VOLUME_TIP = ("The box in the rows in 3-D beside the fitted model in the same box, in their own window, on one set of "
               "controls; it follows the box and the fit shown")


def _inside(values, low, high):
    """The bins of ``values`` within [low, high], as ``rsm_region_snapshot`` selects them."""
    values = np.asarray(values)
    return np.flatnonzero((values >= low) & (values <= high))


def _placement(axis, fitted):
    """The first bin of ``axis`` (a result's bin centres) where ``fitted`` (a box's, cut from that grid) starts, or
    None when ``fitted`` is not a run of ``axis``'s centres: the native axes a model is placed by."""
    axis, fitted = np.asarray(axis, dtype=float), np.asarray(fitted, dtype=float)
    if not 0 < fitted.size <= axis.size:
        return None
    start = int(np.argmin(np.abs(axis - fitted[0])))
    run = axis[start:start + fitted.size]
    step = float(np.median(np.abs(np.diff(axis)))) if axis.size > 1 else 1.0
    if run.shape != fitted.shape or not np.allclose(run, fitted, rtol=0.0, atol=1e-6 * step):
        return None
    return start


def _finite_spans(crop):
    """Each axis's first and last bin of ``crop`` (2-D or 3-D) holding a finite value; None when none does. One
    any-finite reduction per axis, a block of leading planes at a time so no full-size temporary is made
    (RSM-FIT-WINDOWS-UI-1229 B4: on the GUI thread over at most the page's box, never the worker's spot search)."""
    crop = np.asarray(crop)
    occupied = [np.zeros(size, dtype=bool) for size in crop.shape]
    step = max(1, (1 << 22) // max(1, math.prod(crop.shape[1:])))
    for start in range(0, crop.shape[0], step):
        finite = np.isfinite(crop[start:start + step])
        for axis in range(crop.ndim):
            reduced = finite.any(axis=tuple(other for other in range(crop.ndim) if other != axis))
            if axis:
                occupied[axis] |= reduced
            else:
                occupied[0][start:start + reduced.size] = reduced
    if not occupied[0].any():
        return None
    return tuple((int(np.flatnonzero(each)[0]), int(np.flatnonzero(each)[-1])) for each in occupied)


def _nearest_plane(values, value):
    """The bin of ``values`` nearest ``value``, or None when ``value`` lies outside them by more than half a bin."""
    values = np.asarray(values, dtype=float)
    nearest = int(np.argmin(np.abs(values - value)))
    half = float(np.min(np.abs(np.diff(values)))) / 2 if values.size > 1 else 0.0
    return nearest if abs(float(values[nearest]) - value) <= half * (1 + 1e-9) + 1e-12 else None


def _volume_labels(names):
    """The 3D Viewer's axis labels for a result's native axis names, as the RSM page's viewer labels its frame."""
    from xrd_tools.rsm.coordinate_frame import RSMCoordinateFrame
    for frame in RSMCoordinateFrame:
        if tuple(names) == frame.axis_names:
            return frame.axis_labels
    return tuple(str(name) for name in names)


def _read_volume(request, cancel, _progress):
    """A fitted result's whole volume for the 3D Viewer (D, event 1), read and admitted on the viewer's own worker:
    ``request`` is its (identity, path, fingerprint), and a file whose result fingerprint differs is refused."""
    _identity, path, fingerprint = request
    if cancel.is_set():
        raise OperationCancelled()
    payload = read_analysis_artifact(path, expected_kind=AnalysisArtifactKind.RSM)
    if cancel.is_set():
        raise OperationCancelled()
    if payload.result_fingerprint != fingerprint:
        raise ValueError(f'{Path(path).name} no longer holds the result fitted: its fingerprint differs')
    return payload


def _mean_note(selection):
    """What a mean map is (RSM-FIT-WINDOWS-UI-1229 E8), '' for a plane or a box: its normal and interval, and what its
    widths describe."""
    chosen = dict(selection)
    if not chosen.get('mean'):
        return ''
    normal = chosen['plane']
    low, high = dict(chosen['bounds'])[normal]
    return (f'The map is the mean over {normal} [{low:.6g}, {high:.6g}]: widths and ξ describe the {normal}-averaged '
            'peak.')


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

    keep_batch_on_fit = False
    #: the page's live result list is Fit all's alone: a selection change during Fit current keeps its fit
    pins_single_fit = True

    def __init__(self, ndim):
        self.tool = f'region{ndim}d'

    def analyzer(self, settings, cancel, sequential):
        return region_analyzer(self.tool, settings, cancel_token=cancel)

    def prepare(self, snapshot):
        return region_fit_input(self.tool, snapshot)

    def drawable(self, outcome):
        return outcome.ok and getattr(getattr(outcome, 'result', None), 'payload', None) is not None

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

    def clear_failed_comparison(self, host):
        host.dialog.clear_input()
        if host.snapshot is not None:
            self.show_trace(host)

    def shown_export(self, host, request):
        """The single fit shown's admitted box, settings and seeds, with the listed results at its box (review 1 D: a
        bounds edit keeps the fit of another box on screen, and the export records that fit)."""
        shown = host.shown_snapshot
        if shown is None or not request.inputs:
            return None
        return request.inputs[0], request.settings, host.dialog.batch_at(shown.key.selection)

    def input_note(self, host):
        """A mean map's normal and interval, kept in the status after a fit or a Fit all (E8), from the shown input."""
        return '' if host.snapshot is None else _mean_note(host.snapshot.key.selection)

    def admission(self, host, settings):
        """A fit whose first centre was found, not typed (review 1 F): where its automatic seed, the brightest spot in
        the box, was admitted, by fitted axis."""
        return host.dialog.seed_admission(settings)

    def outcome_status(self, outcome, request=None):
        """A fit's status (item 9): a refusal or an unconverged solve leads with its code and next step; a fit without
        the result's metric says in words which values are missing and how to get them (RSM-3D-REGION-WINDOW-1229). An
        evaluation limit from an automatic first seed also names where that seed was admitted (``request.admitted``;
        review 1 F), never a later search."""
        payload = getattr(getattr(outcome, 'result', None), 'payload', None)
        if payload is None:
            return _explained(outcome.message or 'Fit refused')
        diagnostics = payload.diagnostics
        message = str(diagnostics.message or '')
        if not diagnostics.success and _EVALUATION_LIMIT in message:
            text = f'FIT_EVALUATION_LIMIT: {message}\n{next_step("FIT_EVALUATION_LIMIT")}'
            seed = dict(getattr(request, 'admitted', ()) or ()).get('automatic_seed')
            if seed:
                where = ', '.join(f'{name} {value:.6g}' for name, value in seed)
                text += f'\nThe automatic seed is the brightest spot in the box, at {where}.'
            return text
        uncertainty = str(diagnostics.uncertainty or '')
        if uncertainty.startswith(CENTRE_AT_BOX_EDGE):  # told apart from other parameters at a bound
            return f'{uncertainty}.\n{next_step(CENTRE_AT_BOX_EDGE)}'
        text = 'Fit complete' if outcome.ok else f'Fit did not converge: {message}'
        reason = str(payload.physical_reason or '')
        if reason:
            # in words, with its next step (his pick "Status codes in words"): a fit that ran is no refusal, so no code
            code = reason.split(':', 1)[0].strip()
            words = diagnostic_words(code)
            text += f'. {words}' if words != code else f'. {reason}'
        return text

    def explain(self, message):
        return _explained(message)


class RegionFitWindow(RetainedDialogKeyPolicy, QtWidgets.QDialog):
    """A 2-D (plane) or 3-D (box) region fit on the shared fit host. Its RSM page gives it the admitted result
    (``show_result``), its Main view (``set_main_view``) and its result list for Fit all (``configure_batch``)."""

    #: the illustrated guide its help offers for the fit windows' shared topics (Follow view's among them; review 1 G)
    help_guide_topic = 'region-fit.box'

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
        self._fit_after_read = None
        #: the RSM page's Main view: ({axis: (low, high)}, its slice indices or None, the result it shows or None, its
        #: map mode: True Mean over range, False Single plane, None an older caller's plane)
        self._main_view = None
        #: whether a plane window fits a mean map (Main view in the page's Mean over range, or no view yet; E3)
        self._mean = False
        #: what the last Main view set here (``_main_key``): an unchanged view (a slice step on another axis, a
        #: repeated presentation) leaves the box, any edit of it and the shown fit as they are
        self._applied_main = None
        #: what the page sent during a Fit all ('batch': its results and Project; 'result': the result it shows),
        #: taken once the run ends: a browse or a Project edit never drops a running Fit all
        self._pending = {}
        #: a run has ended and what the page sent meanwhile (its newest Main view included) is still to be taken: the
        #: window is active until it is (``active``), so a page polling its owners sees the read that may follow
        self._taking = False
        #: what the status says of the box as it is loaded (a Main view shrunk to the cap)
        self._note = ''
        self._display_index = -1
        #: the 3-D data slice drawn: (its input's key, its normal coordinate, the normal), so another box keeps the
        #: coordinate
        self._display_at = None
        self._log_scale, self._color_map = False, 'Default'
        #: the Surface toggle (S3, his pick "Toggle, in this lane"): the data as a surface, the model as its wire
        self._surface = False
        self._running = False
        #: the running Fit current's request (its run state: Stop, the locks, the clock), else None
        self._fit_request = None
        self._fit_started = 0.0
        #: the status's clock while Fit current runs, once a second
        self._fit_clock = QtCore.QTimer(self)
        self._fit_clock.setInterval(1000)
        self._fit_clock.timeout.connect(self._fit_tick)
        #: the window clears its panels for an edit of the result it shows, which keeps its name (item 5)
        self._keep_title = False
        #: a Fit all's seeds, frozen from the shown fit when it started (his "From the current fit")
        self._run_seeds = None
        self._crop_spot_cache = (None, None)
        #: the worker-built mean of this result and box, also used for the seed if Fit all shows another result
        self._mean_input = None
        #: the 3D Viewer beside a 3-D fit (D), made when first asked for; its source reads; what it shows (the data's
        #: source and payload, the data's projection, the model's (outcome, projection), a read that failed); whether
        #: an update is due; and the page's admitted results by path (``use_payloads``), reused before any read
        self.volume_window = self._volume_reader = None
        #: a 3-D window's own 3-D view of the data and the model (H5, his pick "3-D view inside"), or None
        self.comparison = None
        self._volume_data = self._volume_projection = self._volume_model = self._volume_failed = None
        self._volume_due = False
        self._payloads = None
        self._batch_provider = None
        #: Fit all's words between runs: "Fit all", or the RSM page's (``set_batch_words``), and their tip
        self.batch_idle, self._batch_words = FIT_ALL, None
        #: the host's Source card: a region window has none
        self.source_row = None
        self.rows, self.range_rows, self.seed_rows = {}, {}, []
        outer = QtWidgets.QVBoxLayout(self)
        self.split = ToolWindowSplit(self, name=f'region{ndim}dFit')
        self._build_options()
        self._build_displays()
        # the options and panels above, the actions and the status below, on a splitter whose handle gives the status
        # more height (his "the bottom message panel is fixed and can't be expanded"); the status keeps its text's
        # height (a compact card's), so a longer message makes room for itself, up to a few lines past which the
        # wheel scrolls it (RSM-3D-REGION-WINDOW-1229, his "i still can't scroll in the message window at the bottom")
        self.bottom_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical, self)
        self.bottom_split.setObjectName(f'region{ndim}dFitBottom')
        self.bottom_split.setChildrenCollapsible(False)
        self.bottom_split.addWidget(self.split)
        bottom = QtWidgets.QWidget()
        bottom_layout = QtWidgets.QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.bottom_split, 1)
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
        bottom_layout.addLayout(actions)
        status_card = SectionCard('', compact=True, collapsible=False, scrollable=True)
        self.status = status_card.status
        self.status.setWordWrap(True)
        status_card.set_status_text('Select a recorded RSM result to fit.', tooltip=_STATUS_TIP)
        bottom_layout.addWidget(status_card, 1)
        self.bottom_split.addWidget(bottom)
        self.bottom_split.setStretchFactor(0, 1)
        self.bottom_split.setStretchFactor(1, 0)
        self.bottom_split.handle(1).setToolTip('Drag up to give the status more height, down to give the panels more.')
        self.trend.messageChanged.connect(self.status.setText)
        self.export_actions = FitExportActions(self, tool=f'region{ndim}d', snapshot=self._export_snapshot,
                                               settings=self.export_settings)
        self.host = SnapshotFitHost(f'region{ndim}d', self, current=self.current, scope=self.scope, dialog=self,
                                    adapter=_RegionKind(ndim), trend_columns=True,
                                    pin=lambda scope: None if scope is None else scope[:-1])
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
        # a plane window starts at the map the page draws (RSM-FIT-WINDOWS-UI-1229 E1, his "Fit main view's map now")
        start_tip = ("Main view (the default): the map the RSM page draws in its box: the mean over its normal range in "
                     "Mean over range, its plane in Single plane. Brightest spot: the plane through the result's "
                     "brightest spot. The box starts at the bins holding data, shrunk about its centre to the point "
                     "cap when larger." if self.ndim == 2 else
                     "Brightest spot (the default): the largest cube within the point cap about the result's brightest "
                     "spot. Main view: the box the RSM page shows, shrunk about its centre to the cap when larger. The "
                     "box starts at the bins holding data.")
        self._add('start', FormRow(label='Start at', path=('region', 'start'),
                                   value=MAIN_VIEW if self.ndim == 2 else BRIGHTEST, kind='combo',
                                   choices=(BRIGHTEST, MAIN_VIEW)), 'region-fit.start', start_tip)
        plane_tip = ("The axis normal to the fitted plane; Slice index chooses the plane." if self.ndim == 2 else
                     "The axis the panels' slices are normal to, when Slices shows them (presentation only: the fit is "
                     "the whole box). Hidden while the 3-D view shows the whole box.")
        # his pick "Plane normal in 3-D": the 3-D window's row names the slices the panels show
        self._add('plane', FormRow(label='Plane normal' if self.ndim == 2 else 'Slices normal to',
                                   path=('region', 'plane'), value='', kind='combo', choices=()),
                  'region-fit.box', plane_tip)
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
        # the view's Surface toggle (S) and the 3D Viewer (D) open the results topic, which says how to use them
        bind_topic(self.view.surface_toggle, 'region-fit.results')
        if self.ndim == 3:  # D1: the box in the rows beside the fitted model, in their own window (item 3)
            self.view.set_page_tools(('volume', '3D Viewer', _VOLUME_TIP))
            bind_topic(self.view.page_tool('volume'), 'region-fit.results')
            # H5 (RSM-RANGES-FROM-VIEW-1229, his pick "3-D view inside"): the window opens on the data and the model in
            # 3-D, one above the other (side by side they need about 1,620 px beside the options), in place of the
            # panels, and Slices brings the panels back. Without OpenGL it opens on Slices, since the 3-D view could
            # only say OpenGL is missing. Made with the window, before it first shows: Qt makes a shown window again
            # when a GL view first comes into it
            self.comparison = VolumeComparison(QtCore.Qt.Orientation.Vertical)
            self.comparison.setObjectName('region3dFitVolumes')
            self.view.offer_volume_display(self.comparison, shown=opengl_available())
            self.view.slices_toggle.toggled.connect(self._slices_toggled)
            self.rows['plane'].setVisible(self.view.slices_toggle.isChecked())  # shown with the slices (item 9)
            bind_topic(self.view.slices_toggle, 'region-fit.results')
        self.view.commandRequested.connect(self._view_command)
        self.view.keyedRegionChanged.connect(self._region_changed)
        # Follow view (RSM-RANGES-FROM-VIEW-1229, on by default here; not saved): a settled zoom or pan sets the box;
        # the 2-D rectangle edits it only while Follow view is off
        self.view.offer_follow_view(True)
        self.view.keyedViewSettled.connect(self._view_followed)
        self.view.follow_view.toggled.connect(self._sync_rectangle)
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
                # a bounds edit keeps the fit shown (his pick "Keep for every box edit"), so a draft clears nothing
                row.valueChanged.connect(lambda *_args: self._box_row_edited())
                self._box_layout.addWidget(row)
                self.range_rows[name] = row
            self.split.align_labels()
        for name, values in payload.axes:
            self.range_rows[name].set_values(float(np.min(values)), float(np.max(values)))
        self._sync_plane()

    def _sync_plane(self):
        """A plane's normal takes no range (its Slice index cuts the plane); a mean's normal takes the range averaged
        and no Slice index (E3); every other axis takes a range."""
        plane, mean = self._plane(), self._mean_map()
        for name, row in self.range_rows.items():
            normal = self.ndim == 2 and name == plane
            row.setEnabled(not normal or mean)
            if normal and mean:
                tip = (f"The {name} range averaged: the map is the mean of the finite voxels over it, as the RSM "
                       "page's Mean over range draws it (one bin may be the whole range).")
            elif normal:
                tip = "The plane's normal: Slice index cuts the plane, so this range is not used."
            else:
                tip = (f"The native {name} range of the box: every bin within it is fitted (shown to six significant "
                       "digits; an unedited bound keeps its exact value).")
            row.set_purpose_tooltip(tip)
        if self.ndim == 2:
            self.rows['index'].setEnabled(not mean)
            self.rows['index'].set_purpose_tooltip(
                f"Not used: Main view follows the RSM page's Mean over range, so the map is the mean over the {plane} "
                "range above (the page's Single plane cuts a slice)." if mean else
                "The bin along the plane normal that the plane is cut at (from 0).")

    # ---- the box ----

    def _plane(self):
        return self.rows['plane'].current_value()

    def _start(self):
        return self.rows['start'].current_value()

    def _mean_map(self):
        """Whether a plane window fits a mean map: Main view of the page's Mean over range, or of no view yet (E3)."""
        return self.ndim == 2 and self._mean and self._start() == MAIN_VIEW

    def _slice_index(self):
        """Slice index as typed, if it is a bin of the plane normal; else None."""
        try:
            index = int(self.rows['index'].editor.text().strip())
        except ValueError:
            return None
        return index if 0 <= index < len(dict(self._payload.axes)[self._plane()]) else None

    def _shown_view(self):
        """The page's Main view of the result shown, as (box, indices, result, mode); an empty one when the page has
        shown none yet, or shows another result."""
        if self._main_view is None or self._main_view[2] not in (None, self._name):
            return {}, None, None, None
        return self._main_view

    def _trimmed(self, bounds, fitted):
        """``bounds`` with each fitted axis cut to the bins of the map holding data (B4, his "Plots, 2-D and 3-D
        boxes"): the support is the start crop's finite voxels, a mean's any finite voxel along its normal range. A
        bound whose outer bin holds data stays exact (another result's grid takes the same bins by coordinate); an axis
        left with one bin keeps two from the crop, so the fit names its own refusal; a crop with no finite voxel keeps
        ``bounds``, and the fit refuses as before (FIT_INPUT_EMPTY)."""
        selectors, kept = [], {}
        for name, values in self._payload.axes:
            values = np.asarray(values, dtype=float)
            if self.ndim == 2 and name == self._plane() and not self._mean_map():
                index = self._slice_index()
                if index is None:
                    return bounds
                selectors.append(index)
                continue
            found = _inside(values, *bounds[name])
            if not found.size:
                return bounds
            selectors.append(slice(int(found[0]), int(found[-1]) + 1))
            kept[name] = values[found]
        spans = _finite_spans(self._payload.intensity[tuple(selectors)])
        if spans is None:
            return bounds
        trimmed = dict(bounds)
        for name, (first, last) in zip(kept, spans):
            if name not in fitted:  # a mean's normal keeps the range averaged
                continue
            values = kept[name]
            if first == last and values.size >= 2:
                first, last = (first, first + 1) if first + 1 < values.size else (first - 1, first)
            span = values[first:last + 1]
            low, high = bounds[name]
            trimmed[name] = (low if span.min() == values.min() else float(span.min()),
                             high if span.max() == values.max() else float(span.max()))
        return trimmed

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
        """Set the box, and a plane's slice or a mean's normal range, from Start at (item 5; RSM-FIT-WINDOWS-UI-1229 B4,
        E3): about the brightest spot (its plane, or the largest cube within the point cap), or the RSM page's Main
        view: its box and its map, the mean over its normal range in Mean over range or its plane in Single plane (with
        no view yet, a plane window averages the whole normal and says so). The fitted axes then start at the bins
        holding data; a box over the cap is shrunk about the spot or the data's centre, and said so. The mode, the box
        and the rows' states are set together."""
        payload = self._payload
        names = [name for name, _values in payload.axes]
        coordinates = {name: np.asarray(values, dtype=float) for name, values in payload.axes}
        bounds = {name: (float(np.min(values)), float(np.max(values))) for name, values in coordinates.items()}
        note = ''
        if self._start() == MAIN_VIEW:
            view, indices, _result, mode = self._shown_view()
            self._mean = self.ndim == 2 and (not view or mode is True)
            fitted = self._fitted_names()
            if not view:
                note = (f'Main view: the RSM page has shown no view yet, so the map is the mean over the whole '
                        f'{self._plane()} range.' if self.ndim == 2 else
                        'Main view: the RSM page has shown no view yet, so the box is the whole volume.')
            for name, (low, high) in view.items():
                if name in bounds:
                    bounds[name] = (float(low), float(high))
            if self.ndim == 2 and not self._mean and indices is not None:
                self._set_index(indices[names.index(self._plane())])
            bounds = self._trimmed(bounds, fitted)
            counts = [_inside(coordinates[name], *bounds[name]).size for name in fitted]
            if math.prod(counts) > MAX_POINTS and min(counts) >= 2:
                shrunk = _shrunk(counts)
                for name, count in zip(fitted, shrunk):
                    kept = _inside(coordinates[name], *bounds[name])
                    first, last = _about((kept[0] + kept[-1]) / 2, count, coordinates[name].size)
                    bounds[name] = tuple(sorted((float(coordinates[name][first]), float(coordinates[name][last]))))
                bounds = self._trimmed(bounds, fitted)
                note = (f"Main view: the RSM page's box holds {math.prod(counts):,} points with data, over the "
                        f"{MAX_POINTS:,} a region fit takes, so it is shrunk about its centre to "
                        f"{' × '.join(map(str, shrunk))} bins.")
        else:
            self._mean = False
            fitted = self._fitted_names()
            spot = dict(zip(names, self._spot))
            if self.ndim == 2:  # the spot's plane, at its data; over the cap, a square about the spot within it
                self._set_index(spot[self._plane()])
                bounds = self._trimmed(bounds, fitted)
                kept = {name: _inside(coordinates[name], *bounds[name]) for name in fitted}
                sizes = [kept[name].size for name in fitted]
                if math.prod(sizes) > MAX_POINTS:
                    box = _cube(sizes)
                    for name, count in zip(fitted, box):
                        first = int(np.clip(math.floor(spot[name] - count / 2 + 0.5), kept[name][0],
                                            kept[name][-1] - count + 1))
                        bounds[name] = tuple(sorted((float(coordinates[name][first]),
                                                     float(coordinates[name][first + count - 1]))))
                    bounds = self._trimmed(bounds, fitted)
                    note = (f"Brightest spot: the plane's data span {math.prod(sizes):,} points, over the "
                            f"{MAX_POINTS:,} a region fit takes, so the box is {' × '.join(map(str, box))} bins about "
                            "the spot.")
            else:  # the largest cube within the cap about the spot, at its data
                for name, count in zip(fitted, _cube([coordinates[name].size for name in fitted])):
                    first, last = _about(spot[name], count, coordinates[name].size)
                    bounds[name] = tuple(sorted((float(coordinates[name][first]), float(coordinates[name][last]))))
                bounds = self._trimmed(bounds, fitted)
        for name in names:
            self.range_rows[name].set_values(*bounds[name])
        self._sync_plane()
        self._note, self._ready, self._display_index = note, True, -1
        self._applied_main = self._main_key(self._main_view) if self._start() == MAIN_VIEW else None

    def _main_key(self, main_view):
        """What ``main_view`` sets in this window, for the result shown (None: no view, or another result's): its box,
        and for a plane window its map, a mean's normal (its indices ignored: a mean has no current index, E3) or a
        plane's normal and index. A 3-D box ignores the indices and the mode."""
        if main_view is None or self._payload is None:
            return None
        view, indices, result, mode = main_view
        if result is not None and result != self._name:
            return None
        box = tuple(sorted(view.items()))
        if self.ndim == 3:
            return box, None
        normal = self._plane()
        if mode is True:
            return box, ('mean', normal)
        index = None
        if indices is not None:
            index = normal, indices[[name for name, _values in self._payload.axes].index(normal)]
        return box, index

    def _follow_main_view(self):
        """A window on Main view takes a changed Main view of the result it shows. A change of its box alone is a bounds
        edit, which keeps the fit shown (his pick "Keep for every box edit"); another map mode, normal or Single plane
        is what is fitted, and clears it (review 1 C: a mean ignores the page's slice indices)."""
        result = None if self._main_view is None else self._main_view[2]
        key = self._main_key(self._main_view)
        if (self._payload is not None and self._start() == MAIN_VIEW and result in (None, self._name)
                and key != self._applied_main):
            self.view.cancel_follow()
            index = self._display_index
            self._apply_start()
            shown = self.host.shown_snapshot
            # The tool can have fitted a manually selected plane after the previous page push.
            # Compare with the plane actually fitted, even when the page has kept its own index.
            bounds_only = False
            if self._keeps_shown_fit():
                try:
                    bounds_only = shown.key.selection[1:] == self._plane_selection()
                except ValueError:
                    pass  # The new slice is invalid; a bounds-only edit cannot account for it.
            if bounds_only:
                self._display_index = index  # the data's slice, kept by its coordinate (``paint``)
                self._box_edited()
            else:
                self._input_changed()

    def _view_followed(self, _key, spans):
        """Follow view (RSM-RANGES-FROM-VIEW-1229, review 1 C): a settled zoom or pan of a panel sets the box's two
        in-plane axes (a plane's two; a box's slice's two, its normal keeping its row) to the bins whose centres the
        panel shows on the whole recorded grid, so zooming out recovers bins; an axis showing fewer than two keeps its
        range, and View all (``spans`` None) takes the whole axes. Main view's pipeline follows: the bins holding data,
        then over the point cap the two axes shrunk about their centre, said in the status. Unchanged bins change
        nothing; else the box is a bounds edit (``_box_edited``)."""
        if self._payload is None or not self._ready or self._running:
            return
        try:
            current = dict(dict(self.selection())['bounds'])
        except ValueError:
            return
        coordinates = {name: np.asarray(values, dtype=float) for name, values in self._payload.axes}
        in_plane = [name for name in coordinates if name != self._plane()]
        if spans is not None and len(spans) != len(in_plane):
            return
        bounds = dict(current)
        affected = []
        for place, name in enumerate(in_plane):
            axis = coordinates[name]
            if spans is None:
                bounds[name] = (float(np.min(axis)), float(np.max(axis)))
            else:
                inside = _inside(axis, *sorted(float(bound) for bound in spans[place]))
                if inside.size < 2:
                    continue
                bounds[name] = (float(axis[inside[0]]), float(axis[inside[-1]]))
            affected.append(name)
        if not affected:
            return
        bounds = self._trimmed(bounds, affected)
        counts = {name: _inside(coordinates[name], *bounds[name]).size for name in self._fitted_names()}
        total, note = math.prod(counts.values()), ''
        if total > MAX_POINTS and min(counts[name] for name in affected) >= 2:
            # The normal and any axis with fewer than two visible centres keep their counts.
            fixed = math.prod(count for name, count in counts.items() if name not in affected)
            shrunk = _shrunk([counts[name] for name in affected], limit=MAX_POINTS // fixed)
            for name, count in zip(affected, shrunk):
                kept = _inside(coordinates[name], *bounds[name])
                first, last = _about((kept[0] + kept[-1]) / 2, count, coordinates[name].size)
                bounds[name] = tuple(sorted((float(coordinates[name][first]), float(coordinates[name][last]))))
            bounds = self._trimmed(bounds, affected)
            note = (f"Follow view: the box in view holds {total:,} points with data, over the {MAX_POINTS:,} a region "
                    f"fit takes, so it is shrunk about its centre to {' × '.join(map(str, shrunk))} bins.")
        if all(np.array_equal(_inside(coordinates[name], *bounds[name]), _inside(coordinates[name], *current[name]))
               for name in affected):
            return
        for name in affected:
            self.range_rows[name].set_values(*bounds[name])
        self._note = note
        self._box_edited()

    def set_main_view(self, bounds, indices=None, result=None, mean=None):
        """The RSM page's Main view: its box ``((axis, (low, high)), ...)``, its slices' ``indices`` (one per axis; a
        plane takes its normal's), the result it shows (None: whichever this window shows) and its map mode ``mean``
        (True: Mean over range, whose map a plane window fits; False: Single plane; None, as an older caller gives it:
        the plane). A window on Main view showing that result follows a change of it; during a Fit all, the window
        keeps the box and mode the run admitted and takes the newest view once the run ends (E3)."""
        self._main_view = ({str(name): (float(low), float(high)) for name, (low, high) in bounds},
                           None if indices is None else tuple(int(index) for index in indices),
                           None if result is None else str(result), None if mean is None else bool(mean))
        if not self._running:
            self._follow_main_view()

    def selection(self):
        """The box (every axis's native bounds) and, for a plane, its normal and the normal's coordinate at Slice index:
        a recipe replays the plane by that coordinate, so another result's grid takes its own nearest plane. A mean map
        gives its normal and ``('mean', True)`` instead: the normal's bounds are the range averaged, by coordinate, and
        may be one bin (E3). A cut plane ignores those bounds and uses its selected normal coordinate."""
        if self._payload is None:
            raise ValueError('FIT_INPUT_UNAVAILABLE: select an RSM result')
        if not self._ready:
            raise ValueError('FIT_INPUT_LOADING: finding the brightest spot')
        normal = self._plane() if self.ndim == 2 else None
        bounds = []
        for name, row in self.range_rows.items():
            try:
                low, high = (float(text) for text in row.values())
            except ValueError:
                low = high = math.nan
            one_bin = name == normal  # the page's one-bin normal can be averaged or cut by coordinate
            if not (math.isfinite(low) and math.isfinite(high) and (low <= high if one_bin else low < high)):
                raise ValueError(f'FIT_REGION_BOUNDS_INVALID: enter two increasing finite {name} bounds')
            bounds.append((name, (low, high)))
        return (('bounds', tuple(bounds)),) + self._plane_selection()

    def _plane_selection(self):
        """The fitted plane or mean, independent of the box bounds."""
        if self.ndim == 3:
            return ()
        normal = self._plane()
        if self._mean_map():
            return (('plane', normal), ('mean', True))
        axis = dict(self._payload.axes)[normal]
        index = self._slice_index()
        if index is None:
            text = self.rows['index'].editor.text().strip()
            raise ValueError(f'FIT_SLICE_INDEX_INVALID: {normal} has bins 0 to {len(axis) - 1}, not {text or "none"}.'
                             f'\n{next_step("FIT_SLICE_INDEX_INVALID")}')
        return (('plane', normal), ('coordinate', float(axis[index])))

    def _admission(self, selection):
        """Why the box cannot be fitted ('' : it can), said with its counts and next step (item 9)."""
        chosen = dict(selection)
        bounds = dict(chosen['bounds'])
        coordinates = dict(self._payload.axes)
        if chosen.get('mean') and not _inside(coordinates[chosen['plane']], *bounds[chosen['plane']]).size:
            normal = chosen['plane']
            return (f'FIT_REGION_EMPTY: no {normal} bin lies in the {normal} range averaged; the mean needs at least '
                    f'one.\n{next_step("FIT_REGION_EMPTY")}')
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
        if chosen.get('mean'):  # the brightest spot of the mean map fitted (E7)
            spot = self._mean_spot(selection)
            self._crop_spot_cache = (key, spot)
            return spot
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

    def _mean_spot(self, selection):
        """The brightest spot of the admitted mean map (E7), in native coordinates."""
        snapshot = self._cached_mean(self._input_key(selection))
        if snapshot is None:
            if self.host.computing:
                raise ValueError('FIT_INPUT_LOADING: wait for the mean map to load.')
            raise ValueError('FIT_INPUT_UNAVAILABLE: choose a valid box to load the mean map.')
        index = brightest_spot(snapshot.values)
        return tuple(float(axis.values[position]) for axis, position in zip(snapshot.axes, index))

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
        """Each shown component's fitted centre, native FWHMs and height, or None if no fit is shown."""
        shown, names = self.outcome, self._fitted_names() if self._payload is not None else ()
        if shown is None:
            return None
        seeds = []
        for component in shown.components:
            try:
                centre = tuple(float(item.value) for item in component.center)
                fwhm = tuple(float(item.value) for item in component.central_fwhm)
            except (TypeError, ValueError):
                return None
            if len(centre) != len(names) or not np.isfinite(centre).all():
                return None
            usable = len(fwhm) == len(names) and np.isfinite(fwhm).all() and min(fwhm) > 0
            height = float(component.height.value)
            seeds.append((component.id, centre, fwhm if usable else None,
                          height if math.isfinite(height) and height > 0 else None))
        return tuple(seeds)

    def seed_admission(self, settings):
        """The first seed's provenance as ``settings`` admit it: (('automatic_seed', ((axis, value), ...)),) when its
        centre row is empty, so the fit starts at the brightest spot in the box; () for a typed centre."""
        seeds = dict(settings).get('seeds') or ()
        if not seeds or self.seed_rows[0][0].editor.text().strip():
            return ()
        return (('automatic_seed', tuple(zip(self._fitted_names(), (float(value) for value in seeds[0][1])))),)

    def run_settings(self, action):
        """The host's settings for ``action`` (its ``FitKind.settings``): the options and the seeds, a running Fit all's
        those it started from."""
        settings = self.fit_settings()
        if action != 'reload' or not self._mean_map():  # a mean's read supplies the data for its automatic seed
            seeds = self._run_seeds if action == 'batch' and self._run_seeds is not None else self._seeds()
            settings['seeds'] = tuple(seeds)
        return tuple(sorted(settings.items()))

    def export_settings(self):
        return dict(self.run_settings('export'))

    # ---- the host's input ----

    def _input_key(self, selection):
        payload = self._payload
        path = self._name if Path(self._name).is_absolute() else payload.inspection.path
        return FitInputKey(self._name, path, payload.result_fingerprint, self._generation, selection=selection)

    def _cached_mean(self, key):
        snapshot = self._mean_input
        if snapshot is not None and replace(snapshot.key, settings=()) == key:
            return snapshot
        return None

    def current(self):
        if self._payload is None:
            return None
        selection = self.selection()
        refusal = self._admission(selection)
        if refusal:
            raise ValueError(refusal)
        payload = self._payload
        key = self._input_key(selection)
        reference = SourceReference(key.path, 'rsm_region', self._name, payload.result_fingerprint,
                                    payload.inspection.request_fingerprint, selection=selection, original_path=key.path)
        cached = self._cached_mean(key)
        if cached is not None:
            return FitTarget(self._name, lambda: cached, reference=reference)
        chosen = dict(selection)
        return FitTarget(self._name, lambda: rsm_region_snapshot(payload, key, bounds=chosen['bounds'],
                         plane=chosen.get('plane'), coordinate=chosen.get('coordinate'),
                         mean=bool(chosen.get('mean'))), reference=reference)

    def scope(self):
        return None if self._payload is None else (
            self._name, self._payload.result_fingerprint, self.selection(), self._generation,
            tuple(target.label for target in self.batch()))

    def batch(self):
        return self.batch_at(self.selection())

    def batch_at(self, selection):
        """The listed results' targets at ``selection`` (Fit all's, or an export's of the fit shown)."""
        return () if self._batch_provider is None else tuple(self._batch_provider(selection))

    def use_typed_store(self, store):
        """Share the page's typed values (one store for its fit windows, item 11)."""
        self.host.use_typed_store(store)

    def configure_batch(self, provider, source_root=None, words=None):
        """The RSM page's results for Fit all (``provider(selection)`` returns cheap ``FitTarget``s, None: no Fit all),
        its Project, the notebooks' data root, and its words for them (``words()`` returns the button's text and tip,
        FIT-ALL-SELECTION-1230). During a Fit all, taken once the run ends."""
        if self._running:
            self._pending['batch'] = (provider, source_root, words)
            return
        changed = source_root != self.host.source_root
        self._batch_provider = provider
        self.host.batch = None if provider is None else self.batch
        self.host.batch_words = None if provider is None else words
        self.source_root = source_root
        if self.host.batch_words is None:
            self._batch_words = None
            self._sync_batch_button()
        else:
            self.host.refresh_batch_words()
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
        self.view.cancel_follow()
        self._fit_after_read = None
        self.host.forget_input()  # another result: a held Fit all keeps its rows (R2-F3)
        self._payload, self._name = payload, str(name)
        self._generation += 1
        self._mean_input = None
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
        return (self.host.computing or self.host.owner.running is not None or self._taking or self._volume_due
                or self._volume_busy())

    def fit(self):
        if self._running:
            return
        self.view.settle_follow()
        if not self._await_mean_for_fit(self.fit):
            self.host._action('fit', None)
            self._begin_fit_run()

    def _begin_fit_run(self):
        """Fit current admitted (his picks "Lock box while fitting" and "Hold all, as Fit all"): until its fit ends or
        Stop, the window holds what Fit all holds (the options, box, rectangle and seeds; a Follow view zoom moves only
        the view; the page's changes wait), the notebook buttons wait (an export would replace the fit on the worker),
        the Fit all button reads Stop and the status counts the time the fit has run. A refused fit asked for
        nothing."""
        request = self.host.owner.wanted
        if self._running or request is None or request.action != 'fit':
            return
        self._fit_request, self._fit_started = request, time.monotonic()
        self.set_batch_running(True)
        self.export_actions.set_running(_EXPORT_WAITS)
        self._fit_tick()
        self._fit_clock.start()

    def _fit_elapsed(self):
        seconds = max(0, int(time.monotonic() - self._fit_started))
        return f'{seconds // 60}:{seconds % 60:02d}'

    def _fit_tick(self):
        request = self._fit_request
        if request is None:
            return
        if self.host.owner.wanted is not request:  # it ended without reaching the window (a foreign invalidate)
            self.set_batch_running(False)
            return
        self.status.setText(_FIT_RUNNING.format(elapsed=self._fit_elapsed()))

    def _end_fit_run(self):
        """Fit current's run state goes: the clock stops and the notebook buttons are the owner's again."""
        if self._fit_request is None:
            return
        self._fit_request = None
        self._fit_clock.stop()
        self.export_actions.set_running('')

    def _stop_fit(self):
        """Stop pressed during Fit current: its fit goes now, and the window keeps the box, its options and any fit
        shown before it; what the page sent meanwhile is taken next."""
        elapsed = self._fit_elapsed()
        self.host.stop_fit(self._fit_request)
        self.set_batch_running(False)
        self.status.setText(_FIT_STOPPED.format(elapsed=elapsed))

    def _await_mean_for_fit(self, fit):
        """Continue the click after its new mean map is read, so the automatic seed uses that same map."""
        request = self.host.owner.wanted
        if (request is None or request.action != 'reload' or not self._mean_map()
                or self.seed_rows[0][0].editor.text().strip()):
            return False
        self._fit_after_read = request.scope, fit
        return True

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
                self.view.cancel_follow()
                self._display_index = -1
                self._repaint()
                return
            if self._ready:
                self._apply_start()
        self._input_changed()

    def _start_changed(self):
        if self._payload is None:
            return
        self.view.cancel_follow()
        self._note = ''
        if self._start() == BRIGHTEST and self._spot is None:
            self.host.forget_input()
            self._ready = False
            self._find_spot()
            return
        self._apply_start()
        self._input_changed()

    def _input_changed(self, *, from_follow=False):
        """The box, the slice or a setting changed: the shown fit goes (a held Fit all keeps its rows, R2-F3) and the
        box is read again. Fit current or a Fit all holds the box it admitted: a row committing as the run locks it (its
        focus leaving) changes nothing."""
        if self._payload is None or not self._ready or self._running:
            return
        if not from_follow:
            self.view.cancel_follow()
        self._fit_after_read = None
        self._keep_title = True  # the result shown is read again: the file name beside 3D Viewer stays (item 5)
        try:
            self.host.forget_input()
            self.host.follow_input()
        finally:
            self._keep_title = False

    def _draft_changed(self, *_args):
        if self._payload is not None and self._ready and not self._running:
            self.view.cancel_follow()
            self._fit_after_read = None
            self._keep_title = True
            try:
                self.host.forget_input()
            finally:
                self._keep_title = False

    def _box_edited(self):
        """A bounds edit (RSM-RANGES-FROM-VIEW-1229, his pick "Keep for every box edit"): a Follow view zoom, a typed
        box row, the rectangle, or a Main view push changing only the box. A read or fit still computing is dropped and
        the new box read; the fit shown stays, with its table, trend and status, until Fit current, the status adding
        the "Next fit" note. What is fitted still clears it (``_input_changed``). With no fit shown there is nothing to
        keep: it is any input change, which first drops a read still computing, also when the new box is refused. So is
        a fit of another result (``_keeps_shown_fit``). A run holds the box it admitted (``_input_changed``)."""
        if self._payload is None or not self._ready or self._running:
            return
        self._fit_after_read = None
        if not self._keeps_shown_fit():
            self._input_changed(from_follow=True)
            return
        self.host.follow_input(keep_shown=True)
        if self.outcome is not None:
            self._sync_next_fit_note()
        self._schedule_volume()  # the 3-D view shows the box in the rows also when its read is refused (item 3)

    def _keeps_shown_fit(self):
        """Whether a bounds edit keeps the fit shown: one is shown and it is of the result this window reads (review 1
        C admits only a comparison of the input read). A held Fit all shows its last frame, which may be another listed
        result's: a bounds edit drops that fit, as before, and its rows stay (R2-F3)."""
        shown = self.host.shown_snapshot
        if self.host.shown_outcome is None or shown is None or self._payload is None:
            return False
        own = self._input_key(shown.key.selection)
        # Batch targets count page form revisions; Fit current counts the window's result admissions.
        return ((shown.key.result_identity, shown.key.path, shown.key.fingerprint)
                == (own.result_identity, own.path, own.fingerprint))

    def _box_row_edited(self):
        """A typed box row: a bounds edit, the box no longer the one a start or Follow view set (its note goes)."""
        self.view.cancel_follow()
        self._note = ''
        self._box_edited()

    def _region_changed(self, _key, region):
        """The rectangle dragged on the data panel (R2-F5): its bounds become the box rows' exact values."""
        if region is None or self.ndim != 2 or self._running or self._payload is None:
            return
        for name, bounds in ((region.x_axis[0], region.x), (region.y_axis[0], region.y)):
            if name in self.range_rows:
                self.range_rows[name].set_values(*bounds)
        self._box_row_edited()

    def _shows_current_box(self):
        """Whether the fit shown is of the current box (a bounds edit may keep one of another, review 1 C)."""
        shown = self.host.shown_snapshot
        if not self._keeps_shown_fit():
            return False
        try:
            return shown.key.selection == self.selection()
        except ValueError:
            return False

    def _sync_next_fit_note(self):
        """The status's "Next fit" note while the box differs from the fit shown's (RSM-RANGES-FROM-VIEW-1229): the axes
        whose bounds differ, compared exactly (a mean's averaged range among them; a cut plane's normal range is not
        used), then how the box was set; gone when they match."""
        text = strip_next_fit_note(self.status.text())
        shown = self.host.shown_snapshot if self.outcome is not None else None
        note = ''
        if shown is not None:
            chosen = dict(shown.key.selection)
            fitted = dict(chosen.get('bounds', ()))
            try:
                pending = dict(dict(self.selection())['bounds'])
            except ValueError:
                pending = {}
            cut = chosen.get('plane') if 'coordinate' in chosen else None
            note = next_fit_note(tuple((name, pending[name], fitted[name]) for name in fitted
                                       if name != cut and name in pending))
        if note and self._note:
            note = f'{note} {self._note}'
        self.status.setText(f'{text}\n{note}' if note else text)

    def _export_snapshot(self):
        """The input the export names: the fit shown's (a bounds edit may keep one of another box, review 1 D), else
        the input read."""
        shown = self.host.shown_snapshot
        return shown if shown is not None and self.outcome is not None else self.host.snapshot

    def _view_command(self, command):
        if command.kind is ShellCommandKind.PAGE_TOOL:
            if command.value == 'volume':
                self.show_volume()
            return
        if command.kind is ShellCommandKind.SET_PANEL_INDEX and self.ndim == 3:
            self.view.cancel_follow()
            self._display_index = int(command.value)
        elif command.kind is ShellCommandKind.SET_LOG_SCALE:
            self._log_scale = bool(command.value)
        elif command.kind is ShellCommandKind.SET_COLOR_MAP:
            self._color_map = str(command.value)
        elif command.kind is ShellCommandKind.SET_SURFACE:
            self._surface = bool(command.value)
        else:
            return
        self._repaint()

    # ---- the run surface (FitRunSurface) ----

    def _batch_clicked(self):
        if self._fit_request is not None:  # Fit current's Stop; never Fit all's (a single fit is no run to stop)
            self._stop_fit()
            return
        if not self._running:  # Fit all starts from the shown fit of this box (his "From the current fit"); a fit kept
            # of another box seeds nothing, so the box's own seeds are used (review 1 C)
            self.view.settle_follow()
            self._run_seeds = self._shown_seeds() if self._shows_current_box() else None
            if self._run_seeds is None and self._await_mean_for_fit(self._batch_clicked):
                return
        try:
            self.host._batch()
        except ValueError as error:
            self.status.setText(_explained(error))

    def _sync_batch_button(self):
        if self._running:
            self.batch_btn.setEnabled(not getattr(self, '_stopping', False))
            self.batch_btn.setToolTip(STOP_TIP if self._fit_request is None else _STOP_FIT_TIP)
            return
        available = self._batch_provider is not None
        if self._batch_words is not None:
            text, tip = self._batch_words
        elif available:  # a page that says no words: what Fit all fits, uncounted
            text, tip = FIT_ALL, f"Fit all fits the results listed on the RSM page. {RULE} {BATCH_DETAIL}"
        else:
            text, tip = fit_all_words(0, False, 'RSM', BATCH_DETAIL, waiting=_BATCH_WAITS)
        self.batch_idle = text
        self.batch_btn.setText(text)
        self.batch_btn.setEnabled(available)
        self.batch_btn.setToolTip(tip)

    def set_batch_words(self, text, tip):
        """The RSM page's Fit all words (FIT-ALL-SELECTION-1230): what it will fit, "Fit all (12)" or "Fit 3
        selected", and its tip. A run in flight keeps its Stop; its end shows these."""
        self._batch_words = (str(text), str(tip))
        self._sync_batch_button()

    def refresh_batch_words(self):
        """The page's highlight or list changed: Fit all says what it now fits."""
        self.host.refresh_batch_words()

    def _lock_inputs(self, locked):
        """A Fit all keeps the box it admitted (R2-F5): the rectangle and the seeds are locked with the options."""
        self.view.set_regions_locked(locked)
        for rows in self.seed_rows:
            for row in rows:
                row.setEnabled(not locked)

    def set_batch_running(self, running):
        """A Fit all, or Fit current (``_begin_fit_run``), starting or ending: the host ends either at its terminal."""
        self._running = bool(running)
        if not running:
            self._end_fit_run()
        self.fit_button.setEnabled(not running)
        show_run(self, running, self._lock_inputs, pausable=self._fit_request is None)
        self._sync_batch_button()
        if not running:  # after the host has held the run's rows and receipt
            self._taking = True
            QtCore.QTimer.singleShot(0, self, self._take_pending)

    def _take_pending(self):
        """What the page sent during a Fit all: its results and Project, then the result it shows, else its Main view."""
        self._taking = False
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
        if self._fit_request is not None and self.host.owner.wanted is not self._fit_request:
            self.set_batch_running(False)  # its fit dropped with the input (the host's ``invalidate``)
        self.view.clear_keyed(title=Path(self._name).name if self._keep_title else '')
        self.table.clear_rows()
        self._display_index = -1
        self._schedule_volume()  # the fit shown went: the 3D Viewer's model goes with it

    # ---- display ----

    def show_input(self):
        """The box as read, before any fit: the data panel, and what the status says of the box."""
        snapshot = self.host.snapshot
        self.fit_button.setEnabled(not self._running)
        if snapshot is None:
            return
        key = replace(snapshot.key, settings=())
        if dict(key.selection).get('mean') and key == self._input_key(key.selection):
            self._mean_input = snapshot
        shown = self.host.shown_outcome
        self.paint(shown)
        if shown is not None:  # a bounds edit kept the fit (his pick "Keep for every box edit"): its status stays
            self._sync_next_fit_note()
        else:
            shape = ' × '.join(str(axis.values.size) for axis in snapshot.axes)
            text = self._note or f'{Path(snapshot.key.result_identity).name}: {shape} bins in the box. Fit current fits them.'
            note = _mean_note(snapshot.key.selection)  # what a mean map is (E8)
            self.status.setText(f'{text}\n{note}' if note else text)
        pending, self._fit_after_read = self._fit_after_read, None
        if pending is not None and self._cached_mean(key) is not None and pending[0] == self.scope():
            pending[1]()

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
        data alone), a box's slice along its plane normal at the navigated index; a plane's rectangle on its data while
        Follow view is off. A fit kept over a bounds edit (RSM-RANGES-FROM-VIEW-1229, review 1 C) keeps its model and
        residual on the fitted box while the data panel draws the new one, each panel at its own extent (no linked
        axes): in 3-D at the fitted plane nearest the data slice's coordinate, blank outside the fitted interval and
        without navigation of their own; Surface then draws the data without the old model's wire."""
        snapshot = self.host.snapshot
        if snapshot is None:
            return
        result = None if outcome is None else getattr(getattr(outcome, 'result', None), 'payload', None)
        fitted = self.host.shown_snapshot if result is not None and self.host.shown_snapshot is not None else snapshot
        apart = fitted.key.selection != snapshot.key.selection
        values = np.asarray(snapshot.values, dtype=float)
        if self.ndim == 3:
            names = [axis.name for axis in snapshot.axes]
            plane = self._plane() if self._plane() in names else names[-1]
            normal = names.index(plane)
            along = np.asarray(snapshot.axes[normal].values, dtype=float)
            drawn = self._display_at
            if drawn is not None and drawn[0] != snapshot.key and drawn[2] == plane and self._display_index >= 0:
                nearest = _nearest_plane(along, drawn[1])  # another box: the slice at the coordinate drawn, if held
                self._display_index = -1 if nearest is None else nearest
            if not 0 <= self._display_index < values.shape[normal]:
                self._display_index = self._default_slice(snapshot, normal)
            index = self._display_index
            self._display_at = (snapshot.key, float(along[index]), plane)
            axes = tuple(axis for position, axis in enumerate(snapshot.axes) if position != normal)
            data = np.take(values, index, axis=normal)
            captions = tuple(f'{value:.6g}' for value in along)
        else:
            plane, index, captions, axes, data = None, 0, (), snapshot.axes, values
        blank = np.full(data.shape, np.nan)
        model_axes = axes
        if result is None:
            images = (data, blank, blank)
        elif not apart:
            comparison = result.comparison_slice(values, plane, index) if self.ndim == 3 else result.comparison(values)
            images = (comparison.data, comparison.model, comparison.residual)
        else:
            model, residual, model_axes = self._kept_comparison(
                result, fitted, plane, None if plane is None else float(snapshot.axes[normal].values[index]))
            images = (data, model, residual)
        steps = (self.ndim == 3, self.ndim == 3 and not apart, self.ndim == 3 and not apart)
        panels = tuple(KeyedImageProjection(key, key.instance.title(), np.asarray(image).T,
            AxisProjection(each[0].values, each[0].name, each[0].unit),
            AxisProjection(each[1].values, each[1].name, each[1].unit), index if step else 0,
            captions if step else (), navigation=step, presentation='signed' if key is _KEYS[2] else 'shared')
            for key, image, each, step in zip(_KEYS, images, (axes, model_axes, model_axes), steps))
        self.view.reconcile_keyed(KeyedPanelsProjection(_LAYOUT, panels,
            title=Path(snapshot.key.result_identity).name, log_scale=self._log_scale, color_map=self._color_map,
            share_axis=not apart, surface_panels=(_KEYS[0], None if apart else _KEYS[1]), surface=self._surface))
        self._sync_rectangle()
        self._schedule_volume()

    def _kept_comparison(self, result, fitted, plane, coordinate):
        """A kept fit's model and residual on its own box, with their axes (review 1 C): a plane's whole map; a box's
        slice at the fitted plane nearest ``coordinate``, blank outside the fitted interval."""
        values = np.asarray(fitted.values, dtype=float)
        if plane is None:
            comparison = result.comparison(values)
            return comparison.model, comparison.residual, fitted.axes
        normal = [axis.name for axis in fitted.axes].index(plane)
        axes = tuple(axis for position, axis in enumerate(fitted.axes) if position != normal)
        nearest = _nearest_plane(fitted.axes[normal].values, coordinate)
        if nearest is None:
            blank = np.full(np.take(values, 0, axis=normal).shape, np.nan)
            return blank, blank, axes
        comparison = result.comparison_slice(values, plane, nearest)
        return comparison.model, comparison.residual, axes

    def _sync_rectangle(self, *_args):
        """The 2-D box's rectangle on the data panel while Follow view is off; on, the box is the view, so none shows
        (as a 1-D window hides its band)."""
        snapshot = self.host.snapshot
        if self.ndim != 2 or snapshot is None or self.view.keyed_projection is None:
            return
        region = None
        if not self.view.follow_view.isChecked():
            x, y = snapshot.axes
            bounds = dict(dict(snapshot.key.selection).get('bounds', ()))
            if x.name in bounds and y.name in bounds:
                region = RectRegion(tuple(bounds[x.name]), tuple(bounds[y.name]), (x.name, x.unit), (y.name, y.unit))
        self.view.set_keyed_region(_KEYS[0], region)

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

    # ---- the 3D Viewer (D) ----

    def show_volume(self):
        """The 3D Viewer (D1, his "a button on top that shows the full 3d data volume as well as the 3d fit using the
        same 3d viewer like that in the main window", his pick "Data and fit side by side"): the box in the rows beside
        the fitted model in the same box (RSM-3D-REGION-WINDOW-1229, his picks "The box" and "Mirror there too"), in
        their own window, which follows the box and the fit shown."""
        if self.volume_window is None:
            from xdart.gui.tabs.rsm.tool_windows import RSMVolumeWindow  # region windows are RSM's tools (D3)
            self.volume_window = RSMVolumeWindow(self, compare=True)
            self.volume_window.closed.connect(self._volume_window_closed)
        self.volume_window.show()
        self.volume_window.raise_()
        self.volume_window.activateWindow()
        self._update_volume()

    def use_payloads(self, payloads):
        """The page's admitted results, ``payloads(path)`` (one, or None), so the 3D Viewer shows a fitted result from
        the buffer the page holds rather than reading it again."""
        self._payloads = payloads

    def _slices_toggled(self, slices):
        """Slices (H5): the panels again, and the 3-D view lets its volumes go, as closing the 3D Viewer does (the
        window's read goes too unless the 3D Viewer still shows it); off, the 3-D view draws them again from what the
        window holds. The slices' normal shows only with them (item 9)."""
        self.rows['plane'].setVisible(bool(slices))
        if slices:
            self.comparison.release()
            if self.volume_window is None or not self.volume_window.isVisible():
                self._volume_closed()
        else:
            self._schedule_volume()

    def _volume_targets(self):
        """The 3-D displays kept on the fit shown: this window's own 3-D view while it shows (H5), and the 3D Viewer
        while it is open."""
        targets = []
        if self.comparison is not None and self.view.volume_shown and self.isVisible():
            targets.append(self.comparison)
        if self.volume_window is not None and self.volume_window.isVisible():
            targets.append(self.volume_window)
        return targets

    def _show_volumes(self, targets, name, data, fit, source):
        if isinstance(data, str):
            self._volume_projection = None
        if isinstance(fit, str):
            self._volume_model = None
        for target in targets:
            if target is self.volume_window:
                target.show_comparison(name, data, fit, source=source)
            else:
                target.show_comparison(data, fit, source=source)

    def _schedule_volume(self):
        """Bring the 3-D displays up to date once the event in hand is done (a run's end shows its input, then its
        fit: one update for both); the window is active until then. A hidden display starts no work."""
        if self._volume_due or not self._volume_targets():
            return
        self._volume_due = True
        QtCore.QTimer.singleShot(0, self, self._update_volume)

    def _update_volume(self):
        """Keep the 3-D displays (``_volume_targets``) on the box in the rows (RSM-3D-REGION-WINDOW-1229, his picks
        "The box", "The box in the rows" and "The box, fit side empty"): the data in that box, on the grid of the
        result the fit shown was made on (its identity and fingerprint: a Fit all may end on another result than this
        window's; with no fit shown, this window's result), beside the shown fit's model on the same frame where the
        fitted box overlaps it and blank elsewhere; with no fit shown, no model. While the rows make no box, the fit
        shown keeps its fitted box; with no fit, the data side says why."""
        self._volume_due = False
        targets = self._volume_targets()
        if not targets:
            return
        shown, snapshot = self.outcome, self.host.shown_snapshot  # the fitted box, also after a bounds edit
        if shown is not None and snapshot is not None:
            key = snapshot.key
            source = (key.result_identity, key.path, key.fingerprint)
        elif self._payload is not None:
            shown, snapshot = None, None
            source = (self._name, self._name, self._payload.result_fingerprint)
        else:
            self._volume_data = self._volume_projection = self._volume_model = None
            self._show_volumes(targets, '', 'Select a recorded RSM result to fit.', _NO_FIT, None)
            return
        name = Path(source[0]).name
        payload = self._volume_payload(source)
        if payload is None:
            if self._volume_failed is not None:
                data = (f'VOLUME_SOURCE_UNAVAILABLE: {name} could not be read and verified '
                        f'({self._volume_failed[1]}).')
                fit = "No comparison: the fitted result's volume is unavailable."
            else:
                data, fit = f'Reading {name}…', _NO_FIT if shown is None else _MODEL_WAITS
            self._show_volumes(targets, name, data, fit, source)
            return
        box = self._volume_box(payload, snapshot, name)
        if isinstance(box, str):
            self._show_volumes(targets, name, box, _NO_FIT, source)
            return
        data = self._data_projection(source, payload, box, name)
        fit = _NO_FIT if shown is None else self._model_projection(shown, snapshot, payload, box[0], data, name)
        self._show_volumes(targets, name, data, fit, source)

    def _volume_box(self, payload, snapshot, name):
        """The box the 3-D displays show, as ``(slices, fitted)``: one slice per axis of ``payload``'s grid holding the
        bins ``rsm_region_snapshot`` selects for the box in the rows, or while the rows make no box, for the fitted box
        of the fit shown (``snapshot``; ``fitted`` True); else why there is none."""
        try:
            bounds, fitted = dict(dict(self.selection())['bounds']), False
        except ValueError as error:
            if snapshot is None:
                return str(error)
            bounds = {axis.name: (float(np.min(axis.values)), float(np.max(axis.values))) for axis in snapshot.axes}
            fitted = True
        slices = []
        for axis_name, values in payload.axes:
            if axis_name not in bounds:  # an axis the box does not bound: all of it
                slices.append(slice(0, len(values)))
                continue
            bins = _inside(values, *bounds[axis_name])
            if not bins.size:
                return f'No {axis_name} bin of {name} lies in the box: its {axis_name} range is outside the result.'
            slices.append(slice(int(bins[0]), int(bins[-1]) + 1))
        return tuple(slices), fitted

    def _volume_payload(self, source):
        """The admitted payload of ``source`` (identity, path, fingerprint): this window's, the one read for it, or the
        page's; else None, with a read asked for (latest only). A refusal holds while its source stays selected."""
        identity, path, fingerprint = source
        if self._volume_failed is not None and self._volume_failed[0] != source:
            self._volume_failed = None
        held = None
        if self._payload is not None and identity == self._name and self._payload.result_fingerprint == fingerprint:
            held = self._payload
        elif self._volume_data is not None and self._volume_data[0] == source:
            held = self._volume_data[1]
        elif self._payloads is not None:
            supplied = self._payloads(path)
            if supplied is not None and supplied.result_fingerprint == fingerprint:
                held = supplied
        if held is not None:
            if self._volume_reader is not None:
                self._volume_reader.ask(None)
            self._volume_data, self._volume_failed = (source, held), None
            return held
        self._volume_data = self._volume_projection = None
        if self._volume_failed is None:
            if self._volume_reader is None:  # asked only for a payload it does not hold, so every ask reads: a
                # source read before and let go since is read again, never taken as shown
                self._volume_reader = LatestRequestOwner(lambda request, cancel, progress: _read_volume(
                    request, cancel, progress), self._volume_read, same=lambda one, other: one == other,
                    unchanged=lambda _request, _shown: False, parent=self)
            self._volume_reader.ask(source)
        return None

    def _volume_read(self, request, terminal):
        """A source read returned (the reader's ``done``): kept and shown, or its failure named; whether shown."""
        from xdart.gui.pages.operation_owner import OperationTerminalStatus
        payload = terminal.payload if terminal.status is OperationTerminalStatus.RETURNED else None
        if (type(payload) is not AnalysisArtifactPayload or payload.kind is not AnalysisArtifactKind.RSM
                or payload.result_fingerprint != request[2]):
            self._volume_failed = (request, terminal.failure_message or 'not an admitted RSM result')
        else:
            self._volume_data, self._volume_failed = (request, payload), None
        self._update_volume()
        return payload is not None and self._volume_failed is None

    def _data_projection(self, source, payload, box, name):
        """The data side's projection: ``payload``'s recorded buffer in ``box`` (a view of it, not a copy), made once
        per payload and box."""
        from xdart.gui.tabs.scattering.volume_view import VolumeProjection
        slices, fitted = box
        held = self._volume_projection
        if held is not None and held[0] == source and held[1] is payload and held[2] == box:
            return held[3]
        names = tuple(axis_name for axis_name, _values in payload.axes)
        axes = tuple(np.asarray(values, dtype=float)[part] for (_axis_name, values), part in zip(payload.axes, slices))
        title = f'Data: the fitted box — {name}' if fitted else f'Data: the box in the rows — {name}'
        projection = VolumeProjection(np.asarray(payload.intensity)[slices], axes, _volume_labels(names), title)
        self._volume_projection = (source, payload, box, projection)
        return projection

    def _model_projection(self, shown, snapshot, payload, slices, data, name):
        """The fit side's projection: ``shown``'s model on the data side's frame (``data``, the box ``slices`` of
        ``payload``'s grid), placed by the fitted box's native axes where that box overlaps the frame and blank (NaN)
        elsewhere: all blank when they do not overlap (REVIEW-1). The frame is made only within the 3D Viewer's size
        limit; made once per shown fit and frame."""
        from xdart.gui.tabs.scattering.volume_view import VolumeProjection
        from xrd_tools.rsm.volume_render import VolumeRenderRefused, check_render_size
        held = self._volume_model
        if held is not None and held[0] is shown and held[1] is data:
            return held[2]
        try:
            check_render_size(data.values.shape)  # before the frame is made (REVIEW-1)
        except VolumeRenderRefused as refused:
            return f'{refused}. The fitted model draws in a box within the limit.'
        names = [axis_name for axis_name, _values in payload.axes]
        fitted_names = [axis.name for axis in snapshot.axes]
        model = np.asarray(shown.model(), dtype=np.float32)
        if sorted(fitted_names) != sorted(names) or model.ndim != len(names):
            return "No comparison: the fitted box's axes are not this result's."
        model = np.transpose(model, [fitted_names.index(axis_name) for axis_name in names])
        fitted_axes = {axis.name: axis.values for axis in snapshot.axes}
        frame = np.full(data.values.shape, np.nan, dtype=np.float32)
        into, out_of, same = [], [], True
        for (axis_name, values), part, size in zip(payload.axes, slices, model.shape):
            start = _placement(values, fitted_axes[axis_name])
            if start is None:
                return "No comparison: the fitted box is not on this result's grid."
            low, high = max(part.start, start), min(part.stop, start + size)
            same = same and (part.start, part.stop) == (start, start + size)
            into.append(slice(low - part.start, high - part.start))
            out_of.append(slice(low - start, high - start))
        overlap = all(part.stop > part.start for part in into)
        if overlap:
            frame[tuple(into)] = model[tuple(out_of)]
        title = ('Fit: model on the fitted box' if same else 'Fit: model where the fitted box overlaps this one'
                 if overlap else 'Fit: the fitted box lies outside this one')
        projection = VolumeProjection(frame, data.axes, data.labels, f'{title} — {name}')
        self._volume_model = (shown, data, projection)
        return projection

    def _volume_busy(self):
        """Whether the 3D Viewer reads a source or draws a side."""
        reader = self._volume_reader
        return ((reader is not None and (reader.computing or reader.running is not None))
                or (self.volume_window is not None and self.volume_window.computing)
                or (self.comparison is not None and self.comparison.computing))

    def _volume_window_closed(self):
        """The 3D Viewer closed: its views let go already; the window's read and what it holds go too, unless this
        window's own 3-D view still shows them (H5)."""
        if self.comparison is not None and self.view.volume_shown and self.isVisible():
            return
        self._volume_closed()

    def _volume_closed(self):
        """The 3-D displays closed: their views let go already; the read and what it holds go too."""
        if self._volume_reader is not None:
            self._volume_reader.release()
        self._volume_data = self._volume_projection = self._volume_model = self._volume_failed = None
        self._volume_due = False

    # ---- lifetime ----

    def release(self):
        self._pending.clear()
        if self._fit_request is not None:  # a Fit current dropped by closing: its Stop, locks and clock go with it
            self.set_batch_running(False)
            self.status.setText('')
        self._fit_after_read = None
        self._payload, self._spot, self._ready = None, None, False
        self._mean_input = None
        self._generation += 1
        self.advanced.hide()
        if self.volume_window is not None:  # D3: the 3D Viewer closes with the window, its read and draws dropped
            self.volume_window.release()
            self.volume_window.hide()
        if self.comparison is not None:  # H5: and its own 3-D view lets its volumes go
            self.comparison.release()
        self._volume_closed()
        self.host.invalidate()

    def shutdown(self):
        """The host's worker and the 3-D displays' (the read and every draw) closed: every owner asked on each visit,
        the first receipt not CLEAN returned, else CLEAN."""
        self.release()
        receipts = [self.host.shutdown()]
        if self.volume_window is not None:
            receipts.append(self.volume_window.shutdown())
        if self.comparison is not None:
            receipts.append(self.comparison.shutdown())
        if self._volume_reader is not None:
            receipts.append(self._volume_reader.shutdown())
        return next((receipt for receipt in receipts if receipt.status is not PageCleanup.CLEAN), receipts[0])

    def showEvent(self, event):
        super().showEvent(event)
        self._schedule_volume()  # its own 3-D view (H5) draws once the window shows

    def hideEvent(self, event):
        # closed, the window lets go of its result and fit once the event loop runs again; minimised (spontaneous) it
        # keeps them. On a real display Qt makes a shown window again when a GL view first comes into it or into a
        # window it owns (Surface, the 3D Viewer): a hide and a show at once, after which it is still shown and keeps
        # them (his live check: taking that hide for a close, Surface stayed on, a slice step did nothing and the 3D
        # Viewer had no data)
        if not event.spontaneous():
            QtCore.QTimer.singleShot(0, self, self._release_if_closed)
        super().hideEvent(event)

    def _release_if_closed(self):
        if not self.isVisible():
            self.release()


__all__ = ['BRIGHTEST', 'MAIN_VIEW', 'RegionFitWindow']
