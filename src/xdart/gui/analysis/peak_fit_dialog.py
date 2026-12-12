# -*- coding: utf-8 -*-
"""Self-contained Peak Fitting popup (Direction-A Tools).

Opens from the bottom-left Tools card. Fits the currently displayed 1-D integrated pattern over a user-chosen range
(auto-detecting peaks by default) and shows data, fit and residual, a parameter trend and a results table, isolated
from the main display. Non-modal so the user can change the selected frame and re-fit.

It builds no display or editor widget of its own (hard rule 14; FIT-TOOLS-2026-10 phase 0): its rows are the shared
Controls rows (``FormRow``, ``RangeRow``) in ``SectionCard``s (its rarely changed values in an Advanced card), its
plots ``FitView`` (whose fit range is the dragged range), its trend ``TrendView`` and its table ``ResultsTable``. Int's page drives it through ``vnext_submit`` (its analysis slot runs the headless displayed-fit
operation); without it, the dialog's own path fits through the headless analyzer. ``lmfit`` (the ``xrd-tools[fitting]``
extra) is imported lazily so xdart still launches without it.

NEXT-128-PEAK-FIT: Pearson VII and split pseudo-Voigt; the template backgrounds through the shared
``BackgroundTemplateRow`` (Phase Analysis mounts the same row); a "?" on every option (``xrd_tools.help_topics``
``peak-fit.*``); and Save settings… / Load settings… through the shared ``PageSettings``, with no last-session restore.

NEXT-128-WINDOW-POLISH (the maintainer, 2026-11-02 and 11-03): laid out as Phase Analysis on the shared
``ToolWindowSplit``, options left and plots right, the advanced options in that column; Auto in the Peaks row; every
"?" in one column; Full on by default, the range's ends shown greyed until Full is off.

NEXT-128 background degrees (the maintainer, 2026-11-03): Polynomial (replacing Linear and Constant) and Chebyshev,
alone or after Template, each of the degree in the shared box in the Background row (``background_degree``).
"""

import logging
import math
from pathlib import Path

from xrd_tools.help_topics import diagnostic_text
from xrd_tools.session.readiness import (
    ControlFieldKind, ControlFormField, SectionId, integer_field_refusal,
)

import numpy as np
from dataclasses import replace
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from xdart.gui.pages.values import CloseReceipt, PageCleanup
from xdart.gui.tools.page_settings import PageSettings, SettingsKind, check_fields, plain, saved_fields

from xdart.gui.tabs.scattering.fit_view import (
    FitPanel, FitProjection, FitSeries, FitView, fit_result_series, full_range_row,
)
from xdart.gui.tabs.scattering.results_table import (
    PEAK_OUTCOME_HEADERS, ResultsTable, peak_outcome_rows, peak_parameter_rows,
)
from xdart.gui.tabs.scattering.trend_view import TrendView
from xdart.gui.widgets.controls_panel import FormRow, RangeRow, SectionCard
from xdart.gui.widgets.retained_dialog import RetainedDialogKeyPolicy
from .fit_export import ShownFitDisplay

logger = logging.getLogger(__name__)

_MAX_PEAKS = 12

# Auto-detect prominence floor: a candidate must rise at least this many
# robust noise-sigmas above the local floor to count as a peak.  Keeps
# peakless/diffuse scatter (e.g. a grazing-incidence cut with no rings in
# range) from latching onto noise spikes and grinding a doomed 12-component
# fit — instead it auto-detects nothing and says so immediately.
_NOISE_SIGMA = 5.0

# (display label, fit_peaks model string)
_MODELS = [
    ("Pseudo-Voigt", "pseudovoigt"),
    ("Gaussian", "gaussian"),
    ("Lorentzian", "lorentzian"),
    ("Voigt", "voigt"),
    ("Pearson VII", "pearson7"),
    ("Split pseudo-Voigt", "split_pseudovoigt"),
]
# (display label, background choice): a choice that takes a degree names it in the fit_peaks background string with
# the degree in the box beside it, "polynomial2" (NEXT-128, the maintainer's "Polynomial (this can replace Linear,
# constant)"); Polynomial 1 is the earlier default Linear
_BACKGROUNDS = [
    ("None", "none"),
    ("Polynomial", "polynomial"),
    ("Chebyshev", "chebyshev"),
    ("Template", "template"),
    ("Template + polynomial", "template+polynomial"),
    ("Template + Chebyshev", "template+chebyshev"),
]
#: each group of options' help topic (``xrd_tools.help_topics``)
TOPICS = {"model": "peak-fit.model", "background": "peak-fit.background", "peaks": "peak-fit.peaks",
          "range": "peak-fit.range", "weighting": "peak-fit.weighting", "batch": "peak-fit.batch"}
#: the Source card's help, shared with Phase Analysis (NEXT-128-WINDOW-POLISH item 11)
SOURCE_TOPIC = "fit.source"
SOURCE_TIP = ("What Fit current, Fit all and Reload read: the trace Int shows (the default) or a file you choose, a "
              "processed NeXus result's frame or an .xye file.")
_BATCH_TIP = "Fit every frame in the scan with these settings, then plot the parameters vs frame number."
#: why the Source card's Frame row waits (NEXT-128-WINDOW-POLISH item 14), in both windows
_FRAMES_WAIT = "Fit all is running; step frames when it is done."
#: the run buttons' words (NEXT-128-WINDOW-POLISH item 14, the maintainer, 2026-11-04: "add a Pause/Resume button in
#: addition to Cancel. And replace Cancel with Stop. Also replace Fit/Batch with Fit Current/Fit All or something like
#: that for clarity"), in both windows, with their tips
FIT_CURRENT, FIT_ALL, STOP, PAUSE, RESUME = "Fit current", "Fit all", "Stop", "Pause", "Resume"
FIT_CURRENT_TIP = "Fit the frame shown with these settings."
STOP_TIP = "Stop after the frame being fitted: every frame fitted so far stays in the trend, the table and Save CSV."
PAUSE_TIP = "Pause after the frame being fitted; Resume continues with the next frame."
RESUME_TIP = "Continue fitting with the next frame."
#: the Peak Fitter's saved settings (Save settings…, Load settings…); no last-session restore
PEAK_FIT_SETTINGS = SettingsKind("xdart-peak-fit-settings", 1, "peak_fit_settings", "Peak Fitter",
                                 sections=("background_template",))
_RANGE_KEYS = ("range_low", "range_high")
#: why the template row waits (NEXT-128-WINDOW-POLISH PF9)
_TEMPLATE_WAITS = ("Choose a Template background first (Template, Template + polynomial or Template + Chebyshev): "
                   "these controls set its template.")
_TEXT_KEYS = ("centers", "sigma_init", "sigma_min", "sigma_max", "center_delta", "fraction")


def _path(name):
    return ("peak_fit", name)


def _trace_title(trace, number=None):
    """The fit view's title for a trace: its name and its frame as Int's footer numbers it (``number``, from 1;
    NEXT-128-WINDOW-POLISH item 14: "Fit Should also start from 1 like Int"). A stored row's receipt carries its
    selection, which is never shown (it named the frame "meaning='radial';frame=4;..."): its name is its file's."""
    receipt = getattr(trace, "receipt", None)
    label = str(getattr(receipt, "frame_label", ""))
    stored = "=" in label
    if number is not None:
        return f"{Path(receipt.artifact).stem if stored else trace.title} · frame {number}"
    return trace.title if stored or not label else f"{trace.title} · frame {label}"


def _frame_title(dialog, trace):
    """``trace``'s title in ``dialog``, numbered by the host's ``frame_number`` (Int's windows; others keep theirs)."""
    number = None
    if callable(getattr(dialog, "frame_number", None)):
        try:
            number = dialog.frame_number(trace)
        except (OSError, ValueError, KeyError, TypeError):
            number = None
    return _trace_title(trace, number)


def pause_button(parent=None):
    """Fit all's Pause, beside its Stop: shown only while a run runs (both windows)."""
    button = QtWidgets.QPushButton(PAUSE, parent)
    button.setObjectName("fitRunPause")
    button.setAutoDefault(False)
    button.setToolTip(PAUSE_TIP)
    button.hide()
    return button


def show_run(dialog, running, lock_inputs=None, *, idle=None, pausable=True):
    """A window as its Fit all starts or ends (every fit window): Fit all reads Stop and Pause shows, unpaused; the
    run's options, the fit range on the plot and Reload are locked until it ends (the maintainer's "Lock during a run
    (Recommended)": an option changed mid-run would make the run's results unadoptable). A window whose inputs are not
    a fit range and Reload (a region window's rectangle) locks them with its own ``lock_inputs(running)``. ``idle`` is
    the button's text between runs, by default the window's ``batch_idle``: "Fit all", or a results page's words
    (``set_batch_words``, FIT-ALL-SELECTION-1230) as they stand when the run ends. A run with no frames to pause
    between (a region window's Fit current) passes ``pausable=False``, and Pause stays hidden."""
    running = bool(running)
    dialog._stopping = False
    idle = getattr(dialog, 'batch_idle', FIT_ALL) if idle is None else idle
    dialog.batch_btn.setText(STOP if running else idle)
    dialog.pause_btn.setVisible(running and pausable)
    dialog.pause_btn.setEnabled(running and pausable)
    show_run_paused(dialog, False)
    dialog.split.set_options_locked(running)
    if lock_inputs is not None:
        lock_inputs(running)
        return
    dialog.fit_view.set_fit_range_locked(running)
    dialog.refresh_btn.setEnabled(not running)


def show_run_paused(dialog, paused):
    """A running Fit all paused (Pause reads Resume) or resumed."""
    dialog.pause_btn.setText(RESUME if paused else PAUSE)
    dialog.pause_btn.setToolTip(RESUME_TIP if paused else PAUSE_TIP)


def show_fitted_trace(dialog, trace):
    """A running Fit all's latest fitted frame in either window, before its host draws the fit over it: the points
    and title only, every option as it is (``set_vnext_trace`` writes typed range bounds and the uncertainty switch;
    NEXT-128-WINDOW-POLISH item 14)."""
    dialog._x = np.asarray(trace.axis, dtype=float)
    dialog._y = np.asarray(trace.intensity, dtype=float)
    dialog._x_label = trace.label or "q"
    dialog.fit_view.set_title(_frame_title(dialog, trace))
    dialog._clear_shown_fit()  # the run's frame replaces the fit shown


def show_run_stopping(dialog):
    """Stop pressed: the run ends after the frame being fitted, and neither Stop nor Pause does more meanwhile."""
    dialog._stopping = True
    dialog.batch_btn.setEnabled(False)
    dialog.pause_btn.setEnabled(False)


def _combo(label, name, choices, default=None):
    values = tuple(value for _text, value in choices)
    return FormRow(label=label, path=_path(name), value=values[0] if default is None else default, kind="combo",
                   choices=values, choice_labels={value: text for text, value in choices})


class PeakFitDialog(ShownFitDisplay, RetainedDialogKeyPolicy, QtWidgets.QDialog):
    """Peak-fit the active 1-D pattern.

    Parameters
    ----------
    pattern_provider : callable
        Zero-arg callable returning ``(x, y, x_label)`` for the currently
        selected frame, or ``None`` when nothing is selectable.  Called on
        :meth:`refresh_pattern` (dialog open / Reload) so the dialog always
        fits what the user is looking at.
    """

    #: the topic whose illustrated guide this window's Help offers for the topics the fit windows share (the Source
    #: card's, NEXT-129-SOURCE-GUIDE): the Peak Fitter's
    help_guide_topic = TOPICS["model"]

    def __init__(self, pattern_provider=None, parent=None, *, analysis_context=None,
                 vnext_submit=None, allow_batch=False, source=False):
        super().__init__(parent)
        self._vnext = callable(vnext_submit)
        self._vnext_submit = vnext_submit
        self._allow_batch = bool(allow_batch)
        #: Int's windows choose their input in a Source card (NEXT-128-WINDOW-POLISH item 11); other hosts have none
        self._source_enabled = bool(source)
        self._batch_reason, self._batch_tip = "", _BATCH_TIP
        #: Fit all's words between runs: "Fit all", or a results page's (``set_batch_words``)
        self.batch_idle = FIT_ALL
        self._stopping = False  # Stop pressed on a running Fit all (``show_run_stopping``)
        #: a host's numbering of a trace's frame as Int numbers it (Int's page; None: the trace's own label)
        self.frame_number = None
        self._export_trace = None
        self._export_snapshot_provider = None
        self._provider = (
            analysis_context.current_pattern_tuple
            if analysis_context is not None else pattern_provider)
        if self._provider is None:
            self._provider = lambda: None
        self._x = None
        self._y = None
        self._x_label, self._x_unit = "q", ""
        # Persisted fit range (in x-units); None => whole pattern.  Survives
        # Reload so stepping through frames keeps the chosen window.
        self._fit_lo = None
        self._fit_hi = None
        #: Follow view writing the range from the plot's view (the plot then stays where the user put it)
        self._writing_view = False
        #: a host's probe of a fit it runs (Load settings waits for it); None: the host runs none in the background
        self.busy_probe = None
        #: the shown fit: its fitted x and result (each peak's line is evaluated only while Components is on)
        self._fitted = None
        self._closing = False
        self.setObjectName("peakFitDialog")
        self.setWindowTitle("Peak Fitting")
        self._build_ui()
        if self._vnext:
            self.live_check.setChecked(False); self.live_check.setEnabled(False)
            self.live_check.setToolTip(diagnostic_text("P3_7_LIVE_FITTING_UNAVAILABLE"))
            self.batch_btn.setEnabled(bool(allow_batch))
            if not allow_batch:
                self._batch_reason = diagnostic_text("P3_7_BATCH_DISPLAY_PROJECTION_UNAVAILABLE")
                self.batch_btn.setToolTip(self._batch_reason)
        from .fit_export import FitExportActions
        self.export_actions = FitExportActions(self, tool='peak', snapshot=self.export_snapshot,
                                               settings=self.export_values)
        self._build_settings()
        self._sync_export()
        # Phase Analysis's opening size and shares (the shared split); the fit first.
        self.split.open(self, heights=(600, 260, 140))
        # F1 opens help for the focused option from the first keystroke. The illustrated guide opens from the Help
        # window's Illustrated guide, for any of this window's topics, the shared Source card's too (its
        # ``help_guide_topic``, NEXT-129-SOURCE-GUIDE). NEXT-128-WINDOW-POLISH retired the window's top "?": the
        # maintainer, 2026-11-02, "Remove it (Recommended)".
        from xdart.gui.widgets.context_help import owner_for
        owner_for(self)

    # ---- UI construction ------------------------------------------------
    def _build_ui(self):
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(11, 11, 11, 11)
        lay.setSpacing(8)
        # The options on the left, the displays on the right: the shared tool-window split, as Phase Analysis has
        # them (NEXT-128-WINDOW-POLISH: the maintainer, 2026-11-02, "make it like the phase analysis window (ss2) -
        # controls on the left, plots on the right").
        from xdart.gui.tabs.scattering.tool_window import ToolWindowSplit
        self.split = ToolWindowSplit(self, name="peakFit")

        # The fit's rows: model, background and its template, the peaks (a count and Auto, in one row) and the fit
        # range with Full, on the shared rows, each ending in its "?" (one column: "the question mark right most in
        # the same row" and "aligned with the question marks above").
        from .background_template_row import BackgroundTemplateRow, FitSourceRow
        # The input first (NEXT-128-WINDOW-POLISH item 11: "These should probably be the first thing in the left
        # panel"): Int's display or a file, on the shared Source row.
        self.source_card = self.source_row = None
        if self._source_enabled:
            self.source_card = SectionCard("Source", collapsible=False)
            self.source_card.set_purpose_tooltip(SOURCE_TIP)
            self.source_card.set_help_topic(SOURCE_TOPIC)
            self.source_row = FitSourceRow(self)
            self.source_row.set_help_topic(SOURCE_TOPIC)
            self.source_card.add_row(self.source_row)
            self.split.add_card(self.source_card)
        card = SectionCard("Peak fit", collapsible=False)
        card.set_purpose_tooltip("The peak model, the background and its template, the peaks and the fit range.")
        card.set_help_topic(TOPICS["model"])
        self.model_row = _combo("Model", "model", _MODELS)
        self.bkg_row = _combo("Background", "background", _BACKGROUNDS, default="polynomial")
        # the degree in the Background row (NEXT-128: "another box to choose the polynomial degree should show in the
        # same row"), on the shared int row, bounded by the headless owner's ranges
        from xrd_tools.analysis.display_fit_operations import PEAK_BACKGROUND_DEGREES
        from .background_degree import BackgroundDegree
        self.background_degree = BackgroundDegree(self.bkg_row, _path("background_degree"), PEAK_BACKGROUND_DEGREES,
                                                  topic=TOPICS["background"])
        self.bkg_degree_row = self.background_degree.row
        self.background_template_row = BackgroundTemplateRow(self)
        self.background_template_row.set_help_topic(TOPICS["background"])
        self.count_row = FormRow(label="No. of peaks", path=_path("n_peaks"), value="1", kind="int", minimum=1,
                                 maximum=_MAX_PEAKS)
        # Auto in the Peaks row (his "put the Peaks and "Auto" (for detecting peaks in the same row"), as Int parks its
        # Pts cluster on the Axis row: a shared bool row, its own label the toggle's text
        self.auto_row = FormRow(label="Auto", path=_path("auto"), value=True, kind="bool")
        self.auto_row.set_purpose_tooltip("Detect peaks automatically (scipy find_peaks) over the fit range; off, "
                                          "fit the count beside it.")
        self.auto_row.set_help_topic(TOPICS["peaks"])  # F1; the row's "?" is the Peaks row's
        self.count_row.add_trailing_widget(self.auto_row)
        self.range_row = full_range_row("Range", _path("range_low"), _path("range_high"), _path("range_full"))
        self.full_btn = self.range_row.toggle_button
        self.model_combo, self.bkg_combo = self.model_row.editor, self.bkg_row.editor
        self.auto_check, self.npeaks_spin = self.auto_row.editor, self.count_row.editor
        self.range_lo, self.range_hi = self.range_row.editors
        for row, topic, tip in (
                (self.model_row, "model", "The profile fitted to every peak: pseudo-Voigt, Gaussian, Lorentzian, "
                                          "Voigt, Pearson VII or split pseudo-Voigt."),
                (self.bkg_row, "background", "The background under the peaks: none, or a polynomial or Chebyshev of "
                                             "the degree beside it (polynomial 1, a straight line, by default; 0 a "
                                             "constant); or the template below scaled by one amplitude, alone or "
                                             "plus a polynomial or Chebyshev correction of that degree."),
                (self.count_row, "peaks", "The number of peaks to fit when Auto (beside it) is off, spread across "
                                          "the range unless Peak parameters gives their centers."),
                (self.range_row, "range", "The interval fitted, in the displayed axis. Full (on by default) fits the "
                                          "whole trace; turn it off to type a range, or drag it on the plot.")):
            row.set_purpose_tooltip(tip)
            row.set_help_topic(TOPICS[topic], button=True)
        self.npeaks_spin.setEnabled(False)        # auto on by default
        for edit in (self.range_lo, self.range_hi):
            edit.setValidator(QtGui.QDoubleValidator(self))
        for row in (self.model_row, self.bkg_row, self.background_template_row, self.count_row, self.range_row):
            card.add_row(row)
        self.split.add_card(card)
        self._build_advanced()
        # a host's Fit all rows (the Trend column of Stitch's Peak Fit and of the RSM lineout; RSM-FIT-WINDOWS-UI-1229
        # A3), in their own card at the end of the options column, as Phase's Batch card and the region windows' Fit
        # all card; shown while a row in it is (no Fit all: no card), locked with the others during a run
        self.batch_card = SectionCard("Fit all", collapsible=False)
        self.batch_card.set_purpose_tooltip("What Fit all plots each fitted result against in the trend.")
        self.batch_card.set_help_topic(TOPICS["batch"])
        self.batch_card.hide()
        self.split.add_card(self.batch_card)
        self._batch_rows = []

        # Data and fit above (the fit range dragged on it), the residual below: the shared fit display.
        self.fit_view = FitView(self.split.displays, name="peakFitView", summary=False, stretch=(3, 1),
                                upper_min_height=240, lower_max_height=120, link_x=True, top_bar=True,
                                components=False, follow_view=False)  # Follow view offered, off (Int, Stitch, RSM)
        self.plot, self.resid_plot = self.fit_view.plot, self.fit_view.residuals
        self.fit_view.reconcile(FitProjection(lower=FitPanel(zero_line=True)))
        # Parameters vs frame (live or batch), on the shared trend; its x is the frame, not q.
        self.trend = TrendView(self.split.displays, name="peakFitTrend")
        self.trend.add_header_widget(self.fit_view.components_toggle)  # each peak's own line, off by default
        self.fit_view.components_toggle.toggled.connect(lambda _on: self._draw_fitted())
        self.table = ResultsTable(PEAK_OUTCOME_HEADERS, self.split.displays, name="peakFitTable", max_height=130)
        for widget, stretch in ((self.fit_view, 5), (self.trend, 2), (self.table, 1)):
            self.split.add_display(widget, stretch)
        lay.addWidget(self.split, 1)

        # Actions below the split, as Phase Analysis's: the settings, Reload, Live, Fit and Batch.
        actions = QtWidgets.QHBoxLayout()
        actions.setSpacing(7)
        self.refresh_btn = QtWidgets.QPushButton("Reload")
        self.refresh_btn.setToolTip("Re-grab the currently selected frame's pattern")
        self.live_row = FormRow(label="Live", path=_path("live"), value=False, kind="bool")
        self.live_check = self.live_row.editor
        self.live_check.setToolTip(
            "Re-fit automatically as new frames arrive during a scan "
            "(latest-wins — the fit tracks the newest frame).")
        self.fit_btn = QtWidgets.QPushButton(FIT_CURRENT)
        self.fit_btn.setObjectName("peakFitGo")
        self.fit_btn.setToolTip(FIT_CURRENT_TIP)
        self.batch_btn = QtWidgets.QPushButton(FIT_ALL)
        self.batch_btn.setToolTip(_BATCH_TIP)
        self.pause_btn = pause_button(self)
        self.load_settings_btn = QtWidgets.QPushButton("Load settings…")
        self.load_settings_btn.setToolTip("Restore every option and the template's file from a saved Peak Fitter "
                                          "settings file; a captured trace not named by its file is not saved.")
        self.save_settings_btn = QtWidgets.QPushButton("Save settings…")
        self.save_settings_btn.setToolTip("Save every option and the template's file (once a fit has recorded its "
                                          "content) as a versioned settings file.")
        for button in (self.load_settings_btn, self.save_settings_btn):
            button.setAutoDefault(False)
        actions.addWidget(self.load_settings_btn)
        actions.addWidget(self.save_settings_btn)
        actions.addStretch(1)
        actions.addWidget(self.refresh_btn)
        actions.addWidget(self.live_row)
        actions.addWidget(self.fit_btn)
        actions.addWidget(self.pause_btn)
        actions.addWidget(self.batch_btn)
        lay.addLayout(actions)

        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("peakFitStatus")
        self.status.setWordWrap(True)
        self.status.setToolTip("Peak Fitter status: the loaded trace, refusals and the fit's result.")
        lay.addWidget(self.status)
        self.trend.messageChanged.connect(self.status.setText)
        self.background_template_row.messageChanged.connect(self.status.setText)  # its line's changes (item 14)

        self.fit_btn.clicked.connect(self._do_fit)
        self.refresh_btn.clicked.connect(self.refresh_pattern)
        self.load_settings_btn.clicked.connect(lambda: self._settings_action(self.settings_io.load))
        self.save_settings_btn.clicked.connect(lambda: self._settings_action(self.settings_io.save))
        self.background_template_row.capture_btn.clicked.connect(self._capture_template)
        self.background_template_row.changed.connect(self._sync_export)
        self.bkg_combo.currentIndexChanged.connect(lambda _index: self._sync_export())
        self.auto_check.toggled.connect(lambda on: self.npeaks_spin.setEnabled(not on))
        self.fit_view.rangeChanged.connect(self._region_to_fields)
        self.fit_view.viewFollowed.connect(self._view_followed)
        self.range_row.valueChanged.connect(self._range_value_changed)

    def add_batch_row(self, row):
        """A host's own Fit all row (the Trend column), in the Fit all card, which follows its rows' visibility."""
        self.batch_card.add_row(row)
        self._batch_rows.append(row)
        row.installEventFilter(self)
        self._sync_batch_card()

    def _sync_batch_card(self):
        self.batch_card.setVisible(any(not row.isHidden() for row in self._batch_rows))

    def eventFilter(self, watched, event):
        if event.type() in (QtCore.QEvent.Type.ShowToParent, QtCore.QEvent.Type.HideToParent) and any(
                watched is row for row in getattr(self, "_batch_rows", ())):
            self._sync_batch_card()
        return super().eventFilter(watched, event)

    def _build_advanced(self):
        """The rarely changed fit values, in the Peak parameters card under the fit's (NEXT-128-WINDOW-POLISH: the
        maintainer, 2026-11-03, "i think there's enogh space in the peak fitting window left panel that the advanced
        options can be accommodated there", then "Peak parameters (Recommended)"), on the shared rows: each peak's
        starting values and limits, Center ± delta right after the centers it bounds, then the Solver's. They apply
        identically to Fit, Live and Batch (all backed by fit_peaks / PeakFitPlan)."""
        card = self.advanced_card = SectionCard("Peak parameters", collapsible=False)
        card.set_purpose_tooltip("Where each peak's fit starts and how far it may move (centers, ± delta, σ start and "
                                 "bounds, PV fraction), then the solver's budget and weighting.")
        card.set_help_topic(TOPICS["peaks"])
        rows = {
            "centers": FormRow(label="Peak centers", path=_path("centers"), value=""),
            "center_delta": FormRow(label="Center ± delta", path=_path("center_delta"), value=""),
            "sigma_init": FormRow(label="σ initial", path=_path("sigma_init"), value=""),
            "sigma_bounds": RangeRow(label="σ min / max",
                                     low={"path": _path("sigma_min"), "value": "", "placeholder": "auto"},
                                     high={"path": _path("sigma_max"), "value": "", "placeholder": "auto"}),
            "fraction": FormRow(label="PV fraction", path=_path("fraction"), value=""),
            "max_nfev": FormRow(label="Max iterations", path=_path("max_nfev"), value="", kind="int", minimum=0,
                                maximum=1_000_000, allow_blank=True),
        }
        uncertainty = FormRow(label="Use uncertainties", path=_path("use_uncertainties"), value=False, kind="bool")
        for name in ("centers", "center_delta", "sigma_init", "sigma_bounds", "fraction"):
            card.add_row(rows[name])
        card.add_group_header("Solver", tooltip="The solver's budget, and how much each point counts in the fit.")
        card.add_row(rows["max_nfev"])
        card.add_row(uncertainty)
        self.split.add_card(card)
        self.use_uncertainties = uncertainty.editor
        self.use_uncertainties.setEnabled(False)
        self._uncertainty_row = uncertainty
        self._maxfev_row = rows["max_nfev"]
        self._advanced_rows = rows
        for row, topic, tip in (
                (rows["centers"], "peaks", "Manual peak centers (current x-unit), comma-separated.  When set, these "
                                           "seed the fit and override Auto-detect — for shoulders / weak peaks "
                                           "find_peaks misses."),
                (rows["sigma_init"], "peaks", "Initial peak width σ (blank = auto)"),
                (rows["sigma_bounds"], "peaks", "Bounds on each peak's width σ (blank = automatic)"),
                (rows["center_delta"], "peaks", "Constrain each center to ± this much around its start (blank = free)"),
                (rows["fraction"], "model", "Pseudo-Voigt Gaussian/Lorentzian mix, 0–1 (Pseudo-Voigt and split "
                                            "pseudo-Voigt)"),
                (rows["max_nfev"], "peaks", "Max solver iterations (max_nfev); blank or 0 = lmfit default"),
                (uncertainty, "weighting", "Use admitted measured sigma; no uncertainties are inferred")):
            row.set_purpose_tooltip(tip)
            row.set_help_topic(TOPICS[topic], button=True)
        self.adv_centers = rows["centers"].editor
        self.adv_sigma_init = rows["sigma_init"].editor
        self.adv_sigma_min, self.adv_sigma_max = rows["sigma_bounds"].editors
        self.adv_center_delta = rows["center_delta"].editor
        self.adv_fraction = rows["fraction"].editor
        self.adv_maxfev = rows["max_nfev"].editor
        self.adv_centers.setPlaceholderText("auto-detect — e.g. 2.1, 3.5, 4.8")
        for edit in (self.adv_sigma_init, self.adv_sigma_min, self.adv_sigma_max, self.adv_center_delta,
                     self.adv_fraction):
            edit.setValidator(QtGui.QDoubleValidator(self))
        for edit in (self.adv_sigma_init, self.adv_center_delta):
            edit.setPlaceholderText("auto")
        self.adv_fraction.setPlaceholderText("0.5")
        self.adv_maxfev.setPlaceholderText("auto")

    def _refusal(self):
        """The first whole-number row whose text is refused, named as the rows name it (the background's degree only
        while its choice takes one), or a template background without its template ("" when none)."""
        for row in (self.count_row, self._maxfev_row):
            if row.refusal():
                return f"{row.label.text()}: {row.refusal()}"
        if self.background_degree.refusal():
            return self.background_degree.refusal()
        if self._background().startswith("template"):
            return self.background_template_row.fit_refusal()
        return ""

    def fit_refusal(self):
        """Why the host cannot start Fit all with these options ("" when it can)."""
        refusal = self._refusal()
        if refusal:
            return refusal
        if self._export_trace is None and (not self.whole_trace() or self.adv_centers.text().strip()):
            return "FIT_INPUT_LOADING: load the trace before starting Fit all with a typed range or peak seed."
        return ""

    def _background(self):
        """The background the fit takes: the choice with its degree when it takes one, "polynomial1" (the core's own
        string, so plans, notebooks and settings need no other key)."""
        from xrd_tools.analysis.display_fit_operations import peak_background
        return peak_background(self.bkg_row.current_value(), self.background_degree.degree())

    def _set_background(self, background):
        """A saved background, as its choice and degree: an earlier file's Linear is Polynomial 1, its Constant
        Polynomial 0, its Template + linear Template + polynomial 1."""
        from xrd_tools.analysis.display_fit_operations import peak_background_choice
        self.background_degree.choose(*peak_background_choice(background))

    # ---- range sync -----------------------------------------------------
    def _data_extent(self):
        """The shown trace's extent over its points with a finite x and y (RSM-FIT-WINDOWS-UI-1229 B1, his pick "Int's
        and Stitch's Peak Fit get the same Full rule for traces with empty ends"): the displayed Full range, the range
        hints and the drag limits. A trace with no such point falls back to its finite x, else (0, 1)."""
        return self._extent(self._x, self._y)

    @staticmethod
    def _extent(axis, intensity=None):
        if axis is None or axis.size == 0:
            return (0.0, 1.0)
        finite = np.isfinite(axis)
        if intensity is not None and intensity.shape == axis.shape:
            covered = finite & np.isfinite(intensity)
            if covered.any():
                finite = covered
        if not finite.any():
            return (0.0, 1.0)
        return (float(np.min(axis[finite])), float(np.max(axis[finite])))

    def whole_trace(self):
        """Whether the whole trace is chosen: Full, or both bounds blank (a blank bound is the trace's end)."""
        return self._fit_lo is None and self._fit_hi is None

    def _region_to_fields(self, lo, hi):
        """The fit range dragged on the plot: no longer Full, kept, and written into the Range row."""
        self.range_row.set_toggle(False)
        self._write_range(lo, hi)
        self._sync_next_fit_note()

    def _view_followed(self, spans):
        """Follow view (RSM-RANGES-FROM-VIEW-1229): the plot's settled x span sets the range as a drag does, clamped
        to the trace's finite extent; a span holding the whole trace, or View all (None), turns Full on. The plot stays
        where the user put it."""
        if self._x is None:
            return
        extent = self._data_extent()
        self._writing_view = True
        try:
            if spans is None or (spans[0] <= extent[0] and spans[1] >= extent[1]):
                if self.full_btn.isChecked() and self.whole_trace():
                    return
                self.range_row.set_toggle(True)
                self._on_full(True)
            else:
                low, high = max(float(spans[0]), extent[0]), min(float(spans[1]), extent[1])
                if not low < high:  # a view beside the data holds no range
                    return
                self.range_row.set_toggle(False)
                self._write_range(low, high)
                self.fit_view.set_fit_range(self._fit_range(), limits=extent)
        finally:
            self._writing_view = False
        self._sync_next_fit_note()

    def _follow_range(self):
        """Follow view on: the plot shows the typed range, or Full's whole trace (a program's view, never followed)."""
        if self._writing_view:
            return
        self.fit_view.cancel_follow()
        if self._x is None or not self.fit_view.following:
            return
        if self.whole_trace():
            self.fit_view.show_whole_x()
        else:
            self.fit_view.show_x_range(*self._fit_range())

    def _admitted_bounds(self, values, snapshot):
        """The range a fit used, as admitted: its ``fit_bounds``, or its input's finite extent (a whole-trace range
        resolved on the input)."""
        bounds = values.get("fit_bounds")
        if bounds is None:
            bounds = self._extent(np.asarray(snapshot.axes[0].values, dtype=float),
                                  np.asarray(snapshot.values, dtype=float))
        return bounds

    def _pending_bounds(self):
        """The range the next Fit current would use, or None before a trace."""
        return None if self._x is None else self._request_range()

    def _write_range(self, lo, hi):
        """The fit range (low, high), kept and shown in the Range row as a dragged one is."""
        self._fit_lo, self._fit_hi = lo, hi
        self.range_lo.setText(f"{lo:.4g}")
        self.range_hi.setText(f"{hi:.4g}")

    def _range_value_changed(self, path, value):
        """The Range row: its Full toggle, or a typed bound committed."""
        if tuple(path) == _path("range_full"):
            self._on_full(bool(value))
        else:
            self._fields_to_region()

    def _fields_to_region(self):
        """The Range row's typed values, kept, and shown as the plot's fit range. A blank bound stays blank: the trace's
        end, whichever trace is shown."""
        try:
            typed = [float(edit.text()) if edit.text() else None for edit in (self.range_lo, self.range_hi)]
        except ValueError:
            return
        if None not in typed:
            typed.sort()
        self._fit_lo, self._fit_hi = typed
        if self._x is not None:
            self.fit_view.set_fit_range(self._fit_range(), limits=self._data_extent())
        self._follow_range()
        self._sync_next_fit_note()

    def _on_full(self, _full):
        """Full on: the whole trace, its ends shown greyed in the locked bounds (the row has cleared them); off: the
        bounds unlock still blank, so the whole trace is fitted until a bound is typed or the range dragged."""
        self._fit_lo = self._fit_hi = None
        if self._x is not None:
            self.fit_view.set_fit_range(self._data_extent(), limits=self._data_extent())
        self._follow_range()
        self._sync_next_fit_note()

    def _sync_range_hints(self):
        """The bounds' grey hints: the shown trace's ends, or "full" before a trace."""
        hints = (tuple(f"{value:.4g}" for value in self._data_extent()) if self._x is not None
                 else ("full", "full"))
        self.range_row.set_placeholders(*hints)

    def sync_display_range(self):
        """Keep the visible range and hints on the shown trace without editing the requested bounds."""
        self.fit_view.set_fit_range(self._fit_range(), limits=self._data_extent())
        self._sync_range_hints()

    def batch_x_range(self):
        """The (lo, hi) x-window to clip each frame to in a batch run — for the
        Peak Fitter this is the chosen fit range (the shared batch contract; the
        Phase Fitter returns the full extent)."""
        return self._fit_range()

    def _fit_range(self, extent=None):
        """The (lo, hi) fit window, clamped to the supplied extent or the visible data by default."""
        lo_ext, hi_ext = self._data_extent() if extent is None else extent
        lo = lo_ext if self._fit_lo is None else max(lo_ext, self._fit_lo)
        hi = hi_ext if self._fit_hi is None else min(hi_ext, self._fit_hi)
        if hi <= lo:
            lo, hi = lo_ext, hi_ext
        return lo, hi

    def _request_range(self, per_target=False):
        """A typed range is in native coordinates. A batch still uses the input trace that was shown at admission;
        streaming updates the plot's trace, while the captured trace and requested settings stay put."""
        if per_target:
            trace = self._export_trace
            return None if trace is None else self._fit_range(self._extent(trace.axis))
        if self._x is None:
            return None
        return self._fit_range(None if self.whole_trace() else self._extent(self._x))

    # ---- data + fit -----------------------------------------------------
    def refresh_pattern(self):
        """Re-grab the active frame's pattern, draw the raw data, reset the fit."""
        if self._vnext:
            self._vnext_submit("reload", None)
            return
        self._clear_fit()
        # Reload starts a fresh vs-frame trend — but NOT while a live run is
        # accumulating (don't discard the user's live trend on a manual Reload).
        if not self.live_check.isChecked():
            self.reset_param_trend()
        data = None
        try:
            data = self._provider()
        except Exception:
            logger.exception("peak-fit: failed to read the current pattern")
        if not data:
            self._x = self._y = None
            self._sync_range_hints()
            self.status.setText("No frame selected — pick a frame, then Reload.")
            self.fit_view.reconcile(replace(self.fit_view.projection, upper=FitPanel()))
            self.fit_view.set_fit_range(None)
            return
        x, y, x_label = data
        self._show_pattern(x, y, x_label)
        n = int(np.sum(np.isfinite(self._y)))
        self.status.setText(f"Loaded {n} points. Set the model and click Fit.")

    def set_live_pattern(self, x, y, x_label):
        """Show a pattern pushed by the live runner — the data appears at once;
        the fit overlay arrives later via :meth:`_draw_outcome` on the worker
        result. Called by the workspace live controller per frame."""
        self._show_pattern(x, y, x_label, clear_fit=True)

    def set_batch_running(self, running):
        """Reflect a Fit all run in flight: Fit all becomes Stop beside a Pause, the options are locked
        (``show_run``) and the single-frame controls are disabled (the host owns the run)."""
        self.fit_btn.setEnabled(not running)
        self.live_check.setEnabled(not running and not self._vnext)
        self.batch_btn.setEnabled(not self._vnext or self._allow_batch)
        self.batch_btn.setToolTip(STOP_TIP if running else self._batch_reason or self._batch_tip)
        show_run(self, running)
        # a capture shares the host's fit worker: it waits for a running batch rather than replace it
        self.background_template_row.set_busy('Fit all is running; capture the template when it is done.'
                                              if running else '')
        if self.source_row is not None:  # a step would change the source under the batch (item 14)
            self.source_row.set_busy(_FRAMES_WAIT if running else '')

    def set_batch_words(self, text, tip):
        """A results page's Fit all words (FIT-ALL-SELECTION-1230): what it will fit, "Fit all (12)" or "Fit 3
        selected", and its tip. A running Fit all keeps its Stop and Stop's tip; the run's end shows these."""
        self.batch_idle, self._batch_tip = str(text), str(tip)
        if self.batch_btn.text() != STOP:
            self.batch_btn.setText(self.batch_idle)
            self.batch_btn.setToolTip(self._batch_reason or self._batch_tip)

    def set_batch_reason(self, reason="", tooltip=""):
        """The host's Batch (NEXT-128-WINDOW-POLISH item 11): enabled when ``reason`` is "", its tooltip then saying
        what it fits (``tooltip``); otherwise disabled, its tooltip saying why. A running batch keeps its Stop."""
        self._batch_reason, self._batch_tip = str(reason or ""), str(tooltip or _BATCH_TIP)
        self._allow_batch = not self._batch_reason
        if self.batch_btn.text() != STOP:
            self.batch_btn.setEnabled(not self._vnext or self._allow_batch)
            self.batch_btn.setToolTip(self._batch_reason or self._batch_tip)

    def fit_source(self):
        """The Source card's file (a ``BackgroundTemplateSource``), or None: Int's display, or a host with no card."""
        return None if self.source_row is None else self.source_row.source

    def set_batch_progress(self, done, total):
        """A running Fit all's count (NEXT-128-WINDOW-POLISH item 14: "there is no update progress and i have no idea
        where things stand"); the host draws its fitted frames into the trend, the plot and the table as they come."""
        self.status.setText(f"Fitting all frames… {done}/{total}")

    def set_batch_paused(self, paused):
        """A running Fit all paused or resumed (item 14: "add a Pause/Resume button"): Pause reads Resume meanwhile."""
        show_run_paused(self, paused)

    def set_batch_stopping(self):
        """Stop pressed (item 14: "replace Cancel with Stop"): the run ends after the frame being fitted."""
        show_run_stopping(self)

    def _pattern_panel(self, *series, markers=()):
        """The upper panel: the pattern's points ("data", the 1-D plot's markers), then ``series`` (fit,
        background) and the peak ``markers``."""
        return FitPanel((FitSeries(self._x, self._y, "data", "data"), *series), self._x_label, "Intensity",
                        markers=markers, x_unit=self._x_unit)

    def _show_pattern(self, x, y, x_label, *, clear_fit=False, x_unit=""):
        """Draw the raw pattern and the fit range (kept across reloads, clamped to the data); set _x / _y.
        ``clear_fit``: the last fit goes too (its residual and rows), in the same one redraw. ``x_unit``: the axis's
        unit, labelled as Int labels it."""
        if clear_fit:
            self.fit_view.cancel_follow()
        self._x = np.asarray(x, dtype=float)
        self._y = np.asarray(y, dtype=float)
        self._x_label, self._x_unit = x_label or "q", x_unit or ""
        if self._x_unit:
            from xdart.gui.tabs.scattering.shell_widgets import _axis_presentation
            label, unit = _axis_presentation(self._x_label, self._x_unit)
            self.trend.set_value_unit(unit or label)
        else:
            self.trend.set_value_unit(self._x_label)
        lower = FitPanel(zero_line=True) if clear_fit else self.fit_view.projection.lower
        if clear_fit:
            self._fitted = None
            self._clear_shown_fit()
        self.fit_view.reconcile(FitProjection(self._pattern_panel(), lower))
        if clear_fit:
            self.table.clear_rows()
        self.sync_display_range()
        if not self.full_btn.isChecked():
            # A typed or dragged bound is clamped to the native grid. The visible plot range uses finite data.
            lo, hi = self._fit_range(self._extent(self._x))
            if self._fit_lo is not None:
                self._fit_lo = lo
                self.range_lo.setText(f"{lo:.4g}")
            if self._fit_hi is not None:
                self._fit_hi = hi
                self.range_hi.setText(f"{hi:.4g}")

    def _clear_fit(self):
        self._fitted = None
        self._clear_shown_fit()
        self.fit_view.reconcile(replace(self.fit_view.projection, lower=FitPanel(zero_line=True)))
        self.table.clear_rows()

    def _detect_peaks(self, x, y):
        """Auto-detect peak centers in (x, y) via scipy.signal.find_peaks.

        Returns up to ``_MAX_PEAKS`` most-prominent centers (sorted by x).

        The prominence floor is the LARGER of a fraction of the data range
        and a robust multiple of the noise level, so peakless/diffuse scatter
        auto-detects NOTHING (caller then shows the clean "no peaks" hint)
        rather than latching onto noise spikes and grinding a doomed fit.
        ``y`` is already range- and NaN-masked by the caller, so its indices
        align with ``x``."""
        from scipy.signal import find_peaks
        y = np.asarray(y, dtype=float)
        rng = float(np.nanmax(y) - np.nanmin(y))
        if not np.isfinite(rng) or rng <= 0:
            return []
        # Robust noise estimate: MAD of successive differences.  Real peaks
        # are sparse so they barely perturb it; diff doubles i.i.d. variance
        # (=> /sqrt(2)) and 1.4826 rescales MAD to a Gaussian sigma.
        d = np.diff(y)
        mad = float(np.median(np.abs(d - np.median(d)))) if d.size else 0.0
        noise = 1.4826 * mad / np.sqrt(2.0)
        prominence = max(0.04 * rng, _NOISE_SIGMA * noise)
        # Light boxcar smoothing collapses 1-2 sample noise spikes -- their
        # prominence drops below the noise floor -- while barely touching a
        # real, multi-sample peak.  Detect on the smoothed trace so peakless
        # scatter finds NOTHING (clean "no peaks" hint) instead of fitting a
        # spike as garbage or grinding a doomed 12-component fit.
        w = max(3, (y.size // 150) | 1)          # odd window, >= 3 samples
        ys = np.convolve(y, np.ones(w) / w, mode="same")
        # width >= 2 samples is a second guard against single-sample spikes:
        # a real diffraction peak is broader than one point, a noise outlier
        # is not.
        idx, props = find_peaks(
            ys, prominence=prominence, distance=max(1, y.size // 80), width=2)
        if idx.size == 0:
            return []
        proms = props.get("prominences", np.ones(idx.size))
        if idx.size > _MAX_PEAKS:                 # keep the strongest
            keep = np.argsort(proms)[-_MAX_PEAKS:]
            idx = idx[keep]
        return sorted(float(x[i]) for i in idx)

    def build_fit_request(self):
        """Build ``(AnalysisInput, PeakFitAnalyzer)`` from the current pattern +
        controls, or ``None`` (with a status message) if it can't be fit.

        Shared by the manual Fit button (synchronous) AND the live worker
        (background), so live + manual fit identically — the dialog is just one
        consumer of the agnostic Analyzer contract."""
        if self._x is None or self._y is None:
            return None
        refusal = self._refusal()
        if refusal:
            self.status.setText(refusal)
            return None
        try:
            from xrd_tools.analysis.fitting import fit_peaks  # noqa: F401  lmfit probe
        except Exception:
            self.status.setText(
                "Peak fitting needs lmfit — install it with "
                "`pip install \"xrd-tools[fitting]\"`, then reopen.")
            return None
        from xrd_tools.analysis.plans import PeakFitPlan
        from xrd_tools.analysis.runner import AnalysisInput, PeakFitAnalyzer

        model = _MODELS[self.model_combo.currentIndex()][1]
        background = self._background()
        if background.startswith("template"):
            self.status.setText("The template backgrounds fit through the page's fit route: open the Peak Fitter "
                                "from Int's or a result page's Tools.")
            return None
        # Restrict to the fit range AND the finite samples (NaN-masked detector
        # gaps break lmfit).
        lo, hi = self._fit_range()
        finite = (np.isfinite(self._x) & np.isfinite(self._y)
                  & (self._x >= lo) & (self._x <= hi))
        x = self._x[finite]
        y = self._y[finite]

        # Manual centers (Advanced) take precedence over Auto-detect.
        positions = self._manual_centers(lo, hi)
        if positions:
            n_peaks = len(positions)
            self.npeaks_spin.blockSignals(True)
            self.npeaks_spin.setValue(min(n_peaks, _MAX_PEAKS))
            self.npeaks_spin.blockSignals(False)
        elif self.auto_check.isChecked():
            positions = self._detect_peaks(x, y)
            if not positions:
                self.status.setText(
                    "No peaks auto-detected in this range — narrow the range, "
                    "uncheck Auto and set a count, or enter centers in Advanced.")
                return None
            n_peaks = len(positions)
            self.npeaks_spin.blockSignals(True)
            self.npeaks_spin.setValue(min(n_peaks, _MAX_PEAKS))
            self.npeaks_spin.blockSignals(False)
        else:
            n_peaks = self.npeaks_spin.value()

        if x.size < max(5, 3 * n_peaks):
            self.status.setText("Not enough finite points in the range to fit.")
            return None
        plan = PeakFitPlan(
            positions=tuple(positions) if positions else None,
            model=model, n_peaks=n_peaks, background=background,
            **self._advanced_kwargs())
        inp = AnalysisInput(label="current", x=x, y=y, x_unit=self._x_label)
        return inp, PeakFitAnalyzer(plan)

    # ---- advanced options -----------------------------------------------
    @staticmethod
    def _line_float(line_edit):
        t = line_edit.text().strip()
        if not t:
            return None
        try:
            return float(t)
        except ValueError:
            return None

    def _manual_centers(self, lo, hi):
        """Parsed in-range manual peak centers from Advanced, or None."""
        text = self.adv_centers.text().strip()
        if not text:
            return None
        vals = []
        for part in text.replace(";", ",").split(","):
            part = part.strip()
            if not part:
                continue
            try:
                vals.append(float(part))
            except ValueError:
                continue
        vals = [v for v in vals if lo <= v <= hi]
        return sorted(vals) or None

    def _advanced_kwargs(self):
        """The optional PeakFitPlan kwargs set in the Advanced box (only the
        ones the user filled in)."""
        out = {}
        si = self._line_float(self.adv_sigma_init)
        if si is not None:
            out["sigma_init"] = si
        smin = self._line_float(self.adv_sigma_min)
        smax = self._line_float(self.adv_sigma_max)
        if smin is not None and smax is not None and smax > smin:
            out["sigma_bounds"] = (smin, smax)
        delta = self._line_float(self.adv_center_delta)
        if delta is not None and delta > 0:
            out["center_bounds_delta"] = delta
        frac = self._line_float(self.adv_fraction)
        if frac is not None:
            out["fraction_init"] = min(max(frac, 0.0), 1.0)
        nfev = self.adv_maxfev.value()
        if nfev:
            out["fit_kwargs"] = {"max_nfev": int(nfev)}
        return out

    def vnext_fit_values(self, *, per_target=False):
        """The fit's settings. With the whole trace chosen, ``fit_bounds`` is the shown trace's extent; ``per_target``
        (a hosted Fit all, RSM-FIT-WINDOWS-UI-1229 B1) gives None instead, which the analyzer resolves on each target,
        so every result is fitted over its own data and the run's settings do not depend on the trace shown when it
        started. A typed range keeps its coordinates either way."""
        bounds = self._request_range(per_target)
        centers = tuple(self._manual_centers(*bounds) or ()) if bounds else ()
        smin, smax = self._line_float(self.adv_sigma_min), self._line_float(self.adv_sigma_max)
        fraction = self._line_float(self.adv_fraction)
        nfev = self.adv_maxfev.value()
        values = {
            "selection_mode": "auto" if self.auto_check.isChecked() else "count",
            "n_peaks": len(centers) or int(self.npeaks_spin.value()),
            "model": _MODELS[self.model_combo.currentIndex()][1],
            "background": self._background(),
            "fit_bounds": None if per_target and self.whole_trace() else bounds, "manual_centers": centers,
            "sigma_init": self._line_float(self.adv_sigma_init),
            "sigma_bounds": ((smin, smax) if smin is not None and smax is not None else None),
            "center_bounds_delta": self._line_float(self.adv_center_delta),
            "fraction_init": 0.5 if fraction is None else fraction,
            "max_nfev": int(nfev) if nfev else None,
        }
        if self.use_uncertainties.isChecked() and self.use_uncertainties.isEnabled():
            values['use_uncertainties'] = True
        if values["background"].startswith("template"):
            values.update(self.background_template_row.values())
        return values

    def export_fit_values(self, *, per_target=False):
        """The settings a notebook carries: a template background's file and its recorded identity, never a captured
        trace; refused (ValueError) with the row's reason when the template cannot be exported, or the background's
        degree as its box refuses it (a notebook must fit what the window would). ``per_target``: a Fit all's, its
        whole-trace range resolved on each input (``vnext_fit_values``)."""
        values = dict(self.vnext_fit_values(per_target=per_target))
        if self.background_degree.refusal():
            raise ValueError(self.background_degree.refusal())
        if values["background"].startswith("template"):
            reason = self.background_template_row.export_reason()
            if reason:
                raise ValueError(reason)
        values.pop("background_template", None)
        return values

    def export_values(self):
        """The export's settings (RSM-RANGES-FROM-VIEW-1229, review 1 D and E): with a fit shown, the options now with
        the range that fit used, its manual centres and peak count derived against that range; else the options now
        (``export_fit_values``). A Fit all's admission never reads it."""
        values = self.export_fit_values()
        shown = self.shown_fit
        if shown is not None:
            bounds = dict(shown.values).get("fit_bounds")
            centers = tuple(self._manual_centers(*bounds) or ()) if bounds else ()
            values.update(fit_bounds=bounds, manual_centers=centers,
                          n_peaks=len(centers) or int(self.npeaks_spin.value()))
        return values

    def _sync_export(self):
        """The template row waits for a template background (NEXT-128-WINDOW-POLISH: "they should only be enabled if
        template is selected"); the export buttons say why a template background cannot be exported."""
        self.background_template_row.set_available(self._background().startswith("template"), _TEMPLATE_WAITS)
        if not hasattr(self, "export_actions"):
            return
        reason = self.background_template_row.export_reason() if self._background().startswith("template") else ""
        self.export_actions.set_available(not reason, reason)

    def _capture_template(self):
        """Use displayed: the host captures the displayed trace (and the file, frame and mode behind it)."""
        if self._vnext:
            self._vnext_submit("capture_template", None)
        else:
            self.status.setText("Use displayed captures through the page's fit route: open the Peak Fitter from "
                                "Int's or a result page's Tools.")

    def capture_background_template(self, trace, candidate=None, reason=""):
        """The host's captured trace for the template row, with the file, frame and mode it names (``candidate``)
        or why it names none; True when it is set."""
        self.background_template_row.set_capture(trace, candidate, reason)
        self.status.setText(f"Template captured: {trace.title or trace.label}.")
        return True

    def _do_fit(self):
        self.fit_view.settle_follow()
        refusal = self._refusal()
        if refusal:
            self.status.setText(refusal)
            return
        if self._vnext:
            # nothing shown yet: the displayed trace first, as Reload, so its fit can be drawn (a file source's fit
            # reads and shows its own frame)
            if self._x is None and self.fit_source() is None:
                self._vnext_submit("reload", None)
                if self._x is None:
                    return
            self._vnext_submit("fit", self.vnext_fit_values())
            return
        if self._x is None or self._y is None:
            self.refresh_pattern()
            if self._x is None:
                return
        req = self.build_fit_request()
        if req is None:
            return
        inp, analyzer = req
        outcome = analyzer.analyze(inp)
        if not outcome or not outcome.ok:
            self.status.setText(
                f"Fit failed: {outcome.message if outcome else 'no result'}")
            return
        self._draw_outcome(outcome, auto=self.auto_check.isChecked())

    def set_vnext_trace(self, trace):
        self._export_trace = trace
        self.use_uncertainties.setEnabled(trace.sigma is not None)
        if trace.sigma is None:
            self.use_uncertainties.setChecked(False)
        self._show_pattern(trace.axis, trace.intensity, trace.label or "q", clear_fit=True, x_unit=trace.axis_unit)
        self.fit_view.set_title(_frame_title(self, trace))
        self.status.setText("Displayed trace captured. Click Fit.")

    def _draw_fitted(self):
        """The shown fit over the pattern; each peak's own line only while Components is on (a large trace's
        components are never kept hidden)."""
        if self._fitted is None or self._x is None:
            return
        x, result = self._fitted
        upper, markers, lower = fit_result_series(x, result, peaks=self.fit_view.components_toggle.isChecked())
        self.fit_view.reconcile(FitProjection(self._pattern_panel(*upper, markers=markers),
                                              FitPanel(lower, zero_line=True)))

    def clear_input(self):
        """Release a detached displayed input when its host changes scope or closes."""
        self.fit_view.cancel_follow()
        self._x = self._y = self._export_trace = self._fitted = None
        self._clear_shown_fit()
        self._sync_range_hints()
        self.fit_view.reconcile(FitProjection(FitPanel(), FitPanel(zero_line=True)))
        self.table.clear_rows()
        self.fit_btn.setEnabled(False)
        self.use_uncertainties.setChecked(False)
        self.use_uncertainties.setEnabled(False)

    def export_snapshot(self):
        """The export's input: the fit shown's detached input (review 1 D and E), else the current one."""
        if self.shown_fit is not None:
            return self.shown_fit.snapshot
        if self._export_snapshot_provider is not None:
            return self._export_snapshot_provider()
        if self._export_trace is None:
            return None
        from .fit_export import snapshot_from_trace, plain_settings
        return snapshot_from_trace(self._export_trace, settings=plain_settings(self.vnext_fit_values()))

    def set_vnext_result(self, result):
        lo, hi = self._request_range()
        mask = np.isfinite(self._x) & np.isfinite(self._y) & (self._x >= lo) & (self._x <= hi)
        self._fitted = (self._x[mask], result)
        self._draw_fitted()
        self.table.show_rows(*peak_parameter_rows(result))
        detail = "; ".join(result.diagnostics)
        self.status.setText(result.code if result.fit_success is None else
                            (result.message or result.code) + (f"; {detail}" if detail else ""))
        self.status.setToolTip("\n".join((result.plan_fingerprint,
            result.policy_fingerprint, result.result_fingerprint)))
        self.background_template_row.adopt(result)

    def closeEvent(self, event):
        if self._vnext:
            self._vnext_submit("close", None)
        super().closeEvent(event)

    def _draw_outcome(self, outcome, auto=False):
        # data over the FULL pattern (context); the analyzer's Overlay traces
        # (fit / background / residual) over the fitted range: the total fit solid, the background dashed
        overlay = outcome.overlay
        payload = outcome.result.payload
        ox = overlay.x
        upper = [FitSeries(ox, overlay.traces[name], name, name) for name in ("fit", "background")
                 if name in overlay.traces]
        residual = (FitSeries(ox, overlay.traces["residual"], "residual"),) if "residual" in overlay.traces else ()
        self.fit_view.reconcile(FitProjection(self._pattern_panel(*upper), FitPanel(
            residual, y_label="resid" if residual else "", zero_line=True)))
        headers, rows = peak_outcome_rows(payload)
        self.table.show_rows(headers, rows)

        ok = bool(getattr(payload, "success", True))
        how = "auto-detected" if auto else "fixed-count"
        self.status.setText(
            ("Fit converged." if ok else "Fit did NOT converge (best effort).")
            + f"  {len(rows)} {how} peak(s), "
            + f"{payload.model_name} + {payload.background_name}.")

        # Feed the vs-frame trend when this outcome is for a real frame (live /
        # batch label = frame index); manual Fit uses label="current" -> skipped.
        try:
            frame_idx = int(outcome.label)
        except (TypeError, ValueError):
            frame_idx = None
        if frame_idx is not None:
            self._accumulate_frame_params(frame_idx, outcome.params)

    # ---- saved settings (the shared PageSettings owner) -----------------
    def _build_settings(self):
        """Save settings… and Load settings…: every option as a plain field and the template's named file, through
        the shared owner, with its page surface (``_status``, ``_readiness``, ``_value``, ``_closing``, the chooser).
        No last session is restored."""
        rows = self._advanced_rows
        text = lambda edit: (edit.text, edit.setText)
        #: each saved field (PLAN contract revision 11): (its row, a getter, a setter)
        self._settings_rows = {
            "model": (self.model_row, self.model_row.current_value,
                      lambda value: self.model_combo.setCurrentIndex(self.model_combo.findData(value))),
            # the core's string with its degree ("chebyshev6"): the choice and the box beside it, in that order
            "background": (self.bkg_row, self._background, self._set_background),
            "auto": (self.auto_row, self.auto_check.isChecked, self.auto_check.setChecked),
            "n_peaks": (self.count_row, self.npeaks_spin.value, self.count_row.set_number),
            "range_low": (self.range_row, lambda: self._saved_range_bound(0),
                          lambda value: self._set_range_bound(0, value)),
            "range_high": (self.range_row, lambda: self._saved_range_bound(1),
                           lambda value: self._set_range_bound(1, value)),
            "centers": (rows["centers"], *text(self.adv_centers)),
            "sigma_init": (rows["sigma_init"], *text(self.adv_sigma_init)),
            "sigma_min": (rows["sigma_bounds"], *text(self.adv_sigma_min)),
            "sigma_max": (rows["sigma_bounds"], *text(self.adv_sigma_max)),
            "center_delta": (rows["center_delta"], *text(self.adv_center_delta)),
            "fraction": (rows["fraction"], *text(self.adv_fraction)),
            "max_nfev": (self._maxfev_row, self.adv_maxfev.value, self._maxfev_row.set_number),
            "use_uncertainties": (self._uncertainty_row, self.use_uncertainties.isChecked,
                                  self.use_uncertainties.setChecked),
        }
        self._fields = {key: self._descriptor(key, row) for key, (row, _get, _set) in self._settings_rows.items()}
        self._settings_path_chooser = lambda action, start: self.settings_io.choose_path(action, start)
        self._load_notice = ''
        row = self.background_template_row
        self.settings_io = PageSettings(self, PEAK_FIT_SETTINGS, document=self._settings_document,
                                        apply=self._apply_settings, busy=self._busy_reason,
                                        close=lambda: CloseReceipt(PageCleanup.CLEAN),
                                        snapshot=row.state, restore=row.set_state)

    def _descriptor(self, key, row):
        """The shared field descriptor ``check_fields`` reads: a choice among the stored values, a toggle, a whole
        number with its bounds, or a number or text (the background's string is checked by its owner's reading,
        ``_checked_fields``, as it names its degree)."""
        label = row.label.text() + {"range_low": " (low)", "range_high": " (high)", "sigma_min": " (min)",
                                    "sigma_max": " (max)"}.get(key, "")
        if key == "model":
            combo = row.editor
            return ControlFormField(SectionId.PROCESSING, label, row.path, kind=ControlFieldKind.COMBO,
                                    choices=tuple(combo.itemData(index) for index in range(combo.count())))
        if key in ("auto", "use_uncertainties"):
            return ControlFormField(SectionId.PROCESSING, label, row.path, kind=ControlFieldKind.BOOL)
        if key in ("n_peaks", "max_nfev"):
            minimum, maximum, blank = (1, _MAX_PEAKS, False) if key == "n_peaks" else (0, 1_000_000, True)
            return ControlFormField(SectionId.PROCESSING, label, row.path, kind=ControlFieldKind.INT,
                                    minimum=minimum, maximum=maximum, allow_blank=blank)
        return ControlFormField(SectionId.PROCESSING, label, _path(key))

    def _setting(self, key):
        """A saved field's current value; ValueError names a whole-number row whose text is refused."""
        row, get, _set = self._settings_rows[key]
        if key in ("n_peaks", "max_nfev") and row.refusal():
            raise ValueError(f"{row.label.text()}: {row.refusal()}")
        if key == "background" and self.background_degree.refusal():
            raise ValueError(self.background_degree.refusal())
        return get()

    def _saved_range_bound(self, index):
        """A fit-range bound as saved: None (the whole trace) when it is the shown trace's own end, so a document
        restored on a wider trace fits all of it; else the bound kept exactly."""
        value = self._fit_lo if index == 0 else self._fit_hi
        if value is not None and self._x is not None and math.isclose(value, self._data_extent()[index],
                                                                        rel_tol=1e-12, abs_tol=0.0):
            return None
        return value

    def _set_range_bound(self, index, value):
        """A saved fit-range bound: kept exactly, shown as the Range row shows a dragged one, and drawn."""
        if index == 0:
            self._fit_lo = value
        else:
            self._fit_hi = value
        editor = self.range_row.editors[index]
        with QtCore.QSignalBlocker(editor):
            editor.setText("" if value is None else f"{value:.4g}")
        if self._x is not None:
            self.fit_view.set_fit_range(self._fit_range(), limits=self._data_extent())

    @property
    def _readiness(self):
        return ("", True)

    def _value(self, key):
        return "" if key == "project_root" else self._setting(key)

    def _status(self, text, *, ready=True):
        """The settings owner's message, on this window's status line; a load's notice stays after it."""
        notice, self._load_notice = self._load_notice, ''
        self.status.setText(" ".join(part for part in (str(text), notice) if part))

    def _busy_reason(self):
        if self.busy_probe is not None and self.busy_probe():
            return "The Peak Fitter is fitting; load settings when the fit is done."
        return ""

    def _settings_action(self, action):
        outcome = action()
        if hasattr(outcome, 'reason'):
            self.status.setText(outcome.reason)

    def _settings_document(self, _page):
        """Every option as a plain value (a range as its two bounds) and the template's named file with its
        recorded identity; a captured trace not named by its file is not saved."""
        document = {"kind": PEAK_FIT_SETTINGS.kind, "version": PEAK_FIT_SETTINGS.version,
                    "fields": {key: plain(self._setting(key)) for key in self._settings_rows}}
        section = self.background_template_row.section()
        if section is not None:
            document["background_template"] = section
        return document

    def _checked_fields(self, document):
        """The document's fields this window has, each within its row's choices and bounds: ValueError names the
        first that is not (nothing applies)."""
        fields = saved_fields(self, document)
        check_fields(self, fields)
        for key, value in fields.items():
            field = self._fields[key]
            if field.kind is ControlFieldKind.INT:
                if value is None and field.allow_blank:
                    continue
                refusal = ('is not a whole number' if type(value) is not int else integer_field_refusal(
                    str(value), minimum=field.minimum, maximum=field.maximum, allow_blank=field.allow_blank))
            elif key in _RANGE_KEYS:
                refusal = '' if value is None or (type(value) in (int, float) and math.isfinite(value)) else (
                    'is not a number')
            elif key == "background":  # a choice and its degree; an earlier file's choices read as their successors
                from xrd_tools.analysis.display_fit_operations import peak_background_choice
                try:
                    peak_background_choice(value)
                    refusal = ''
                except ValueError as error:
                    refusal = str(error)
            else:
                refusal = ''
            if refusal:
                raise ValueError(f"{field.label}: {value!r} {refusal}")
        low = fields.get("range_low", self._fit_lo)
        high = fields.get("range_high", self._fit_hi)
        if low is not None and high is not None and not low < high:
            raise ValueError("Range: low must be less than high")
        return fields

    def _apply_settings(self, _page, document):
        """Check the whole document first, then restore its options and the template's named file (read at the next
        fit; a missing one is named now). A document without a template section clears the template."""
        document = PEAK_FIT_SETTINGS.validate(document)
        fields = self._checked_fields(document)
        template = self.background_template_row.parse_section(document.get("background_template"))
        for key, value in fields.items():
            _row, _get, setter = self._settings_rows[key]
            if key in _TEXT_KEYS:
                setter("" if value is None else str(value))
            elif key in _RANGE_KEYS:
                setter(None if value is None else float(value))
            else:
                setter(value)
        if any(key in fields for key in _RANGE_KEYS):
            # Full is a saved range with no bound: on again for that, off (the bounds unlocked) for a typed one
            self.range_row.set_toggle(self._fit_lo is None and self._fit_hi is None)
        self.background_template_row.restore(template)
        self._sync_export()
        reason = self.background_template_row.reason
        self._load_notice = reason if reason and self._background().startswith("template") else ''

    # ---- the parameter trend ---------------------------------------------
    def reset_param_trend(self):
        """A fresh vs-frame trend (Reload, a new live or batch run)."""
        self.trend.clear()

    def _accumulate_frame_params(self, frame_idx, params):
        """One frame's parameters on the trend (a re-fit of the frame replaces its row)."""
        self.trend.set_row(str(int(frame_idx)), int(frame_idx), params)
