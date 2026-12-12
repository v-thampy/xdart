"""One fit-window controller for native hosts, on the existing worker and fit components."""
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import math

import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.analysis.fit_export import HeldExport, plain_settings, write_fit_notebook
from xdart.gui.tabs.scattering.fit_view import FitPanel, FitProjection, FitSeries
from xdart.gui.tabs.scattering.results_table import peak_parameter_rows, phase_result_rows
from xdart.gui.widgets.controls_panel import FormRow
from xdart.gui.widgets.latest_request import LatestRequestOwner
from xdart.gui.pages.operation_owner import OperationTerminalStatus
from xdart.gui.pages.values import PageCleanup
from xrd_tools.analysis.fit_snapshot import FitInputKey, FitInputSnapshot
from xrd_tools.analysis.fit_sources import phase_fit_snapshot
from xrd_tools.analysis.runner import DisplayedPeakFitAnalyzer, DisplayedPhaseFitAnalyzer, run_batch
from xrd_tools.notebooks.inputs import SkippedReference, SourceReference, load_snapshot, snapshot_metric_digest


@dataclass(frozen=True)
class FitTarget:
    """A cheap queued input; load and optional metadata resolution run on the fit worker. ``x`` is its trend
    coordinate when no trend column is chosen (an Int frame's number; None: its place in the batch). ``reference`` is
    its notebook source, or a zero-argument callable that makes it on the worker (an Int frame's row digest)."""
    label: str
    load: Callable
    trend: Callable | None = None
    column_names: tuple[str, ...] = ()
    reference: object = None
    x: float | None = None


class FitTargetRefused(ValueError):
    """A ``FitTarget`` its page cannot give Fit all (a Stitch result not drawn, whose slice or background is not
    captured): the run goes on, and its notebook records it skipped with this reason (FIT-ALL-SELECTION-1230, the
    maintainer's "Record the skips")."""


@dataclass(frozen=True)
class _Refused:
    """The worker's record of an input its page refused (``FitTargetRefused``): its reason."""
    reason: str


def _reference(target):
    """A target's notebook source: its own, made on the worker when it is a callable (None: capture a sidecar)."""
    reference = target.reference if isinstance(target, FitTarget) else None
    return reference() if callable(reference) else reference


@dataclass(frozen=True)
class _Request:
    action: str
    kind: str
    scope: object
    settings: tuple
    inputs: tuple
    column: str = ''
    destination: Path | None = None
    data_root: object = None
    #: a phase Batch seeds each fit from the previous one (the analyzer's option, never a plan field)
    sequential: bool = False
    #: a Fit all run's channel (``_BatchRun``): its fitted rows and latest frame, taken at each progress poll, and its
    #: Pause and Stop
    stream: object = field(default=None, compare=False)
    #: the kind's adapter (``FitKind``): its worker methods are plain Python, never a Qt object
    adapter: object = field(default=None, compare=False)
    #: a Fit all in typed mode (NEXT-1212-RSM-FITTING R2-F4): ``(label, ((result, x), ...))``, the values admitted;
    #: the worker then reads no trend column
    typed: tuple | None = None
    #: a Fit all's notebook as admitted (R1-F1): its export settings, or why the run cannot be exported
    export_settings: tuple | None = field(default=None, compare=False)
    export_refusal: str = ''
    #: an export: each input's binding as its run's fit read it (R2-F2; None: its load failed), each batch input's typed x and
    #: their label; ``held`` (a held run's export) is adopted whatever the window's request is now (R2-F1)
    bound: tuple = field(default=(), compare=False)
    xs: tuple = field(default=(), compare=False)
    x_label: str = ''
    held: bool = False
    #: a 'prepare' step's GUI-thread continuation, given its worker computation's value
    then: object = field(default=None, compare=False)
    #: what the kind recorded of a single fit at admission beyond its settings (``FitKind.admission``: a region fit's
    #: automatic first seed, which its evaluation-limit status names)
    admitted: tuple = field(default=(), compare=False)
    #: the adopted fit an export records, independently of a pending box that may be refused
    shown_fit: object = field(default=None, compare=False)


@dataclass(frozen=True)
class _AxisUnit:
    name: str
    unit: str


@dataclass(frozen=True)
class _BoundInput:
    key: FitInputKey
    metric_sha256: str
    reference: SourceReference | None
    axes: tuple[_AxisUnit, ...]


@dataclass(frozen=True)
class _RunReceipt:
    """A held Fit all run (R1-F1, bound by R2-F2): its admitted request (inputs, settings, trend mode, typed values,
    data root and notebook settings), each input its run reached with the identity its fit read (None: its load failed;
    one its page refused is a ``SkippedReference`` among the request's inputs, FIT-ALL-SELECTION-1230), in order, and
    the input its notebook's current fit is (the shown fit's)."""
    request: _Request
    bound: tuple
    primary: int


class _BatchRun:
    """A running Fit all's channel between the window and the worker (NEXT-128-WINDOW-POLISH item 14), a lock and
    plain values, so the worker never touches a Qt object. The worker puts each fitted frame's row ``(identity, x,
    params)`` (the maintainer's "Count + live trend") and the latest fitted frame whole with its input, which the plot
    and the table follow ("the tracked parameter updates but the 1d plot doesn't as the fits progress"); the window
    takes them at each progress poll. The window sets Pause and Stop ("add a Pause/Resume button in addition to Cancel.
    And replace Cancel with Stop"), which the worker reads between frames: a paused run waits before its next frame,
    and a stopped one fits no further frame and returns the frames it fitted, which the window keeps."""

    def __init__(self):
        self._lock = threading.Lock()
        self._rows, self._shown = [], None
        self._shown_pending = False
        self._resume, self._stop = threading.Event(), threading.Event()
        self._resume.set()

    def put(self, row=None, shown=None):
        """A fitted frame (the worker): its row (None: it fitted no parameter) and ``(outcome, snapshot)`` to show
        (None: nothing to draw), which replaces the one not yet taken."""
        with self._lock:
            if row is not None:
                self._rows.append(row)
            if shown is not None:
                self._shown = shown
                self._shown_pending = True

    def take(self):
        """The rows put since the last take, and the latest frame to show since then (or None)."""
        with self._lock:
            rows, shown, self._rows = self._rows, self._shown if self._shown_pending else None, []
            self._shown_pending = False
        return rows, shown

    def latest(self):
        """The last drawable frame, retained after progress takes its notification so terminal adoption can use it."""
        with self._lock:
            return self._shown

    @property
    def paused(self):
        return not self._resume.is_set()

    @property
    def stopped(self):
        return self._stop.is_set()

    def pause(self):
        if not self._stop.is_set():
            self._resume.clear()

    def resume(self):
        self._resume.set()

    def stop(self):
        self._stop.set()
        self._resume.set()

    def hold(self, cancel, report):
        """Before each frame (the worker): wait while paused, reporting ``"Paused"`` once it waits and ``"Fitting"``
        once it goes on; True when no further frame is fitted: stopped, or the owner's cancel (a newer request, or the
        window closing, which a paused run wakes for)."""
        if not self._resume.is_set() and not cancel.is_set() and not self._stop.is_set():
            report("Paused")
            while not self._resume.wait(.05):
                if cancel.is_set():
                    break
            if not cancel.is_set() and not self._stop.is_set():
                report("Fitting")
        return cancel.is_set() or self._stop.is_set()


#: a streaming trend redraws at most this often (s): one redraw of 3621 rows costs 11.2 ms, so a redraw per 50 ms
#: progress poll would hold the GUI (and the worker's interpreter lock) a fifth of the time
_TREND_FLUSH_S = 0.5


def _snapshot(target, settings):
    snapshot = target.load() if isinstance(target, FitTarget) else target
    if not isinstance(snapshot, FitInputSnapshot):
        raise ValueError('FIT_INPUT_REQUIRED: load a scientific input first')
    return replace(snapshot, key=replace(snapshot.key, settings=plain_settings(dict(settings))))


def _bind_input(target, snapshot):
    metric = snapshot_metric_digest(snapshot)
    try:
        reference = _reference(target)
    except (OSError, ValueError):  # the admitted, detached fit remains usable
        reference = None
    if not isinstance(reference, SourceReference) or reference.result_fingerprint != snapshot.key.fingerprint:
        reference = None  # a later sidecar must still match the input the run read
    else:
        file_facts = reference.file_facts
        if file_facts is None:
            try:
                facts = Path(reference.original_path or snapshot.key.path).stat()
            except OSError:
                pass
            else:
                file_facts = facts.st_size, facts.st_mtime_ns
        reference = replace(reference, file_facts=file_facts, metric_sha256=metric)
    axes = tuple(_AxisUnit(axis.name, axis.unit) for axis in snapshot.axes)
    return _BoundInput(snapshot.key, metric, reference, axes)


def _job(request, cancel, progress):
    if request.action == 'prepare':  # a window's slow default (its brightest spot), plain Python on the worker
        return request.inputs[0]()
    settings = dict(request.settings)
    if request.action == 'capture':  # a template: the fit's own input, a phase fit's converted to Å⁻¹
        snapshot = _snapshot(request.inputs[0], request.settings)
        if cancel.is_set():
            return None
        return request.adapter.prepare(snapshot).trace_input()
    if request.action == 'export':
        return _write_export(request, cancel)
    if request.action == 'reload':
        snapshot = _snapshot(request.inputs[0], request.settings)
        return None if cancel.is_set() else snapshot
    analyzer = request.adapter.analyzer(settings, cancel, request.sequential)
    last, keys, xs = [None], {}, {}
    stream, position, total = request.stream, [0], len(request.inputs)
    typed = None if request.typed is None else dict(request.typed[1])
    #: each input this run reached, with its receipt bound during loading (None: its load failed)
    reached = {}

    def load(index, target):
        if stream is not None:
            reached[index] = None
        if typed is not None and isinstance(target, FitTarget):
            # A refused load still owns its admitted coordinate in the CSV.
            xs[target.label] = typed.get(target.label)
        try:
            snapshot = _snapshot(target, request.settings)
        except FitTargetRefused as refused:
            if stream is not None:
                reached[index] = _Refused(str(refused))
            raise
        if stream is not None:
            reached[index] = _bind_input(target, snapshot)
        # Only the shown final input survives; the runner retains scalar rows for earlier fits.
        last[0] = snapshot
        label = snapshot.key.result_identity
        keys[label] = snapshot.key
        xs[label] = getattr(target, 'x', None)
        if typed is not None:  # typed mode (R2-F4): the value admitted for this result, never a metadata lookup
            xs[label] = typed.get(getattr(target, 'label', label))
        elif request.column and isinstance(target, FitTarget) and target.trend is not None:
            try:
                value = target.trend(request.column)
                xs[label] = value.value if value.available else None
            except (OSError, ValueError, KeyError):
                pass  # the fit remains independent of an unavailable trend coordinate
        return request.adapter.prepare(snapshot)

    def frame_fitted(outcome):
        # its trend row as the host draws it when the batch ends: a trend column's value, else its frame, else its
        # place; and the frame to show, whole with the input it was fitted from (the runner keeps only the last whole)
        x = xs.get(outcome.label)
        row = None if not outcome.params else (
            outcome.label, x if request.column or x is not None else float(position[0]), dict(outcome.params))
        stream.put(row, (outcome, last[0]) if request.adapter.drawable(outcome) and last[0] is not None else None)
        position[0] += 1

    # a run's Pause and Stop are read before each frame; the owner's cancel stops any request
    should_stop = cancel.is_set if stream is None else (
        lambda: stream.hold(cancel, lambda stage: progress(stage, position[0], total)))
    def loader(index, target):
        def load_one():
            return load(index, target)
        # a failed load is reported under its result's name, never its place (R1-F2)
        load_one.label = str(getattr(target, 'label', index))
        return load_one
    outcomes = run_batch(analyzer, tuple(loader(index, target) for index, target in enumerate(request.inputs)),
                         should_cancel=should_stop,
                         on_progress=lambda done, total: progress('Fitting', done, total),
                         on_frame=None if stream is None else frame_fitted, compact=True)
    return tuple(outcomes), last[0], keys, xs, tuple(sorted(reached.items(), key=lambda item: item[0]))


def _changed(key):
    return ValueError(f"INPUT_CHANGED: {Path(key.path).name} has changed since Fit all read it; run Fit all again to "
                      "export it")


def _write_export(request, cancel):
    """Write the primary input and the batch. For a held run, check the primary and any snapshots captured during
    export against the admitted inputs. The other source references are checked when the notebook is replayed."""
    def reference(index, item):
        if not request.held:
            return _reference(item)
        if isinstance(item, (SourceReference, SkippedReference)):  # a skip is recorded as the run made it
            return item
        if request.bound[index] is None:
            name = Path(str(getattr(item, 'label', item))).name
            raise ValueError(f'INPUT_UNBOUND: {name} could not be read during Fit all; run Fit all again to export it')
        return None

    def snapshot(index, item):
        loaded = _snapshot(item, request.settings)
        if request.held:
            binding = request.bound[index]
            if (replace(loaded.key, settings=binding.key.settings) != binding.key
                    or snapshot_metric_digest(loaded) != binding.metric_sha256):
                raise _changed(binding.key)
        return loaded

    primary = request.inputs[0]
    primary_reference = reference(0, primary) if request.held else None
    if primary_reference is not None:
        current = load_snapshot(primary_reference, bundle_root=request.destination.parent, data_root=request.data_root)
    else:
        current = snapshot(0, primary)
    if cancel.is_set():
        return None
    if not request.held:
        primary_reference = reference(0, primary)

    def batch_inputs():
        for index, item in enumerate(request.inputs[1:], 1):
            if cancel.is_set():
                raise ValueError('CANCELLED: notebook export cancelled')
            made = reference(index, item)
            if made is None:
                try:
                    made = snapshot(index, item)
                except FitTargetRefused as refused:  # skipped, as Fit all skips it
                    made = SkippedReference(str(getattr(item, 'label', index)), str(refused))
            yield made
    return write_fit_notebook(request.destination, current, request.kind, dict(request.settings),
                              batch_inputs=batch_inputs(), data_root=request.data_root, trend_column=request.column,
                              reference=primary_reference, batch_x=request.xs, x_label=request.x_label)


class FitKind:
    """What a fit kind supplies the host (NEXT-1212-RSM-FITTING item 10): its analyzer and input preparation on the
    worker (plain Python), whether an outcome can be drawn, and its display hooks on the GUI thread. The host's shared
    run surface on its window is ``FitRunSurface``; everything else a kind shows goes through these hooks."""

    def analyzer(self, settings, cancel, sequential):
        raise NotImplementedError

    def prepare(self, snapshot):
        """The analyzer's input from a loaded snapshot (worker)."""
        return snapshot

    keep_batch_on_fit = True
    #: whether a finished single fit is compared through the host's ``pin`` as Fit all is (a region window's: the
    #: page's live result list, which only Fit all fits, changing meanwhile keeps it; RSM-3D-REGION-WINDOW-1229);
    #: otherwise its whole scope must be unchanged
    pins_single_fit = False

    def drawable(self, outcome):
        """Whether ``outcome`` can be shown (worker and GUI): the stream keeps the last such outcome."""
        return outcome.overlay is not None

    def mount(self, host):
        """Connect the window's kind-owned controls to the host."""

    def settings(self, host, action):
        raise NotImplementedError

    def sequential(self, host):
        return False

    def show_trace(self, host):
        raise NotImplementedError

    def show_fitted_input(self, host, snapshot):
        """A running Fit all's latest fitted input, before its fit is drawn over it."""
        raise NotImplementedError

    def draw(self, host, outcome):
        raise NotImplementedError

    def show_rows(self, host, result):
        """A running Fit all's latest fitted parameters."""
        raise NotImplementedError

    def show_details(self, host, result):
        """The adopted fit's parameters (and details)."""
        raise NotImplementedError

    def clear_failed_comparison(self, host):
        """Remove a stale comparison when this kind has no displayable outcome."""

    def shown(self, host, request):
        """A single fit adopted and drawn (``host.snapshot`` its input): the window binds it as admitted, for its
        export and its "Next fit" note (RSM-RANGES-FROM-VIEW-1229, review 1 D and E)."""

    def shown_export(self, host, request):
        """What an export records for the single fit shown, admitted as ``request``: (its input, its settings, the Fit
        all targets), or None for the current ones. None in the targets slot uses the current list."""
        return None

    def says_outcome(self, outcome):
        """Whether a single fit's status is its outcome's message (else the details already show it)."""
        return True

    def admission(self, host, settings):
        """What a single fit's status needs of its request as admitted beyond ``settings``, as (name, value) pairs
        (a region fit's automatic first seed, RSM-RANGES-FROM-VIEW-1229 review 1 F); none by default."""
        return ()

    def outcome_status(self, outcome, request=None):
        """A single fit's status line (``says_outcome``) for ``request``'s outcome: its message, else whether it
        completed."""
        return outcome.message or ('Fit complete' if outcome.ok else 'Fit refused')

    def explain(self, message):
        """A failed request's status line from its message (a kind may add the code's next step)."""
        return message

    def input_note(self, host):
        """What the status keeps saying of the shown input after a fit or a Fit all ('' : nothing), appended to its
        line: a region window's mean map names its normal and interval (RSM-FIT-WINDOWS-UI-1229 E8)."""
        return ''

    def batch_export(self, host, settings):
        """A Fit all's notebook settings as admitted with its fit ``settings`` (R1-F1): the export form of the
        options now, unless the kind runs from settings of its own (a region run's seeds from the shown fit)."""
        return self.settings(host, 'export')

    def adopt(self, host, outcomes):
        """A fit's echo on the window's own rows (a template's identity)."""


class FitRunSurface:
    """The run surface every fit window gives the host, as Peak Fit and Phase Analysis already do: ``status`` (a
    label), ``trend`` (TrendView), ``batch_btn`` and ``pause_btn`` (Peak Fit's run-control helpers),
    ``set_batch_running``, ``set_batch_progress``, ``set_batch_paused``, ``set_batch_stopping``, ``fit_refusal()``,
    ``clear_input()``, ``source_row`` (a Source card, or None) and ``export_actions`` (FitExportActions). Documented
    here, not enforced: the host touches nothing else on a window except through its kind's ``FitKind``."""


class _PeakKind(FitKind):
    """Peak Fit (Int, Stitch, RSM lineouts): today's code, moved."""

    def analyzer(self, settings, cancel, sequential):
        return DisplayedPeakFitAnalyzer(settings=settings, cancel_token=cancel)

    def mount(self, host):
        # a peak fit's own peaks are evaluated only while Components is on
        host.dialog.fit_view.components_toggle.toggled.connect(lambda _on: host._draw_outcome(host._shown_outcome))

    #: a Fit all of the whole trace fits each target over its own finite extent (RSM-FIT-WINDOWS-UI-1229 B1): its
    #: settings, its notebook's and the terminal comparison carry ``fit_bounds`` None, never the shown trace's extent
    per_target_full = True

    def settings(self, host, action):
        # Frozen phase entries feed the analyzer unchanged; only FitInputKey
        # uses their detached plain identity. Notebook requests use CIF paths.
        if action == 'batch' and self.per_target_full:
            values = host.dialog.vnext_fit_values(per_target=True)
        else:
            values = (host.dialog.export_actions.settings() if action == 'export'
                      else host.dialog.vnext_fit_values())
        return tuple(sorted(values.items()))

    def batch_export(self, host, settings):
        """A Fit all's notebook settings as admitted (R1-F1), its whole-trace range per input as the run's (B1): the
        options now, never the fit shown's range (review 1 E: Fit all's admission uses its pending controls)."""
        values = (host.dialog.export_fit_values(per_target=True) if self.per_target_full
                  else host.dialog.export_fit_values())
        return tuple(sorted(values.items()))

    def shown(self, host, request):
        host.dialog.bind_shown_fit(host.snapshot, request.settings)

    def shown_export(self, host, request):
        shown = host.dialog.shown_fit
        if shown is None:
            return None
        original = request.inputs[0]
        snapshot = shown.snapshot
        if isinstance(original, FitTarget) and original.reference is not None:
            # Keep a portable reference only if it describes the fitted input, including its metric at replay.
            primary = replace(original, load=lambda: snapshot,
                              reference=lambda: _bind_input(original, snapshot).reference)
        else:
            primary = snapshot
        return primary, self.settings(host, 'export'), None

    def show_trace(self, host):
        options = {'wavelength': host.snapshot.wavelength_angstrom} if host.kind == 'phase' else {}
        host.dialog.set_vnext_trace(host.snapshot.trace_input(), **options)

    def show_fitted_input(self, host, snapshot):
        from .peak_fit_dialog import show_fitted_trace
        show_fitted_trace(host.dialog, snapshot.trace_input())
        if self.per_target_full:
            host.dialog.sync_display_range()

    def draw(self, host, outcome):
        """The shown fit over the pattern (a phase fit's x back in a 2θ result's own axis); a peak fit's own peaks
        only while Components is on."""
        if outcome is None or outcome.overlay is None or host.snapshot is None:
            return
        overlay = outcome.overlay
        if host.kind == 'phase' and host.snapshot.axes[0].unit in {'2th_deg', '2th_rad'}:
            from xrd_tools.core.containers import convert_radial_axis
            convert = lambda values: convert_radial_axis(np.asarray(values), 'q_A^-1',
                host.snapshot.axes[0].unit, host.snapshot.wavelength_angstrom)
            x, markers = convert(overlay.x), convert(overlay.markers)
        else:
            x, markers = overlay.x, overlay.markers
        upper = tuple(FitSeries(x, values, name, name) for name, values in overlay.traces.items()
                      if name != 'residual')
        result = outcome.result
        if (host.kind != 'phase' and getattr(result, 'model', '')
                and host.dialog.fit_view.components_toggle.isChecked()):
            from xrd_tools.analysis.fitting.fit import peak_component_curves
            upper += tuple(FitSeries(x, values, 'component', name) for name, values in peak_component_curves(
                result.model, result.parameter_names, result.parameter_values, overlay.x))
        lower = (FitSeries(x, overlay.traces['residual'], 'residual', 'residual'),)
        host.dialog.fit_view.reconcile(FitProjection(host.dialog._pattern_panel(*upper, markers=tuple(markers)),
                                                    FitPanel(lower, zero_line=True)))

    def show_rows(self, host, result):
        host.dialog.table.show_rows(*peak_parameter_rows(result))

    def show_details(self, host, result):
        host.dialog.table.show_rows(*peak_parameter_rows(result))

    def clear_failed_comparison(self, host):
        if host.snapshot is None:
            host.dialog.clear_input()
        else:
            self.show_trace(host)

    def adopt(self, host, outcomes):
        """A fit's template echo on the shared row (NEXT-128-PEAK-FIT): the first completed fit of the row's file
        records its identity; else a template refusal says why."""
        row = host.dialog.background_template_row
        results = [outcome.result for outcome in outcomes if getattr(outcome, 'result', None) is not None]
        if not any(row.adopt(result) for result in results) and results:
            row.refuse(results[-1])


class _PhaseKind(_PeakKind):
    """Phase Analysis: today's code, moved (its input in Å⁻¹; its Batch may run sequentially)."""

    per_target_full = False  # its range is its own (``fit_range``), unchanged

    def analyzer(self, settings, cancel, sequential):
        return DisplayedPhaseFitAnalyzer(settings=settings, cancel_token=cancel, sequential=sequential)

    def prepare(self, snapshot):
        return phase_fit_snapshot(snapshot)

    def sequential(self, host):
        return host.dialog.sequential_batch()

    def show_rows(self, host, result):
        host.dialog.show_phase_rows(result)

    def show_details(self, host, result):
        host.dialog.show_phase_result_details(result)

    def says_outcome(self, outcome):
        return outcome.overlay is None


_KINDS = {'peak': _PeakKind(), 'phase': _PhaseKind()}


#: the Trend column choice that plots each result against a value typed for it (NEXT-1212-RSM-FITTING item 11)
TYPED_VALUES = 'Typed values'


def check_typed_values(label, values):
    """A typed-values pair as the store keeps it: a text label and {result: finite number}; else ValueError naming
    Typed values."""
    if type(label) is not str:
        raise ValueError('Typed values: the x label is text')
    if not isinstance(values, dict):
        raise ValueError('Typed values: the values map each result to a number')
    checked = {}
    for name, value in values.items():
        if type(name) is not str or not name:
            raise ValueError('Typed values: each value is named by its result')
        try:
            number = float(value) if type(value) in {int, float} else math.nan
        except OverflowError:
            number = math.nan
        if not math.isfinite(number):
            raise ValueError(f'Typed values: the value for {Path(name).name} is not a finite number')
        checked[name] = number
    return label, checked


class TypedValuesStore(QtCore.QObject):
    """Typed trend x per result (NEXT-1212-RSM-FITTING item 11, his "typed per result"): a label and {result path: x}.
    A page shares one store among its fit windows (``SnapshotFitHost.use_typed_store``); a host otherwise keeps its
    own."""

    changed = QtCore.Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._label, self._values = '', {}

    def values(self):
        return self._label, dict(self._values)

    def set_values(self, label, values):
        label, values = check_typed_values(label, dict(values))
        if (label, values) == (self._label, self._values):
            return
        self._label, self._values = label, values
        self.changed.emit(label, dict(values))


def _typed_text(value):
    return '' if value is None else f'{value:.12g}'


_UNNAMED_CAPTURE = ("a result page's trace is not named by a NeXus file and frame; choose its file to save or export "
                    "the template")
#: a single fit's status while a batch's rows are held (NEXT-128-WINDOW-POLISH item 14, R7 F5), on both routes
BATCH_KEPT = "The trend keeps the rows from Fit all; run Fit all again to refresh them."
#: Fit all's status as it is paused or stopped and as it ends (item 14, the maintainer, 2026-11-04: "when cancelled it
#: shows "running solve is draining" in the status. why?": a solve under way is never interrupted, so a run pauses or
#: stops after the frame being fitted, and says so)
_PAUSING = "Pausing after the frame being fitted…"
_PAUSED = "Paused at {done}/{total}. Resume to continue, or Stop to keep the frames fitted."
_STOPPING = "Stopping after the frame being fitted…"
_STOPPED = "Stopped: {fitted} of {total} frames fitted"
_STOPPED_EMPTY = "Stopped before any frame was fitted"
_DONE = "Done: {fitted} of {total} frames fitted"
_RUN_WAITS = "Fit all is running; try again when it is done, or Stop it."
#: held rows of a result Int no longer shows (item 14, the maintainer's "Yes fix it now": a run is tied to the file it
#: started on), kept until an action follows Int
BATCH_OTHER = "Int now shows another result: the trend keeps this Fit all's rows until Fit current, Reload or Fit all."


def _not_fitted(outcomes):
    """The results a results page's Fit all did not fit, grouped by reason, three names a reason, then "and N more"
    (FIT-ALL-SELECTION-1230: "results not in the overlay are skipped with a reason"). Save CSV keeps every name and
    reason; a result a Stop left unreached has no outcome and is not named."""
    groups = {}
    for outcome in outcomes:
        if not outcome.ok:
            groups.setdefault(outcome.message or 'not fitted', []).append(Path(str(outcome.label)).name)
    return '\n'.join(f"Not fitted: {', '.join(names[:3])}{f' and {len(names) - 3} more' if len(names) > 3 else ''}: "
                     f"{reason}" for reason, names in groups.items())


class SnapshotFitHost(QtCore.QObject):
    """Mount Int's fit dialogs with explicit Batch capability, never unholding Int's own profile."""

    #: the typed values changed (their store's, shared or the host's own): ``(label, {result: x})``
    typedValuesChanged = QtCore.Signal(str, object)

    def __init__(self, kind, parent=None, *, current, scope, batch=None, source_root=None, dialog=None,
                 owns_phase_source=True, pin=None, adapter=None, trend_columns=False, batch_words=None):
        super().__init__(parent)
        from .peak_fit_dialog import PeakFitDialog
        from .phase_fit_dialog import PhaseFitDialog
        self.kind, self.current, self.scope, self.batch, self.source_root = kind, current, scope, batch, source_root
        #: a results page's Fit all words, ``batch_words()`` giving the button's text and tip ("Fit all (12)", "Fit 3
        #: selected", FIT-ALL-SELECTION-1230); None (Int's page): the window's own words. Set, the run's end also
        #: names the results it did not fit.
        self.batch_words = batch_words
        #: the kind's adapter (``FitKind``): Peak Fit's and Phase Analysis's own, or a window's (``adapter``)
        self._kind = adapter if adapter is not None else _KINDS[kind]
        self.outcomes, self.snapshot, self._keys = (), None, {}
        self._last_settings = ()
        self._batching = False
        #: a result page's host builds its own window, and a single fit of it is dropped by Fit all (``_batch``)
        self._result_page = dialog is None
        #: the held Fit all run (``_RunReceipt``), as long as its rows are held (R2-F3)
        self._receipt = None
        #: the adopted rows' trend x as the CSV writes it (typed values or a trend column; None: neither), its label,
        #: and the trend's x label for them (None: the trend's own)
        self._csv_xs, self._x_label, self._trend_x_label = None, '', None
        self._typed_store = None
        self.use_typed_store(TypedValuesStore(self))
        self.typed_editor, self.typed_rows, self.typed_label_row, self.typed_values_button = None, {}, None, None
        #: whether shutdown also stops the Fitter's Add CIF… worker (Int's page owns it for the windows it mounts)
        self._owns_phase_source = bool(owns_phase_source)
        self.owner = LatestRequestOwner(_job, self._done, same=lambda a, b: a is b, progress=self._progress,
                                        parent=self)
        self._shown_outcome = None
        #: the fit shown's input and, for a single fit, its admitted request: a bounds edit reads the next box into
        #: ``snapshot`` while they stay (``follow_input(keep_shown=True)``, RSM-RANGES-FROM-VIEW-1229, review 1 C and D)
        self.shown_snapshot = self._shown_request = None
        #: the status shown with that fit, which a bounds edit's admitted read shows again (after a refused box)
        self._shown_status = None
        #: the adopted fits' trend rows (a cancelled or refused Batch's streamed rows give way to them again); a running
        #: Batch's rows taken but not yet drawn, its request, and when the trend last drew them
        self._trend_rows, self._trend_phases = [], ()
        #: whether the adopted rows are a batch's: a single fit then is shown and never changes them (R7 F5)
        self._batch_held = False
        self._batch_scope = None
        #: what a Fit all is tied to, from a scope (NEXT-128-WINDOW-POLISH item 14, the maintainer's "Yes fix it now"):
        #: Int's page ties a run to the window and its own source, not to the result Int shows, so a run finishes on
        #: its file and keeps its rows when Int moves on; and the scope the "Int moved on" note was said for
        self._pin = pin if callable(pin) else (lambda scope: scope)
        self._noted_scope = None
        self._held_rows, self._held_shown, self._held_request, self._last_flush = [], None, None, 0.0
        #: a running Fit all's latest count (Resume shows it again)
        self._run_count = None
        self._flush_timer = QtCore.QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.timeout.connect(self._flush_trend)
        if dialog is not None:
            # NEXT-128-WINDOW-POLISH item 11: Int's page mounts its own window and routes its actions; this host runs
            # the window's file-source fits, its batches and its exports, with none of the result pages' rows. Its
            # Fit all (and Stop) reaches ``_batch`` through the page; its Pause needs no page gate.
            self.dialog, self.column_row = dialog, None
            self._kind.mount(self)
            dialog.pause_btn.clicked.connect(self._pause)
            dialog.export_actions.held = self.held_export
            if trend_columns:  # a window's own Batch card takes the Trend column row (the region windows)
                self._build_column_row()
                dialog.add_batch_row(self.column_row)
            return
        self.dialog = (PeakFitDialog if kind == 'peak' else PhaseFitDialog)(parent=parent,
            vnext_submit=self._action, allow_batch=batch is not None)
        self.dialog.batch_btn.clicked.connect(self._batch)
        self.dialog.pause_btn.clicked.connect(self._pause)
        self.dialog.trend.save.clicked.disconnect()
        self.dialog.trend.save.clicked.connect(self._choose_csv)
        self.dialog.export_actions.export = self._export
        self.dialog.export_actions.held = self.held_export
        self.dialog.export_actions.source_root = source_root() if callable(source_root) else source_root
        self.dialog._export_snapshot_provider = self.current
        self._build_column_row()
        self.dialog.busy_probe = lambda: self.computing  # Load settings waits for a fit (both tools)
        # Phase Analysis keeps it in its Batch card, Peak Fit in its Fit all card (RSM-FIT-WINDOWS-UI-1229 A3: no row
        # above the options and plots), which shows only with a Fit all
        self.dialog.add_batch_row(self.column_row)
        self.column_row.setVisible(batch is not None)
        self._kind.mount(self)
        self.refresh_batch_words()

    @property
    def computing(self):
        return self.owner.computing

    def refresh_batch_words(self):
        """Show the results page's Fit all words as they stand (FIT-ALL-SELECTION-1230): when the window opens, and
        when the page's highlight or list changes. A run in flight keeps its Stop; its end shows the latest words."""
        if self.batch_words is not None and self.dialog is not None:
            self.dialog.set_batch_words(*self.batch_words())

    def _build_column_row(self):
        """The Trend column row: Result order, Typed values (with its editor's button) or a scan column."""
        self.column_row = FormRow(label='Trend column', path=('fit', 'trend_column'), value='Result order',
                                   kind='combo', choices=('Result order', TYPED_VALUES))
        self.column_row.editor.setEditable(True)
        self.column_row.setToolTip('Contributing-row mean of this scan column; missing values are unavailable. '
                                   'Typed values: a number you type for each result, such as its temperature.')
        self.typed_values_button = QtWidgets.QPushButton('Edit typed values…')
        self.typed_values_button.setObjectName('typedValuesButton')
        self.typed_values_button.setAutoDefault(False)
        self.typed_values_button.setToolTip('Type the x value of each listed result (such as its temperature) and the '
                                            "trend's x label; Fit all plots the results against them.")
        self.typed_values_button.clicked.connect(self.edit_typed_values)
        self.column_row.add_trailing_widget(self.typed_values_button)
        self.column_row.editor.currentTextChanged.connect(self._sync_typed_button)
        self._sync_typed_button()

    def _sync_typed_button(self, *_args):
        if self.typed_values_button is not None:
            self.typed_values_button.setVisible(self.typed_mode)

    @property
    def trend_column(self):
        if self.column_row is None:
            return ''
        value = self.column_row.editor.currentText().strip()
        return '' if value in {'Result order', TYPED_VALUES} else value

    @property
    def typed_mode(self):
        """Whether Fit all plots each result against its typed value (the Trend column's Typed values)."""
        return self.column_row is not None and self.column_row.editor.currentText().strip() == TYPED_VALUES

    def set_trend_columns(self, names):
        if self.column_row is None:
            return
        combo = self.column_row.editor
        current = combo.currentText()
        blocker = QtCore.QSignalBlocker(combo)
        combo.clear()
        combo.addItems(('Result order', TYPED_VALUES,
                        *dict.fromkeys(str(n) for n in names if str(n) not in {'Result order', TYPED_VALUES})))
        combo.setCurrentText(current)
        del blocker
        self._sync_typed_button()

    # ---- typed values (NEXT-1212-RSM-FITTING item 11) ----

    def use_typed_store(self, store):
        """Share ``store`` (a page's ``TypedValuesStore``, one for its fit windows) in place of this host's own."""
        if store is self._typed_store:
            return
        if self._typed_store is not None:
            self._typed_store.changed.disconnect(self.typedValuesChanged)
        self._typed_store = store
        store.changed.connect(self.typedValuesChanged)

    def typed_values(self):
        """``(label, {result: x})``: the typed values now (a held run plots those it was admitted with)."""
        return self._typed_store.values()

    def set_typed_values(self, label, values):
        self._typed_store.set_values(label, values)

    def edit_typed_values(self):
        """Edit typed values…: Int's Advanced editor with the x label and one row per listed result."""
        from xdart.gui.tabs.scattering.advanced_editor import AdvancedDialog
        try:
            listed = [] if self.batch is None else list(dict.fromkeys(target.label for target in self.batch()))
        except (ValueError, OSError) as error:
            self.dialog.status.setText(str(error))
            return
        if self.typed_editor is not None:
            old, self.typed_editor = self.typed_editor, None
            old.close()
            old.deleteLater()
        label, values = self.typed_values()
        editor = AdvancedDialog(self.dialog, title='Typed values', object_name='typedValuesDialog')
        self.typed_label_row = FormRow(label='x label', path=('typed_values', 'label'), value=label)
        self.typed_label_row.set_purpose_tooltip("The trend's x-axis label for these values, such as Temperature (K)")
        self.typed_label_row.valueChanged.connect(lambda *_args: self._typed_edited())
        self.typed_rows = {}
        for name in listed:
            row = FormRow(label=Path(name).name, path=('typed_values', name), value=_typed_text(values.get(name)))
            row.set_purpose_tooltip(f'The x value of {name} in the trend (a number); empty: none yet')
            row.valueChanged.connect(lambda *_args: self._typed_edited())
            self.typed_rows[name] = row
        editor.add_group('Trend x', (self.typed_label_row,))
        editor.add_group('One value per listed result', tuple(self.typed_rows.values()))
        self.typed_editor = editor
        editor.show()
        editor.raise_()

    def _typed_edited(self):
        """A committed edit in the typed-values editor: every row read again into the store."""
        if self.typed_label_row is None:
            return
        _label, values = self.typed_values()
        for name, row in self.typed_rows.items():
            text = row.editor.text().strip()
            if not text:
                values.pop(name, None)
                continue
            try:
                number = float(text)
            except ValueError:
                number = math.nan
            if not math.isfinite(number):
                self.dialog.status.setText(f'TYPED_VALUE_INVALID: {Path(name).name}: {text} is not a finite number')
                return
            values[name] = number
        self.set_typed_values(self.typed_label_row.editor.text().strip(), values)

    def _typed_admission(self):
        """Typed mode's values for a request, ``(label, ((result, x), ...))``, or None outside typed mode."""
        if not self.typed_mode:
            return None
        label, values = self.typed_values()
        return label, tuple(sorted(values.items()))

    def _typed_missing(self, targets):
        """Typed mode's refusal while a listed result has no value, naming them ('' : none missing)."""
        if not self.typed_mode:
            return ''
        _label, values = self.typed_values()
        missing = [Path(target.label).name for target in targets if target.label not in values]
        if not missing:
            return ''
        names = ', '.join(missing[:5]) + (f' and {len(missing) - 5} more' if len(missing) > 5 else '')
        return (f'TYPED_VALUES_MISSING: no typed value for {names}; type one for each listed result under Edit typed '
                'values…')

    def _request(self, action, inputs, destination=None, *, settings=None, quiet=False, shown_fit=None):
        """Ask the worker for ``action`` on ``inputs`` with the kind's settings for it (``settings``: an export's
        chosen ones); ``quiet`` keeps the status (a bounds edit's read under a fit kept on screen)."""
        source = getattr(self.dialog, 'source_row', None)
        reason = '' if source is None else source.input_refusal()
        if reason:
            self.dialog.status.setText(reason)
            source.report_problem(reason)
            return
        if self._batching and action != 'batch':  # Fit all owns the worker until it ends (an export would replace it)
            self.dialog.status.setText(_RUN_WAITS)
            return
        settings = self._request_settings(action) if settings is None else settings
        self.owner.forget()
        if not quiet:
            self.dialog.status.setText({'reload': 'Loading…', 'export': 'Exporting…',
                                        'capture': 'Capturing the substrate…'}.get(action, 'Fitting…'))
        self._batching = action == 'batch'
        self._end_stream()
        if action == 'batch':
            self.dialog.set_batch_running(True)
            self.dialog.trend.clear()  # the batch's own rows join as its frames are fitted
        elif action == 'fit' and source is not None:
            source.set_busy('A fit is running; step frames when it is done.')
        elif action == 'reload':
            self.dialog.fit_btn.setEnabled(False)
        sequential = action == 'batch' and self._kind.sequential(self)
        typed, export_settings, export_refusal, xs = self._typed_admission(), None, '', ()
        if action == 'batch':
            # the run's notebook as admitted (R1-F1): a later option edit neither changes nor blocks it
            try:
                export_settings = self._kind.batch_export(self, settings)
            except ValueError as error:
                export_refusal = str(error)
            export_refusal = export_refusal or getattr(self.dialog.export_actions, 'unavailable_reason', '')
            self._trend_axis(typed)
        elif action == 'export' and typed is not None:
            xs = tuple(dict(typed[1]).get(getattr(item, 'label', None)) for item in tuple(inputs)[1:])
        scope = self.scope() if shown_fit is None else None
        self.owner.ask(_Request(action, self.kind, scope, settings, tuple(inputs),
                                self.trend_column, destination,
                                self.source_root() if callable(self.source_root) else self.source_root,
                                sequential=sequential, stream=_BatchRun() if action == 'batch' else None,
                                adapter=self._kind, typed=typed if action in {'batch', 'export'} else None,
                                export_settings=export_settings, export_refusal=export_refusal, xs=xs,
                                x_label='' if typed is None or not xs else typed[0],
                                admitted=self._kind.admission(self, settings) if action == 'fit' else (),
                                shown_fit=shown_fit))

    def _trend_axis(self, typed):
        """The trend's x label for rows of a request in typed mode (its label), else the trend's own."""
        if self.dialog is not None:
            self.dialog.trend.set_x_label(None if typed is None else (typed[0] or TYPED_VALUES))

    def _progress(self, request, progress):
        """A running Fit all's count in the status (or its Pause or Stop), its fitted frames into the trend and its
        latest one into the plot and the table (NEXT-128-WINDOW-POLISH item 14: "i started a batch fit over a long
        sequence. there is no update progress"; his "Count + live trend"; "the tracked parameter updates but the 1d plot
        doesn't as the fits progress")."""
        if self.dialog is None or request.action != 'batch' or request.stream is None:
            return
        run = request.stream
        self._run_count = (progress.completed, progress.total)
        if run.stopped:
            self.dialog.status.setText(_STOPPING)
        elif run.paused:
            self.dialog.status.setText(_PAUSED.format(done=progress.completed, total=progress.total)
                                       if progress.stage == 'Paused' else _PAUSING)
        else:
            self.dialog.set_batch_progress(progress.completed, progress.total)
        rows, shown = run.take()
        self._held_rows += rows
        if shown is not None:
            self._held_shown = shown
        self._held_request = request
        self._flush_trend()

    def _flush_trend(self):
        """Draw the held rows and the latest fitted frame: at once, or when ``_TREND_FLUSH_S`` has passed since the
        last draw (a timer)."""
        request = self._held_request
        if request is None or self.dialog is None or self.owner.wanted is not request:
            self._end_stream()
            return
        if not self._held_rows and self._held_shown is None:
            return
        wait = self._last_flush + _TREND_FLUSH_S - time.monotonic()
        if wait > 0:
            if not self._flush_timer.isActive():
                self._flush_timer.start(int(wait * 1000) + 1)
            return
        rows, shown = self._held_rows, self._held_shown
        self._held_rows, self._held_shown = [], None
        self._last_flush = time.monotonic()
        if rows:
            self.dialog.trend.set_rows(rows, phase_names=dict(request.settings).get('phase_names', ()))
        if shown is not None:
            self._show_fitted(*shown)

    def _show_fitted(self, outcome, snapshot):
        """A running Fit all's latest fitted frame: its points, title and fit in the plot and its parameters in the
        table, drawn without the trace read's option writes (``set_vnext_trace`` writes typed range bounds and the
        uncertainty switch, and a run adopts its results only with the options it started with); the run's end
        shows its last frame through the full read."""
        self.snapshot = snapshot
        self._kind.show_fitted_input(self, snapshot)
        self._shown_outcome, self.shown_snapshot, self._shown_request = outcome, snapshot, None
        self._shown_status = None  # a running Fit all's progress, not a fit's status; its end sets one
        self._draw_outcome(outcome)
        self._kind.show_rows(self, outcome.result)

    def _end_stream(self):
        """No Batch streams now: its held rows and frame go undrawn."""
        self._flush_timer.stop()
        self._held_rows, self._held_shown, self._held_request, self._last_flush = [], None, None, 0.0
        self._run_count = None

    def _restore_trend(self):
        """A Batch ended unadopted (cancelled, refused or failed): the trend shows the adopted fits' rows again."""
        if self.dialog is not None:
            self.dialog.trend.clear()
            self.dialog.trend.set_x_label(self._trend_x_label)
            self.dialog.trend.set_rows(self._trend_rows, phase_names=self._trend_phases)

    def _request_settings(self, action):
        return self._kind.settings(self, action)

    def reload(self):
        try:
            target = self.current()
            if target is None:
                raise ValueError('FIT_INPUT_REQUIRED: select a result')
            self.invalidate()
            self._request('reload', (target,))
        except Exception as error:
            self.dialog.status.setText(str(error))

    def _action(self, action, _values):
        if action == 'close':
            self.invalidate()
        elif action == 'reload':
            self.reload()
        elif action in {'fit', 'capture_template'}:
            try:
                self._request('fit' if action == 'fit' else 'capture', (self.current(),))
            except Exception as error:
                self.dialog.status.setText(str(error))

    def _running_run(self):
        """The running Fit all's channel, or None."""
        request = self.owner.wanted
        return request.stream if self._batching and request is not None and request.action == 'batch' else None

    def _batch(self):
        run = self._running_run()
        if run is not None:
            # Stop (item 14: "replace Cancel with Stop"; "when the batch fit is cancelled it clears the parameter
            # tracking window - it shouldn't"): the run ends after the frame being fitted and ``_done`` keeps every
            # frame it fitted
            run.stop()
            self.dialog.set_batch_stopping()
            self.dialog.status.setText(_STOPPING)
            return
        if self.computing and self._result_page:  # a result page's single fit: dropped, as before
            self.owner.release()
            self._end_stream()
            self.dialog.set_batch_running(False)
            self.dialog.status.setText('Fit cancelled')
            return
        fit_view = getattr(self.dialog, 'fit_view', None)
        if fit_view is not None:
            fit_view.settle_follow()
        refusal = self.dialog.fit_refusal()  # both windows name why their options cannot fit (item 14)
        if refusal:
            self.dialog.status.setText(refusal)
            return
        if self.batch is not None:
            try:
                targets = tuple(self.batch())
            except (ValueError, OSError) as error:  # the host names why it has nothing to batch
                self.dialog.status.setText(str(error))
                return
            if not targets:
                self.dialog.status.setText('FIT_BATCH_EMPTY: select or open results before Fit all.')
                return
            self.set_trend_columns(n for target in targets for n in target.column_names)
            missing = self._typed_missing(targets)  # Fit all with Typed values waits for every value (item 11)
            if missing:
                self.dialog.status.setText(missing)
                return
            self._request('batch', targets)

    def prepare(self, compute, then, status='Preparing…'):
        """Run ``compute`` (plain Python, no Qt object) on the fit worker, then ``then(value)`` on the GUI thread
        unless a newer request replaced it: a window's slow default, such as the brightest spot of a large volume, stays
        off the GUI thread and counts as the window's work while it runs."""
        self._batching = False
        self._end_stream()
        self.dialog.status.setText(status)
        self.owner.ask(_Request('prepare', self.kind, None, (), (compute,), adapter=self._kind, then=then))

    def stop_fit(self, request):
        """Drop ``request``, a window's running single fit (a region window's Stop of Fit current; RSM-3D-REGION-WINDOW-
        1229): its job's cancel event is set, so a region solve stops at its next evaluation, and the fit shown, its
        rows, the input read and the status stay with the window. Whether it was still running. A Fit all stops
        through ``_batch``, and no other window calls this."""
        if request is None or request.action != 'fit' or self.owner.wanted is not request:
            return False
        self.owner.ask(None)
        self._end_stream()
        return True

    def _pause(self):
        """Pause or Resume a running Fit all (item 14: "add a Pause/Resume button in addition to Cancel"): paused, it
        waits after the frame being fitted until Resume, Stop or the window closing."""
        run = self._running_run()
        if self.dialog is None or run is None or run.stopped:
            return
        if run.paused:
            run.resume()
            self.dialog.set_batch_paused(False)
            if self._run_count is not None:
                self.dialog.set_batch_progress(*self._run_count)
        else:
            run.pause()
            self.dialog.set_batch_paused(True)
            self.dialog.status.setText(_PAUSING)

    def _done(self, request, terminal):
        self._batching = False
        self._end_stream()
        if self.dialog is None:  # a retired host: its window is gone
            return False
        self.dialog.set_batch_running(False)
        if request.action == 'prepare':
            if terminal.status is not OperationTerminalStatus.RETURNED:
                self.dialog.status.setText(terminal.failure_message or terminal.status.value)
                return False
            request.then(terminal.payload)
            return False
        unchanged = True  # a held export never consults the live input or settings
        if request.shown_fit is not None:
            unchanged = self._shown_request is request.shown_fit
        elif not request.held:
            try:
                # A substrate compares by trace identity. Fit all compares only what its scope is tied to, and so does
                # a kind's single fit that opts in (``FitKind.pins_single_fit``).
                pinned = request.action == 'batch' or (request.action == 'fit' and self._kind.pins_single_fit)
                scoped = (self._pin(request.scope) == self._pin(self.scope()) if pinned
                          else request.scope == self.scope())
                unchanged = (scoped and plain_settings(dict(request.settings))
                             == plain_settings(dict(self._request_settings(request.action))))
            except (ValueError, KeyError, OSError):
                unchanged = False
        if not unchanged:
            if request.action == 'batch':
                self._restore_trend()
            self.dialog.status.setText('FIT_INPUT_CHANGED: reload the current selection')
            return False
        if terminal.status is not OperationTerminalStatus.RETURNED:
            if request.action == 'batch':
                self._restore_trend()
            message = self._kind.explain(terminal.failure_message or terminal.status.value)
            self.dialog.status.setText(message)
            source = getattr(self.dialog, 'source_row', None)
            if source is not None and 'FIT_SOURCE_' in message:
                source.report_problem(message)
            return False
        if request.action == 'export':
            self.dialog.status.setText(f'Exported {terminal.payload}')
            return True
        if request.action == 'capture':  # a result's trace names no NeXus frame: usable, not saved or exported
            return terminal.payload is not None and self.dialog.capture_background_template(
                terminal.payload, None, _UNNAMED_CAPTURE)
        if request.action == 'reload':
            self.snapshot = terminal.payload
            if self.snapshot is None:
                return False
            self._show_trace()
            return True
        outcomes, snapshot, keys, xs, reached = terminal.payload
        run = request.stream if request.action == 'batch' else None
        latest = None if run is None else run.latest()
        stopped = run is not None and run.stopped and len(outcomes) < len(request.inputs)
        if stopped and latest is None:
            # Stop before any frame was fitted (item 14): nothing replaces the rows held before the run
            self._restore_trend()
            self.dialog.status.setText(_STOPPED_EMPTY)
            return False
        self.snapshot = snapshot if latest is None else latest[1]
        # a single fit while a batch's rows are held (NEXT-128-WINDOW-POLISH item 14, Codex R7 F5) is shown and changes
        # none of them: its input (a stored curve, or the trace Int shows) and settings need not be the batch's, so
        # one table would mix them; the next Batch replaces the rows (Reload or another source clears them)
        kept = self._batch_held and request.action == 'fit' and self._kind.keep_batch_on_fit
        self._adopt_template(outcomes if latest is None else (latest[0],))
        if not kept:
            self.outcomes, self._keys = tuple(outcomes), keys
            self._trend_rows = [(each.label, x if request.column or x is not None else float(position), each.params)
                                for position, each in enumerate(outcomes) for x in (xs.get(each.label),)]
            self._trend_phases = tuple(dict(request.settings).get('phase_names', ()))
            self._batch_held = request.action == 'batch'
            self._batch_scope = request.scope if self._batch_held else None
            self._noted_scope = None
            self._receipt = self._run_receipt(request, reached, outcomes, latest) if self._batch_held else None
            # the CSV's x (typed values or a trend column), and the trend's x label, as this run plotted them
            plotted = request.typed is not None or bool(request.column)
            self._csv_xs = {each.label: xs.get(each.label) for each in outcomes} if plotted else None
            self._x_label = (request.typed[0] or TYPED_VALUES) if request.typed is not None else request.column
            self._trend_x_label = None if request.typed is None else (request.typed[0] or TYPED_VALUES)
            self.dialog.trend.set_x_label(self._trend_x_label)
            # Binding the template's content identity is a result of this fit, not a settings edit: the CSV names the
            # bound form (Codex R7 F2)
            self._last_settings = plain_settings(dict(self._request_settings(request.action)))
            self.dialog.trend.clear()
            # every row in one redraw (item 14): one ``set_row`` per outcome redrew every row each time
            self.dialog.trend.set_rows(self._trend_rows, phase_names=self._trend_phases)
            self._refresh_export()
        if not outcomes:
            return False
        outcome = outcomes[-1]
        displayed = outcome if latest is None else latest[0]
        self._shown_outcome = self.shown_snapshot = self._shown_request = self._shown_status = None
        if self._kind.drawable(displayed) and self.snapshot is not None:
            self._show_trace()
            self._shown_outcome, self.shown_snapshot = displayed, self.snapshot
            self._shown_request = request if request.action == 'fit' else None
            self._draw_outcome(displayed)
            self._kind.show_details(self, displayed.result)
            if request.action == 'fit':  # a single fit: shown as admitted (its export and "Next fit" note)
                self._kind.shown(self, request)
        else:
            self._kind.clear_failed_comparison(self)
        status = None
        if request.action == 'batch':  # where the run stands at its end (item 14), a stopped one's frames kept
            fitted = sum(1 for each in self.outcomes if each.ok)
            status = (_STOPPED if stopped else _DONE).format(fitted=fitted, total=len(request.inputs))
            if self.batch_words is not None and (skipped := _not_fitted(self.outcomes)):
                status = f'{status}\n{skipped}'  # a results page names the results it did not fit
        elif self._kind.says_outcome(outcome):
            status = self._kind.outcome_status(outcome, request)
        if status is not None:
            note = self._kind.input_note(self)
            self.dialog.status.setText(f'{status}\n{note}' if note else status)
        if kept:
            self.note_batch_kept()
        self.note_other_result()  # a run that finished after Int moved on keeps its rows, and says so
        if self._shown_outcome is not None:
            self._shown_status = self.dialog.status.text()
        source = getattr(self.dialog, 'source_row', None)
        if source is not None and 'FIT_SOURCE_' in (outcome.message or ''):
            source.report_problem(outcome.message)
        return outcome.ok

    @property
    def shown_outcome(self):
        """The fit drawn now (an ``AnalysisOutcome``), or None."""
        return self._shown_outcome

    @property
    def holds_batch(self):
        """Whether the adopted rows are a batch's, which a single fit leaves as they are (R7 F5)."""
        return self._batch_held

    def _run_receipt(self, request, reached, outcomes, latest):
        """Bind the adopted run to its reached inputs. Prefer the shown fit's identity, or the last outcome's
        identity when no fit can be shown. Fall back to the first reached input, or the last bound input if the
        first was explicitly skipped and cannot be a notebook's current input."""
        refused = {index: binding.reason for index, binding in reached if isinstance(binding, _Refused)}
        reached = tuple((index, None if index in refused else binding) for index, binding in reached)
        shown = latest[0].label if latest is not None else outcomes[-1].label if outcomes else None
        fallback = reached[0][0] if reached else 0
        if fallback in refused:
            fallback = next((index for index, binding in reversed(reached) if binding is not None), fallback)
        primary = next((index for index, binding in reversed(reached) if binding is not None
                        and binding.key.result_identity == shown), fallback)
        inputs = [None] * len(request.inputs)
        for index, binding in reached:
            target = request.inputs[index]
            if binding is not None:
                # Release source-backed loaders and their closures. Sidecar fallback is checked against its binding.
                inputs[index] = binding.reference if binding.reference is not None else target
            elif index in refused:  # its notebook records it skipped, with its reason
                inputs[index] = SkippedReference(str(getattr(target, 'label', index)), refused[index])
            else:
                reference = getattr(target, 'reference', None)
                inputs[index] = reference if isinstance(reference, SourceReference) else str(getattr(target, 'label', index))
        if request.export_refusal.startswith('BACKGROUND_TEMPLATE_NOTEBOOK_UNAVAILABLE:'):
            # The controls still match this run. Its fit may just have bound a reproducible template's identity.
            try:
                portable = self._kind.batch_export(self, request.settings)
            except ValueError as error:
                request = replace(request, export_refusal=str(error))
            else:
                request = replace(request, export_settings=portable, export_refusal='')
        return _RunReceipt(replace(request, stream=None, inputs=tuple(inputs)), tuple(reached), primary)

    @property
    def held_receipt(self):
        """The held Fit all run, while its rows are held (R2-F3), or None."""
        return self._receipt if self._batch_held else None

    def held_export(self):
        """The held run as the export buttons see it (``HeldExport``), or None."""
        receipt = self.held_receipt
        if receipt is None:
            return None
        binding = dict(receipt.bound).get(receipt.primary)
        target = receipt.request.inputs[receipt.primary]
        return HeldExport(binding.key.result_identity if binding else str(getattr(target, 'label', target or '')),
                          '' if binding is None else binding.key.path, receipt.request.export_refusal)

    def _held_export_request(self, destination):
        """The held run's notebook request: its current input and every input it reached, each checked against the key
        its fit read, with the run's settings, trend mode, typed values and data root (R1-F1, R2-F1, R2-F2)."""
        receipt = self.held_receipt
        request = receipt.request
        if request.export_refusal or request.export_settings is None:
            raise ValueError(request.export_refusal or 'FIT_EXPORT_UNAVAILABLE: this Fit all cannot be exported')
        keys = dict(receipt.bound)
        reached = tuple(index for index, _key in receipt.bound)
        order = (receipt.primary, *reached)
        typed = None if request.typed is None else dict(request.typed[1])
        xs = () if typed is None else tuple(typed.get(getattr(request.inputs[index], 'label', None))
                                            for index in reached)
        return _Request('export', request.kind, request.scope, request.export_settings,
                        tuple(request.inputs[index] for index in order), request.column, Path(destination),
                        request.data_root, adapter=request.adapter, typed=request.typed,
                        bound=tuple(keys.get(index) for index in order), xs=xs,
                        x_label='' if typed is None else (request.typed[0] or TYPED_VALUES), held=True)

    def _refresh_export(self):
        actions = None if self.dialog is None else getattr(self.dialog, 'export_actions', None)
        if actions is not None:
            actions.refresh()

    def forget_input(self):
        """The input is changing (a crop, the shown result or Project): a held Fit all keeps its rows and receipt and
        only the shown frame and fit go (R2-F3); with none held, everything goes (``invalidate``)."""
        if self._batch_held:
            self.forget_shown()
        else:
            self.invalidate()

    def follow_input(self, keep_shown=False):
        """``forget_input``, then read the current input. ``keep_shown`` (a bounds edit, RSM-RANGES-FROM-VIEW-1229, his
        pick "Keep for every box edit"): a fit shown stays with its input (``shown_snapshot``), its rows, the trend and
        the status; only a read or fit still computing is dropped, and the next input is read into ``snapshot``."""
        if keep_shown and self._shown_outcome is not None and not self._batching:
            self.owner.release()
            self._end_stream()
            try:
                target = self.current()
                if target is None:
                    raise ValueError('FIT_INPUT_REQUIRED: select a result')
                if self._shown_status is not None:  # an admitted box: the fit's own status again, not a refusal's
                    self.dialog.status.setText(self._shown_status)
                self._request('reload', (target,), quiet=True)
            except Exception as error:
                self.dialog.status.setText(str(error))
            return
        if self._batch_held:
            self.read_frame()
        else:
            self.reload()

    def shows_other_result(self):
        """Whether held rows are of a result the window no longer shows while their run's tie (``pin``) holds: Int's
        display moved on (a file source's own frame step changes its tie, and keeps its rows by design)."""
        if not self._batch_held:
            return False
        scope = self.scope()
        return self._batch_scope != scope and self._pin(self._batch_scope) == self._pin(scope)

    def batch_scope_changed(self):
        """Whether held rows belong to another host scope (Int can Browse a new source without a Source-card edit)."""
        return self._batch_held and self._batch_scope != self.scope()

    def note_other_result(self):
        """Say once, while Int shows another result than the held rows' (``batch_scope_changed``), that the trend
        keeps them until an action follows Int (Int's page calls it after each render)."""
        if self.dialog is None or self.computing or not self.shows_other_result():
            return
        scope = self.scope()
        if scope == self._noted_scope:
            return
        self._noted_scope = scope
        text = self.dialog.status.text().rstrip(". ")
        if BATCH_OTHER.rstrip(".") in text:  # Browsing on again: said already
            return
        self.dialog.status.setText(f"{text}. {BATCH_OTHER}" if text else BATCH_OTHER)

    def note_batch_kept(self):
        """Say in the status that the trend keeps the batch's rows (a single fit's, on either route)."""
        if self.dialog is not None:
            text = self.dialog.status.text().rstrip(". ")
            self.dialog.status.setText(f"{text}. {BATCH_KEPT}" if text else BATCH_KEPT)

    def _draw_outcome(self, outcome):
        self._kind.draw(self, outcome)

    def _adopt_template(self, outcomes):
        self._kind.adopt(self, outcomes)

    def _show_trace(self):
        self._kind.show_trace(self)

    def invalidate(self):
        running = self._batching
        self.owner.release()
        self._batching = False
        self._end_stream()
        self.snapshot = self._shown_outcome = self.shown_snapshot = self._shown_request = None
        self._shown_status = None
        self.outcomes, self._keys, self._trend_rows, self._trend_phases = (), {}, [], ()
        self._batch_held = False
        self._batch_scope = self._noted_scope = None
        self._receipt, self._csv_xs, self._x_label, self._trend_x_label = None, None, '', None
        if self.dialog is not None:
            if running:  # a dropped run's Stop, Pause and locks go with it
                self.dialog.set_batch_running(False)
            self.dialog.clear_input()
            if self.dialog.source_row is not None:
                self.dialog.source_row.set_busy('')
            self.dialog.trend.clear()
            self.dialog.trend.set_x_label(None)
            self._refresh_export()

    def forget_shown(self):
        """A step to another frame of the same result (NEXT-128-WINDOW-POLISH item 14): the shown frame and its fit go
        and a request still computing is dropped; the batch's rows and trend stay, since they cover every frame."""
        running = self._batching
        self.owner.release()
        self._batching = False
        self._end_stream()
        self.snapshot = self._shown_outcome = self.shown_snapshot = self._shown_request = None
        self._shown_status = None
        if self.dialog is not None:
            if running:  # a dropped run's Stop, Pause and locks go with it
                self.dialog.set_batch_running(False)
            self.dialog.clear_input()
            if self.dialog.source_row is not None:
                self.dialog.source_row.set_busy('')

    def read_frame(self):
        """Read the current input (the stepped frame) with what is shown forgotten first (``forget_shown``), the
        batch's rows and trend kept: Reload's read without Reload's invalidation."""
        self.forget_shown()
        try:
            target = self.current()
            if target is None:
                raise ValueError('FIT_INPUT_REQUIRED: select a result')
            self._request('reload', (target,))
        except Exception as error:
            self.dialog.status.setText(str(error))

    def retire(self):
        """The window closed (Int's page): drop its fit and the window, keeping the worker for ``shutdown``."""
        self.invalidate()
        self.dialog = None

    def _export(self, path):
        """Export (the worker): a held Fit all run's notebook (R2-F1), else the current request's."""
        try:
            if self.held_receipt is not None:
                request = self._held_export_request(path)
                if self._batching:  # Fit all owns the worker until it ends
                    self.dialog.status.setText(_RUN_WAITS)
                    return
                self.owner.forget()
                self.dialog.status.setText('Exporting…')
                self._end_stream()
                self.owner.ask(request)
                return
            current, settings, targets, shown_fit = self._export_inputs()
            self._request('export', (current, *targets), Path(path), settings=settings, shown_fit=shown_fit)
        except Exception as error:
            self.dialog.status.setText(str(error))

    def _export_inputs(self):
        """What an export records with no Fit all held (review 1 D): the single fit shown's input, settings and Fit all
        targets as its kind keeps them (a region fit's admitted box and seeds), else the current ones. An XYE source
        contains one curve and has no Fit all targets."""
        shown = self._shown_export()
        current, settings, targets = ((self.current(), self._request_settings('export'), None)
                                      if shown is None else shown)
        if targets is None:
            source = None if getattr(self.dialog, 'source_row', None) is None else self.dialog.fit_source()
            targets = (() if self.batch is None or getattr(source, 'kind', None) == 'xye' else tuple(self.batch()))
        return current, settings, targets, None if shown is None else self._shown_request

    def _shown_export(self):
        """The single fit shown's (input, settings, Fit all targets) as its kind exports them, or None."""
        return None if self._shown_request is None else self._kind.shown_export(self, self._shown_request)

    def export_to(self, path):
        """Direct publication interface, also used by scripts/tests; GUI uses the worker path. A held Fit all run's
        notebook (R2-F1), else the current request's."""
        if self.held_receipt is not None:
            return _write_export(self._held_export_request(path), threading.Event())
        current, settings, inputs, _shown_fit = self._export_inputs()
        typed = self._typed_admission()
        xs = () if typed is None else tuple(dict(typed[1]).get(getattr(item, 'label', None)) for item in inputs)
        return _write_export(_Request('export', self.kind, None, settings, (current, *inputs),
                                      self.trend_column, Path(path),
                                      self.source_root() if callable(self.source_root) else self.source_root,
                                      adapter=self._kind, xs=xs, x_label='' if not xs else typed[0]),
                             threading.Event())

    def export_csv(self, path):
        from xrd_tools.analysis.fit_table import outcomes_table, table_csv
        receipt = self.held_receipt
        if receipt is None:
            unit = '' if self.snapshot is None else self.snapshot.axes[0].unit
            contexts = self._keys
        else:
            unit = ''
            contexts = {item.key.result_identity: item for _index, item in receipt.bound if item is not None}
        table = outcomes_table(self.outcomes, axis_unit=unit, contexts=contexts,
                              model=self.kind, settings=dict(self._last_settings), xs=self._csv_xs,
                              x_label=self._x_label)
        Path(path).write_text(table_csv(table), encoding='utf-8')

    def _choose_csv(self):
        if self._batching and self.dialog is not None:
            # a running Fit all: the frames fitted so far, as the trend shows them, as Int's windows save them (item
            # 14: "Also the other two old behaviors"); its own table follows when the run ends
            self.dialog.trend.save_csv()
            return
        from xdart.gui.widgets.file_dialogs import browse
        path = '' if self.snapshot is None else self.snapshot.key.path
        picks = browse(self.dialog, 'Save fit results', save=True, current=path,
                       default_name='fit.csv', file_filter='CSV (*.csv)')
        if picks:
            try:
                self.export_csv(picks[0])
                self.dialog.status.setText(f'Saved {picks[0]}')
            except Exception as error:
                self.dialog.status.setText(str(error))

    def shutdown(self):
        """Close the fit worker and the Fitter's Add CIF… worker: CLEAN, or PENDING while either runs."""
        self.invalidate()
        receipts = [self.owner.shutdown()]
        source = getattr(self.dialog, 'phase_source', None) if self._owns_phase_source else None
        if source is not None:
            receipts.append(source.shutdown())
        return next((receipt for receipt in receipts if receipt.status is not PageCleanup.CLEAN), receipts[0])
