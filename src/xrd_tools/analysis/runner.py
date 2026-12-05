"""Analysis-agnostic runner protocol (headless, Qt-free).

The contract xdart's live + batch runners drive so they can apply ANY analysis
(peak fitting today; phase fitting / sin2psi / texture later) WITHOUT knowing
which one.  An :class:`Analyzer` wraps an analysis Plan
(:mod:`xrd_tools.analysis.plans`) and projects its :class:`AnalysisResult` into
a uniform :class:`AnalysisOutcome`:

* an :class:`Overlay` — ``fit`` / ``background`` / ``residual`` traces (+ markers
  such as peak centers) to layer onto the pattern plot for live display, and
* a flat ``params`` dict (``center_0``, ``fwhm_0``, …) — the per-frame parameter
  series the batch runner accumulates and plots vs frame index.

``unit`` declares granularity: ``"frame"`` (one pattern -> one outcome, e.g.
peak/phase fitting) or ``"scan"`` (a SET of patterns -> one outcome, e.g.
sin2psi/texture across tilts/orientations).  The runner branches ONCE on
``unit`` and is otherwise analysis-agnostic — that single branch is what keeps
the live/batch machinery reusable across every analysis.

Importing this module is cheap and GUI-free; ``lmfit`` (the ``[fitting]`` extra)
is only pulled when an analyzer actually runs a fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from xrd_tools.analysis.plans import (
    AnalysisResult,
    PeakFitPlan,
    PhaseFitPlan,
    Sin2PsiPlan,
    StrainPlan,
    run_peak_fit,
    run_phase_fit,
    run_sin2psi,
    run_strain,
)
from xrd_tools.core.containers import IntegrationResult2D


@dataclass
class AnalysisInput:
    """One unit of work for an analyzer: a 1-D pattern (+ optional context)."""

    label: str
    x: np.ndarray
    y: np.ndarray
    sigma: "np.ndarray | None" = None
    x_unit: str = ""
    #: optional richer context (e.g. an IntegrationResult1D) for analyzers that
    #: need more than the bare (x, y) arrays.
    result_1d: Any = None
    metadata: "dict[str, Any]" = field(default_factory=dict)


@dataclass
class Overlay:
    """Layered display traces an analyzer produces over the pattern plot."""

    x: np.ndarray
    #: keyed by trace kind: ``"fit"`` / ``"background"`` / ``"residual"`` / …
    traces: "dict[str, np.ndarray]" = field(default_factory=dict)
    #: x-positions of point markers (e.g. fitted peak centers).
    markers: "list[float]" = field(default_factory=list)


@dataclass
class AnalysisOutcome:
    """Uniform analyzer result: display overlay + flat params + raw result."""

    label: str
    ok: bool
    #: flat scalar params for the per-frame series (``center_0``, ``fwhm_0``, …).
    params: "dict[str, float]" = field(default_factory=dict)
    overlay: "Overlay | None" = None
    #: the raw :class:`AnalysisResult` for callers that need full detail.
    result: "AnalysisResult | None" = None
    message: str = ""
    #: Compact scientific table rows survive releasing the numerical result.
    parameter_values: "dict[str, float | None]" = field(default_factory=dict)
    parameter_errors: "dict[str, float | None]" = field(default_factory=dict)
    parameter_units: "dict[str, str]" = field(default_factory=dict)


@runtime_checkable
class Analyzer(Protocol):
    """The analysis-agnostic contract the live/batch runners drive."""

    kind: str
    unit: str  # 'frame' | 'scan'

    def analyze(self, inp: AnalysisInput) -> AnalysisOutcome:
        """Analyze ONE input (frame-unit analyzers)."""
        ...

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        """Analyze a SET of inputs as one unit (scan-unit analyzers)."""
        ...


# --------------------------------------------------------------------------
# Batch driver (analysis-agnostic) — the headless core the GUI batch worker
# wraps in a thread, and the same call notebooks/pipelines use directly.
# --------------------------------------------------------------------------


def run_batch(analyzer, inputs, on_progress=None, should_cancel=None, on_frame=None, *, compact=False):
    """Apply ``analyzer`` across a sequence of :class:`AnalysisInput`.

    Branches ONCE on ``analyzer.unit`` (the single analysis-specific decision):

    * ``"frame"`` — one outcome per input (e.g. peak/phase fitting), the
      per-frame series a vs-index plot is built from.
    * ``"scan"`` — the whole set is one unit (e.g. sin2psi/texture across
      tilts); returns a single-element list.

    Never raises for an analysis failure — a bad input yields an inert
    ``ok=False`` outcome so the batch always completes.  ``on_progress(done,
    total)`` is called after each input (and once at the end for scan-unit).
    ``on_frame(outcome)`` streams each outcome as it is computed (so a live
    vs-frame plot can grow during the run).  ``should_cancel()`` is polled
    before each frame (frame-unit only); if it returns true the loop stops and
    the outcomes gathered so far are returned.

    ``compact=True`` (FIT-TOOLS-2026-10, Codex's design review F5) is for many or
    heavy inputs, frame-unit analyzers only. ``inputs`` is then a sized
    collection of descriptors, each an input or a zero-argument callable that
    loads one (a result read, a cut extracted), loaded only when its turn comes,
    so one input is in memory at a time. ``should_cancel`` is polled before
    each load: a cancel stops before the next load and between fits (a fit
    under way is drained, not interrupted). ``on_frame`` sees each outcome
    whole (the host draws the one it shows); every outcome but the last keeps
    only its label, status, params and message, so what the batch retains does
    not grow with the number of inputs: one heavy outcome, the last."""
    if compact:
        return _run_compact(analyzer, inputs, on_progress, should_cancel, on_frame)
    inputs = list(inputs)
    total = len(inputs)
    if getattr(analyzer, "unit", "frame") == "scan":
        try:
            out = analyzer.analyze_scan(inputs)
        except Exception as exc:  # noqa: BLE001 — inert on failure
            out = AnalysisOutcome(label="scan", ok=False, message=str(exc))
        if on_frame is not None:
            on_frame(out)
        if on_progress is not None:
            on_progress(total, total)
        return [out]
    outcomes = []
    for i, inp in enumerate(inputs):
        if should_cancel is not None and should_cancel():
            break
        try:
            out = analyzer.analyze(inp)
        except Exception as exc:  # noqa: BLE001 — one bad frame can't abort the batch
            out = AnalysisOutcome(label=inp.label, ok=False, message=str(exc))
        outcomes.append(out)
        if on_frame is not None:
            on_frame(out)
        if on_progress is not None:
            on_progress(i + 1, total)
    return outcomes


def _run_compact(analyzer, descriptors, on_progress, should_cancel, on_frame):
    """``run_batch(compact=True)``: load, fit, keep a row, let go (the docstring above)."""
    if getattr(analyzer, "unit", "frame") != "frame":
        raise ValueError("a compact batch runs frame-unit analyzers")
    total = len(descriptors)
    outcomes: "list[AnalysisOutcome]" = []
    for index, descriptor in enumerate(descriptors):
        if should_cancel is not None and should_cancel():
            break
        inp = None
        try:
            inp = descriptor() if callable(descriptor) else descriptor
            out = analyzer.analyze(inp)
        except Exception as exc:  # noqa: BLE001 — one bad input (or load) can't abort the batch
            out = AnalysisOutcome(label=_input_label(inp, descriptor, index), ok=False, message=str(exc))
        del inp  # the input goes before the next one is loaded
        if outcomes:  # the one before keeps only its row
            last = outcomes[-1]
            outcomes[-1] = AnalysisOutcome(last.label, last.ok, last.params, message=last.message,
                parameter_values=last.parameter_values, parameter_errors=last.parameter_errors,
                parameter_units=last.parameter_units)
        outcomes.append(out)
        if on_frame is not None:
            on_frame(out)
        del out
        if on_progress is not None:
            on_progress(index + 1, total)
    return outcomes


def _input_label(inp: Any, descriptor: Any, index: int) -> str:
    """The label of an input that failed: its own, its snapshot key's identity, else its place."""
    for candidate in (inp, descriptor):
        key = getattr(candidate, "key", None)
        label = getattr(key, "result_identity", None) or getattr(candidate, "label", None)
        if isinstance(label, str):
            return label
    return str(index)


def batch_params_table(outcomes):
    """Flatten a list of :class:`AnalysisOutcome` to ``(labels, columns)``.

    ``labels`` is one label per outcome (the frame index for frame-unit work);
    ``columns`` is an order-preserving ``{param_name: [value per outcome]}`` —
    the vs-index series for plotting or CSV export.  A param absent from a given
    outcome (e.g. a frame where that peak wasn't fit) is ``nan``, so every column
    is the same length and the series stay aligned with ``labels``."""
    labels = [o.label for o in outcomes]
    keys: "list[str]" = []
    seen: "set[str]" = set()
    for o in outcomes:
        for k in o.params:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    columns = {k: [float(o.params.get(k, np.nan)) for o in outcomes] for k in keys}
    return labels, columns


# --------------------------------------------------------------------------
# Peak fitting (frame-unit) — the first concrete analyzer.
# --------------------------------------------------------------------------


@dataclass
class PeakFitAnalyzer:
    """Frame-unit analyzer wrapping :class:`PeakFitPlan` + :func:`run_peak_fit`.

    Projects the resulting ``PeakFitResult1D`` payload to an :class:`Overlay`
    (fit / background / residual traces + peak-center markers) and flat
    ``params`` (``center_i`` / ``center_err_i`` / ``fwhm_i`` / ``amplitude_i``).
    PhaseFit / Sin2Psi analyzers follow the same wrap-a-Plan-and-project shape.
    """

    plan: PeakFitPlan = field(default_factory=PeakFitPlan)
    kind: str = "peak_fit"
    unit: str = "frame"

    def analyze(self, inp: AnalysisInput) -> AnalysisOutcome:
        x = np.asarray(inp.x, dtype=float)
        y = np.asarray(inp.y, dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        try:
            result = run_peak_fit(self.plan, x, y)
        except Exception as exc:  # backend/fit failure -> inert outcome
            return AnalysisOutcome(inp.label, ok=False, message=str(exc))
        payload = result.payload
        return AnalysisOutcome(
            label=inp.label,
            ok=bool(getattr(payload, "success", True)),
            params=_peak_params(payload),
            overlay=_peak_overlay(x, y, payload),
            result=result,
        )

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        raise NotImplementedError(
            "PeakFitAnalyzer is frame-unit; the runner calls analyze() per frame."
        )


def _peak_params(payload: Any) -> "dict[str, float]":
    out: "dict[str, float]" = {}
    fit_result = getattr(payload, "fit_result", None)
    for name in ("redchi", "chisqr", "aic", "bic"):
        value = getattr(fit_result, name, None)
        if value is not None:
            try:
                out[name] = float(value)
            except (TypeError, ValueError):
                pass
    centers = list(payload.peak_centers or [])
    sigmas = list(payload.peak_sigmas or [])
    amps = list(payload.peak_amplitudes or [])
    cerrs = list(getattr(payload, "peak_centers_err", []) or [])
    params = getattr(payload, "params", None)
    for i, c in enumerate(centers):
        out[f"center_{i}"] = float(c)
        if i < len(cerrs) and cerrs[i] is not None:
            out[f"center_err_{i}"] = float(cerrs[i])
        fwhm = None
        if params is not None:
            p = params.get(f"p{i}_fwhm")
            if p is not None:
                fwhm = float(p.value)
        if fwhm is None and i < len(sigmas):
            fwhm = 2.3548 * float(sigmas[i])  # Gaussian-equivalent fallback
        if fwhm is not None:
            out[f"fwhm_{i}"] = fwhm
        if i < len(amps):
            out[f"amplitude_{i}"] = float(amps[i])
    return out


def _peak_overlay(x: np.ndarray, y: np.ndarray, payload: Any) -> Overlay:
    best = np.asarray(payload.best_fit, dtype=float)
    traces: "dict[str, np.ndarray]" = {"fit": best, "residual": y - best}
    try:
        comps = payload.fit_result.eval_components(x=x)
        bg = sum(v for k, v in comps.items() if str(k).startswith("bg"))
        if np.ndim(bg) == 1:
            traces["background"] = np.asarray(bg, dtype=float)
    except Exception:
        pass
    return Overlay(
        x=np.asarray(x, dtype=float),
        traces=traces,
        markers=[float(c) for c in (payload.peak_centers or [])],
    )


# --------------------------------------------------------------------------
# sin2psi strain (scan-unit) — the first scan-unit analyzer.
# --------------------------------------------------------------------------


@dataclass
class Sin2PsiAnalyzer:
    """Scan-unit analyzer wrapping :class:`Sin2PsiPlan` + :func:`run_sin2psi`.

    sin²ψ strain analysis aggregates χ-sectors WITHIN one GI polar map (it fits
    the same Bragg peak in each tilt sector, then regresses d vs sin²ψ), so it is
    ``unit="scan"`` — one *set* of inputs collapses to one outcome.  The
    ``(q, χ)`` polar map is an :class:`IntegrationResult2D`; carry it on an
    :class:`AnalysisInput` via ``result_1d`` (or ``metadata['result_2d']``).
    ``analyze_scan`` reads the first input that carries one, so it works whether
    the runner hands it the whole batch or a single carrier input.

    Projects :class:`Sin2PsiResult` to flat strain params (``d0`` / ``slope`` /
    ``r_squared`` / optional ``stress``) + a sin²ψ-vs-d regression overlay
    (``data`` points + the fitted ``fit`` line).  Follows the same
    wrap-a-Plan-and-project shape as :class:`PeakFitAnalyzer`.
    """

    plan: Sin2PsiPlan
    kind: str = "sin2psi"
    unit: str = "scan"

    def analyze(self, inp: AnalysisInput) -> AnalysisOutcome:
        raise NotImplementedError(
            "Sin2PsiAnalyzer is scan-unit; the runner calls analyze_scan()."
        )

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        inputs = list(inputs)
        label = inputs[0].label if inputs else "sin2psi"
        result2d = _extract_result2d(inputs)
        if result2d is None:
            return AnalysisOutcome(
                label, ok=False,
                message="sin2psi needs an IntegrationResult2D (q, χ) polar map on "
                        "an input's result_1d (or metadata['result_2d']).",
            )
        try:
            result = run_sin2psi(self.plan, result2d)
        except Exception as exc:  # backend/fit/regression failure -> inert
            return AnalysisOutcome(label, ok=False, message=str(exc))
        payload = result.payload
        n = np.asarray(getattr(payload, "d_values", []), dtype=float).size
        ok = (n >= 2 and np.isfinite(getattr(payload, "d0", np.nan))
              and np.isfinite(getattr(payload, "slope", np.nan)))
        return AnalysisOutcome(
            label=label,
            ok=bool(ok),
            params=_sin2psi_params(payload),
            overlay=_sin2psi_overlay(payload),
            result=result,
        )


def _extract_result2d(inputs: "Sequence[AnalysisInput]"):
    """The 2-D polar map from the first input that carries one, else None."""
    for inp in inputs:
        if isinstance(inp.result_1d, IntegrationResult2D):
            return inp.result_1d
        cand = (inp.metadata or {}).get("result_2d")
        if isinstance(cand, IntegrationResult2D):
            return cand
    return None


def _sin2psi_params(payload: Any) -> "dict[str, float]":
    out: "dict[str, float]" = {
        "d0": float(payload.d0),
        "d0_err": float(payload.d0_err),
        "slope": float(payload.slope),
        "slope_err": float(payload.slope_err),
        "r_squared": float(payload.r_squared),
        "n_sectors": float(len(payload.peak_fits or [])),
    }
    psi = np.asarray(payload.psi_deg, dtype=float)
    if psi.size:
        out["psi_min"] = float(np.min(psi))
        out["psi_max"] = float(np.max(psi))
    if getattr(payload, "stress", None) is not None:
        out["stress"] = float(payload.stress)
    if getattr(payload, "stress_err", None) is not None:
        out["stress_err"] = float(payload.stress_err)
    return out


def _sin2psi_overlay(payload: Any) -> Overlay:
    x = np.asarray(payload.sin2psi, dtype=float)
    d = np.asarray(payload.d_values, dtype=float)
    fit = np.asarray(payload.d0 + payload.slope * x, dtype=float)
    return Overlay(x=x, traces={"data": d, "fit": fit}, markers=[])


# --------------------------------------------------------------------------
# Strain (frame-unit) — STRAIN-ANALYSIS-128: one GI fiber map per frame, so a
# batch (compact too) gives the intercept / slope / stress trends.
# --------------------------------------------------------------------------


def strain_input_from_view(view: Any, *, receipt: Any, wavelength_m: "float | None",
                           derived: bool = False) -> AnalysisInput:
    """One saved frame's GI fiber map as a strain input: the record's own (q, χ) grid, with its σ where it has one (a
    GI q_chi integration writes none), the frame's own incidence and the frame-bound wavelength, carried with the
    receipt that names the artifact and frame.

    Refuses, with the reason: a derived re-bin (it resamples another map), a map that is not a GI fiber q_chi map (a
    standard cake's χ is the detector azimuth, not the sample tilt), a frame without its incidence, a missing
    wavelength, and a receipt that is not this frame's. Nothing is defaulted."""
    from xrd_tools.analysis.display_fit_operations import DisplayedTraceReceipt
    from xrd_tools.core.energy import wavelength_m_to_energy_eV
    from xrd_tools.core.frame_view import TwoDKind, view_to_result_2d

    if derived:
        raise ValueError("strain needs the run's own map: a derived re-bin resamples another map")
    if view.two_d_kind is not TwoDKind.QTOT_CHIGI:
        raise ValueError("strain needs a GI fiber q_chi map: a standard cake's χ is the detector azimuth, "
                         "not the sample tilt")
    incidence = view.incident_angle
    if incidence is None and view.geometry is not None:
        incidence = view.geometry.incident_angle
    if incidence is None or not np.isfinite(incidence):
        raise ValueError("strain needs the frame's incidence angle, and this record has none")
    if wavelength_m is None or not np.isfinite(wavelength_m) or wavelength_m <= 0:
        raise ValueError("strain needs the frame's wavelength, and none is recorded")
    if not isinstance(receipt, DisplayedTraceReceipt) or receipt.frame_label != str(view.label):
        raise ValueError("strain needs this frame's receipt (the artifact and frame the map came from)")
    result2d = view_to_result_2d(view)
    if result2d is None:
        raise ValueError("strain needs the frame's 2-D map, and this record has none")
    return AnalysisInput(str(view.label), np.empty(0), np.empty(0), metadata={
        "result_2d": result2d, "incident_angle_deg": float(incidence),
        "energy_eV": wavelength_m_to_energy_eV(wavelength_m), "wavelength_m": float(wavelength_m),
        "receipt": receipt,
        # GI-CORRECTIONS-1222: a map whose q was refracted when it was reduced, or whose GI state cannot be read, is
        # never refracted again
        "refracted": (getattr(view, "extra", None) or {}).get("gi_coordinates_2d") in {"refracted", "unreadable"}})


@dataclass
class StrainAnalyzer:
    """Frame-unit analyzer wrapping :class:`StrainPlan` + :func:`run_strain`.

    Each input is one frame's GI fiber map from :func:`strain_input_from_view`; the refraction check runs at that
    frame's own incidence and energy. Projects the fit over both branches to flat params (``intercept`` /
    ``slope`` / ``r_squared`` / ``n_used``, ``stress`` / ``stress_err`` with elastic constants and an independent
    d0, ``d0`` / ``d0_err`` when given, ``apparent`` 1.0 when refraction is unknown or significant, otherwise 0.0)
    and a sin²ψ-vs-d overlay (``data`` + ``fit``). Weighted chi²_red accompanies the conditional formal errors.
    """

    plan: StrainPlan
    kind: str = "strain"
    unit: str = "frame"

    def analyze(self, inp: AnalysisInput) -> AnalysisOutcome:
        metadata = inp.metadata or {}
        result2d = metadata.get("result_2d")
        if not isinstance(result2d, IntegrationResult2D):
            return AnalysisOutcome(inp.label, ok=False,
                                   message="strain needs a frame's GI q_chi map (see strain_input_from_view)")
        try:
            result = run_strain(self.plan, result2d, incident_angle_deg=metadata.get("incident_angle_deg"),
                                energy_eV=metadata.get("energy_eV"), refracted=bool(metadata.get("refracted")))
        except Exception as exc:  # sector/fit/regression refusal -> inert
            return AnalysisOutcome(inp.label, ok=False, message=str(exc))
        receipt = metadata.get("receipt")
        if receipt is not None:
            result.provenance["capture"] = {
                "artifact": str(receipt.artifact), "frame_label": receipt.frame_label,
                "run_fingerprint": receipt.run_fingerprint, "map_kind": "qtot_chigi",
                "wavelength_m": metadata.get("wavelength_m")}
        payload = result.payload
        notices = ["" if result.provenance["sigma_recorded"] else _NO_SIGMA, payload.fit.notice,
                   "" if payload.fit.d0 is None else payload.fit.d0.label,
                   getattr(payload.refraction, "notice", "")]
        return AnalysisOutcome(
            label=inp.label,
            ok=True,
            params=_strain_params(payload),
            overlay=_strain_overlay(payload),
            result=result,
            message="; ".join(notice for notice in notices if notice),
        )

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        raise NotImplementedError(
            "StrainAnalyzer is frame-unit; the runner calls analyze() per frame."
        )


_NO_SIGMA = "no σ recorded: each point's error is its sector fit's standard error"


def _strain_params(payload: Any) -> "dict[str, float]":
    fit = payload.fit
    out: "dict[str, float]" = {
        "intercept": float(fit.intercept),
        "intercept_err": float(fit.intercept_err),
        "slope": float(fit.slope),
        "slope_err": float(fit.slope_err),
        "r_squared": float(fit.r_squared),
        "n_used": float(fit.n_used),
    }
    if fit.stress is not None:
        out["stress"] = float(fit.stress)
    if fit.stress_err is not None:
        out["stress_err"] = float(fit.stress_err)
    if fit.d0 is not None:
        out["d0"] = float(fit.d0.value)
        if fit.d0.stderr is not None:
            out["d0_err"] = float(fit.d0.stderr)
    if fit.reduced_chi_squared is not None:
        out["reduced_chi_squared"] = float(fit.reduced_chi_squared)
    out["apparent"] = 1.0 if payload.refraction is None or payload.refraction.apparent else 0.0
    return out


def _strain_overlay(payload: Any) -> Overlay:
    points = payload.fit.admitted
    x = np.array([point.sin2psi for point in points], dtype=float)
    d = np.array([point.d for point in points], dtype=float)
    fit = np.asarray(payload.fit.intercept + payload.fit.slope * x, dtype=float)
    return Overlay(x=x, traces={"data": d, "fit": fit}, markers=[])


# --------------------------------------------------------------------------
# Phase fitting (frame-unit) — structure-informed multi-phase fit.
# --------------------------------------------------------------------------


@dataclass
class PhaseFitAnalyzer:
    """Frame-unit analyzer wrapping :class:`PhaseFitPlan` + :func:`run_phase_fit`.

    Unlike :class:`PeakFitAnalyzer`, phase fitting needs the crystallographic
    ``phases`` (``PhaseModel`` objects from CIFs) — the Plan's ``FitConfig``
    carries only phase NAMES — so they are injected at construction.  Projects
    the per-frame ``MultiPhaseResult`` to flat params (``frac_<phase>``,
    ``<phase>_a`` / ``_b`` / ``_c``, ``q_shift``, ``redchi``) — the vs-frame
    series a batch run plots — plus a fit / residual overlay
    (``fitter.eval_model``).
    """

    plan: PhaseFitPlan
    phases: "list[Any]" = field(default_factory=list)
    kind: str = "phase_fit"
    unit: str = "frame"

    def analyze(self, inp: AnalysisInput) -> AnalysisOutcome:
        if not self.phases:
            return AnalysisOutcome(
                inp.label, ok=False,
                message="No phases — add one or more CIF files.")
        x = np.asarray(inp.x, dtype=float)
        y = np.asarray(inp.y, dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        try:
            result = run_phase_fit(self._effective_plan(), [(x, y)],
                                   self.phases, labels=[inp.label])
        except Exception as exc:  # backend/fit failure -> inert outcome
            return AnalysisOutcome(inp.label, ok=False, message=str(exc))
        store = result.payload
        if len(store) == 0:
            return AnalysisOutcome(inp.label, ok=False,
                                   message="phase fit produced no result")
        entry = store[0]
        return AnalysisOutcome(
            label=inp.label,
            ok=bool(entry.get("success", False)),
            params=_phase_params(entry),
            overlay=_phase_overlay(x, y, entry),
            result=result,
        )

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        raise NotImplementedError(
            "PhaseFitAnalyzer is frame-unit; the runner calls analyze() per frame."
        )

    def _effective_plan(self) -> PhaseFitPlan:
        """A plan whose FitConfig selects every injected phase by name (an empty
        phase_names selects NONE in fit_sequence — so fill it from self.phases)."""
        config = self.plan.config
        if getattr(config, "phase_names", None):
            return self.plan
        from xrd_tools.analysis.fitting import FitConfig
        names = [getattr(p, "name", f"phase_{i}")
                 for i, p in enumerate(self.phases)]
        filled = FitConfig(init_kw=dict(config.init_kw),
                           fit_kw=dict(config.fit_kw),
                           phase_names=names,
                           min_intensity=config.min_intensity,
                           name=config.name)
        return PhaseFitPlan(config=filled, sequential=self.plan.sequential)


def _phase_params(entry: "dict[str, Any]") -> "dict[str, float]":
    out: "dict[str, float]" = {}
    for name, frac in (entry.get("phase_fractions") or {}).items():
        out[f"frac_{name}"] = float(frac)
    for name, lat in (entry.get("lattice_params") or {}).items():
        for k, v in (lat or {}).items():
            out[f"{name}_{k}"] = float(v)
    out["q_shift"] = float(entry.get("q_shift", 0.0) or 0.0)
    redchi = entry.get("redchi")
    if redchi is not None and np.isfinite(redchi):
        out["redchi"] = float(redchi)
    return out


def _phase_overlay(x: np.ndarray, y: np.ndarray, entry: "dict[str, Any]") -> Overlay:
    x = np.asarray(x, dtype=float)
    result = entry.get("result")
    traces: "dict[str, np.ndarray]" = {}
    if result is not None:
        try:
            model = np.asarray(result.fitter.eval_model(result.params), dtype=float)
            if model.shape == x.shape:
                traces["fit"] = model
                traces["residual"] = np.asarray(y, dtype=float) - model
        except Exception:
            pass
    return Overlay(x=x, traces=traces, markers=[])


# --------------------------------------------------------------------------
# The displayed-fit operations as analyzers (FIT-TOOLS-2026-10, Codex's design
# review F3): the accepted single-input policy of Int's Peak Fit and Phase Fit
# (``display_fit_operations``: its selection policy, limits and refusals),
# adapted to this interface so a host's Batch (``run_batch``) fits each input
# with it. The analyzers above keep their own callers unchanged.
# --------------------------------------------------------------------------


def _displayed_input(inp: Any):
    """An input's label, trace and snapshot (None): a ``FitInputSnapshot`` (its key is the trace's receipt) or an
    :class:`AnalysisInput` (a notebook's pattern, its label its identity)."""
    from pathlib import Path

    from xrd_tools.analysis.display_fit_operations import DisplayedTraceInput, DisplayedTraceReceipt
    from xrd_tools.analysis.fit_snapshot import FitInputSnapshot
    if isinstance(inp, FitInputSnapshot):
        return inp.key.result_identity, inp.trace_input(), inp
    label = str(inp.label)
    receipt = DisplayedTraceReceipt("analysis-input-v1", 0, "", None, Path(label), label)
    trace = DisplayedTraceInput(np.asarray(inp.x, dtype=float), np.asarray(inp.y, dtype=float), label,
                                str(inp.x_unit or ""), label, 0, receipt, sigma=inp.sigma)
    return label, trace, None


def _bound_template(settings: "dict[str, Any]", identity: "str | None") -> "dict[str, Any]":
    """One batch reads one template content (NEXT-128-PEAK-FIT, Codex REVIEW-3 F2): once a fit of this analyzer has
    read a file-named template, its later inputs carry that content identity, so a file changed mid-batch is refused
    (BACKGROUND_TEMPLATE_CHANGED) rather than fitted with another content, or with another content's seeds."""
    if (identity is not None and settings.get("background_template_source") is not None
            and settings.get("background_template_identity") is None and settings.get("background_template") is None):
        settings["background_template_identity"] = identity
    return settings


def _first_template_identity(current: "str | None", plan: Any, result: Any) -> "str | None":
    """The content identity the analyzer's batch is bound to: the first one a completed fit read."""
    if current is None and plan.background_template_source is not None and plan.background_template is None:
        return getattr(result, "background_template_identity", "") or None
    return current


def _displayed_outcome(label: str, plan: Any, result: Any, params: "dict[str, float]") -> AnalysisOutcome:
    """A displayed fit's terminal as an outcome: a refusal is not ok, its code and reasons its message; a completed
    fit's overlay is its fit, background and residual on the x they were fitted on, and its markers."""
    from xrd_tools.analysis.display_fit_operations import displayed_fit_axis
    from xrd_tools.analysis.scan_operations import AnalysisDisposition
    if result.disposition is not AnalysisDisposition.COMPLETED:
        return AnalysisOutcome(label, False, result=result, message="; ".join((result.code, *result.diagnostics)))
    traces = {"fit": result.fit, "background": result.background, "residual": result.residual}
    for name in ("fit_background", "amorphous"):  # PHASE-ANALYSIS-128: a phase fit's own components, when present
        if getattr(result, name, None) is not None:
            traces[name] = getattr(result, name)
    overlay = Overlay(np.array(displayed_fit_axis(plan), copy=True), traces,
                      [float(value) for value in result.marker_positions])
    values = dict(zip(result.parameter_names, result.parameter_values))
    errors = dict(zip(result.parameter_names, result.parameter_stderr))
    units = {}
    for name in values:
        parameter = name.split("_", 1)[-1]
        if parameter in {"center", "sigma", "fwhm"}:
            units[name] = result.axis_unit
        elif parameter == "sb":  # NEXT-1212-RSM-FITTING: S/B is unitless, xi angstrom, HWHM inverse angstrom
            units[name] = ""
        elif parameter == "xi":
            units[name] = "Å"
        elif parameter == "hwhm_q":
            units[name] = "Å⁻¹"
        elif name.endswith(("_a", "_b", "_c")):
            units[name] = "Å"
        elif name.endswith(("_alpha", "_beta", "_gamma")):
            units[name] = "deg"
    return AnalysisOutcome(label, bool(result.fit_success), params, overlay, result, result.message,
                           values, errors, units)


#: a peak's trend families after its centre and the centre's error, in this order; the shape's own follow
_PEAK_TREND_ORDER = ("fwhm", "height", "amplitude", "sigma")
#: a peak parameter named apart in the trend: a Voigt's γ is no phase fit's lattice γ family
_PEAK_TREND_NAMES = {"gamma": "voigt_gamma"}


@dataclass
class DisplayedPeakFitAnalyzer:
    """``run_displayed_peak_fit`` as a frame-unit analyzer: each input (a ``FitInputSnapshot`` or an
    :class:`AnalysisInput`) fitted with ``settings``, ``DisplayedPeakFitPlan``'s fields but its trace. Its params are
    each peak's ``center_i``, ``center_err_i`` (only when the fit estimated it: an unknown error is no zero), then
    every other parameter of the peak as ``<name>_i`` (``fwhm``, ``height``, ``amplitude``, ``sigma``, then the
    shape's: ``fraction``, ``sigma_r``, ``expon``, a Voigt's γ as ``voigt_gamma``, then the derived ``sb``,
    ``hwhm_q`` and ``xi`` when available), and the background's own
    (``bg_…``, a template's ``bg_A`` and ``bgx_…``), the trend's families; its result the ``DisplayedPeakFitResult``.
    ``cancel_token`` cancels a fit between its steps; an lmfit solve under way is drained, not interrupted."""

    settings: "dict[str, Any]" = field(default_factory=dict)
    cancel_token: Any = None
    kind: str = "peak_fit"
    unit: str = "frame"
    #: the template content this analyzer's batch reads (``_bound_template``)
    _template_identity: "str | None" = field(default=None, init=False, repr=False)

    def analyze(self, inp: Any) -> AnalysisOutcome:
        from xrd_tools.analysis.display_fit_operations import DisplayedPeakFitPlan, run_displayed_peak_fit
        label, trace, snapshot = _displayed_input(inp)
        plan = DisplayedPeakFitPlan(trace, **_bound_template(dict(self.settings), self._template_identity))
        result = run_displayed_peak_fit(plan, cancel_token=self.cancel_token)
        self._template_identity = _first_template_identity(self._template_identity, plan, result)
        values = dict(zip(result.parameter_names, result.parameter_values))
        errors = dict(zip(result.parameter_names, result.parameter_stderr))
        params: "dict[str, float]" = {}
        for index in range(0 if result.marker_positions is None else int(result.marker_positions.size)):
            prefix = f"p{index}_"
            if f"{prefix}center" in values:
                params[f"center_{index}"] = float(values[f"{prefix}center"])
            if errors.get(f"{prefix}center") is not None:
                params[f"center_err_{index}"] = float(errors[f"{prefix}center"])
            # every other parameter of the peak, the derived FWHM and height among them (NEXT-128-WINDOW-POLISH item
            # 14: "the track options should also show the other peak pars like fraction for PV and height (even
            # though it is derived)"): the widths, height and area first, then the shape's own
            names = [name[len(prefix):] for name in result.parameter_names
                     if name.startswith(prefix) and name != f"{prefix}center"]
            for name in sorted(names, key=lambda name: (_PEAK_TREND_ORDER.index(name) if name in _PEAK_TREND_ORDER
                                                        else len(_PEAK_TREND_ORDER), names.index(name))):
                params[f"{_PEAK_TREND_NAMES.get(name, name)}_{index}"] = float(values[f"{prefix}{name}"])
        # the background's own parameters, peak-independent (his "as well as the peak independent bg pars"): a fitted
        # background's (bg_), a template's scale (bg_A) and the part added to it (bgx_)
        for name in result.parameter_names:
            if name.startswith(("bg_", "bgx_")):
                params[name] = float(values[name])
        outcome = _displayed_outcome(label, plan, result, params)
        reason = "" if snapshot is None else snapshot.reciprocal_reason
        if outcome.ok and reason:
            from xrd_tools.help_topics import next_step
            return replace(outcome, message=f"{outcome.message}\n{reason}\n{next_step(reason.split(':', 1)[0])}")
        return outcome

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        raise NotImplementedError("DisplayedPeakFitAnalyzer is frame-unit; the runner calls analyze() per input.")


@dataclass
class DisplayedPhaseFitAnalyzer:
    """``run_displayed_phase_fit`` as a frame-unit analyzer, with ``settings`` (``DisplayedPhaseFitPlan``'s fields but
    its trace and wavelength). A snapshot is fitted at its own recorded wavelength (None is refused by name, never
    replaced by a default); an :class:`AnalysisInput` at ``wavelength_angstrom``, the caller's. Its params are each
    phase's ``frac_<phase>`` and ``<phase>_<a|b|c|alpha|beta|gamma>``. ``sequential`` (PHASE-ANALYSIS-128, the
    notebook's ``fit_sequence(sequential=True)``) seeds each input from the last completed fit of this analyzer, so
    one analyzer serves one batch; a refused or cancelled input leaves the seed as it was."""

    settings: "dict[str, Any]" = field(default_factory=dict)
    wavelength_angstrom: "float | None" = None
    cancel_token: Any = None
    kind: str = "phase_fit"
    unit: str = "frame"
    sequential: bool = False
    _seed: "tuple" = field(default=(), init=False, repr=False)
    _topology: "tuple" = field(default=(), init=False, repr=False)
    #: the template content this analyzer's batch reads (``_bound_template``): a changed file never inherits seeds
    _template_identity: "str | None" = field(default=None, init=False, repr=False)

    def analyze(self, inp: Any) -> AnalysisOutcome:
        from xrd_tools.analysis.display_fit_operations import DisplayedPhaseFitPlan, run_displayed_phase_fit
        from xrd_tools.analysis.scan_operations import AnalysisDisposition
        label, trace, snapshot = _displayed_input(inp)
        wavelength = self.wavelength_angstrom if snapshot is None else snapshot.wavelength_angstrom
        settings = _bound_template(dict(self.settings), self._template_identity)
        if self.sequential and self._seed:
            settings.update(initial_values=self._seed, initial_topology=self._topology)
        plan = DisplayedPhaseFitPlan(trace, wavelength_angstrom=wavelength, **settings)
        result = run_displayed_phase_fit(plan, cancel_token=self.cancel_token)
        self._template_identity = _first_template_identity(self._template_identity, plan, result)
        if self.sequential and result.disposition is AnalysisDisposition.COMPLETED:
            self._seed = tuple(zip(result.parameter_names, result.parameter_values))
            self._topology = result.seed_topology
        params = {f"frac_{name}": float(value) for name, value in result.phase_fractions}
        for name, cell in result.lattice_parameters:
            params.update((f"{name}_{key}", float(value)) for key, value in cell)
        return _displayed_outcome(label, plan, result, params)

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        raise NotImplementedError("DisplayedPhaseFitAnalyzer is frame-unit; the runner calls analyze() per input.")
