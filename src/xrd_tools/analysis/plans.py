"""Typed headless analysis plans built on the public notebook APIs."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

from xrd_tools.core.containers import IntegrationResult1D, IntegrationResult2D, PONI
from xrd_tools.core.energy import energy_eV_to_wavelength_m
from xrd_tools.core.roi import RoiSpec, invalid_pixel_mask, roi_reduce
from xrd_tools.core.scan import FrameSource, MaskSpec
from xrd_tools.corrections.normalization import (
    BeamNormalizationRefused,
    frame_divisors,
    frame_records_transmission,
    source_column_names,
)
from xrd_tools.sources import ensure_frame_source
from xrd_tools.integrate.stitch_conditioning import (
    StitchConditioning,
    condition_stitch_frame,
    load_stitch_frame,
    conditioned_stitch_frame,
)
from xrd_tools.rsm.coordinate_frame import (
    RSMCoordinateFrame,
    rsm_coordinate_matrix,
)

if TYPE_CHECKING:
    from xrd_tools.analysis.fitting import FitConfig, PhaseFitter


def _default_fit_config():
    from xrd_tools.analysis.fitting import FitConfig

    return FitConfig()


def stitch_images(*args: Any, **kwargs: Any) -> Any:
    from xrd_tools.integrate.multi import stitch_images as _impl

    return _impl(*args, **kwargs)


def process_scan_from_nexus(*args: Any, **kwargs: Any) -> Any:
    from xrd_tools.rsm.pipeline import process_scan_from_nexus as _impl

    return _impl(*args, **kwargs)


def grid_scans_streaming(*args: Any, **kwargs: Any) -> Any:
    from xrd_tools.rsm.pipeline import grid_scans_streaming as _impl

    return _impl(*args, **kwargs)


def fit_peaks(*args: Any, **kwargs: Any) -> Any:
    from xrd_tools.analysis.fitting import fit_peaks as _impl

    return _impl(*args, **kwargs)


def fit_sequence(*args: Any, **kwargs: Any) -> Any:
    from xrd_tools.analysis.fitting import fit_sequence as _impl

    return _impl(*args, **kwargs)


def sin2psi_analysis(*args: Any, **kwargs: Any) -> Any:
    from xrd_tools.analysis.strain import sin2psi_analysis as _impl

    return _impl(*args, **kwargs)


@dataclass(slots=True)
class AnalysisResult:
    """Small JSON-friendly envelope around an analysis payload."""

    kind: str
    payload: Any
    provenance: dict[str, Any] = field(default_factory=dict)
    #: per-frame source records for a grouped/single Stitch/RSM result — the
    #: raw-popup enabler the whole-result writer persists (a Stitch record's
    #: contributing frames, ``write_rsm(frame_records=…)``).  Not provenance (it
    #: can carry binary thumbnails); excluded from to_dict/to_json.
    frame_records: list[dict[str, Any]] | None = field(
        default=None, repr=False, compare=False)
    #: detached non-primary data for an operation-specific persistence layer
    #: (for Stitch, exact per-bin coverage and normalization weight).
    auxiliary: Any = field(default=None, repr=False, compare=False)
    #: a GI Stitch's cuts beside the payload, each (IntegrationResult1D, StitchDiagnostics).
    gi_cuts: tuple = field(default=(), repr=False, compare=False)
    #: a Stitch 2D's I(q) beside the map, (IntegrationResult1D, StitchDiagnostics); None otherwise.
    profile: Any = field(default=None, repr=False, compare=False)
    #: a GI Stitch 2D's q_ip-q_oop map, (IntegrationResult2D, StitchDiagnostics); None otherwise.
    gi_map: Any = field(default=None, repr=False, compare=False)

    def to_dict(self, *, include_payload: bool = True) -> dict[str, Any]:
        data = {
            "kind": self.kind,
            "payload_type": type(self.payload).__name__,
            "provenance": _json_safe(self.provenance),
        }
        if include_payload:
            data["payload"] = _json_safe(self.payload)
        return data

    def to_json(self, *, include_payload: bool = True, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(include_payload=include_payload), **kwargs)


class StitchCancelled(RuntimeError):
    """Cooperative cancellation raised before a Stitch result is published."""


def _stitch_cancelled(cancel_token: threading.Event | None) -> None:
    if cancel_token is not None and cancel_token.is_set():
        raise StitchCancelled("stitch operation cancelled")


def _stitch_progress(
    callback: Callable[[int, int], None] | None,
    completed: int,
    total: int,
) -> None:
    if callback is None:
        return
    try:
        callback(completed, total)
    except Exception:
        logger.debug("stitch progress callback failed", exc_info=True)


@dataclass(frozen=True, slots=True)
class StitchPlan:
    """Plan for MultiGeometry stitching of a frame source."""

    base_poni: PONI | None = None
    #: a calibrated/preset Diffractometer (closes GAP A: per-frame rotations from
    #: its fitted scales, not a deg2rad hardwire). When set, it drives the stitch
    #: geometry; the rot1_key/rot2_key path below is the no-calibration fallback.
    diffractometer: Any = None
    #: merge engine: "multigeometry" (pyFAI MG), "pyfai_hist" (pyFAI q/chi maps →
    #: the streaming Σraw/Σnorm histogram), or "xu_hist" (xu q-provider; not built
    #: yet). Histogram backends require the geometry path (a Diffractometer).
    backend: str = "multigeometry"
    #: per-pixel CorrectionStack (solid-angle / polarization …). The histogram
    #: backends weight by it (None = unit weight); the streaming multigeometry
    #: backend passes its solid angle and polarization to pyFAI (None = solid
    #: angle only) and refuses air absorption, which pyFAI does not apply.
    corrections: Any = None
    #: grazing-incidence settings (a GISettings: the GICorrectionStack +
    #: incident_angle_deg / sample_orientation / tilt). pyfai_hist backend only.
    #: αi from gi.incident_angle_deg, else the Diffractometer's incident_angle
    #: mapping. Absolute GI correctness is pending real-data validation (grazing.py).
    gi: Any = None
    rot1_key: str = "rot1"
    rot2_key: str | None = None
    monitor_key: str | None = None
    mode: str = "1d"
    npt_1d: int = 2000
    npt_rad_2d: int = 1500
    npt_azim_2d: int = 720
    unit: str = "q_A^-1"
    method: str = "BBox"
    radial_range: tuple[float, float] | None = None
    azimuth_range: tuple[float, float] | None = None
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)
    max_eager_bytes: int | None = 2 * 1024 * 1024 * 1024
    #: Sequential pyFAI MultiGeometry path. It preserves MultiGeometry's
    #: per-frame integration/accumulation equations while retaining one image.
    streaming_multigeometry: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    conditioning: StitchConditioning | None = None
    #: Each frame label's resolved automatic ceiling (decision 39) where it is not the data type's:
    #: Auto also leaves out native values at or above it. Runtime only, never in the provenance.
    saturation: Mapping[int, int] | None = field(default=None, repr=False, compare=False)
    #: Each frame label's scan hot and dead pixels (HOT-PIXEL-MASK-1229; flat indices into the frame
    #: ``stitch_frame_signal`` reads), left out after conditioning as invalid pixels are. Runtime only: the plan records
    #: the rule (``BadPixelPolicy.record``).
    bad_pixels: Mapping[int, np.ndarray] | None = field(default=None, repr=False, compare=False)
    #: streaming multigeometry only: pyFAI error model ("poisson" gives sigma),
    #: and detector dark / flat images in the frames' orientation. pyFAI
    #: subtracts the dark and applies the flat in the normalization; with a dark,
    #: the Poisson variance is max(1, raw) + dark (the dark's counting noise).
    error_model: str | None = None
    dark: np.ndarray | None = field(default=None, repr=False, compare=False)
    flat: np.ndarray | None = field(default=None, repr=False, compare=False)
    #: Flat pixels below this fraction of the flat's median are masked as dead.
    flat_min_fraction: float = 0.1
    #: streaming multigeometry 1-D only: native GI (``integrate.stitch_gi.StitchGI``), its cuts
    #: binned beside I(q) from the same frames; the result's ``gi_cuts``.
    stitch_gi: Any = None
    #: streaming multigeometry 2-D only: I(q) over every χ in ``npt_1d`` bins beside the map, from the
    #: same frames in the same pass (a Stitch 2D record's pattern); the result's ``profile``.
    stitch_profile: bool = False
    #: with ``stitch_profile``: the map's own radial unit and range (None: its frames' extent), I(q)
    #: beside it keeping ``unit`` and ``radial_range``, as Int's 2-D and 1-D integrations; None
    #: (``map_unit``): the map shares them.
    map_unit: str | None = None
    map_radial_range: tuple[float, float] | None = None
    #: streaming multigeometry with a Diffractometer: I(q)'s χ window (°), as Int 1D's azimuthal range (a
    #: 1-D Stitch's, or I(q)'s beside a 2-D map); None: every χ. ``azimuth_range`` is the map's.
    azimuth_range_1d: tuple[float, float] | None = None
    #: decision 4's foil choices: the foil-status column with its four ``absorption_lengths``, and the exposure
    #: column with no monitor (Foil transmission × exposure) or none with a monitor before the foils (Monitor ×
    #: foil transmission). Each frame's divisor is ``frame_divisors`` (RSM's too). None: the monitor alone.
    foil_key: str | None = None
    exposure_key: str | None = None
    absorption_lengths: tuple[float, float, float, float] | None = None
    #: NORMALIZATION-TRANSM-1229, only with ``foil_key``: the column in which a scan records its transmission
    #: (``transm``). A frame whose scan records it is divided by it in place of its foil codes and never reads its
    #: foil column (``frame_records_transmission`` decides, frame by frame); the others keep their codes. None: every
    #: frame's codes, the rule before 1.2.29.
    transmission_key: str | None = None
    #: GI-CORRECTIONS-1222: a corrected native GI Stitch's optics energy (eV), the operation's frozen acquisition
    #: energy, kept apart from the projection wavelength (a fitted offset moves only the latter); None: each frame's
    #: wavelength's. Runtime only, never in the provenance.
    optics_energy_eV: float | None = field(default=None, repr=False, compare=False)

    def provenance(self) -> dict[str, Any]:
        """A JSON-safe record of this stitch for persistence (a Stitch record's
        plan provenance).

        The merge parameters + the applied corrections — NOT the binary ``mask``
        nor the full Diffractometer blob (that round-trips separately under
        ``/entry/diffractometer``; only its preset/convention tag is noted here).
        """
        def _ser(obj):
            to_dict = getattr(obj, "to_dict", None)
            return to_dict() if callable(to_dict) else None

        prov: dict[str, Any] = {
            "backend": self.backend,
            "mode": self.mode,
            "unit": self.unit,
            "npt_1d": self.npt_1d,
            "npt_rad_2d": self.npt_rad_2d,
            "npt_azim_2d": self.npt_azim_2d,
            "radial_range": list(self.radial_range) if self.radial_range else None,
            "azimuth_range": (list(self.azimuth_range)
                              if self.azimuth_range else None),
            # the map's own axis, only when it has one (older records share I(q)'s)
            **({} if self.map_unit is None else {
                "map_unit": self.map_unit,
                "map_radial_range": None if self.map_radial_range is None else list(self.map_radial_range)}),
            # I(q)'s χ window, only when it has one (every χ otherwise, as older records)
            **({} if self.azimuth_range_1d is None else {"azimuth_range_1d": list(self.azimuth_range_1d)}),
            "monitor_key": self.monitor_key,
            # decision 4's foil choices, only when the plan has one
            **({} if self.foil_key is None else {
                "foil_key": self.foil_key, "exposure_key": self.exposure_key,
                "absorption_lengths": list(self.absorption_lengths),
                # a recorded transmission's column, only when the plan names one
                **({} if self.transmission_key is None else {"transmission_key": self.transmission_key})}),
            "streaming_multigeometry": self.streaming_multigeometry,
            "corrections": _ser(self.corrections),
            "error_model": self.error_model,
            "dark": self.dark is not None,
            "flat": self.flat is not None,
            **_flat_cutoff_record(self),
            "gi": _gi_settings_provenance(
                self.gi,
                wavelength_m=_stitch_plan_wavelength_m(self),
            ),
        }
        if self.gi is not None and getattr(self.gi.corrections, "refraction", False):
            # GI-CORRECTIONS-1222: how this Stitch placed refracted pixels (a result before it used refract_q's
            # approximate form, R-a..R-d)
            from xrd_tools.integrate.stitch_hist import STITCH_REFRACTION_CONVENTION  # noqa: PLC0415
            prov["gi_refraction_convention"] = STITCH_REFRACTION_CONVENTION
        diff = self.diffractometer
        if self.conditioning is not None:
            prov["conditioning"] = self.conditioning.to_dict()
        if diff is not None:
            prov["diffractometer"] = (getattr(diff, "preset", None)
                                      or getattr(diff, "convention", None))
        return prov

    @classmethod
    def from_provenance(
        cls,
        prov: "dict[str, Any]",
        *,
        diffractometer: Any = None,
        base_poni: "PONI | None" = None,
        mask: "np.ndarray | None" = None,
    ) -> "StitchPlan":
        """Rebuild a StitchPlan from a :meth:`provenance` dict — the reload half of
        the round-trip (e.g. to repopulate the GUI processing panel from a saved
        ``.nexus``).

        Only the **processing options** round-trip through provenance; the
        geometry (``diffractometer``/``base_poni``) + the binary ``mask`` are NOT
        in it (they persist separately, e.g. under ``/entry/diffractometer``) —
        pass them in to reattach.
        """
        from xrd_tools.corrections.grazing import GISettings  # noqa: PLC0415
        from xrd_tools.corrections.stack import CorrectionStack  # noqa: PLC0415
        corr = prov.get("corrections")
        gi = prov.get("gi")
        rr = prov.get("radial_range")
        ar = prov.get("azimuth_range")
        mr = prov.get("map_radial_range")
        ar1 = prov.get("azimuth_range_1d")
        streaming_multigeometry = prov.get("streaming_multigeometry", False)
        if type(streaming_multigeometry) is not bool:
            raise TypeError(
                "streaming_multigeometry provenance must be an exact bool"
            )
        return cls(
            diffractometer=diffractometer,
            base_poni=base_poni,
            mask=mask,
            backend=prov.get("backend", "multigeometry"),
            mode=prov.get("mode", "1d"),
            unit=prov.get("unit", "q_A^-1"),
            npt_1d=int(prov.get("npt_1d", 2000)),
            npt_rad_2d=int(prov.get("npt_rad_2d", 1500)),
            npt_azim_2d=int(prov.get("npt_azim_2d", 720)),
            radial_range=tuple(rr) if rr else None,
            azimuth_range=tuple(ar) if ar else None,
            map_unit=prov.get("map_unit"),
            map_radial_range=tuple(mr) if mr else None,
            azimuth_range_1d=tuple(ar1) if ar1 else None,
            monitor_key=prov.get("monitor_key"),
            foil_key=prov.get("foil_key"),
            exposure_key=prov.get("exposure_key"),
            absorption_lengths=(None if prov.get("absorption_lengths") is None
                                else tuple(float(value) for value in prov["absorption_lengths"])),
            transmission_key=prov.get("transmission_key"),
            streaming_multigeometry=streaming_multigeometry,
            conditioning=(StitchConditioning(**prov["conditioning"])
                          if prov.get("conditioning") is not None else None),
            # MultiGeometry records from before it applied its corrections (they
            # carry no error_model) recorded a CorrectionStack it never applied.
            corrections=(CorrectionStack.from_dict(corr) if corr and (
                prov.get("backend", "multigeometry") != "multigeometry" or "error_model" in prov)
                else None),
            gi=GISettings.from_dict(gi) if gi else None,
            error_model=prov.get("error_model"),
            flat_min_fraction=float(prov.get("flat_min_fraction", 0.1)),
        )


def _chi_window(plan: StitchPlan, name: str) -> dict[str, tuple[float, float]]:
    """I(q)'s χ window as the kernel's ``name`` argument, only when the plan has one (every χ: as before)."""
    return {} if plan.azimuth_range_1d is None else {name: plan.azimuth_range_1d}


def _flat_cutoff_record(plan: StitchPlan) -> dict[str, float]:
    """The flat cutoff for a plan record: only with a flat and away from 10 %."""
    if plan.flat is None or plan.flat_min_fraction == 0.1:
        return {}
    return {"flat_min_fraction": float(plan.flat_min_fraction)}


def _multigeometry_corrections(plan: StitchPlan) -> dict[str, Any]:
    """pyFAI MultiGeometry correction arguments for a streaming plan."""
    stack = plan.corrections
    if stack is not None and stack.air_absorption_mu is not None:
        raise ValueError(
            "air absorption is not a pyFAI MultiGeometry correction; use the "
            "'pyfai_hist' backend")
    if plan.error_model not in (None, "poisson"):
        raise ValueError("the MultiGeometry stitch error model must be 'poisson' or absent")
    return {
        "correct_solid_angle": True if stack is None else bool(stack.solid_angle),
        "polarization_factor": None if stack is None else stack.polarization_factor,
        "error_model": plan.error_model,
        "dark": plan.dark,
        "flat": plan.flat,
        "flat_min_fraction": plan.flat_min_fraction,
    }


def _harvest_frame_records(source, scan_labels, *, selected_labels=None):
    """Fail-soft wrapper around :func:`harvest_frame_records` — the per-frame raw
    pointers are an enhancement (the raw popup), never core to the reduction, so a
    harvest failure logs and yields ``None`` rather than killing the run."""
    try:
        from xrd_tools.io.nexus_record import harvest_frame_records  # noqa: PLC0415
        return harvest_frame_records(source, scan_labels=scan_labels,
                                     selected_labels=selected_labels)
    except Exception:  # noqa: BLE001
        logger.debug("frame-record harvest failed; raw popup will be unavailable",
                     exc_info=True)
        return None


def _member_wavelength_m(member: Any) -> float | None:
    """A stitch member's calibration wavelength in metres, or ``None`` if it
    carries none (its own ``poni``, else its diffractometer's calibration poni)."""
    wl = getattr(getattr(member, "poni", None), "wavelength", None)
    if wl is None:
        cal = getattr(getattr(member, "diffractometer", None), "calibration", None)
        wl = getattr(getattr(cal, "poni", None), "wavelength", None)
    if wl is None:
        return None
    try:
        wl_f = float(wl)
    except (TypeError, ValueError):
        return None
    return wl_f if np.isfinite(wl_f) and wl_f > 0.0 else None


def _stitch_plan_wavelength_m(plan: Any, source: Any = None) -> float | None:
    diffractometer = (
        getattr(plan, "diffractometer", None)
        or getattr(source, "diffractometer", None)
    )
    calibration = getattr(diffractometer, "calibration", None)
    base_poni = (
        getattr(plan, "base_poni", None)
        or getattr(source, "poni", None)
    )
    # Match run_stitch's actual geometry precedence: a calibrated
    # diffractometer owns the integrator, otherwise the resolved base PONI does.
    for owner in (calibration, base_poni):
        poni = getattr(owner, "poni", owner)
        wavelength = getattr(poni, "wavelength", None)
        if wavelength is None:
            continue
        try:
            value = float(wavelength)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0.0:
            return value
    return None


def _gi_settings_provenance(settings: Any, *, wavelength_m: float | None) -> Any:
    if settings is None:
        return None
    values = settings.to_dict()
    recorded = values.get("integrator_wavelength_m")
    if wavelength_m is not None:
        if recorded is not None and not np.isclose(
            float(recorded), float(wavelength_m), rtol=1.0e-12, atol=0.0
        ):
            raise ValueError(
                "GI integrator wavelength differs from the plan calibration"
            )
        values["integrator_wavelength_m"] = float(wavelength_m)
    return values


def _rsm_source_energy_eV(source: Any) -> float:
    """Use the RSM pipeline's one canonical source-energy resolver."""
    from xrd_tools.rsm.pipeline import _energy_from_scan  # noqa: PLC0415

    energy = float(_energy_from_scan(source))
    if not np.isfinite(energy) or energy <= 0.0:
        raise ValueError("GI RSM requires a positive finite X-ray energy")
    return energy


def _common_grouped_rsm_gi_energy_eV(
    energies: Sequence[float], *, rtol: float = 1.0e-3,
) -> float:
    """Admit one canonical energy for a grouped GI map or refuse divergence."""
    if not energies:
        raise ValueError("grouped GI RSM requires at least one source")
    ref = float(energies[0])
    if not np.isfinite(ref) or ref <= 0.0:
        raise ValueError("GI RSM requires a positive finite X-ray energy")
    from xrd_tools.core.energy import check_energy_consistency  # noqa: PLC0415

    for index, value in enumerate(energies[1:], 1):
        energy = float(value)
        if not np.isfinite(energy) or energy <= 0.0:
            raise ValueError("GI RSM requires a positive finite X-ray energy")
        check_energy_consistency(
            energy,
            ref,
            what_a=f"grouped GI RSM member[{index}] energy",
            what_b="grouped GI RSM member[0] energy",
            rtol=rtol,
        )
        if abs(energy - ref) > rtol * max(abs(energy), abs(ref), 1.0):
            raise ValueError(
                "grouped GI RSM requires matching X-ray wavelengths "
                f"within {rtol * 100.0:.2f}%: member[{index}] energy="
                f"{energy:.9g} eV differs from member[0] energy={ref:.9g} eV"
            )
    return ref


def _assert_members_same_wavelength(members: Sequence[Any], *, rtol: float = 1.0e-3) -> None:
    """Fail loud if grouped stitch members were taken at different X-ray
    wavelengths.

    A multi-member stitch integrates EVERY member through one shared base
    calibration (``plan.base_poni`` / ``members[0].poni``), and ``q ∝ sinθ/λ`` —
    so a member at a different λ lands in a silently-wrong q-space with no error
    (``check_energy_consistency`` only ever compares GI-vs-calibration within one
    scan, never member-vs-member).  Only members that expose a wavelength are
    compared; a divergence beyond ``rtol`` (0.1%) raises."""
    known = [(i, wl) for i, m in enumerate(members)
             if (wl := _member_wavelength_m(m)) is not None]
    if len(known) < 2:
        return
    ref_i, ref = known[0]
    for i, wl in known[1:]:
        if abs(wl - ref) > rtol * max(abs(wl), abs(ref)):
            raise ValueError(
                f"multi-member stitch requires matching X-ray wavelengths "
                f"(q ∝ 1/λ): member[{i}] λ={wl:.6e} m differs from member[{ref_i}] "
                f"λ={ref:.6e} m by >{rtol * 100:.1f}%. Stitching members taken at "
                f"different energies into one shared q-grid is silently wrong — "
                f"reduce them separately or recalibrate to a common geometry.")


def _stitch_frame(src, label, plan, *, poisson=False, record=None):
    """One frame as run_stitch reads it: (raw, the frame to integrate, a grouped point's statistics or None). A
    grouped point's loader conditions its native operands; a frame is conditioned here. ``record`` borrows the raw
    frame. The scan's hot and dead pixels (``plan.bad_pixels``) are left out of what is integrated."""
    frame = src.frame_for(label)
    grouped_point = frame.point_statistics_loader is not None
    saturation = None if plan.saturation is None else plan.saturation.get(label)
    statistics = None
    if plan.backend == 'multigeometry' and plan.streaming_multigeometry and grouped_point:
        statistics = frame.point_statistics_loader(label, plan.conditioning, saturation, poisson=poisson)
    raw = (conditioned_stitch_frame(src, label, plan.conditioning, saturation)
           if grouped_point else load_stitch_frame(src, label, plan.conditioning)) if statistics is None else statistics.signal
    if record is not None:
        record(label, raw)
    image = (np.asarray(raw, dtype=float) if plan.conditioning is None or grouped_point
             else condition_stitch_frame(raw, plan.conditioning, saturation))
    hot = None if plan.bad_pixels is None else plan.bad_pixels.get(label)
    if hot is not None:  # a copy: the frame may be the source's own array
        if statistics is not None:
            statistics = replace(statistics, signal=_without_pixels(statistics.signal, hot))
        image = statistics.signal if statistics is not None else _without_pixels(image, hot)
    return raw, image, statistics


def _without_pixels(image, pixels):
    image = np.array(image, dtype=float, copy=True)
    image.flat[pixels] = np.nan
    return image


def stitch_frame_signal(src, label, plan):
    """A frame's values as run_stitch integrates them, before its dark, flat and normalization: HOT-PIXEL-MASK-1229's
    evidence (``plan`` without ``bad_pixels``)."""
    return _stitch_frame(src, label, plan)[1]


def run_stitch(
    plan: StitchPlan,
    source: FrameSource | Sequence[FrameSource],
    *,
    frame_indices: Sequence[int] | None = None,
    scan_labels: Sequence[Any] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_token: threading.Event | None = None,
    collect_frame_records: bool = True,
    frame_record_callback: Callable[[int, np.ndarray], None] | None = None,
    frame_screen: Any = None,
    workers: int = 1,
    angular_support: Any = None,
    preview=None,
) -> AnalysisResult:
    """Run MultiGeometry stitching over one headless frame source or a GROUP.

    ``frame_screen`` (a :class:`xrd_tools.integrate.frame_screen.FrameScreen`)
    screens dropped frames during the streaming MultiGeometry merge; the eager
    paths refuse it rather than ignore it.

    A group (a sequence of sources — a multi-scan stitch) is concatenated into one
    :class:`~xrd_tools.sources.composite.CompositeFrameSource` and merged as a
    single output, frames re-indexed ``0..N-1`` (the documented grouping path).
    ``scan_labels`` tags the grouped contributing frames for the raw-popup records
    (default ``1..N``; pass the real scan numbers, e.g. ``[5, 7, 8]``).

    ``cancel_token`` is polled before source admission, before and after every
    image load, and before the result is returned. ``progress_callback`` reports
    image-load work plus one final scientific-completion step. The histogram
    backend reports both bounded-memory passes when it must scout an omitted
    radial/azimuthal range.
    ``frame_record_callback`` borrows each loaded raw array before conditioning;
    callers must detach thumbnails and must not retain the full frame.
    ``workers`` integrates that many frames at once in the streaming MultiGeometry
    stitch (read and merged in frame order on this thread: the same result); the
    other paths take one.
    """

    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("stitch progress callback must be callable")
    if cancel_token is not None and type(cancel_token) is not threading.Event:
        raise TypeError("stitch cancellation token must be an exact threading.Event")
    if type(collect_frame_records) is not bool:
        raise TypeError("collect_frame_records must be an exact bool")
    if type(workers) is not int or workers < 1:
        raise ValueError("stitch workers must be a positive int")
    if frame_record_callback is not None and not callable(frame_record_callback):
        raise TypeError("stitch frame-record callback must be callable")
    if plan.conditioning is not None and type(plan.conditioning) is not StitchConditioning:
        raise TypeError("conditioning must be exact StitchConditioning or absent")
    if type(plan.streaming_multigeometry) is not bool:
        raise TypeError("streaming_multigeometry must be an exact bool")
    if plan.streaming_multigeometry and plan.backend != "multigeometry":
        raise ValueError("streaming_multigeometry requires the multigeometry backend")
    if frame_screen is not None and not (
            plan.streaming_multigeometry and plan.backend == "multigeometry"):
        raise ValueError("frame screening needs the streaming MultiGeometry stitch")
    if preview is not None:
        from xrd_tools.integrate.stitch_stream import StitchPreviewStream

        if type(preview) is not StitchPreviewStream or not plan.streaming_multigeometry:
            raise ValueError("Stitch preview needs a native streaming accumulator")
    streaming_corrections = (plan.error_model, plan.dark, plan.flat)
    if plan.backend == "multigeometry" and not plan.streaming_multigeometry and (
            plan.corrections is not None
            or any(value is not None for value in streaming_corrections)):
        raise ValueError(
            "MultiGeometry corrections, error model, dark and flat need the "
            "streaming MultiGeometry stitch")
    if plan.backend != "multigeometry" and any(
            value is not None for value in streaming_corrections):
        raise ValueError(
            "the stitch error model, dark and flat apply only to the "
            "streaming MultiGeometry backend")
    _stitch_cancelled(cancel_token)

    # A group (sequence of sources) → one CompositeFrameSource; a single source
    # passes through unchanged.  Harvest reads ``src`` directly: a composite
    # exposes both its members (for scan-tagging) and its ``_map`` (to translate a
    # subselected GLOBAL frame back to the right member+local label).
    grouped = isinstance(source, Sequence) and not isinstance(source, (str, bytes))
    if grouped:
        from xrd_tools.sources.composite import CompositeFrameSource  # noqa: PLC0415
        members = [ensure_frame_source(s) for s in source]
        if not members:
            raise ValueError("run_stitch received an empty source group")
        if len(members) > 1:
            _assert_members_same_wavelength(members)
        src = CompositeFrameSource(members) if len(members) > 1 else members[0]
    else:
        src = ensure_frame_source(source)
    labels = [int(i) for i in (frame_indices or src.frame_indices)]
    if not labels:
        raise ValueError("run_stitch requires at least one frame")
    image_passes = 1
    if plan.backend == "pyfai_hist" and (
        plan.radial_range is None
        or (plan.mode == "2d" and plan.azimuth_range is None)
    ):
        image_passes = 2
    progress_total = len(labels) * image_passes + 1
    progress_done = 0
    _stitch_progress(progress_callback, 0, progress_total)
    corrections = (_multigeometry_corrections(plan)
                   if plan.backend == "multigeometry" and plan.streaming_multigeometry
                   else {})
    base_poni = plan.base_poni or getattr(src, "poni", None)
    # base_poni is required UNLESS a calibrated Diffractometer supplies the base
    # geometry itself (its DetectorCalibration carries dist/poni/Detector_config).
    _diff = plan.diffractometer or getattr(src, "diffractometer", None)
    if base_poni is None and getattr(_diff, "calibration", None) is None:
        raise ValueError(
            "StitchPlan.base_poni or source.poni is required (or a Diffractometer "
            "carrying a DetectorCalibration)")

    recorded_labels = set()

    def _iter_images(report=True):
        nonlocal progress_done
        for label in labels:
            _stitch_cancelled(cancel_token)
            raw, image, statistics = _stitch_frame(src, label, plan, poisson=plan.error_model == 'poisson',
                                                   record=frame_record_callback if label not in recorded_labels
                                                   else None)
            recorded_labels.add(label)
            raw = None
            _stitch_cancelled(cancel_token)
            yield image if statistics is None else statistics
            _stitch_cancelled(cancel_token)
            if report:  # the streaming MultiGeometry stitch counts merged frames instead (``merged``)
                progress_done += 1
                _stitch_progress(progress_callback, progress_done, progress_total)

    def merged(count):
        nonlocal progress_done
        progress_done = count
        _stitch_progress(progress_callback, progress_done, progress_total)

    def _load_images_eager() -> list[np.ndarray]:
        images: list[np.ndarray] = []
        eager_bytes = 0
        for image in _iter_images():
            eager_bytes += int(image.nbytes)
            if (
                plan.max_eager_bytes is not None
                and eager_bytes > int(plan.max_eager_bytes)
            ):
                raise MemoryError(
                    "this stitch backend materializes all selected images before "
                    "calling pyFAI MultiGeometry. Selected frames require at "
                    f"least {eager_bytes / (1024 ** 3):.2f} GiB, exceeding "
                    f"StitchPlan.max_eager_bytes={plan.max_eager_bytes}. "
                    "Use fewer frames, raise the limit intentionally, or use "
                    "backend='pyfai_hist' when its q-grid convention fits the "
                    "analysis."
                )
            images.append(image)
        return images

    if plan.transmission_key is not None and plan.foil_key is None:
        raise ValueError("a recorded transmission's column is read only with a foil correction")
    if plan.foil_key is not None and plan.transmission_key is not None:  # NORMALIZATION-TRANSM-1229
        try:
            normalization = _recorded_transmission_divisors(src, labels, plan)
        except BeamNormalizationRefused as error:
            raise ValueError(
                f"stitch foil correction ({plan.foil_key!r}, {plan.transmission_key!r}): {error}") from None
    elif plan.foil_key is not None:  # decision 4's foil choices: the shared divisor, RSM's too
        try:
            normalization = frame_divisors(
                len(labels),
                monitor=None if plan.monitor_key is None else _metadata_series(src, labels, plan.monitor_key),
                foil=_metadata_series(src, labels, plan.foil_key),
                exposure=None if plan.exposure_key is None else _metadata_series(src, labels, plan.exposure_key),
                absorption_lengths=plan.absorption_lengths)
        except BeamNormalizationRefused as error:
            raise ValueError(f"stitch foil correction ({plan.foil_key!r}): {error}") from None
    else:
        normalization = (
            _metadata_series(src, labels, plan.monitor_key)
            if plan.monitor_key is not None else None
        )
    _stitch_cancelled(cancel_token)
    if normalization is not None and (
        not np.all(np.isfinite(normalization))
        or np.any(np.asarray(normalization) <= 0)
    ):
        # Same multi-source footgun as the geometry path: a composite NaN-pads the
        # monitor for a member that lacks it → NaN normalization → those frames
        # silently vanish from the merge. Fail loud instead.
        values = np.asarray(normalization)
        bad = np.flatnonzero(~np.isfinite(values) | (values <= 0)).tolist()
        raise ValueError(
            f"stitch monitor {plan.monitor_key!r} has non-positive or non-finite "
            f"value(s) at frame "
            f"position(s) {bad[:10]}{' …' if len(bad) > 10 else ''} — a "
            f"grouped/composite source is NaN-padding a member that lacks this "
            f"monitor. Every member of a multi-source stitch must provide it.")

    auxiliary, gi_cuts, profile, gi_map = None, (), None, None
    diffractometer = plan.diffractometer or getattr(src, "diffractometer", None)
    if plan.stitch_gi is not None and (diffractometer is None or not plan.streaming_multigeometry
                                    or (plan.mode == "2d" and not plan.stitch_profile)):
        raise ValueError("a GI cut needs the streaming Stitch with a Diffractometer (in 2-D, I(q) beside the map)")
    gi_spec = None if plan.stitch_gi is None else getattr(plan.stitch_gi, "corrections", None)
    if gi_spec is not None and gi_spec.refraction:
        # GI-CORRECTIONS-1222 event 4, B1 (maintainer, 2026-12-01: "Hold Stitch refraction (Recommended)"): a headless
        # plan holds refraction as the operation does (stitch_operation._refuse_held_gi_refraction)
        raise ValueError("Stitch applies the GI intensity corrections but not yet refraction: turn refraction off in "
                         "the GI corrections")
    if plan.stitch_profile and (diffractometer is None or not plan.streaming_multigeometry
                                or plan.mode != "2d" or plan.backend != "multigeometry"):
        raise ValueError("an I(q) profile needs the streaming 2-D Stitch with a Diffractometer")
    if (plan.map_unit is not None or plan.map_radial_range is not None) and not plan.stitch_profile:
        raise ValueError("a map's own radial axis goes beside I(q) (stitch_profile)")
    if plan.azimuth_range_1d is not None and (
            diffractometer is None or not plan.streaming_multigeometry or plan.backend != "multigeometry"
            or (plan.mode == "2d" and not plan.stitch_profile)):
        raise ValueError("I(q)'s χ window needs the streaming Stitch with a Diffractometer "
                         "(in 2-D, I(q) beside the map)")
    if diffractometer is not None:
        # GAP-A path: per-frame rotations from the calibrated Diffractometer.
        from xrd_tools.integrate.multi import (  # noqa: PLC0415
            create_multigeometry_integrator_series_from_geometry,
            stitch_1d,
            stitch_1d_streaming,
            stitch_2d,
            stitch_2d_streaming,
            stitch_2d_with_1d_streaming,
        )
        motors: dict[str, np.ndarray] = {}
        for m in diffractometer.all_referenced_motors():
            try:
                motors[m] = _metadata_series(src, labels, m)
            except Exception:  # noqa: BLE001 — motor not in this source's metadata
                continue
        base_cal = getattr(diffractometer, "calibration", None)
        if base_cal is not None and "detector_config" in plan.extra:
            raise ValueError(
                "ambiguous detector_config: the Diffractometer already carries a "
                "DetectorCalibration (with its own Detector_config); remove "
                "detector_config from StitchPlan.extra")
        if base_cal is None:
            from xrd_tools.core.geometry import DetectorCalibration  # noqa: PLC0415
            base_cal = DetectorCalibration(
                poni=base_poni, detector_config=dict(plan.extra.get("detector_config", {})))
        integrator_series = create_multigeometry_integrator_series_from_geometry(
            diffractometer, motors, base_calibration=base_cal)
        integrators = (
            None if plan.streaming_multigeometry else list(integrator_series)
        )
        _stitch_cancelled(cancel_token)
        extra = {k: v for k, v in plan.extra.items() if k != "detector_config"}
        if plan.streaming_multigeometry and extra:
            raise ValueError(
                "streaming MultiGeometry cannot consume extra integration kwargs"
            )
        if plan.gi is not None and plan.backend != "pyfai_hist":
            raise ValueError(
                "GI stitching (StitchPlan.gi) is only available on the 'pyfai_hist' "
                f"backend; got backend={plan.backend!r}.")
        if plan.backend == "xu_hist":
            raise NotImplementedError(
                "the 'xu_hist' stitch backend (xu Ang2Q q-provider) is not built "
                "yet; use 'multigeometry' or 'pyfai_hist'")
        if plan.backend == "pyfai_hist":
            from xrd_tools.integrate.stitch_hist import (  # noqa: PLC0415
                pyfai_gi_q_frames, pyfai_q_frames, stitch_q_grid)
            # the pyfai_hist provider emits |q| in Å⁻¹ ONLY — a non-q unit would
            # silently mislabel a q-axis as 2θ/r (fail loud instead).
            if plan.unit != "q_A^-1":
                raise ValueError(
                    f"the 'pyfai_hist' stitch backend only emits q in Å⁻¹ "
                    f"(unit='q_A^-1'); got unit={plan.unit!r}. Use the "
                    "'multigeometry' backend for other units.")
            # the histogram merge takes its parameters directly from the plan; it
            # cannot forward pyFAI integrate kwargs. Surface anything it would drop.
            if extra:
                raise ValueError(
                    f"the 'pyfai_hist' stitch backend cannot consume pyFAI "
                    f"integrate kwargs {sorted(extra)} (StitchPlan.extra); they "
                    "apply only to the 'multigeometry' backend.")
            if plan.method != "BBox":
                logger.warning(
                    "StitchPlan.method=%r is ignored by the 'pyfai_hist' backend "
                    "(the histogram merge does its own pixel splitting).",
                    plan.method)
            # 2D uses the 2D radial bin count; 1D uses the 1D count.
            npt_rad = plan.npt_rad_2d if plan.mode == "2d" else plan.npt_1d
            if plan.gi is not None:
                # The GI optical constants use gi.corrections.energy_eV — warn if
                # it diverges from the canonical calibration wavelength (one
                # energy, the calibration's, is the source of truth).
                _gc = getattr(plan.gi, "corrections", None)
                _cal = getattr(diffractometer, "calibration", None)
                _wl = getattr(getattr(_cal, "poni", None), "wavelength", None)
                if _gc is not None and _wl:
                    from xrd_tools.core.energy import (  # noqa: PLC0415
                        check_energy_consistency, wavelength_m_to_energy_eV)
                    check_energy_consistency(
                        getattr(_gc, "energy_eV", None),
                        wavelength_m_to_energy_eV(_wl),
                        what_a="GICorrectionStack.energy_eV",
                        what_b="calibration wavelength")
                # per-frame αi: explicit fixed angle (gi.incident_angle_deg), else
                # the Diffractometer's incident_angle mapping (degrees).
                if plan.gi.incident_angle_deg is not None:
                    inc = np.full(len(labels), float(plan.gi.incident_angle_deg))
                else:
                    per = diffractometer.to_pyfai_per_frame(motors)
                    inc = np.atleast_1d(np.asarray(per["incident_angle"], dtype=float))
                    if inc.shape[0] == 1 and len(labels) > 1:
                        inc = np.full(len(labels), float(inc[0]))
                    if not np.any(inc != 0.0):
                        raise ValueError(
                            "GI stitching: the incident angle is 0 for every frame — "
                            "set GISettings.incident_angle_deg or activate the "
                            "Diffractometer's incident_angle mapping (an incidence "
                            "motor in the scan).")
                def frames_factory():
                    return pyfai_gi_q_frames(
                        _iter_images(), integrators, gi=plan.gi.corrections,
                        incident_angles_deg=inc,
                        sample_orientation=plan.gi.sample_orientation,
                        tilt_deg=plan.gi.tilt_deg,
                        gi_exit_angle_convention=(
                            plan.gi.gi_exit_angle_convention
                        ),
                        corrections=plan.corrections,
                        mask=plan.mask, normalization=normalization)
            else:
                def frames_factory():
                    return pyfai_q_frames(
                        _iter_images(), integrators, corrections=plan.corrections,
                        mask=plan.mask, normalization=normalization)
            payload = stitch_q_grid(
                frames_factory,
                mode=plan.mode, npt=npt_rad, npt_azim=plan.npt_azim_2d,
                unit=plan.unit, radial_range=plan.radial_range,
                azimuth_range=plan.azimuth_range)
        elif plan.mode == "2d" and plan.streaming_multigeometry:
            gi_angles, gi_normals = _stitch_gi_poses(plan, src, labels)
            own_map = plan.stitch_profile and plan.map_unit is not None  # else I(q) shares the map's axis
            arguments = dict(
                npt_rad=plan.npt_rad_2d, npt_azim=plan.npt_azim_2d,
                unit=plan.map_unit if own_map else plan.unit, method=plan.method,
                radial_range=plan.map_radial_range if own_map else plan.radial_range,
                azimuth_range=plan.azimuth_range,
                mask=plan.mask, normalization=normalization,
                frame_screen=frame_screen, preview=preview, **corrections,
            )
            if plan.stitch_profile:
                payload, auxiliary, *profile, gi_cuts, gi_map = stitch_2d_with_1d_streaming(
                    _iter_images(report=False), len(labels), integrator_series.__iter__, npt_1d=plan.npt_1d,
                    gi=plan.stitch_gi, gi_angles=gi_angles, gi_normals=gi_normals, workers=workers, progress=merged,
                    support=angular_support, check_cancelled=lambda: _stitch_cancelled(cancel_token),
                    optics_energy_eV=plan.optics_energy_eV,
                    **(dict(unit_1d=plan.unit, radial_range_1d=plan.radial_range) if own_map else {}),
                    **_chi_window(plan, "azimuth_range_1d"),
                    **arguments)
                profile = tuple(profile)
            else:
                payload, auxiliary = stitch_2d_streaming(
                    _iter_images(report=False), len(labels), integrator_series.__iter__, workers=workers,
                    progress=merged, **arguments)
        elif plan.mode == "2d":
            assert integrators is not None
            images = _load_images_eager()
            payload = stitch_2d(
                images, integrators, npt_rad=plan.npt_rad_2d,
                npt_azim=plan.npt_azim_2d, unit=plan.unit, method=plan.method,
                radial_range=plan.radial_range, azimuth_range=plan.azimuth_range,
                mask=plan.mask, normalization=normalization, **extra)
            auxiliary = None
        elif plan.streaming_multigeometry:
            gi_angles, gi_normals = _stitch_gi_poses(plan, src, labels)
            payload, auxiliary, gi_cuts = stitch_1d_streaming(
                _iter_images(report=False), len(labels), integrator_series.__iter__,
                npt=plan.npt_1d, unit=plan.unit, method=plan.method,
                radial_range=plan.radial_range,
                mask=plan.mask, normalization=normalization,
                frame_screen=frame_screen, preview=preview, gi=plan.stitch_gi, gi_angles=gi_angles,
                gi_normals=gi_normals, workers=workers, check_cancelled=lambda: _stitch_cancelled(cancel_token),
                optics_energy_eV=plan.optics_energy_eV,
                progress=merged, support=angular_support, **_chi_window(plan, "azimuth_range"), **corrections,
            )
        else:
            assert integrators is not None
            images = _load_images_eager()
            payload = stitch_1d(
                images, integrators, npt=plan.npt_1d, unit=plan.unit,
                method=plan.method, radial_range=plan.radial_range,
                mask=plan.mask, normalization=normalization, **extra)
            auxiliary = None
    else:
        if plan.gi is not None:
            raise ValueError(
                "GI stitching (StitchPlan.gi) requires the geometry path — set "
                "StitchPlan.diffractometer (the per-frame incident angle αi is read "
                "from its incident_angle mapping).")
        rot1 = _metadata_series(src, labels, plan.rot1_key)
        rot2 = (
            _metadata_series(src, labels, plan.rot2_key)
            if plan.rot2_key is not None else None
        )
        if plan.streaming_multigeometry:
            if plan.extra:
                raise ValueError(
                    "streaming MultiGeometry cannot consume extra integration kwargs"
                )
            from xrd_tools.integrate.multi import (  # noqa: PLC0415
                create_multigeometry_integrator_series,
                stitch_1d_streaming,
                stitch_2d_streaming,
            )

            integrator_series = create_multigeometry_integrator_series(
                base_poni,
                rot1_angles=rot1,
                rot2_angles=rot2,
            )
            if plan.mode == "1d":
                payload, auxiliary, _gi = stitch_1d_streaming(
                    _iter_images(),
                    len(labels),
                    integrator_series.__iter__,
                    npt=plan.npt_1d,
                    unit=plan.unit,
                    method=plan.method,
                    radial_range=plan.radial_range,
                    mask=plan.mask,
                    normalization=normalization,
                    frame_screen=frame_screen,
                    preview=preview,
                    **corrections,
                )
            elif plan.mode == "2d":
                payload, auxiliary = stitch_2d_streaming(
                    _iter_images(),
                    len(labels),
                    integrator_series.__iter__,
                    npt_rad=plan.npt_rad_2d,
                    npt_azim=plan.npt_azim_2d,
                    unit=plan.unit,
                    method=plan.method,
                    radial_range=plan.radial_range,
                    azimuth_range=plan.azimuth_range,
                    mask=plan.mask,
                    normalization=normalization,
                    frame_screen=frame_screen,
                    preview=preview,
                    **corrections,
                )
            else:
                raise ValueError(f"mode must be '1d' or '2d', got {plan.mode!r}")
        else:
            images = _load_images_eager()
            payload = stitch_images(
                images,
                base_poni,
                rot1_angles=rot1,
                rot2_angles=rot2,
                mode=plan.mode,
                npt_1d=plan.npt_1d,
                npt_rad_2d=plan.npt_rad_2d,
                npt_azim_2d=plan.npt_azim_2d,
                unit=plan.unit,
                method=plan.method,
                radial_range=plan.radial_range,
                azimuth_range=plan.azimuth_range,
                mask=plan.mask,
                normalization=normalization,
                **plan.extra,
            )
            auxiliary = None
    _stitch_cancelled(cancel_token)
    if preview is not None:
        return None
    _stitch_progress(progress_callback, progress_total, progress_total)
    return AnalysisResult(
        kind="stitch",
        payload=payload,
        provenance={
            "plan": {
                # Dark and flat are detector images: record their presence only.
                **{key: value for key, value in
                   _plan_dict(replace(plan, dark=None, flat=None)).items()
                   if key != "flat_min_fraction"},
                "dark": plan.dark is not None,
                "flat": plan.flat is not None,
                **_flat_cutoff_record(plan),
                "gi": _gi_settings_provenance(
                    plan.gi,
                    wavelength_m=_stitch_plan_wavelength_m(plan, src),
                ),
            },
            "source": getattr(src, "name", type(src).__name__),
            "frame_indices": labels,
        },
        # only the frames that actually contributed (the subselected `labels`),
        # in src's own label space (composite GLOBAL index, else the source's own)
        frame_records=(
            _harvest_frame_records(
                src,
                scan_labels,
                selected_labels=(None if frame_indices is None else labels),
            )
            if collect_frame_records
            else None
        ),
        auxiliary=auxiliary,
        gi_cuts=gi_cuts,
        profile=profile,
        gi_map=gi_map,
    )


def _stitch_gi_poses(plan, src, labels):
    """Every frame's pyFAI incidence and tilt and its surface normal in psic's lab frame, from psic's circles
    ((None, None) without GI); the normals drive a corrected Stitch's physical angles (GI-CORRECTIONS-1222 T2a)."""
    gi = plan.stitch_gi
    if gi is None:
        return None, None
    series = {name: _metadata_series(src, labels, name) for name in gi.metadata_names()}
    normals = [gi.normal({name: values[i] for name, values in series.items()}) for i in range(len(labels))]
    return [gi.pyfai_angles(normal) for normal in normals], normals


@dataclass(frozen=True, slots=True)
class RSMPlan:
    """Plan for streaming reciprocal-space map gridding.

    H/K/L remains the established default and requires the physical source UB.
    Cartesian Q must be selected explicitly; it executes with an identity
    matrix and therefore accepts only an omitted or exact-identity ``UB``.
    """

    mapper: Any = field(repr=False, compare=False)
    diff_motors: tuple[str, ...] = ()
    bins: tuple[int, int, int] = (101, 101, 101)
    UB: np.ndarray | None = field(default=None, repr=False, compare=False)
    coordinate_frame: RSMCoordinateFrame = RSMCoordinateFrame.HKL
    energy: float | None = None
    chunk_size: int = 8
    q_bounds: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float]
    ] | None = None
    roi: tuple[int, int, int, int] | None = None
    static_mask: np.ndarray | None = field(default=None, repr=False, compare=False)
    scout_pad: float = 0.0
    #: per-pixel CorrectionStack (solid-angle / polarization …) folded into the
    #: Σraw/Σnorm grid as the SAME norm stitching uses; None = unit norm
    #: (the count-mean). Geometry-static (fixed lab detector).
    corrections: Any = None
    #: grazing-incidence settings (a GISettings) — adds the GI intensity weight
    #: (footprint/Fresnel/absorption) to the grid. Requires gi.incident_angle_deg
    #: (a FIXED αi). Refraction + per-frame-varying αi + the absolute GI signs are
    #: the real-data-gated tail (see rsm/corrections.gi_grid_weight).
    gi: Any = None

    def __post_init__(self) -> None:
        if type(self.coordinate_frame) is not RSMCoordinateFrame:
            raise TypeError("RSMPlan coordinate_frame must be exact")
        # Refuse plans that can only fail after source I/O or gridding begins.
        # The returned canonical matrix is deliberately not retained: the plan
        # preserves the exact caller-supplied/source UB for provenance custody.
        rsm_coordinate_matrix(self.coordinate_frame, self.UB)

    def provenance(self) -> dict[str, Any]:
        """A JSON-safe record of this RSM run for persistence (pass to
        ``write_rsm(provenance=…)``).

        The frame, grid parameters, and applied corrections — NOT the binary mask/UB
        nor the PixelQMap; the diffractometer geometry round-trips separately
        under ``/entry/diffractometer`` (its preset tag is noted here).
        """
        def _ser(obj):
            to_dict = getattr(obj, "to_dict", None)
            return to_dict() if callable(to_dict) else None

        diff = getattr(self.mapper, "diff_config", None)
        return {
            "kind": "rsm",
            "bins": list(self.bins),
            "diff_motors": list(self.diff_motors),
            "energy": self.energy,
            "coordinate_frame": self.coordinate_frame.value,
            "q_bounds": ([list(r) for r in self.q_bounds]
                         if self.q_bounds is not None else None),
            "roi": list(self.roi) if self.roi is not None else None,
            "chunk_size": self.chunk_size,
            "corrections": _ser(self.corrections),
            "gi": _gi_settings_provenance(
                self.gi,
                wavelength_m=(
                    None
                    if self.energy is None
                    else energy_eV_to_wavelength_m(self.energy)
                ),
            ),
            "diffractometer": (getattr(diff, "preset", None)
                               or getattr(diff, "convention", None)),
        }

    @classmethod
    def from_provenance(
        cls,
        prov: "dict[str, Any]",
        *,
        mapper: Any = None,
        UB: "np.ndarray | None" = None,
        static_mask: "np.ndarray | None" = None,
    ) -> "RSMPlan":
        """Rebuild an RSMPlan from a :meth:`provenance` dict — the reload half of
        the round-trip.  The ``mapper`` (PixelQMap/geometry), ``UB``, and the
        binary ``static_mask`` are NOT in provenance (they come from the scan /
        the persisted geometry) — pass them in to reattach.
        """
        from xrd_tools.corrections.grazing import GISettings  # noqa: PLC0415
        from xrd_tools.corrections.stack import CorrectionStack  # noqa: PLC0415
        corr = prov.get("corrections")
        gi = prov.get("gi")
        qb = prov.get("q_bounds")
        roi = prov.get("roi")
        return cls(
            mapper=mapper,
            UB=UB,
            static_mask=static_mask,
            bins=tuple(prov.get("bins", (101, 101, 101))),
            diff_motors=tuple(prov.get("diff_motors", ())),
            energy=prov.get("energy"),
            coordinate_frame=RSMCoordinateFrame(
                prov.get(
                    "coordinate_frame",
                    RSMCoordinateFrame.HKL.value,
                )
            ),
            q_bounds=(tuple(tuple(r) for r in qb) if qb is not None else None),
            roi=tuple(roi) if roi else None,
            chunk_size=int(prov.get("chunk_size", 8)),
            corrections=CorrectionStack.from_dict(corr) if corr else None,
            gi=GISettings.from_dict(gi) if gi else None,
        )


def run_rsm(
    plan: RSMPlan,
    source: FrameSource | Sequence[FrameSource],
    *,
    scan_labels: Sequence[Any] | None = None,
) -> AnalysisResult:
    """Run the streaming RSM pipeline for one source or a list of sources.

    ``scan_labels`` tags grouped contributing frames for the raw-popup records
    (default ``1..N``; pass the real scan numbers, e.g. ``[5, 7, 8]``).
    """

    grouped = isinstance(source, Sequence) and not isinstance(source, (str, bytes))
    effective_gi_energy: float | None = None
    if grouped:
        from xrd_tools.rsm.pipeline import ScanInput

        members = [ensure_frame_source(scan) for scan in source]
        if plan.gi is not None:
            if plan.energy is None:
                inferred = [_rsm_source_energy_eV(member) for member in members]
            else:
                inferred = [float(plan.energy)] * len(members)
            effective_gi_energy = _common_grouped_rsm_gi_energy_eV(inferred)
        inputs = [
            ScanInput(
                scan=m,
                energy=(effective_gi_energy if plan.gi is not None else plan.energy),
                UB=plan.UB,
                roi=plan.roi,
            )
            for m in members
        ]
        payload = grid_scans_streaming(
            plan.mapper,
            inputs,
            plan.diff_motors,
            plan.bins,
            chunk_size=plan.chunk_size,
            q_bounds=plan.q_bounds,
            static_mask=plan.static_mask,
            scout_pad=plan.scout_pad,
            corrections=plan.corrections,
            gi=plan.gi,
            coordinate_frame=plan.coordinate_frame,
        )
        n_sources = len(inputs)
        _harvest = members
    else:
        src = ensure_frame_source(source)  # type: ignore[arg-type]
        _harvest = src
        if plan.gi is not None:
            effective_gi_energy = (
                _rsm_source_energy_eV(src)
                if plan.energy is None
                else _common_grouped_rsm_gi_energy_eV((float(plan.energy),))
            )
        payload = process_scan_from_nexus(
            src,
            plan.mapper,
            plan.diff_motors,
            plan.bins,
            UB=plan.UB,
            energy=(effective_gi_energy if plan.gi is not None else plan.energy),
            chunk_size=plan.chunk_size,
            q_bounds=plan.q_bounds,
            roi=plan.roi,
            static_mask=plan.static_mask,
            scout_pad=plan.scout_pad,
            corrections=plan.corrections,
            gi=plan.gi,
            coordinate_frame=plan.coordinate_frame,
        )
        n_sources = 1
    plan_provenance = _plan_dict(plan)
    if plan.gi is not None and effective_gi_energy is not None:
        plan_provenance = {
            **plan_provenance,
            "energy": effective_gi_energy,
            "gi": _gi_settings_provenance(
                plan.gi,
                wavelength_m=energy_eV_to_wavelength_m(effective_gi_energy),
            ),
        }
    return AnalysisResult(
        kind="rsm",
        payload=payload,
        provenance={
            "plan": plan_provenance,
            "n_sources": n_sources,
        },
        frame_records=_harvest_frame_records(_harvest, scan_labels),
    )


@dataclass(frozen=True, slots=True)
class PeakFitPlan:
    positions: tuple[float, ...] | None = None
    model: str = "pseudovoigt"
    n_peaks: int | None = None
    background: str = "linear"
    sigma_init: float | Sequence[float] | None = None
    sigma_bounds: tuple[float, float] | None = None
    amplitude_init: float | Sequence[float] | None = None
    amplitude_bounds: tuple[float, float] | None = None
    center_bounds_delta: float | None = None
    fraction_init: float = 0.5
    fit_kwargs: dict[str, Any] = field(default_factory=dict)
    #: a template background's (x, y) reference curve, on the fit's x units (NEXT-128-PEAK-FIT)
    background_template: tuple[np.ndarray, np.ndarray] | None = None


def run_peak_fit(plan: PeakFitPlan, x: np.ndarray, y: np.ndarray) -> AnalysisResult:
    payload = fit_peaks(
        x,
        y,
        positions=None if plan.positions is None else list(plan.positions),
        model=plan.model,
        n_peaks=plan.n_peaks,
        background=plan.background,
        sigma_init=plan.sigma_init,
        sigma_bounds=plan.sigma_bounds,
        amplitude_init=plan.amplitude_init,
        amplitude_bounds=plan.amplitude_bounds,
        center_bounds_delta=plan.center_bounds_delta,
        fraction_init=plan.fraction_init,
        background_template=plan.background_template,
        **plan.fit_kwargs,
    )
    # the provenance names the template by its size: its arrays are the caller's input, as x and y are
    template = plan.background_template
    provenance = _plan_dict(replace(plan, background_template=None))
    provenance["background_template"] = None if template is None else {"points": int(np.size(template[0]))}
    return AnalysisResult(kind="peak_fit", payload=payload, provenance={"plan": provenance})


@dataclass(frozen=True, slots=True)
class PhaseFitPlan:
    """Plan wrapper for phase-aware fitting."""

    config: "FitConfig" = field(default_factory=_default_fit_config)
    sequential: bool = False


def run_phase_fit(
    plan: PhaseFitPlan,
    patterns: Sequence[
        tuple[np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, np.ndarray | None]
        | IntegrationResult1D
    ],
    phases: list[Any],
    *,
    labels: Sequence[str] | None = None,
    progress_callback=None,
    fit_background_template: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
) -> AnalysisResult:
    normalized = [
        (p.radial, p.intensity, p.sigma)
        if isinstance(p, IntegrationResult1D) else p
        for p in patterns
    ]
    payload = fit_sequence(
        normalized,
        phases,
        plan.config,
        sequential=plan.sequential,
        labels=labels,
        progress_callback=progress_callback,
        fit_background_template=fit_background_template,
    )
    return AnalysisResult(kind="phase_fit", payload=payload, provenance={"plan": _plan_dict(plan)})


@dataclass(frozen=True, slots=True)
class Sin2PsiPlan:
    q_range: tuple[float, float]
    chi_centers: tuple[float, ...] | None = None
    chi_width: float = 5.0
    n_sectors: int | None = None
    chi_range: tuple[float, float] | None = None
    model: str = "pseudovoigt"
    background: str = "linear"
    sigma_init: float | None = None
    sigma_bounds: tuple[float, float] | None = None
    center_bounds_delta: float | None = None
    E: float | None = None
    nu: float | None = None


def run_sin2psi(plan: Sin2PsiPlan, result2d: IntegrationResult2D) -> AnalysisResult:
    payload = sin2psi_analysis(
        result2d,
        q_range=plan.q_range,
        chi_centers=None if plan.chi_centers is None else list(plan.chi_centers),
        chi_width=plan.chi_width,
        n_sectors=plan.n_sectors,
        chi_range=plan.chi_range,
        model=plan.model,
        background=plan.background,
        sigma_init=plan.sigma_init,
        sigma_bounds=plan.sigma_bounds,
        center_bounds_delta=plan.center_bounds_delta,
        E=plan.E,
        nu=plan.nu,
    )
    return AnalysisResult(kind="sin2psi", payload=payload, provenance={"plan": _plan_dict(plan)})


@dataclass(frozen=True, slots=True)
class StrainPlan:
    """One frame's strain analysis (STRAIN-ANALYSIS-128): the sectors, the per-sector peak fit, the sectors the user
    left out (by their signed χ centre, in degrees, so a batch leaves out the same sector in every frame), the d0
    policy (a ``D0Reference``, ``"psi_star"`` or None), the reflection's elastic constants and the optical material
    for the refraction check. Only equibiaxial stress is offered; uniaxial stress waits for a geometry model."""

    q_range: tuple[float, float]
    chi_range: tuple[float, float] | None = None
    chi_centers: tuple[float, ...] | None = None
    chi_width: float = 5.0
    n_sectors: int | None = None
    branches: tuple[int, ...] = (1,)
    min_finite_fraction: float = 0.5
    model: str = "pseudovoigt"
    background: str = "linear"
    sigma_init: float | None = None
    sigma_bounds: tuple[float, float] | None = None
    center_bounds_delta: float | None = None
    min_height_sigma: float = 5.0
    excluded_chi: tuple[float, ...] = ()
    d0: Any = None
    elastic: Any = None
    stress_state: str = "equibiaxial"
    material: str | None = None
    density_kg_m3: float | None = None


#: The refraction notice of a map whose q was refracted when it was reduced (GI-CORRECTIONS-1222: never twice).
REFRACTION_ALREADY_CORRECTED = ("refraction not estimated: this map's grazing-incidence record says its q was "
                                "refracted when it was reduced, or cannot be read")


def run_strain(plan: StrainPlan, result2d: IntegrationResult2D, *, incident_angle_deg: float | None = None,
               energy_eV: float | None = None, refracted: bool = False) -> AnalysisResult:
    """The strain analysis of one GI fiber map; missing refraction context is explicitly apparent/unknown, and a map
    already refracted at reduction (``refracted``) gets no second estimate."""
    from xrd_tools.analysis.axis_units import require_inverse_angstrom
    from xrd_tools.analysis.strain import (
        RefractionEstimate, StrainAnalysisResult, fit_strain_sectors, refraction_estimate, strain_regression,
        strain_sectors,
    )

    require_inverse_angstrom(result2d.unit)
    sectors = strain_sectors(
        result2d, chi_centers=plan.chi_centers, chi_width=plan.chi_width, n_sectors=plan.n_sectors,
        chi_range=plan.chi_range, branches=plan.branches, min_finite_fraction=plan.min_finite_fraction,
        q_range=plan.q_range)
    points = fit_strain_sectors(
        sectors, plan.q_range, model=plan.model, background=plan.background, sigma_init=plan.sigma_init,
        sigma_bounds=plan.sigma_bounds, center_bounds_delta=plan.center_bounds_delta,
        min_height_sigma=plan.min_height_sigma)
    if plan.excluded_chi:
        points = tuple(
            replace(point, excluded="left out by you")
            if point.excluded is None and point.sector is not None
            and any(abs(point.sector.chi_center - chi) < 1e-6 for chi in plan.excluded_chi) else point
            for point in points)
    usable = [point for point in points if point.excluded is None]
    fit = strain_regression(usable, d0=plan.d0, elastic=plan.elastic, stress_state=plan.stress_state)
    branch_fits = {}
    observed_branches = sorted({point.branch for point in usable})
    for branch in observed_branches:
        side = [point for point in usable if point.branch == branch]
        if len(observed_branches) > 1 and len(side) >= 3:
            try:
                branch_fits[branch] = strain_regression(side)
            except ValueError:
                pass
    missing = [name for name, value in (("incidence", incident_angle_deg), ("energy", energy_eV)) if value is None]
    refraction = RefractionEstimate(None, True, None, None,
                                   "refraction unknown: missing " + " and ".join(missing) + "; stress is apparent")
    if refracted:
        refraction = RefractionEstimate(None, False, None, None, REFRACTION_ALREADY_CORRECTED)
    elif incident_angle_deg is not None and energy_eV is not None:
        refraction = refraction_estimate(
            points, fit, incident_angle_deg=incident_angle_deg, energy_eV=energy_eV, material=plan.material,
            density_kg_m3=plan.density_kg_m3)
    payload = StrainAnalysisResult(sectors, points, fit, branch_fits, refraction)
    return AnalysisResult(kind="strain", payload=payload, provenance={
        "plan": _plan_dict(plan), "incident_angle_deg": incident_angle_deg, "energy_eV": energy_eV,
        "sigma_recorded": result2d.sigma is not None, "refracted_source": bool(refracted)})


def make_phase_fitter(
    result: IntegrationResult1D | tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray | None],
    **kwargs: Any,
) -> PhaseFitter:
    """Convenience factory that accepts either an IntegrationResult1D or arrays."""

    from xrd_tools.analysis.fitting import PhaseFitter

    if isinstance(result, IntegrationResult1D):
        return PhaseFitter(result.radial, result.intensity, result.sigma, **kwargs)
    return PhaseFitter(*result, **kwargs)


def _recorded_transmission_divisors(source: FrameSource, labels: Sequence[int], plan) -> np.ndarray:
    """Each frame's divisor under a foil choice naming a recorded transmission column (NORMALIZATION-TRANSM-1229):
    a frame whose scan records it is divided by its transm (read by its exact name, from the frame itself, never a
    composite's padded arrays), the others by their foil codes; the monitor and exposure as the foil-only rule reads
    them. Each kind of frame is one ``frame_divisors`` call, so each keeps the shared refusal order."""
    names_for_frame = source_column_names(source)
    frame_metadata = getattr(source, "metadata_for", None)
    recorded: list[int] = []
    values: list[float] = []
    for position, label in enumerate(labels):
        metadata = (frame_metadata(int(label)) if callable(frame_metadata)
                    else source.frame_for(int(label)).metadata) or {}
        if frame_records_transmission(names_for_frame(int(label)), metadata, plan.transmission_key):
            recorded.append(position)
            values.append(float(metadata[plan.transmission_key]))
    taken = set(recorded)
    coded = [position for position in range(len(labels)) if position not in taken]
    monitor = None if plan.monitor_key is None else _metadata_series(source, labels, plan.monitor_key)
    exposure = None if plan.exposure_key is None else _metadata_series(source, labels, plan.exposure_key)
    divisors = np.empty(len(labels), dtype=np.float64)
    for rows, factor in ((coded, None), (recorded, values)):
        if not rows:
            continue
        index = np.asarray(rows, dtype=np.intp)
        divisors[index] = frame_divisors(
            len(rows), monitor=None if monitor is None else monitor[index],
            exposure=None if exposure is None else exposure[index],
            **(dict(foil=_metadata_series(source, [labels[row] for row in rows], plan.foil_key),
                    absorption_lengths=plan.absorption_lengths) if factor is None
               else dict(transmission=np.asarray(factor, dtype=np.float64))))
    divisors.setflags(write=False)
    return divisors


def _metadata_series(source: FrameSource, labels: Sequence[int], key: str | None) -> np.ndarray:
    if key is None:
        raise ValueError("metadata key must not be None")
    motors = getattr(source, "motors", None)
    if motors and key in motors:
        values = np.asarray(motors[key], dtype=float)
        if values.shape[0] == len(getattr(source, "frame_indices")):
            row_of = {int(label): i for i, label in enumerate(source.frame_indices)}
            return np.asarray([values[row_of[int(label)]] for label in labels], dtype=float)
    frame_for = getattr(source, "frame_for", None)
    metadata_for = getattr(source, "metadata_for", None)
    out: list[float] = []
    for label in labels:
        metadata = None
        if callable(metadata_for):
            metadata = metadata_for(int(label))
        elif callable(frame_for):
            metadata = frame_for(int(label)).metadata
        if metadata is None:
            metadata = {}
        value = _metadata_get_case_insensitive(metadata, key)
        if value is None:
            raise KeyError(f"frame {label} has no metadata key {key!r}")
        out.append(float(value))
    return np.asarray(out, dtype=float)


def _metadata_get_case_insensitive(metadata: Any, key: str) -> Any:
    if key in metadata:
        return metadata[key]
    key_lower = str(key).lower()
    for candidate, value in dict(metadata).items():
        if str(candidate).lower() == key_lower:
            return value
    return None


def _plan_dict(plan: Any) -> dict[str, Any]:
    if is_dataclass(plan):
        return _json_safe(asdict(plan))
    return _json_safe(plan)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if is_dataclass(value):
        return _json_safe(asdict(value))
    try:
        json.dumps(value)
    except TypeError:
        return repr(value)
    return value


# ---------------------------------------------------------------------------
# ROI statistics (rectangular ROIs reduced over a scan's RAW frames)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RoiStatsPlan:
    """Reduce one or more :class:`RoiSpec` rectangles over a scan's raw frames.

    ``background`` (optional) is combined with each signal ROI per
    ``background_op`` off the background *density* (mean per valid bg pixel), so
    both ``"subtract"`` and ``"divide"`` stay area-scaled for the ``sum`` reducer.
    ``x_key`` picks a scan_data/metadata column for the x-axis (else frame
    label).  ``mask`` is a static detector mask (beamstop / bad module,
    :class:`~xrd_tools.core.scan.MaskSpec` or a bool/flat-index array) excluded
    from every ROI — the SAME mask the reducer applies, so ROI stats and the
    reduction agree (§6.3).  ``mask_saturation`` opts into the dtype-ceiling
    saturation mask (the uint32 dummy + non-finite are always excluded)."""

    rois: tuple[RoiSpec, ...] = ()
    background: RoiSpec | None = None
    background_op: str = "subtract"        # "subtract" | "divide"
    reducer: str = "mean"                  # mean | sum | max | min | std
    x_key: str | None = None
    mask: Any = None                       # static detector MaskSpec / array
    mask_saturation: bool = False
    frame_indices: tuple[int, ...] | None = None


@dataclass
class RoiStatsResult:
    """Per-frame ROI series — one ``{frame -> value}`` column per ROI."""

    x: np.ndarray
    x_label: str
    series: dict[str, np.ndarray]          # roi name -> stat per frame
    frames: np.ndarray
    valid_counts: dict[str, np.ndarray]    # roi name -> valid-pixel count per frame
    diagnostics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RoiSignal:
    """One signal ROI carrying its OWN reducer + optional paired background.

    The per-ROI generalization of :class:`RoiStatsPlan` (which shares a single
    reducer/background across every ROI): each signal owns its column ``name``,
    its ``reducer``, and an optional ``background`` ROI combined per
    ``background_op`` off the background density (``"subtract"`` and ``"divide"``
    are both area-scaled for ``sum``).  Drive a sequence of these with
    :func:`run_roi_signals`."""

    roi: RoiSpec
    reducer: str = "mean"                  # mean | sum | max | min | std
    background: RoiSpec | None = None
    background_op: str = "subtract"        # "subtract" | "divide"
    name: str = ""


def _combine_background(value, n_valid, reducer, background_op, bkg_mean):
    """Combine a signal ROI value with its background, both ops keyed off the
    background **density** ``bkg_mean`` (mean per valid bg pixel) so they are
    area-consistent: for the ``sum`` reducer the background is scaled by the
    signal ROI's valid-pixel count (a small bg box and a large one give the same
    per-pixel correction).  ``subtract`` → ``value - scaled``; ``divide`` →
    ``value / scaled``."""
    if bkg_mean is None or not np.isfinite(bkg_mean):
        # No usable background: subtract is a no-op; divide is undefined.
        return value if background_op == "subtract" else float("nan")
    scaled = bkg_mean * n_valid if reducer == "sum" else bkg_mean
    if background_op == "divide":
        return value / scaled if scaled != 0 else float("nan")
    return value - scaled


def _dedup_names(names):
    """Disambiguate colliding resolved ROI names (append ``_2``, ``_3``, …) so
    the per-ROI series dict never collapses two signals onto one key — which
    would interleave their values into one wrong-length array.  Mirrors the
    GUI's ``_unique_col_name`` so a headless caller is protected too."""
    seen = set()
    out = []
    for name in names:
        candidate = name
        k = 2
        while candidate in seen:
            candidate = f"{name}_{k}"
            k += 1
        seen.add(candidate)
        out.append(candidate)
    return out


def _resolve_static_mask(mask, shape):
    """Resolve a static detector mask (``MaskSpec`` / bool 2-D / flat-index
    array) to a bool array of ``shape`` (True = exclude), or ``None`` if absent /
    unresolvable.  Warn-don't-crash: a shape mismatch logs and yields ``None`` so
    a bad mask never aborts the whole scan."""
    if mask is None:
        return None
    try:
        spec = mask if hasattr(mask, "to_bool") else MaskSpec(mask)
        return np.asarray(spec.to_bool(tuple(shape)), dtype=bool)
    except Exception:
        logger.warning("ROI stats: could not resolve the static mask to %s; "
                       "ignoring it", tuple(shape), exc_info=True)
        return None


def _reduce_signal(img, mask, signal):
    """Reduce one :class:`RoiSignal` over a single (mask-computed) image →
    ``(value, n_valid)``, applying its optional background.  Both subtract and
    divide use the background DENSITY (mean over valid bg pixels), so a sum
    reducer stays area-scaled for either op."""
    val, n_valid = roi_reduce(img, signal.roi, mask=mask, reducer=signal.reducer)
    if signal.background is None:
        return val, n_valid
    bkg_mean, _ = roi_reduce(img, signal.background, mask=mask, reducer="mean")
    val = _combine_background(val, n_valid, signal.reducer,
                              signal.background_op, bkg_mean)
    return val, n_valid


def _recorded_saturation(source, label, cache):
    """The saturation the frame's own file records (a NeXus/Eiger container's, a PILATUS header's), read once
    per file, or None: its data type's rule. ROI has no calibration, so no documented counter limit."""
    from xrd_tools.core.invalid import saturation_count
    from xrd_tools.io.image import read_detector_image_layout
    try:
        path = source.frame_for(label).source_path
    except Exception:  # noqa: BLE001 - a source without locators keeps the data type's rule
        return None
    if path is None or str(path).lower().endswith(".raw"):
        return None
    key = str(path)
    if key not in cache:
        try:
            cache[key] = saturation_count(read_detector_image_layout(path).saturation)
        except Exception:  # noqa: BLE001 - an unreadable header keeps the data type's rule
            cache[key] = None
    return cache[key]


def run_roi_signals(
    signals,
    source,
    *,
    x_key: str | None = None,
    mask: Any = None,
    mask_saturation: bool = False,
    frame_indices=None,
    on_progress=None,
    on_frame=None,
    should_cancel=None,
) -> AnalysisResult:
    """Reduce a sequence of :class:`RoiSignal`s (each with its OWN reducer +
    optional background) over each raw frame of ``source`` into per-frame
    series — the per-ROI generalization of :func:`run_roi_stats`, with optional
    streaming hooks mirroring :func:`xrd_tools.analysis.runner.run_batch`.

    One pass over the frames (the dominant I/O cost) reduces every signal, so N
    ROIs do not load each frame N times.  ``on_frame(frame_index, {name:
    value})`` fires after each frame; ``on_progress(done, total)`` after each;
    ``should_cancel()`` is polled BEFORE each frame (returning True stops early —
    the result then covers only the frames processed so far).  All default
    ``None`` ⇒ a plain blocking run.  An unreadable raw frame records NaN + a
    diagnostic (warn, never crash).  Returns ``AnalysisResult(kind="roi_stats",
    payload=RoiStatsResult)``."""
    src = ensure_frame_source(source)
    signals = tuple(signals) or (RoiSignal(RoiSpec.full_frame()),)
    names = _dedup_names(
        [sig.name or sig.roi.name or f"roi{i}" for i, sig in enumerate(signals)])
    all_frames = [int(f) for f in
                  (src.frame_indices if frame_indices is None else frame_indices)]
    series: dict[str, list] = {n: [] for n in names}
    counts: dict[str, list] = {n: [] for n in names}
    no_raw: list[int] = []
    done_frames: list[int] = []
    total = len(all_frames)
    cancelled = False
    static_mask = None          # resolved lazily on the first frame (uniform shape)
    mask_resolution_attempted = False
    mask_resolved = False
    recorded: dict = {}         # each source file's recorded saturation, read once (decision 39)

    for done, f in enumerate(all_frames, start=1):
        if should_cancel is not None and should_cancel():
            cancelled = True
            break
        try:
            img = np.asarray(src.load_frame(f))
        except Exception:
            row = {}
            for n in names:
                series[n].append(float("nan"))
                counts[n].append(0)
                row[n] = float("nan")
            no_raw.append(f)
        else:
            if mask is not None and not mask_resolution_attempted:
                mask_resolution_attempted = True
                static_mask = _resolve_static_mask(mask, img.shape)
                mask_resolved = static_mask is not None
            frame_mask = invalid_pixel_mask(
                img, mask_saturation=mask_saturation,
                saturation=_recorded_saturation(src, f, recorded) if mask_saturation else None)
            if static_mask is not None and static_mask.shape == img.shape:
                frame_mask = frame_mask | static_mask
            row = {}
            for sig, n in zip(signals, names):
                val, n_valid = _reduce_signal(img, frame_mask, sig)
                series[n].append(val)
                counts[n].append(n_valid)
                row[n] = val
        done_frames.append(f)
        if on_frame is not None:
            on_frame(f, row)
        if on_progress is not None:
            on_progress(done, total)

    x_label = "frame"
    x = np.asarray(done_frames, dtype=float)
    if x_key:
        try:
            x = _metadata_series(src, done_frames, x_key)
            x_label = x_key
        except (KeyError, ValueError, TypeError):
            pass  # a frame lacked the key -> fall back to frame labels

    payload = RoiStatsResult(
        x=np.asarray(x, dtype=float), x_label=x_label,
        series={n: np.asarray(v, dtype=float) for n, v in series.items()},
        frames=np.asarray(done_frames),
        valid_counts={n: np.asarray(v) for n, v in counts.items()},
        diagnostics={
            "no_raw_frames": no_raw,
            "cancelled": cancelled,
            "mask_resolution_attempted": mask_resolution_attempted,
            "mask_resolved": mask_resolved,
        },
    )
    return AnalysisResult(
        kind="roi_stats", payload=payload,
        provenance={"signals": [_json_safe(asdict(s)) for s in signals]})


def run_roi_stats(plan: RoiStatsPlan, source) -> AnalysisResult:
    """Reduce ``plan.rois`` over each raw frame of ``source`` into per-frame
    series.  An unreadable raw frame records NaN + a diagnostic (warn, never
    crash).  ``x`` is ``plan.x_key`` aligned to the frames, else the frame
    labels.  Returns ``AnalysisResult(kind="roi_stats", payload=RoiStatsResult)``.

    A thin wrapper that maps the plan's SHARED reducer/background onto per-ROI
    :class:`RoiSignal`s and delegates to :func:`run_roi_signals`."""
    rois = plan.rois or (RoiSpec.full_frame(),)
    signals = tuple(
        RoiSignal(roi=roi, reducer=plan.reducer, background=plan.background,
                  background_op=plan.background_op, name=roi.name or f"roi{i}")
        for i, roi in enumerate(rois))
    result = run_roi_signals(
        signals, source, x_key=plan.x_key, mask=plan.mask,
        mask_saturation=plan.mask_saturation, frame_indices=plan.frame_indices)
    # Preserve the original provenance (the plan dict) for back-compat.
    return AnalysisResult(kind=result.kind, payload=result.payload,
                          provenance={"plan": _plan_dict(plan)})


__all__ = [
    "AnalysisResult",
    "PeakFitPlan",
    "PhaseFitPlan",
    "RSMPlan",
    "RoiSignal",
    "RoiStatsPlan",
    "RoiStatsResult",
    "Sin2PsiPlan",
    "StitchPlan",
    "make_phase_fitter",
    "run_peak_fit",
    "run_phase_fit",
    "run_roi_signals",
    "run_roi_stats",
    "run_rsm",
    "run_sin2psi",
    "run_stitch",
]
