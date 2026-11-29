"""GI-CORRECTIONS-1222 2b-3: the session's memory plan funds each worker's GI correction terms (DESIGN.md "Memory").

The per-worker bytes come from measured builds (probes/s2b3/terms_memory_v2.py); a footprint-only spec has no maps and
funds nothing; a Run without corrections keeps its earlier resource identity, recipe and Average payload (P).
"""
from __future__ import annotations

import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from xrd_tools.session.policy import SessionResourceRequirements, requirements_from, resolve_session_policy

E0 = 12398.4198  # eV at 1 Angstrom
CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)
#: The parent's requirement terms, in order (0b3cd71a)
PARENT_TERMS = ("height", "width", "native_itemsize", "background_bytes", "modes_1d", "modes_2d", "npt_1d", "npt_rad",
                "npt_azim", "sigma_1d", "sigma_2d", "resolver_background_bytes", "worker_background_bytes",
                "background_binding_bytes", "source_auxiliary_bytes")


def _material(delta, beta):
    from xrd_tools.corrections.optics import OpticalMaterial
    return OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=E0)


def _spec(kind):
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    if kind == "substrate":
        return GICorrections(film=_material(*CXRO_HFO2), film_thickness_m=20e-9, substrate=_material(*CXRO_SI),
                             fresnel=True, absorption=True)
    if kind == "single":
        return GICorrections(film=_material(*CXRO_HFO2), fresnel=True, absorption=True)
    if kind == "footprint":
        return GICorrections(footprint=Footprint("unbounded"))
    raise AssertionError(kind)


def _plan(spec=None):
    from xrd_tools.reduction import GIMode, Integration1DPlan, Integration2DPlan, ReductionPlan
    values = dict(integration_1d=Integration1DPlan(npt=200, unit="qip_A^-1"),
                  integration_2d=Integration2DPlan(npt_rad=100, npt_azim=90, unit="qip_A^-1"),
                  gi=GIMode(incident_angle=0.2, mode_1d="q_ip", mode_2d="qip_qoop"),
                  extra={"enabled_modes_1d": ("q_ip",), "enabled_modes_2d": ("qip_qoop",)})
    if spec is not None:
        values["gi_corrections"] = spec
    return ReductionPlan(**values)


def _requirements(plan, shape=(3072, 3072)):
    return requirements_from(SimpleNamespace(frame_shape=shape, dtype=np.dtype("<u4")), plan)


@pytest.mark.parametrize("kind", ["substrate", "single"])
def test_an_optical_spec_funds_its_terms_for_every_worker(kind):
    from xrd_tools.session.policy import _categories, _tunables
    spec = _spec(kind)
    plain, corrected = _requirements(_plan()), _requirements(_plan(spec))
    funded = spec.worker_memory_bytes(3072, 3072)
    assert corrected.gi_correction_bytes == funded > 0 and plain.gi_correction_bytes == 0
    counts = {"workers": 3, "reduction_inflight": 3, "queue_depth": 2, "owner_block_bytes": 0, "staging_items": 1,
              "record_items": 1, "record_heavy_items": 1, "publication_items": 1, "publication_heavy_items": 1,
              "thumbnail_items": 1}
    before, after = _categories(plain, counts), _categories(corrected, counts)
    assert after["worker"] - before["worker"] == 3 * funded
    assert {k: v for k, v in after.items() if k != "worker"} == {k: v for k, v in before.items() if k != "worker"}
    assert _tunables(corrected)["workers"][1] - _tunables(plain)["workers"][1] == funded
    assert corrected.fingerprint != plain.fingerprint
    # granted workers shrink to what the envelope holds with the terms, never below one
    small = resolve_session_policy(corrected, envelope_bytes=6 << 30, requested_workers=8, env={}).allocation
    large = resolve_session_policy(plain, envelope_bytes=6 << 30, requested_workers=8, env={}).allocation
    assert 1 <= small.workers <= large.workers and small.assigned_bytes <= small.envelope_bytes


def test_a_substrate_block_costs_more_than_a_single_interface_one():
    """The linked film-on-substrate field evaluates more terms per pixel; its block transient dominates a 1 Mpixel
    frame, while a 9 Mpixel one is ruled by the exit-angle phase for both."""
    substrate, single = _spec("substrate"), _spec("single")
    assert substrate.worker_memory_bytes(1043, 981) > 3 * single.worker_memory_bytes(1043, 981)
    assert substrate.worker_memory_bytes(3072, 3072) >= single.worker_memory_bytes(3072, 3072) == 36 * 3072 * 3072


def test_a_footprint_only_spec_funds_nothing():
    plain, footprint = _requirements(_plan()), _requirements(_plan(_spec("footprint")))
    assert footprint.gi_correction_bytes == 0 and footprint.fingerprint == plain.fingerprint


@pytest.mark.parametrize(("kind", "detector"), [("substrate", "Pilatus1M"), ("single", "Pilatus1M"),
                                               ("single", "Pilatus2M")])
def test_the_funded_bytes_cover_a_measured_build_and_what_a_worker_holds(kind, detector, monkeypatch):
    """A real terms build at a pose the integrator has not seen, and the composed flat from a float32 user flat with
    the entry held: both stay within the funded bytes. On a 1 Mpixel detector (four blocks) the field phase binds; on
    a single-interface 2.5 Mpixel one the exit-angle phase does."""
    import pyFAI.units as U
    from xrd_tools.core.containers import PONI
    from xrd_tools.corrections.grazing import corrected_weight_faults, gi_frame_terms
    from xrd_tools.integrate.calibration import poni_to_integrator
    from xrd_tools.integrate.gid import _fiber_from_integrator
    ai = poni_to_integrator(PONI(dist=0.25, poni1=0.0, poni2=0.084 if detector == "Pilatus1M" else 0.127,
                                 wavelength=1.0e-10, detector=detector))
    shape = tuple(ai.detector.shape)
    spec = _spec(kind)
    fi = _fiber_from_integrator(ai, incident_angle=0.15, tilt_angle=0.0, sample_orientation=1)
    gi_frame_terms(spec, fi, theta_deg=0.15, tilt_deg=0.0, sample_orientation=1, shape=shape)  # pyFAI's pixel arrays
    theta = 0.2
    unit = U.get_unit_fiber("qoop_A^-1", incident_angle=np.radians(theta), tilt_angle=0.0, sample_orientation=1)
    fi.reset_integrator(np.radians(theta), 0.0, 1)
    q_oop = np.asarray(fi.array_from_unit(shape, "center", unit), dtype=np.float64)
    # pyFAI's serialised read is its own (the integrator reserve); the worker receives a fresh q_oop array, which the
    # build frees before its field phase
    monkeypatch.setattr(fi, "reset_integrator", lambda *a, **k: None)
    monkeypatch.setattr(fi, "array_from_unit", lambda *a, **k: q_oop.copy())
    tracemalloc.start()
    try:
        terms = gi_frame_terms(spec, fi, theta_deg=theta, tilt_deg=0.0, sample_orientation=1, shape=shape)
        build = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    del q_oop
    assert np.count_nonzero(~terms.horizon) > 0.9 * terms.horizon.size  # the field is evaluated almost everywhere
    user_flat = np.random.default_rng(3).uniform(0.9, 1.1, shape).astype(np.float32)
    tracemalloc.start()
    try:
        composed = np.asarray(user_flat, dtype=np.float64) * terms.optical
        faults = corrected_weight_faults(user_flat, composed)
        held = terms.optical.nbytes + terms.horizon.nbytes + tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    del composed, faults
    funded = spec.worker_memory_bytes(*shape)
    assert max(build, held) <= funded, (build, held, funded)
    assert funded <= 1.5 * max(build, held), (build, held, funded)  # and not grossly above what it measures


def test_reintegrate_keeps_a_corrected_allocation_through_its_saved_recipe():
    from xrd_tools.reduction.reintegrate import _allocation_recipe, _policy
    corrected = _requirements(_plan(_spec("substrate")), shape=(195, 487))
    allocation = resolve_session_policy(corrected, envelope_bytes=8 << 30, env={}).allocation
    recipe = _allocation_recipe(allocation)
    assert recipe["requirements"]["gi_correction_bytes"] == corrected.gi_correction_bytes > 0
    restored = _policy(corrected, {"version": 1, "kind": "explicit", "allocation": recipe}).allocation
    assert restored.requirements.fingerprint == corrected.fingerprint
    assert dict(restored.categories) == dict(allocation.categories)


def test_an_uncorrected_run_keeps_its_resource_identity_recipe_and_average_payload():
    """P: without corrections the requirement terms, the fingerprint, Reintegrate's saved recipe and Average's
    allocation payload are the parent's, term for term."""
    from xrd_tools.reduction.average import _allocation_payload
    from xrd_tools.reduction.reintegrate import _allocation_recipe
    from xrd_tools.reduction import GIMode, Integration1DPlan, Integration2DPlan, ReductionPlan
    plan = ReductionPlan(integration_1d=Integration1DPlan(npt=200, unit="qip_A^-1"),
                         integration_2d=Integration2DPlan(npt_rad=100, npt_azim=90, unit="qip_A^-1"),
                         gi=GIMode(incident_angle=0.2, mode_1d="q_ip", mode_2d="qip_qoop"),
                         extra={"enabled_modes_1d": ("q_ip",), "enabled_modes_2d": ("qip_qoop",)})
    requirements = requirements_from(SimpleNamespace(frame_shape=(195, 487), dtype=np.dtype("<u4")), plan)
    assert requirements.fingerprint == tuple(getattr(requirements, name) for name in PARENT_TERMS[:-1])
    allocation = resolve_session_policy(requirements, envelope_bytes=8 << 30, env={}).allocation
    assert tuple(_allocation_recipe(allocation)["requirements"]) == PARENT_TERMS[:-1]
    assert tuple(_allocation_payload(allocation)["requirements"]) == PARENT_TERMS
    point = SessionResourceRequirements(195, 487, 8, modes_1d=1, npt_1d=24, source_auxiliary_bytes=8 * 195 * 487)
    assert point.fingerprint == tuple(getattr(point, name) for name in PARENT_TERMS)


@pytest.mark.parametrize("optical", [True, False])
def test_a_refracted_integration_stays_within_the_funded_bytes(optical):
    """Stage 4: a refracted total-q integration at a pose the integrator has not seen needs at most what a measured
    one does plus a few bytes per pixel (pyFAI's fiber path holds |q|' and chi_GI'); beside what the worker holds (the
    entry, or the horizon alone) it stays within the funded bytes."""
    from dataclasses import replace

    from xrd_tools.core.containers import PONI
    from xrd_tools.corrections.grazing import GICorrections
    from xrd_tools.integrate.calibration import poni_to_integrator
    from xrd_tools.integrate.gid import _fiber_from_integrator, integrate_gi_polar_1d
    ai = poni_to_integrator(PONI(dist=0.25, poni1=0.0, poni2=0.084, wavelength=1.0e-10, detector="Pilatus1M"))
    shape = tuple(ai.detector.shape)
    pixels = shape[0] * shape[1]
    image = np.random.default_rng(5).poisson(50, shape).astype(np.float32)
    mask = np.zeros(shape, dtype=bool)
    mask[: shape[0] // 3] = True
    peaks = {}
    for which, refraction in (("measured", None), ("refracted", (1.51052745e-05, 1.90960441e-06))):
        fi = _fiber_from_integrator(ai, incident_angle=0.2 + (0.01 if refraction else 0.0), tilt_angle=0.0,
                                    sample_orientation=1)
        tracemalloc.start()
        try:
            integrate_gi_polar_1d(image, fi, npt=500, unit="q_A^-1", radial_range=(0.1, 3.0), mask=mask,
                                  refraction=refraction, method="cython")
            peaks[which] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    extra = peaks["refracted"] - peaks["measured"]
    spec = _spec("single") if optical else GICorrections(film=_spec("single").film)
    spec = replace(spec, refraction=True)
    held = (14 if optical else 1) * pixels  # the held entry (horizon, G, composed flat), or the horizon alone
    assert 0 < extra <= 10 * pixels, extra / pixels
    assert held + extra <= spec.worker_memory_bytes(*shape)


def test_the_specular_check_stays_within_its_funded_bytes(monkeypatch):
    """Stage 5: the reduction's specular check on a 1 Mpixel frame builds nothing detector-sized (its masks on the
    window, the predicted pixel solved on the flat detector's plane) and, searching the detector whole as for a
    distorted one, holds one block at a time: both peak within the bytes a specular-only spec funds, which are not
    zero though it evaluates no exit angle."""
    from types import SimpleNamespace

    from xrd_tools.core.containers import PONI
    from xrd_tools.corrections import specular
    from xrd_tools.corrections.grazing import GICorrections
    from xrd_tools.integrate.calibration import poni_to_integrator
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.reduction.core import _gi_specular
    ai = poni_to_integrator(PONI(dist=0.25, poni1=0.0, poni2=0.084, wavelength=1.0e-10, detector="Pilatus1M"))
    shape = tuple(ai.detector.shape)
    raw = np.random.default_rng(9).poisson(30, shape).astype(np.uint32)
    fi = _fiber_from_integrator(ai, incident_angle=0.5, tilt_angle=0.0, sample_orientation=1)
    _ = fi.detector.mask  # pyFAI's cached detector mask belongs to the integrator, as for every integration
    spec = GICorrections(specular_check=True)
    plan = SimpleNamespace(saturation=None, gi=SimpleNamespace(tilt_angle=0.0, sample_orientation=1))
    peaks = {}
    for path in ("plane", "search"):
        if path == "search":
            monkeypatch.setattr(specular, "_nearest_on_plane", lambda *a, **k: False)
        tracemalloc.start()
        try:
            _gi_specular(raw, fi, plan, None, 0.5)
            peaks[path] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peaks["plane"] < 1 << 20, peaks  # nothing detector-sized: under 1 MiB on 1 Mpixel
    peak = max(peaks.values())
    assert 0 < peak <= spec.worker_memory_bytes(*shape), (peaks, spec.worker_memory_bytes(*shape))
    # beside an optical or refracted spec's held terms (the check runs after the frame's integrations, while the
    # worker still holds them) its bytes add to theirs (a pin of the composition: at detector sizes the exit-angle
    # build binds either way)
    from dataclasses import replace
    pixels = shape[0] * shape[1]
    for base, held in ((_spec("single"), 14 * pixels), (GICorrections(film=_spec("single").film, refraction=True),
                                                         pixels)):
        assert held + peak <= replace(base, specular_check=True).worker_memory_bytes(*shape), base


@pytest.mark.parametrize("mode_1d, mode_2d", [("q_total", "q_chi"), ("q_oop", "qip_qoop"), ("q_ip", "qip_qoop"),
                                              ("exit_angle", "exit_angles"), ("chi_gi", "q_chi")])
@pytest.mark.parametrize("corrected", [False, True], ids=["uncorrected", "optics"])
def test_choice4_a_gi_worker_keeps_its_three_pose_free_centres_within_the_integrator_reserve(mode_1d, mode_2d,
                                                                                            corrected, monkeypatch):
    """Choice 4 (Codex: "Agree, provided their residency is accounted for"): across a pose reset a GI worker keeps only
    pyFAI's 2theta, q and chi centres, 8 B a pixel each, and with the arrays pyFAI caches at that pose (cos-incidence,
    solid angle, the pose's fiber centres; q_oop with optics) it holds at most eight float64 arrays a pixel at a pose
    boundary (here 48 B with optics on total q and q-chi): 604 MB on a 3072 x 3072 detector, inside the 1 GiB
    integrator reserve the memory plan funds for each worker, where pyFAI's cached arrays are counted (``grazing.py``'s
    memory note; measured on Combi4's 9.4 Mpixel, uncorrected: the three centres 226 MB, 377 MB in all, no engine)."""
    from tests.core.test_gi_int_stack import _plan, _reduced, _scan, _spec as optics
    from xrd_tools.integrate import _fiber
    from xrd_tools.session.policy import INTEGRATOR_RESERVE_BYTES
    seen = []
    reset = _fiber._XrdToolsFiberIntegrator.reset_integrator

    def logged(self, *args, **kwargs):
        before = self._cached_array
        reset(self, *args, **kwargs)
        if self._cached_array is not before:  # a new pose: what survived it, and what the pose had cached
            pixels = int(np.prod(self.detector.shape))
            held = sum(int(getattr(value, "nbytes", 0)) for value in before.values())
            seen.append((frozenset(self._cached_array) & set(_fiber._POSE_FREE_CENTRES), held / pixels))
    monkeypatch.setattr(_fiber._XrdToolsFiberIntegrator, "reset_integrator", logged)
    _reduced(_plan(mode_1d, mode_2d, gi_corrections=optics() if corrected else None), _scan((0.2, 0.25)))
    assert seen
    for kept, held_per_pixel in seen:
        assert kept <= {"2th_center", "q_center", "chi_center"}, kept
        assert held_per_pixel <= 64.0, held_per_pixel
    assert 64 * 3072 * 3072 <= 0.6 * INTEGRATOR_RESERVE_BYTES
