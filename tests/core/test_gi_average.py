"""GI-CORRECTIONS-1222 2b-3, I7: the corrected Average (DESIGN.md "Replay" and row I7).

Average keeps its finite-contributor mean, its first-valid representative energy and its 0.1 % metadata tolerance.
It admits corrected contributors only when they share the applied incidence, and binds the one effective energy's
optics before it reduces the mean. The reference for the corrected mean is the same mean reduced with corrections off
and the factors composed by hand from the stage-1 kernels (as tests/core/test_gi_int_stack.py does).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import tifffile

SHAPE = (195, 487)
CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)
ENERGY_EV = 10000.0
THRESHOLD = 3000


def _spec(*, policy="acquisition", footprint="unbounded"):
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    reference = None if policy == "acquisition" else ENERGY_EV

    def typed(delta, beta):
        return OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=reference, energy_policy=policy)
    return GICorrections(film=typed(*CXRO_HFO2), film_thickness_m=20e-9, substrate=typed(*CXRO_SI),
                         footprint=Footprint(footprint), fresnel=True, absorption=True)


def _image(index: int) -> np.ndarray:
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    rng = np.random.default_rng(7 + index)
    return (60 + 30 * np.sin(xx / 9.0 + index) + 20 * np.cos(yy / 7.0) + rng.poisson(4, SHAPE)).astype(np.uint16)


def _series(root: Path, thetas, energies_kev, images=None):
    from xrd_tools.sources.selection import image_series_spec
    root.mkdir(parents=True, exist_ok=True)
    images = images or [_image(k) for k in range(len(thetas))]
    for k, (theta, energy) in enumerate(zip(thetas, energies_kev), 1):
        tifffile.imwrite(root / f"scan_{k:04d}.tif", images[k - 1])
        (root / f"scan_{k:04d}.txt").write_text(
            f"# Counters\nI0 = 1000\n# Motors\nth = {theta}, energy = {energy}\n"
            "User: gi, time: Mon Jan 15 10:30:00 2024  # Temp\n", newline="\n")
    return image_series_spec(root / "scan_0001.tif", metadata_format="txt"), images


def _calibration():
    from xrd_tools.session.experiment_state import CalibrationState, FactStatus, PoniValues
    return CalibrationState(PoniValues(0.15, 0.012, 0.04, 0.0, 0.0, 0.0, 1.0e-10), "Pilatus100k", {},
                            status=FactStatus.PRESENT)


def _plan(spec=None):
    from xrd_tools.reduction import GIMode, Integration1DPlan, ReductionPlan
    values = dict(integration_1d=Integration1DPlan(npt=40, unit="q_A^-1", radial_range=(0.5, 3.0), method="numpy"),
                  gi=GIMode(incidence_motor="th", mode_1d="q_total", mode_2d="qip_qoop", method="no"),
                  extra={"enabled_modes_1d": ("q_total",)}, threshold_max=THRESHOLD)
    if spec is not None:
        values["gi_corrections"] = spec
    return ReductionPlan(**values)


def _average(source, target, plan):
    from xrd_tools.reduction import AverageScanRecipe
    from xrd_tools.reduction import average as module
    runner = module.AverageScanRunner(AverageScanRecipe(source, target, plan, calibration=_calibration()))
    result = runner.start()
    assert runner.close() is result
    return result


def _said(result) -> str:
    return f"{result.disposition} {result.diagnostic_code} {result.diagnostic}"


def test_i7_a_corrected_average_is_the_corrected_finite_mean(tmp_path):
    """F: three frames at one incidence, a block of pixels over the threshold in the first only (two contributors
    there, three elsewhere): the corrected Average equals that finite mean reduced with G, the horizon and the
    footprint composed by hand at the one bound energy; its record holds label 1 with that binding."""
    import pyFAI.units as U
    from xrd_tools.core.containers import PONI
    from xrd_tools.corrections.grazing import film_field_factor, physical_exit_from_qoop, physical_incidence
    from xrd_tools.corrections.optics import optical_constants
    from xrd_tools.integrate.calibration import poni_to_integrator
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.io import get_1d, get_average_finite_counts
    from xrd_tools.io.gi_record import read_gi_record
    from xrd_tools.reduction import Frame, Scan, run_reduction
    images = [_image(k) for k in range(3)]
    images[0][40:60, 100:180] = 4000  # over the threshold: those pixels average the other two frames
    source, images = _series(tmp_path / "raw", (0.2, 0.2, 0.2), (10.0, 10.0, 10.0), images)
    result = _average(source, tmp_path / "sample.nexus", _plan(_spec()))
    assert result.disposition == "COMMITTED", _said(result)
    counts = get_average_finite_counts(result.target).values
    assert int(counts[50, 140]) == 2 and int(counts[0, 0]) == 3
    stack = np.stack([np.asarray(image, dtype=float) for image in images])
    stack[stack > THRESHOLD] = np.nan
    mean = np.nanmean(stack, axis=0)
    # the hand composition at the bound energy (10 keV), the shared incidence and the PONI geometry
    wavelength = 1.239841984e-6 / ENERGY_EV
    poni = PONI(dist=0.15, poni1=0.012, poni2=0.04, wavelength=wavelength, detector="Pilatus100k")
    integrator = poni_to_integrator(poni)
    theta = np.radians(0.2)
    fi = _fiber_from_integrator(integrator, incident_angle=0.2, tilt_angle=0.0, sample_orientation=1)
    unit = U.get_unit_fiber("qoop_A^-1", incident_angle=theta, tilt_angle=0.0, sample_orientation=1)
    fi.reset_integrator(theta, 0.0, 1)
    q_oop = np.asarray(fi.array_from_unit(SHAPE, "center", unit), dtype=float)
    exit_angle = physical_exit_from_qoop(q_oop, theta_rad=theta, tilt_rad=0.0, wavelength_m=wavelength)
    horizon = exit_angle <= 0.0
    spec = _spec()
    bound = spec.bound(ENERGY_EV)
    film = optical_constants(bound.film, ENERGY_EV)
    substrate = optical_constants(bound.substrate, ENERGY_EV)
    g = np.ones(SHAPE)
    g[~horizon] = film_field_factor(physical_incidence(theta, 0.0), exit_angle[~horizon], film=film,
                                    thickness_m=20e-9, substrate=substrate)
    from dataclasses import replace
    reference_plan = replace(_plan(), threshold_max=None, flat=g, mask=horizon)
    frame = Frame(1, image=mean, metadata={"th": 0.2})
    frame.normalization_factor = 1.0 / np.sin(theta)
    reference = run_reduction(reference_plan, Scan("ref", [frame], poni=poni, integrator=integrator), executor=1)
    assert not reference.failed, reference.error
    expected = np.asarray(reference.frames[1].result_1d.intensity)
    actual = np.asarray(get_1d(result.target, frame=1).intensity)
    assert np.array_equal(np.isnan(expected), np.isnan(actual))
    np.testing.assert_allclose(actual[~np.isnan(actual)], expected[~np.isnan(expected)], rtol=1e-6, atol=0)
    with h5py.File(result.target, "r") as handle:
        record = read_gi_record(handle["entry"])
    assert record.labels == (1,)
    assert record.spec.film.reference_energy_eV == ENERGY_EV and record.spec.unbound() == spec
    row = record.row(1)
    assert row["theta"] == 0.2 and row["energy"] == ENERGY_EV and row["footprint"] == pytest.approx(1 / np.sin(theta))


def test_i7_frames_at_different_incidences_refuse_only_when_corrected(tmp_path):
    """F: an Average otherwise admissible (two angles, averaged as before without corrections) refuses with
    corrections on, naming the motor and the two angles."""
    source, _images = _series(tmp_path / "raw", (0.2, 0.25), (10.0, 10.0))
    plain = _average(source, tmp_path / "plain.nexus", _plan())
    assert plain.disposition == "COMMITTED", _said(plain)
    corrected = _average(source, tmp_path / "corrected.nexus", _plan(_spec()))
    assert corrected.disposition != "COMMITTED"
    text = _said(corrected)
    assert "AVERAGE_GI_INCIDENCE_DIFFERS" in text and "th differs (0.2 and 0.25)" in text, text


def test_i7_one_effective_energy_binds_the_optics_before_reduction(tmp_path):
    """F: energies within the 0.1 % tolerance are one effective energy, the first valid one; the acquisition-default
    typed optics bind there before the reduction, and the record says so."""
    from xrd_tools.io.gi_record import read_gi_record
    source, _images = _series(tmp_path / "raw", (0.2, 0.2), (10.0, 10.005))
    result = _average(source, tmp_path / "sample.nexus", _plan(_spec()))
    assert result.disposition == "COMMITTED", _said(result)
    with h5py.File(result.target, "r") as handle:
        record = read_gi_record(handle["entry"])
    assert record.spec.film.reference_energy_eV == ENERGY_EV == record.spec.substrate.reference_energy_eV
    assert record.row(1)["energy"] == ENERGY_EV


@pytest.mark.parametrize("corrected", [False, True])
def test_i7_energies_beyond_the_tolerance_refuse_with_or_without_corrections(tmp_path, corrected):
    """P (uncorrected) and F (corrected): energies 1 % apart are no one effective energy; Average refuses as it
    did, before any correction is bound."""
    source, _images = _series(tmp_path / "raw", (0.2, 0.2), (10.0, 10.1))
    result = _average(source, tmp_path / "sample.nexus", _plan(_spec() if corrected else None))
    assert result.disposition != "COMMITTED"
    assert "energy" in _said(result).lower(), _said(result)


def test_i7_an_uncorrected_average_keeps_its_payloads(tmp_path):
    """P: without corrections the recipe's payload and its science payload have the parent's keys, so its science
    and version identities do not move."""
    from xrd_tools.reduction import AverageScanRecipe
    from xrd_tools.reduction import average as module
    source, _images = _series(tmp_path / "raw", (0.2, 0.2), (10.0, 10.0))
    recipe = AverageScanRecipe(source, tmp_path / "sample.nexus", _plan(), calibration=_calibration())
    assert set(module._recipe_payload(recipe)) == {
        "api_version", "source", "target", "entry", "source_base", "output_mode", "live_mode", "save_xye",
        "batch_mode", "integration_1d", "integration_2d", "integrator_gi", "threshold_min", "threshold_max",
        "mask_saturation", "reduction_extra", "calibration", "background", "numeric_metadata_keys",
        "invariant_metadata_keys", "envelope_bytes", "resource_requests", "resource_env"}
    science = module._science_payload(recipe, ("th",), ())
    assert "gi_corrections" not in science and "integrator_gi" in science


def test_i7_a_refracted_average_reduces_the_mean_as_a_refracted_run_does(tmp_path):
    """F (stage 4): with refraction on, the corrected Average equals the same refracted reduction of its frames'
    finite mean (refraction once, from raw, at the one bound energy), and its output records refracted coordinates."""
    from dataclasses import replace

    from xrd_tools.core.containers import PONI
    from xrd_tools.integrate.calibration import poni_to_integrator
    from xrd_tools.io import get_1d
    from xrd_tools.io.gi_record import read_applied_state
    from xrd_tools.reduction import Frame, Scan, run_reduction
    images = [_image(k) for k in range(3)]
    assert max(float(np.max(image)) for image in images) < THRESHOLD  # every pixel contributes: the plain mean
    source, images = _series(tmp_path / "raw", (0.2, 0.2, 0.2), (10.0, 10.0, 10.0), images)
    spec = replace(_spec(), refraction=True)
    result = _average(source, tmp_path / "sample.nexus", _plan(spec))
    assert result.disposition == "COMMITTED", _said(result)
    mean = np.mean(np.stack([np.asarray(image, dtype=float) for image in images]), axis=0)
    wavelength = 1.239841984e-6 / ENERGY_EV
    poni = PONI(dist=0.15, poni1=0.012, poni2=0.04, wavelength=wavelength, detector="Pilatus100k")
    reference = run_reduction(replace(_plan(spec.bound(ENERGY_EV)), threshold_max=None),
                              Scan("ref", [Frame(1, image=mean, metadata={"th": 0.2})], poni=poni,
                                   integrator=poni_to_integrator(poni)), executor=1)
    assert not reference.failed, reference.error
    expected = np.asarray(reference.frames[1].result_1d.intensity)
    actual = np.asarray(get_1d(result.target, frame=1).intensity)
    assert np.array_equal(np.isnan(expected), np.isnan(actual))
    np.testing.assert_allclose(actual[~np.isnan(actual)], expected[~np.isnan(expected)], rtol=1e-6, atol=0)
    with h5py.File(result.target, "r") as handle:
        assert read_applied_state(handle["entry/integrated_1d"])["coordinates"] == "refracted"
