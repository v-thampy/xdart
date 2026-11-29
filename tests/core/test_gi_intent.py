"""GI-CORRECTIONS-1222 stage 2b-1: the GI correction spec as Run intent, identity and per-target binding.

Frozen oracle rows (DESIGN.md v2.1, section 10), their intent halves: L3 (an inactive or Standard-geometry spec is
kept as authored but is no Run science), I13 (the RunIntent/profile/session round trip), O6 (the typed reference
energy binds once per target from its admitted acquisition energy; the 1 eV boundary uses the admitted energy in eV).
The record halves (persisted bindings, Append resume, the label-indexed group) are stage 2b-2.
"""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from xrd_tools.session import RunIntentProfileError, dump_run_intent_profile, load_run_intent_profile
from xrd_tools.session.run_configuration import GIIntent, RunIntent

E0 = 10000.0
CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)


def _material(delta, beta, *, energy=E0, policy="literal"):
    from xrd_tools.corrections.optics import OpticalMaterial
    return OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=None if policy == "acquisition" else energy,
                           energy_policy=policy)


def _spec(*, active=True, policy="literal", energy=E0, **kw):
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    values = dict(film=_material(*CXRO_HFO2, energy=energy, policy=policy), film_thickness_m=20e-9,
                  substrate=_material(*CXRO_SI, energy=energy, policy=policy), footprint=Footprint("off"),
                  fresnel=active, absorption=active)
    values.update(kw)
    return GICorrections(**values)


def _intent(spec=None, *, grazing=True) -> RunIntent:
    return RunIntent(
        processing_mode="Int 1D + 2D",
        bai_1d_args={"npt": 40, "unit": "q_A^-1"},
        bai_2d_args={"npt_rad": 30, "npt_azim": 24},
        gi=GIIntent(enabled=grazing, incidence_motor="Manual", th_val=0.2, mode_1d="q_oop", mode_2d="qip_qoop"),
        gi_corrections=spec,
    )


def _signed(frozen):
    assets = {"poni_values": None, "poni_detector_config_json": None, "poni_sha256": None, "mask_sha256": None}
    return {**frozen.as_provenance(), "accepted_scientific_assets": assets}


def _append_identity(frozen):
    from xdart.gui.tabs.scattering.adapters.dynamic_output import _science_projection
    from xrd_tools.io.append import science_fingerprint
    projection = _science_projection(frozen, _signed(frozen))
    return projection, science_fingerprint(projection)


def _selection(energy=E0):
    from xrd_tools.core.energy import energy_eV_to_wavelength_m
    return {"source": "metadata", "source_energy_eV": energy, "calibration_energy_eV": energy,
            "fitted_energy_offset_eV": 0.0, "energy_eV": energy, "wavelength_m": energy_eV_to_wavelength_m(energy),
            "disagreement": False}


# ---------------------------------------------------------------------------- L3: inactive is no science

def test_l3_an_inactive_authored_spec_is_kept_but_is_no_run_science():
    inactive = _spec(active=False)
    assert not inactive.active
    plain, kept = _intent().freeze(), _intent(inactive).freeze()
    assert kept.gi_corrections == inactive and kept.effective_gi_corrections is None
    assert kept.fingerprint == plain.fingerprint
    assert kept.as_provenance() == plain.as_provenance() and "gi_corrections" not in kept.as_provenance()
    assert _append_identity(kept) == _append_identity(plain)
    # the profile and the session (which saves the profile) keep the authored values, inactive ones included
    document = json.loads(dump_run_intent_profile(_intent(inactive)))
    assert document["intent"]["gi_corrections"] == inactive.to_dict()
    assert load_run_intent_profile(json.dumps(document)).gi_corrections == inactive
    assert RunIntent.from_frozen(kept).gi_corrections == inactive
    assert _intent(inactive).clone_candidate().gi_corrections == inactive
    # no spec authored: the profile is the earlier one, without the key
    assert "gi_corrections" not in json.loads(dump_run_intent_profile(_intent()))["intent"]


def test_l3_inactive_finite_values_are_kept_but_are_no_run_science():
    """F (DESIGN §5, stage 3): a beam height, sample length and profile under the Unbounded or Off model are authored
    inactive values: the profile, the session and a candidate keep them; the fingerprint, the provenance, the Append
    identity and the reduction plan see only the effective spec."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.session.readiness import native_int_reduction_plan
    unbounded = GICorrections(footprint=Footprint("unbounded", beam_height_m=5e-5, sample_length_m=0.02,
                                                  profile="gaussian"))
    plain = GICorrections(footprint=Footprint("unbounded"))
    kept, science = _intent(unbounded).freeze(), _intent(plain).freeze()
    assert kept.gi_corrections == unbounded and kept.effective_gi_corrections == plain
    assert kept.fingerprint == science.fingerprint and kept.as_provenance() == science.as_provenance()
    assert _append_identity(kept) == _append_identity(science)
    assert native_int_reduction_plan(kept, energy_selection=_selection()).gi_corrections == plain
    document = json.loads(dump_run_intent_profile(_intent(unbounded)))
    assert document["intent"]["gi_corrections"] == unbounded.to_dict()
    assert load_run_intent_profile(json.dumps(document)).gi_corrections == unbounded
    assert RunIntent.from_frozen(kept).gi_corrections == unbounded
    # Off with finite values only: an inactive spec, kept, and no science at all
    off = GICorrections(footprint=Footprint("off", beam_height_m=5e-5, sample_length_m=0.02))
    frozen = _intent(off).freeze()
    assert not off.active and frozen.gi_corrections == off and frozen.effective_gi_corrections is None
    assert frozen.fingerprint == _intent().freeze().fingerprint
    assert load_run_intent_profile(dump_run_intent_profile(_intent(off))).gi_corrections == off


def test_l3_standard_geometry_has_no_gi_correction_science():
    from xrd_tools.session.readiness import native_int_reduction_plan
    active = _spec()
    standard, plain = _intent(active, grazing=False).freeze(), _intent(grazing=False).freeze()
    assert standard.gi_corrections == active and standard.effective_gi_corrections is None
    assert standard.fingerprint == plain.fingerprint and standard.as_provenance() == plain.as_provenance()
    plan = native_int_reduction_plan(standard, energy_selection=_selection())
    assert plan.gi is None and plan.gi_corrections is None
    # re-enabling grazing restores the authored spec as science
    assert _intent(active).freeze().effective_gi_corrections == active


# ---------------------------------------------------------------------------- I13: intent, profile, session

def test_i13_an_active_spec_is_run_science_and_round_trips():
    active = _spec()
    frozen, plain = _intent(active).freeze(), _intent().freeze()
    assert frozen.effective_gi_corrections == active
    assert frozen.fingerprint != plain.fingerprint
    provenance = frozen.as_provenance()
    assert provenance["gi_corrections"] == active.to_dict()
    projection, identity = _append_identity(frozen)
    assert projection["gi_corrections"] == active.to_dict() and identity != _append_identity(plain)[1]
    text = dump_run_intent_profile(_intent(active))
    restored = load_run_intent_profile(text)
    assert restored.gi_corrections == active
    assert restored.freeze().fingerprint == frozen.fingerprint
    assert dump_run_intent_profile(restored) == text
    # a marked record decodes strictly: a missing flag, an unmarked dict or a wrong type refuses
    document = json.loads(text)
    for broken in ({k: v for k, v in active.to_dict().items() if k != "refraction"},
                   {k: v for k, v in active.to_dict().items() if k not in ("schema", "version")},
                   {**active.to_dict(), "fresnel": 1}):
        document["intent"]["gi_corrections"] = broken
        with pytest.raises(RunIntentProfileError, match="gi_corrections"):
            load_run_intent_profile(json.dumps(document))
    with pytest.raises(TypeError, match="gi_corrections"):
        _intent(active.to_dict())


# ---------------------------------------------------------------------------- O6: one binding per target

def test_o6_energy_policies_have_separate_identities():
    default = _intent(_spec(policy="acquisition")).freeze()
    literal = _intent(_spec(energy=E0)).freeze()
    other = _intent(_spec(energy=E0 + 500.0)).freeze()
    prints = {default.fingerprint, literal.fingerprint, other.fingerprint}
    assert len(prints) == 3
    assert len({_append_identity(item)[1] for item in (default, literal, other)}) == 3
    # the shared identity holds the authored policy, never a target's bound energy
    assert default.as_provenance()["gi_corrections"]["film"]["reference_energy_eV"] is None


def test_o6_the_default_binds_once_per_target_from_its_admitted_energy():
    from xrd_tools.corrections.optics import OpticalInputError
    from xrd_tools.session.readiness import native_int_reduction_plan
    frozen = _intent(_spec(policy="acquisition")).freeze()
    first = native_int_reduction_plan(frozen, energy_selection=_selection(E0)).gi_corrections
    second = native_int_reduction_plan(frozen, energy_selection=_selection(E0 + 900.0)).gi_corrections
    assert (first.film.reference_energy_eV, first.substrate.reference_energy_eV) == (E0, E0)
    assert (second.film.reference_energy_eV, second.substrate.reference_energy_eV) == (E0 + 900.0, E0 + 900.0)
    assert first.unbound() == second.unbound() == frozen.effective_gi_corrections
    # Append resume reuses the target's saved binding even where the grown selection's energy differs
    resumed = native_int_reduction_plan(frozen, energy_selection=_selection(E0 + 0.6), gi_binding=first)
    assert resumed.gi_corrections == first
    with pytest.raises(OpticalInputError, match="saved GI corrections differ"):
        native_int_reduction_plan(frozen, energy_selection=_selection(E0),
                                  gi_binding=_spec(energy=E0, fresnel=False, absorption=False, refraction=True))
    with pytest.raises(OpticalInputError, match="energy"):
        native_int_reduction_plan(frozen, energy_selection={**_selection(), "energy_eV": None})
    # a caller that only names or displays outputs binds nothing
    assert native_int_reduction_plan(frozen).gi_corrections == frozen.effective_gi_corrections
    # a literal reference energy is authored: it never rebinds
    literal = _intent(_spec(energy=E0 + 250.0)).freeze()
    bound = native_int_reduction_plan(literal, energy_selection=_selection(E0)).gi_corrections
    assert bound == literal.effective_gi_corrections


def test_o6_the_one_ev_boundary_uses_the_admitted_energy():
    from xrd_tools.core.containers import PONI
    from xrd_tools.core.energy import energy_eV_to_wavelength_m
    from xrd_tools.integrate.calibration import poni_to_integrator
    from xrd_tools.reduction import Frame, GIMode, Integration1DPlan, ReductionPlan, Scan, run_reduction
    energies = [E0, E0 + 1.0, E0 + 2.0]
    poni = PONI(dist=0.15, poni1=0.012, poni2=0.04, wavelength=energy_eV_to_wavelength_m(E0), detector="Pilatus100k")
    rng = np.random.default_rng(5)
    frames = [Frame(i, image=rng.poisson(50, (195, 487)).astype(float), metadata={"th": 0.2}) for i in range(3)]
    selection = {**_selection(E0), "frame_labels": [0, 1, 2], "frame_energies_eV": energies}
    plan = ReductionPlan(integration_1d=Integration1DPlan(npt=40, unit="q_A^-1", radial_range=(0.0, 3.0)),
                         gi=GIMode(incidence_motor="th", mode_1d="q_oop", mode_2d="qip_qoop", method="no"),
                         gi_corrections=_spec(), extra={"energy_selection": selection})

    def scan(labels):
        return Scan("gi", [frames[i] for i in labels], poni=poni, integrator=poni_to_integrator(poni))
    reduced = run_reduction(plan, scan((0, 1)), executor=1)
    assert not reduced.failed, reduced.error
    # each frame records its admitted energy itself, not a wavelength round trip of it
    assert [reduced.frames[label].gi_corrections["energy_eV"] for label in (0, 1)] == [E0, E0 + 1.0]
    with pytest.raises(ValueError, match="eV"):
        run_reduction(plan, scan((2,)), executor=1)


def test_an_active_spec_without_grazing_geometry_refuses():
    from xrd_tools.reduction import Integration1DPlan, ReductionPlan
    with pytest.raises(ValueError, match="grazing-incidence geometry"):
        ReductionPlan(integration_1d=Integration1DPlan(npt=40, unit="q_A^-1"), gi_corrections=_spec())
    # an inactive spec stays exactly no spec, with or without grazing geometry
    assert ReductionPlan(integration_1d=Integration1DPlan(npt=40, unit="q_A^-1"),
                         gi_corrections=_spec(active=False)).gi_corrections is None
    assert replace(ReductionPlan(integration_1d=Integration1DPlan(npt=40)), extra={}).gi_corrections is None
