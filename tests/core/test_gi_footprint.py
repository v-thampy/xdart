"""GI-CORRECTIONS-1222 stage 3 (C2b): the finite footprint (DESIGN §3.4, rows F1 and F2, and a P row).

A beam of height h at the sample lights a finite sample of length L: top-hat min(1/sin αi, L/h), Gaussian of FWHM h
erf(L sin αi √ln2 / h)/sin αi; L → ∞ gives 1/sin αi; αi → 0 gives L/h and 2√(ln2/π)·L/h; the top-hat crossover sits
at sin αi = h/L. The off and unbounded models keep their record and identity (literals captured at 447ed2d8).
"""
from __future__ import annotations

import hashlib
import math

import pytest

H, L = 100e-6, 10e-3  # 100 µm beam, 10 mm sample: crossover at sin αi = 0.01
ANGLES = (0.0731, 0.31, 0.5, 0.9, 1.7, 4.0)  # degrees, none at the crossover (0.57296°)


def _finite(profile="top_hat", height=H, length=L):
    from xrd_tools.corrections.grazing import Footprint
    return Footprint("finite", beam_height_m=height, sample_length_m=length, profile=profile)


def test_f1_the_closed_forms_and_both_limits():
    """F: each profile's factor is its closed form to 1e-12; a very long sample gives 1/sin αi; zero incidence gives
    the analytic limit, which an incidence just above zero approaches."""
    a = L * math.sqrt(math.log(2.0)) / H
    for degrees in ANGLES:
        alpha = math.radians(degrees)
        s = math.sin(alpha)
        assert _finite().factor(alpha) == pytest.approx(min(1.0 / s, L / H), rel=1e-12, abs=0)
        assert _finite("gaussian").factor(alpha) == pytest.approx(math.erf(a * s) / s, rel=1e-12, abs=0)
        for profile in ("top_hat", "gaussian"):
            assert _finite(profile, length=1e6).factor(alpha) == pytest.approx(1.0 / s, rel=1e-12, abs=0)
    assert _finite().factor(0.0) == L / H
    gaussian_limit = 2.0 * math.sqrt(math.log(2.0) / math.pi) * L / H
    assert _finite("gaussian").factor(0.0) == pytest.approx(gaussian_limit, rel=1e-12, abs=0)
    assert _finite("gaussian").factor(1e-9) == pytest.approx(gaussian_limit, rel=1e-12, abs=0)
    assert _finite().factor(1e-9) == L / H


def test_f1_the_top_hat_crossover_is_at_sin_alpha_h_over_l():
    """F: below sin αi = h/L the whole sample is lit (L/h); above it the strip lies on the sample (1/sin αi)."""
    crossover = math.asin(H / L)
    below, above = crossover * (1 - 1e-6), crossover * (1 + 1e-6)
    assert _finite().factor(below) == L / H
    assert _finite().factor(above) == pytest.approx(1.0 / math.sin(above), rel=1e-15)
    assert 1.0 / math.sin(above) < L / H


@pytest.mark.parametrize("height, length", [(None, L), (H, None), (0.0, L), (-H, L), (H, math.inf), (math.nan, L)])
def test_f2_the_finite_model_needs_a_positive_finite_height_and_length(height, length):
    """F: without a positive finite beam height and sample length the finite model is unavailable."""
    from xrd_tools.corrections.optics import OpticalInputError
    with pytest.raises(OpticalInputError, match="finite footprint needs"):
        _finite(height=height, length=length)


def test_f2_incidence_admission_by_model():
    """F: a negative or non-finite incidence refuses; the finite factor takes zero, which the unbounded one cannot;
    and a Run's terms admit zero for a finite-only spec, never with an optical factor or the unbounded model."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections, gi_frame_terms
    from xrd_tools.corrections.optics import OpticalInputError
    for bad in (-1e-4, math.nan, math.inf, math.pi / 2):
        with pytest.raises(OpticalInputError):
            _finite().factor(bad)
    with pytest.raises(OpticalInputError):
        Footprint("unbounded").factor(0.0)

    class _Fiber:  # the terms of a footprint-only spec read no pixel coordinate
        wavelength = 1.0e-10
    terms = gi_frame_terms(GICorrections(footprint=_finite()), _Fiber(), theta_deg=0.0, tilt_deg=0.0,
                           sample_orientation=1, shape=(4, 4))
    assert terms.footprint_factor == L / H and terms.horizon is None and terms.optical is None
    with pytest.raises(OpticalInputError, match="strictly between 0 and 90"):
        gi_frame_terms(GICorrections(footprint=Footprint("unbounded")), _Fiber(), theta_deg=0.0, tilt_deg=0.0,
                       sample_orientation=1, shape=(4, 4))


def test_f1_the_finite_spec_survives_its_record_form():
    """F: the finite footprint's parameters travel in the spec's record form (dict, digest) and back."""
    from xrd_tools.corrections.grazing import GICorrections
    spec = GICorrections(footprint=_finite("gaussian"))
    again = GICorrections.from_dict(spec.to_dict())
    assert again == spec and again.footprint.beam_height_m == H and again.footprint.profile == "gaussian"
    assert spec.digest() != GICorrections(footprint=_finite()).digest()


def test_p_the_off_and_unbounded_models_keep_their_record_and_identity():
    """P: an unbounded spec and an off-footprint spec with optics keep the dict, digest and frozen fingerprint
    captured before stage 3 (447ed2d8)."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    from xrd_tools.session.run_configuration import GIIntent, RunIntent
    film = OpticalMaterial(delta=1.51052745e-05, beta=1.90960441e-06, reference_energy_eV=10000.0,
                           energy_policy="literal")
    expected = {
        "unbounded": (GICorrections(footprint=Footprint("unbounded")),
                      "40163a9ed2129c66c715cff50f03329832015013eb24db724f0469e2f7285ca6",
                      "0f7335753aceea449e5c4790bcc23563d86cc16780bc544f83d5d18306e417ac"),
        "off with optics": (GICorrections(film=film, fresnel=True),
                            "3768b7e5847bb7f9bccd11bd16d5118945f5451f396b6a49243e2b5aad83e81d",
                            "6db403ab6914fb97737238b50c1e11d57248a7f1ba7d4cbf11dc20178054eab9"),
    }
    for name, (spec, digest, fingerprint) in expected.items():
        assert spec.to_dict()["footprint"] == {"model": spec.footprint.model, "beam_height_m": None,
                                               "sample_length_m": None, "profile": "top_hat"}, name
        assert spec.digest() == digest, name
        intent = RunIntent(processing_mode="Int 1D", bai_1d_args={"npt": 40, "unit": "q_A^-1"},
                           bai_2d_args={"npt_rad": 30, "npt_azim": 24},
                           gi=GIIntent(enabled=True, incidence_motor="Manual", th_val=0.2, mode_1d="q_oop",
                                       mode_2d="qip_qoop"), gi_corrections=spec)
        frozen = intent.clone_candidate().freeze(generation=1).fingerprint
        assert hashlib.sha256(repr(frozen).encode()).hexdigest() == fingerprint, name


def test_f2_inactive_finite_values_are_kept_but_join_no_identity():
    """F (DESIGN §5): a beam height, sample length or profile under another model is an authored inactive value. The
    spec keeps it through its record form (profile, session); the Run's science omits it, so the frozen fingerprint is
    the plain model's (the literal above) and the record's spec has none."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.session.run_configuration import GIIntent, RunIntent
    kept = GICorrections(footprint=Footprint("unbounded", beam_height_m=H, sample_length_m=L, profile="gaussian"))
    assert GICorrections.from_dict(kept.to_dict()) == kept
    assert kept.effective() == GICorrections(footprint=Footprint("unbounded"))
    finite = GICorrections(footprint=_finite("gaussian"))
    assert finite.effective() is finite
    intent = RunIntent(processing_mode="Int 1D", bai_1d_args={"npt": 40, "unit": "q_A^-1"},
                       bai_2d_args={"npt_rad": 30, "npt_azim": 24},
                       gi=GIIntent(enabled=True, incidence_motor="Manual", th_val=0.2, mode_1d="q_oop",
                                   mode_2d="qip_qoop"), gi_corrections=kept)
    frozen = intent.clone_candidate().freeze(generation=1)
    assert frozen.gi_corrections == kept  # the authored spec, as the session saves it
    assert frozen.effective_gi_corrections == GICorrections(footprint=Footprint("unbounded"))
    assert hashlib.sha256(repr(frozen.fingerprint).encode()).hexdigest() == (
        "0f7335753aceea449e5c4790bcc23563d86cc16780bc544f83d5d18306e417ac")
    from xrd_tools.corrections.optics import OpticalInputError
    with pytest.raises(OpticalInputError, match="finite footprint needs"):
        Footprint("unbounded", beam_height_m=-H)


@pytest.mark.parametrize("profile", ["top_hat", "gaussian"])
def test_f1_the_finite_factor_divides_each_frame(profile):
    """F: a finite footprint scales each frame's reduced 1-D and 2-D intensity by 1/f at its physical incidence (the
    closed form, written out), below and above the top-hat crossover (0.573°)."""
    from dataclasses import replace
    from tests.core.test_gi_int_stack import _arrays, _assert_same, _plan, _reduced, _scan
    from xrd_tools.corrections.grazing import GICorrections
    angles = (0.12, 0.31, 0.9)
    plan_off = _plan("q_oop", "qip_qoop")
    off = _reduced(plan_off, _scan(angles))
    on = _reduced(replace(plan_off, gi_corrections=GICorrections(footprint=_finite(profile))), _scan(angles))
    a = L * math.sqrt(math.log(2.0)) / H
    for index, angle in enumerate(angles):
        s = math.sin(math.radians(angle))
        factor = min(1.0 / s, L / H) if profile == "top_hat" else math.erf(a * s) / s
        expected = _arrays(off[index])
        assert any(math.isfinite(value) for value in expected["1d"].ravel())
        expected["1d"] = expected["1d"] / factor
        expected["2d"] = expected["2d"] / factor
        _assert_same(_arrays(on[index]), expected, rtol=1e-6)
