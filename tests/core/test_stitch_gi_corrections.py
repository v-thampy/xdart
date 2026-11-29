"""GI-CORRECTIONS-1222 stage 6 (milestone B; DESIGN v2.2 section 10, rows T1-T5): Int's GI corrections in Stitch.

T1's headless carrier: a GI Stitch's value (``StitchGI``) carries Int's ``GICorrections`` as effective science through
its identity, its record and both replays (the contributor decoder and the notebook operation replay); an uncorrected
GI Stitch keeps the identity, record and replay payload it had (P).
"""
from __future__ import annotations

from pathlib import Path

import pytest

CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)


def _spec(**changes):
    from dataclasses import replace

    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    spec = GICorrections(
        film=OpticalMaterial(delta=CXRO_HFO2[0], beta=CXRO_HFO2[1], reference_energy_eV=12400.0),
        film_thickness_m=20e-9,
        substrate=OpticalMaterial(delta=CXRO_SI[0], beta=CXRO_SI[1], reference_energy_eV=12400.0),
        footprint=Footprint("unbounded"), fresnel=True, absorption=True)
    return replace(spec, **changes) if changes else spec


def _gi(**changes):
    from xrd_tools.integrate.stitch_gi import StitchGI
    return StitchGI(cuts=("q_ip", "q_oop"), incidence_motor="eta", sample_orientation=2, **changes)


def test_t1_an_uncorrected_gi_stitch_keeps_its_identity_record_and_replay_payload():
    """P: without corrections the GI value's identity, record and notebook payload are the ones a GI Stitch had."""
    from xrd_tools.notebooks.operation_replay import _decode, _encode
    gi = _gi()
    assert getattr(gi, "corrections", None) is None
    assert gi.identity() == ("stitch-gi-v3", ("q_ip", "q_oop"), "eta", None, None, 0.0, 2,
                             (("mu", None), ("phi", None)), None, None)
    record = gi.to_provenance()
    assert "corrections" not in record and "corrections_digest" not in record
    payload = _encode(gi, Path("/project"))
    assert "corrections" not in payload["fields"]
    assert _decode(payload, Path("/project"), Path("/output")) == gi


def test_t1_the_corrections_join_the_identity_and_the_record_and_round_trip():
    """F: a corrected GI value's identity carries the spec's digest, its record the spec and digest, and the record
    decodes to the same value; a record whose spec does not match its digest refuses."""
    from xrd_tools.integrate.stitch_gi import StitchGI
    spec = _spec()
    gi = _gi(corrections=spec)
    assert gi.identity()[-1] == ("gi-corrections-v1", spec.digest())
    assert gi.identity() != _gi().identity()
    record = gi.to_provenance()
    assert record["corrections"] == spec.to_dict() and record["corrections_digest"] == spec.digest()
    assert StitchGI.from_provenance(record) == gi
    assert StitchGI.from_provenance(_gi().to_provenance()) == _gi()
    tampered = dict(record, corrections_digest="0" * 64)
    with pytest.raises(ValueError, match="digest"):
        StitchGI.from_provenance(tampered)


def test_t1_an_inactive_spec_is_no_correction_and_the_specular_check_is_int_s():
    """F: an inactive spec is held as no correction (the uncorrected identity); Int's specular check refuses."""
    from xrd_tools.corrections.grazing import GICorrections
    assert _gi(corrections=GICorrections()).corrections is None
    assert _gi(corrections=GICorrections()).identity() == _gi().identity()
    with pytest.raises(ValueError, match="specular"):
        _gi(corrections=_spec(specular_check=True))
    with pytest.raises(TypeError, match="GICorrections"):
        _gi(corrections=_spec().to_dict())


def test_t1_the_notebook_replay_round_trips_a_corrected_gi_stitch():
    """F: the notebook operation replay encodes the spec with its own schema and decodes the same corrected value."""
    from xrd_tools.notebooks.operation_replay import _decode, _encode
    gi = _gi(corrections=_spec())
    payload = _encode(gi, Path("/project"))
    assert payload["fields"]["corrections"] == {"$gi_corrections": _spec().to_dict()}
    assert _decode(payload, Path("/project"), Path("/output")) == gi
