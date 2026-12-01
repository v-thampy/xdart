"""Stage B's RSM calibration admission rows, through the existing geometry owner."""
from hashlib import sha256
import json
import os

import pytest

from tests.core.test_calibration_setup_rows_core import (
    _copied_preframe_data, _json, _provenance, _repin, _write_json,
    compatibility_pair,  # noqa: F401
)
from xrd_tools.analysis.module_transaction import MetadataColumnSelector
from xrd_tools.analysis.rsm_geometry_asset import (
    RSMGeometryAssetRefused, bind_rsm_member_geometry, capture_rsm_calibration_geometry,
    lower_rsm_effective_geometry,
)
from xrd_tools.integrate.stitch_calibration import xu_partner_path


def _capture(path):
    try:
        return capture_rsm_calibration_geometry(path.name, project_root=path.parent), ""
    except RSMGeometryAssetRefused as error:
        return None, f"{error.code}: {error}"


def _report(label, capture):
    receipt, reason = capture
    print(label, "accepted" if receipt is not None else reason)


@pytest.mark.parametrize("fault", ("missing-partner", "missing-link", "changed-primary", "changed-partner"))
def test_r9_named_primary_requires_verified_association(compatibility_pair, fault):
    _, primary = compatibility_pair
    partner = xu_partner_path(primary)
    link = _provenance(partner)
    if fault == "changed-primary":
        primary.write_text(json.dumps(_json(primary), indent=2), encoding="utf-8")
        _repin(primary)
    expected_partner = sha256(partner.read_bytes()).hexdigest()
    verified = _capture(primary)
    _report("R9 exact named pair", verified)

    if fault in ("missing-partner", "missing-link"):
        (partner if fault == "missing-partner" else link).unlink()
    else:
        changed = primary if fault == "changed-primary" else partner
        original = changed.read_bytes()
        stat = changed.stat()
        if changed == primary:
            # Change only JSON whitespace, so the failure belongs to the link, not the setup schema.
            position = original.index(b'": ') + len(b'":')
            replacement = original[:position] + b"\t" + original[position + 1:]
        else:
            marker = b'"validation_frame_count":'
            position = original.index(marker) + len(marker)
            digit = b"8" if original[position:position + 1] == b"9" else b"9"
            replacement = original[:position] + digit + original[position + 1:]
        changed.write_bytes(replacement)
        os.utime(changed, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        same_stat = (changed.stat().st_size, changed.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
        assert same_stat and changed.read_bytes() != original
        print(f"R9 {fault} new bytes, same size/mtime={same_stat}")

    named = _capture(primary)
    separate = _capture(partner)
    _report(f"R9 {fault} via named primary", named)
    _report(f"R9 {fault} via explicit XU", separate)
    assert verified[0].raw_sha256 == expected_partner
    assert (separate[0] is not None) == (fault != "missing-partner")
    assert named[0] is None, "RSM silently paired a calibration by basename"
    assert any(word in named[1].casefold() for word in ("partner", "pair", "xrayutilities"))
    assert named[1].casefold().count("save ") == 1
    if fault == "missing-partner":
        assert f"Select {partner.name}" not in named[1]
    else:
        assert any(word in named[1].casefold() for word in ("pin", "verified", "saved with", "made from"))
        assert f"Select {partner.name} directly" in named[1]


@pytest.mark.parametrize("fault", ("unsupported-version", "camera-conflict"))
def test_r5b_rsm_capture_refuses_a_bad_extension_on_a_verified_pair(compatibility_pair, fault):
    from pyFAI.goniometer import Goniometer

    _, primary = compatibility_pair
    document = _json(primary)
    block = document["xdart_setup"]
    if fault == "unsupported-version":
        block["version"] = 999
    else:
        block["camera"] = {"rows": "x-", "columns": "z+"}
    _write_json(primary, document)
    _repin(primary)
    legacy = Goniometer.sload(str(primary))
    print(f"R5b {fault} pyFAI detector={tuple(legacy.detector.shape)}")
    resolved = _capture(primary)
    _report(f"R5b {fault} RSM", resolved)
    explicit = _capture(xu_partner_path(primary))
    _report(f"R5b {fault} explicit independent XU", explicit)
    assert tuple(legacy.detector.shape) == (487, 195)
    assert explicit[0] is not None
    assert resolved[0] is None, f"RSM ignored {fault} in the primary setup"
    assert fault.split("-")[-1] in resolved[1].casefold() or "camera" in resolved[1].casefold()


@pytest.mark.parametrize("route", ("named-primary", "direct-xu"))
def test_r5b_rsm_refuses_a_malformed_instrument_in_legacy_provenance(compatibility_pair, route):
    primary, _ = compatibility_pair
    selected = primary if route == "named-primary" else xu_partner_path(primary)
    sidecar = _provenance(selected)
    provenance = _json(sidecar)
    provenance["instrument_geometry"] = False
    _write_json(sidecar, provenance)
    with pytest.raises(RSMGeometryAssetRefused, match="instrument"):
        capture_rsm_calibration_geometry(selected, project_root=selected.parent)


def test_r4a_rsm_keeps_the_paired_raw_frame_in_both_fit_eras(tmp_path):
    _copied_preframe_data(tmp_path)
    stem = "LaB6_11p27keV_dist_p33m_scan7"
    facts = []
    for suffix in ("", "_2"):
        primary = tmp_path / f"{stem}{suffix}.json"
        named, _ = _capture(primary)
        explicit, _ = _capture(xu_partner_path(primary))
        effective = lower_rsm_effective_geometry(named)
        fact = (named.raw_sha256 == explicit.raw_sha256, effective.diffractometer_projection.camera,
                (effective.detector_header.Nch1, effective.detector_header.Nch2))
        facts.append(fact)
        print(f"R4a turn era {suffix or 'original'} RSM partner identity, raw camera, shape={fact!r}")

    independent = tmp_path / "MG_gonio_object_5images.json"
    native_asset = _capture(independent)
    _report("R4a Scan 14 primary with the packaged independent asset beside it", native_asset)
    assert facts == [(True, ("x-", "z+"), (512, 1028))] * 2
    assert native_asset[0] is None and "no xrayutilities partner" in native_asset[1]


def test_r9_one_column_can_supply_two_distinct_occurrences_but_never_the_same_pair(compatibility_pair):
    _, primary = compatibility_pair
    geometry = lower_rsm_effective_geometry(_capture(primary)[0])
    remaining = tuple((role, MetadataColumnSelector(role)) for role in ("chi", "phi", "nu", "del"))
    one = ("mu", MetadataColumnSelector("axis", 0))
    valid = (one, ("eta", MetadataColumnSelector("axis", 1)), *remaining)
    identical = (one, ("eta", MetadataColumnSelector("axis", 0)), *remaining)
    admitted = bind_rsm_member_geometry(geometry, member_ordinal=0, motor_selectors=valid)
    selectors = tuple((role, selector.name, selector.occurrence) for role, selector in admitted.motor_selectors)
    print("R9 distinct column/occurrence pairs accepted", selectors)
    with pytest.raises(ValueError, match="occurrences must be unique") as refused:
        bind_rsm_member_geometry(geometry, member_ordinal=0, motor_selectors=identical)
    print("R9 same column/occurrence pair refused", str(refused.value))
    assert admitted.motor_selectors == valid
