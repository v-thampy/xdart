"""NORMALIZATION-TRANSM-1229: a scan that records its transmission (the newer filter controls' ``transm`` column) uses
it, frame by frame, as the transmission in Stitch's and RSM's two foil choices (the maintainer, 2026-12-07: "the transm
records the transmission. so in principle we should be able to simply scale the intensity by this value"; asked
whether xdart should use it automatically: "automatic").

- Foil transmission × exposure divides by transm × exposure; Monitor × foil transmission by monitor × transm.
- A scan without the column keeps its foil codes with the absorption values, exactly as before; Monitor and None are
  unchanged. When a scan records both, transm wins, and its foil column is never read.
- Each scan uses its own source, so a run may mix both kinds. A plan records the column only when one of its scans
  used it, so every other plan keeps the identity and provenance it had; a scan's recorded columns say which source
  it used.
- A transm that is not finite, positive and at most 1 is refused before any integration.
- A form without the column (one made before 1.2.29, or a notebook exported then) keeps the foil codes.

Synthetic fixtures; every value is invented.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from xrd_tools.analysis.module_transaction import MetadataColumnSelector, ModuleDisposition
from xrd_tools.analysis.rsm_operation import (
    RSMNormalizationMode,
    RSMNormalizationPolicy,
    RSMOperationRefused,
    rsm_normalization_divisors,
    rsm_output_current,
)
from xrd_tools.analysis.stitch_operation import (
    StitchFoilNormalization,
    read_stitch_contributor_view,
    run_stitch_operation,
    stitch_output_current,
)
from xrd_tools.core.scan import ScanFrame
from xrd_tools.io.analysis_artifact import AnalysisArtifactOverwrite
from xrd_tools.sources import MemoryFrameSource
from tests.core.test_beam_normalization import foil_to_factor

LENGTHS = (1.06, 3.04, 4.65, 9.5)
TRANSM = MetadataColumnSelector("transm", 0)
FOIL = MetadataColumnSelector("foil status", 0)
SECONDS = MetadataColumnSelector("Seconds", 0)
I0 = MetadataColumnSelector("I0", 0)


def _codes(code) -> float:
    """A foil code's transmission, as the notebook's ``foil_to_factor`` (bit for bit, ``test_beam_normalization``)."""
    return float(foil_to_factor(np.asarray([code], dtype=np.float64), LENGTHS)[0])


def _divisor(monitor, code, seconds, transm, choice, *, recorded=True) -> float:
    """A frame's divisor under a foil choice: its transm when it records one (and ``recorded``), else its codes'."""
    transmission = transm if transm is not None and recorded else _codes(code)
    return transmission * seconds if choice == "fe" else monitor * transmission


# --- the owner (corrections.normalization) ---

def test_the_owner_divides_by_a_recorded_transmission_as_by_the_foils():
    from xrd_tools.corrections.normalization import frame_divisors
    transmission, seconds, monitor = np.array([0.5, 0.125, 1.0]), np.array([2.0, 0.5, 3.0]), np.array([3.0, 5.0, 7.0])
    exposure = frame_divisors(3, transmission=transmission, exposure=seconds)
    assert exposure.tobytes() == (transmission * seconds).tobytes() and not exposure.flags.writeable
    assert frame_divisors(3, monitor=monitor, transmission=transmission).tobytes() == (monitor * transmission).tobytes()
    assert frame_divisors(3, transmission=transmission).tobytes() == transmission.tobytes()
    with pytest.raises(ValueError):  # one transmission per frame: the recorded one or the foils', never both
        frame_divisors(3, transmission=transmission, foil=np.zeros(3), absorption_lengths=LENGTHS)


@pytest.mark.parametrize("value", (np.nan, np.inf, 0.0, -0.25, 1.5))
def test_the_owner_refuses_a_transmission_not_finite_positive_and_at_most_one(value):
    from xrd_tools.corrections.normalization import BeamNormalizationRefused, frame_divisors
    with pytest.raises(BeamNormalizationRefused) as refused:
        frame_divisors(2, transmission=[1.0, value], exposure=[1.0, 1.0])
    assert refused.value.code == "TRANSMISSION_INVALID"
    assert str(refused.value) == "a recorded transmission must be finite, positive and at most 1"


def test_the_owner_keeps_its_refusal_order_with_a_recorded_transmission():
    from xrd_tools.corrections.normalization import BeamNormalizationRefused, frame_divisors
    bad = [0.5, 2.0]
    for arrays, code in ((dict(transmission=[0.5], exposure=[1.0, 1.0]), "NORMALIZATION_METADATA_SHAPE_INVALID"),
                         (dict(transmission=bad, exposure=[1.0, 0.0]), "EXPOSURE_INVALID"),
                         (dict(transmission=bad, monitor=[1.0, -1.0]), "INVALID_MONITOR_VALUE"),
                         (dict(transmission=bad, monitor=[1.0, 1.0]), "TRANSMISSION_INVALID")):
        with pytest.raises(BeamNormalizationRefused) as refused:
            frame_divisors(2, **arrays)
        assert refused.value.code == code, arrays


def test_a_scan_records_its_transmission_when_its_columns_name_transm_once():
    from xrd_tools.corrections.normalization import (
        TRANSMISSION_COLUMN, BeamNormalizationRefused, records_transmission)
    assert TRANSMISSION_COLUMN == "transm"
    assert records_transmission(("eta", "Seconds", "foil status", "filters", "transm", "corrdet", "maxpix"))
    assert not records_transmission(("eta", "Seconds", "foil status", "Transm", "filters"))
    with pytest.raises(BeamNormalizationRefused) as refused:  # which of two is the transmission is unknown
        records_transmission(("transm", "Seconds", "transm"))
    assert refused.value.code == "TRANSMISSION_COLUMN_AMBIGUOUS"


def test_the_status_names_each_scans_transmission_source_in_plain_words():
    from xrd_tools.corrections.normalization import transmission_sources
    assert transmission_sources((), ("scan 3",), "foil status") == ""  # no scan records transm: the status it had
    assert transmission_sources(("scan 1", "scan 2"), (), "foil status") == "Transmission from transm: scan 1, scan 2"
    assert transmission_sources(("scan 1",), ("scan 3",), "foil status") == (
        "Transmission from transm: scan 1; from the foil codes in foil status: scan 3")


def test_the_status_names_a_scans_file_or_entry_only_as_needed():
    """A SPEC scan is "scan N" (its later occurrence "scan N.2"), a NeXus member its entry; the source's name comes
    first only when another source has a member of the same words (review event 1)."""
    from xrd_tools.corrections.normalization import distinct_words, entry_words, scan_words
    assert [scan_words(key) for key in ("12.1", "12.2", "7")] == ["scan 12", "scan 12.2", "scan 7"]
    assert entry_words("entry0001") == "entry entry0001"
    assert distinct_words((("a", "scan 1"), ("a", "scan 2"))) == ("scan 1", "scan 2")
    assert distinct_words((("a", "scan 1"), ("b", "scan 1"), ("b", "scan 2"))) == ("a scan 1", "b scan 1", "scan 2")


def test_a_foil_choice_without_the_column_keeps_its_identity_and_records_literally():
    """The parent's anchor (a guard, green before 1.2.29): a foil choice that names no transmission column keeps the
    identity and records it had, value for value, so no implementation can move every identity alike."""
    from types import SimpleNamespace
    from xrd_tools.analysis.rsm_operation import _normalization_provenance
    from xrd_tools.analysis.stitch_operation import _foil_normalization_identity, _foil_normalization_record
    exposure = SimpleNamespace(foil_normalization=StitchFoilNormalization(FOIL, LENGTHS, SECONDS))
    monitor = SimpleNamespace(foil_normalization=StitchFoilNormalization(FOIL, LENGTHS))
    assert _foil_normalization_identity(exposure) == (
        ("beam-normalization-v1", "foil-transmission-exposure", ("foil status", 0), ("Seconds", 0), LENGTHS),)
    assert _foil_normalization_identity(monitor) == (
        ("beam-normalization-v1", "monitor-foil-transmission", ("foil status", 0), None, LENGTHS),)
    assert _foil_normalization_record(monitor) == {
        "mode": "monitor-foil-transmission", "foil_selector": {"name": "foil status", "occurrence": 0},
        "exposure_selector": None, "absorption_lengths": list(LENGTHS)}
    fe = RSMNormalizationPolicy(RSMNormalizationMode.FOIL_TRANSMISSION_EXPOSURE, FOIL, SECONDS, LENGTHS)
    mf = RSMNormalizationPolicy(RSMNormalizationMode.MONITOR_FOIL_TRANSMISSION, FOIL, None, LENGTHS,
                                monitor_selector=I0)
    assert fe._canonical_value() == (RSMNormalizationMode.FOIL_TRANSMISSION_EXPOSURE, ("foil status", 0),
                                     ("Seconds", 0), LENGTHS)
    assert mf._canonical_value() == (RSMNormalizationMode.MONITOR_FOIL_TRANSMISSION, ("foil status", 0), None,
                                     LENGTHS, ("I0", 0))
    assert _normalization_provenance(mf) == {
        "mode": "monitor-foil-transmission", "foil_selector": {"name": "foil status", "occurrence": 0},
        "exposure_selector": None, "absorption_lengths": list(LENGTHS),
        "placement": "conditioned-numerator-before-grid", "monitor_selector": {"name": "I0", "occurrence": 0}}


def test_the_transmission_column_is_named_only_under_a_foil_choice_and_apart_from_its_other_columns(tmp_path):
    """The field is the transmission of the two foil choices: never Monitor's or None's, never one of the choice's other
    columns, and one column per scan, read at its first occurrence."""
    fe, mf = RSMNormalizationMode.FOIL_TRANSMISSION_EXPOSURE, RSMNormalizationMode.MONITOR_FOIL_TRANSMISSION
    with pytest.raises(ValueError, match="takes no transmission selector"):
        RSMNormalizationPolicy(RSMNormalizationMode.MONITOR, None, None, (0.0, 0.0, 0.0, 0.0), monitor_selector=I0,
                               transmission_selector=TRANSM)
    for mode, foil, exposure, monitor in ((fe, TRANSM, SECONDS, None), (fe, FOIL, TRANSM, None),
                                          (mf, FOIL, None, TRANSM)):
        with pytest.raises(ValueError, match="^RSM normalization selectors must be distinct$"):
            RSMNormalizationPolicy(mode, foil, exposure, LENGTHS, monitor_selector=monitor,
                                   transmission_selector=TRANSM)
    for foil, exposure in ((TRANSM, SECONDS), (FOIL, TRANSM)):
        with pytest.raises(ValueError,
                           match="^the transmission column must be distinct from the foil and exposure columns$"):
            StitchFoilNormalization(foil, LENGTHS, exposure, transmission_selector=TRANSM)
    second = MetadataColumnSelector("transm", 1)
    with pytest.raises(ValueError, match="^the transmission column is read at its first occurrence$"):
        StitchFoilNormalization(FOIL, LENGTHS, SECONDS, transmission_selector=second)
    with pytest.raises(ValueError, match="^the transmission column is read at its first occurrence$"):
        RSMNormalizationPolicy(fe, FOIL, SECONDS, LENGTHS, transmission_selector=second)
    form = _choice(_transm_form(tmp_path, "multigeometry", scans="1"), "mf")
    with pytest.raises(ValueError, match="^the monitor and transmission columns must be distinct$"):
        _requests(replace(form, monitor_selector=TRANSM))


# --- Stitch's two backends, frame by frame (what the operation and the live preview call) ---

_FRAMES = ((3.0, 0.0, 2.0, 0.5),       # the new controls: foil status 0, transm
           (5.0, 1101.0, 0.5, 0.25),   # both recorded: transm wins
           (11.0, 20.0, 1.0, None))    # no transm: the foil codes


def _frame_metadata(index, choice, extra):
    monitor, code, seconds, transm = _FRAMES[index]
    metadata = {"I0": monitor, "foil status": code, "Seconds": seconds, **extra,
                "div": _divisor(monitor, code, seconds, transm, choice),
                "divC": _divisor(monitor, code, seconds, transm, choice, recorded=False)}
    return metadata if transm is None else {**metadata, "transm": transm}


def _backend_keys(choice, *, transmission=True):
    keys = (dict(foil_key="foil status", exposure_key="Seconds") if choice == "fe"
            else dict(monitor_key="I0", foil_key="foil status"))
    return {**keys, "absorption_lengths": LENGTHS, **(dict(transmission_key="transm") if transmission else {})}


def _pyfai(choice, drop=()):
    from xrd_tools.analysis import StitchPlan, run_stitch
    from xrd_tools.core.containers import PONI
    shape = (195, 487)
    poni = PONI(dist=0.2, poni1=shape[0] * 172e-6 / 2.0, poni2=shape[1] * 172e-6 / 2.0, rot1=0.0, rot2=0.0,
                rot3=0.0, wavelength=1.0e-10, detector="Pilatus100k")
    y, x = np.mgrid[:shape[0], :shape[1]]
    ring = 500.0 * np.exp(-((np.hypot(y - shape[0] / 2.0, x - shape[1] / 2.0) - 60.0) / 10.0) ** 2)
    frames = []
    for i in range(3):
        metadata = {key: value for key, value in _frame_metadata(i, choice, {"rot1": float(5 * i)}).items()
                    if (i, key) not in drop}
        frames.append(ScanFrame(i, image=ring + np.random.default_rng(i).poisson(3, size=shape), metadata=metadata))
    source = MemoryFrameSource(frames, name="transm")
    return lambda keys: run_stitch(StitchPlan(base_poni=poni, rot1_key="rot1", mode="1d", npt_1d=200, **keys), source)


def _xu(tmp_path, choice, drop=()):
    from xrd_tools.integrate.xu_stitch import run_xu_hist_stitch_1d
    from tests.core.test_xu_stitch import _receipt
    receipt = _receipt(tmp_path)
    rng = np.random.default_rng(5)
    frames = []
    for i, (delta, nu) in enumerate(((14.0, -10.0), (25.0, 20.0), (18.0, 5.0))):
        metadata = {key: value for key, value in _frame_metadata(i, choice, {"del": delta, "nu": nu}).items()
                    if (i, key) not in drop}
        frames.append(ScanFrame(i, image=rng.uniform(10, 50, (195, 1475)), metadata=metadata))
    source = MemoryFrameSource(frames)

    def run(keys):
        keys = dict(keys)
        return run_xu_hist_stitch_1d(receipt, source, frame_indices=(0, 1, 2), npt=48,
                                     monitor_key=keys.pop("monitor_key", None), max_frame_bytes=16 * 1024 * 1024,
                                     **keys)
    return run


@pytest.mark.parametrize("choice", ("fe", "mf"))
def test_on_pyfai_each_frame_takes_its_recorded_transmission_and_the_rest_their_foil_codes(choice):
    run = _pyfai(choice)
    np.testing.assert_array_equal(run(_backend_keys(choice)).payload.intensity,
                                  run(dict(monitor_key="div")).payload.intensity)


@pytest.mark.parametrize("choice", ("fe", "mf"))
def test_on_xrayutilities_each_frame_takes_its_recorded_transmission_and_the_rest_their_foil_codes(tmp_path, choice):
    run = _xu(tmp_path, choice)
    transm, column = run(_backend_keys(choice)), run(dict(monitor_key="div"))
    np.testing.assert_array_equal(transm.payload.intensity, column.payload.intensity)
    np.testing.assert_array_equal(transm.diagnostics.normalization, column.diagnostics.normalization)


@pytest.mark.parametrize("backend", ("pyfai", "xu"))
@pytest.mark.parametrize("choice", ("fe", "mf"))
def test_without_the_transmission_column_every_frame_keeps_its_foil_codes(tmp_path, backend, choice):
    """The parent's rule, unchanged: a backend given no transmission column divides every frame by its foil codes,
    transm or not (a plan made before 1.2.29 replays so)."""
    run = _pyfai(choice) if backend == "pyfai" else _xu(tmp_path, choice)
    np.testing.assert_array_equal(run(_backend_keys(choice, transmission=False)).payload.intensity,
                                  run(dict(monitor_key="divC")).payload.intensity)


@pytest.mark.parametrize("backend", ("pyfai", "xu"))
def test_a_frame_recording_transm_never_reads_its_foil_column(tmp_path, backend):
    """Frame 0 records transm and no foil status column at all."""
    drop = ((0, "foil status"),)
    run = _pyfai("fe", drop) if backend == "pyfai" else _xu(tmp_path, "fe", drop)
    np.testing.assert_array_equal(run(_backend_keys("fe")).payload.intensity,
                                  run(dict(monitor_key="div")).payload.intensity)


@pytest.mark.parametrize("backend", ("pyfai", "xu"))
def test_a_backend_refuses_a_transmission_above_one(tmp_path, backend):
    from xrd_tools.integrate.xu_stitch import XuStitchScienceRefused
    run = _pyfai("fe") if backend == "pyfai" else _xu(tmp_path, "fe")
    with pytest.raises((ValueError, XuStitchScienceRefused)) as refused:
        run(dict(_backend_keys("fe"), transmission_key="I0"))  # I0 as the transmission: 3 at frame 0
    assert "a recorded transmission must be finite, positive and at most 1" in str(refused.value)
    if backend == "xu":
        assert refused.value.code == "TRANSMISSION_INVALID"


# --- Stitch's operation: three scans, each its own source ---

_SCANS = {  # per frame: I0, foil status (None: no column), Seconds, transm (None: no column)
    1: ((3.0, 0.0, 2.0, 0.5), (5.0, 0.0, 0.5, 0.125)),      # the new controls: foil status 0, transm changing
    2: ((3.0, 1101.0, 2.0, 0.25), (5.0, 20.0, 0.5, 1.0)),   # both recorded: transm wins (1 is admitted)
    3: ((3.0, 1101.0, 2.0, None), (5.0, 20.0, 0.5, None)),  # no transm: its foil codes, as before
}


def _transm_form(root, backend, *, scans="3,[1,2,3]", rows=_SCANS):
    """The native Stitch fixture's three scans (scan 3 given scan 1's frames), each with a monitor before the foils
    (I0), its foil codes, its counting time and, for scans 1 and 2, transm; and as columns each frame's divisor under
    each foil choice (divFE, divMF) and under the foil codes alone (divCE, the rule before 1.2.29). A transm given as
    text (a token such as 1e400) is written as it is, and a divisor it makes non-finite as 1 (unread)."""
    from tests.core.test_stitch_operation import _native_form
    root.mkdir(parents=True, exist_ok=True)
    form = _native_form(root, backend, scans=scans)
    for source in Path(form.image_dir).glob("*scan1_*"):
        source.with_name(source.name.replace("scan1_", "scan3_")).write_bytes(source.read_bytes())
    spec, out, scan, row = Path(form.spec_path), [], None, 0
    for line in spec.read_text().splitlines():
        first = rows[scan][0] if scan else None
        if line.startswith("#S "):
            scan, row = int(line.split()[1]), 0
            out.append(line)
        elif line.startswith("#L "):
            names = ["I0", *(["foil status"] if first[1] is not None else []), "Seconds",
                     *(["transm"] if first[3] is not None else []), "divFE", "divMF", "divCE"]
            out.append(line + "  " + "  ".join(names))
            columns = len(names)
        elif line.startswith("#N "):
            out.append(line)  # replaced below, once the scan's columns are known
        elif line and (line[0].isdigit() or line[0] == "-"):
            monitor, code, seconds, transm = rows[scan][row]
            value = None if transm is None else float(transm)
            divisors = [_divisor(monitor, code, seconds, value, choice) for choice in ("fe", "mf")]
            cells = [monitor, *([code] if code is not None else []), seconds, *([transm] if transm is not None else []),
                     *(divisor if math.isfinite(divisor) else 1.0 for divisor in divisors),
                     1.0 if code is None else _divisor(monitor, code, seconds, None, "fe")]
            out.append(line + " " + " ".join(cell if isinstance(cell, str) else repr(float(cell)) for cell in cells))
            row += 1
            index = max(i for i, text in enumerate(out) if text.startswith("#N "))
            out[index] = f"#N {len(line.split()) + columns}"
        else:
            out.append(line)
    spec.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    return replace(form, overwrite=AnalysisArtifactOverwrite.REPLACE)


def _choice(form, choice, *, transmission=True):
    """A foil choice; ``transmission``: the form names the transmission column, as the pages' forms do from 1.2.29."""
    return replace(form, monitor_selector=None if choice == "fe" else I0,
                   foil_normalization=StitchFoilNormalization(
                       FOIL, LENGTHS, SECONDS if choice == "fe" else None,
                       **(dict(transmission_selector=TRANSM) if transmission else {})))


def _column(form, name):
    """Monitor: a column holding each frame's divisor."""
    return replace(form, monitor_selector=MetadataColumnSelector(name), foil_normalization=None)


def _fixed_transmission(spec):
    """Add a scan-start motor that must never substitute for a point column."""
    path = Path(spec)
    lines = [line + ("  transm" if line.startswith("#O0 ") else " 0.875" if line.startswith("#P0 ") else "")
             for line in path.read_text().splitlines()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _duplicate_transmission(spec):
    """Add another physical column with a different value under the same name."""
    path = Path(spec)
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("#N "):
            line = f"#N {int(line.split()[1]) + 1}"
        elif line.startswith("#L "):
            line += "  transm"
        elif line and (line[0].isdigit() or line[0] == "-"):
            line += " 0.875"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _requests(form):
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool
    return prepare_stitch_tool(form).requests


def _stitched(form):
    from xrd_tools.io.analysis_artifact import read_analysis_artifact
    results = []
    for request in _requests(form):
        result = run_stitch_operation(request)
        assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
        results.append((result, read_analysis_artifact(Path(request.module.output.target))))
    return results


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
@pytest.mark.parametrize("choice", ("fe", "mf"))
def test_each_stitched_scan_divides_by_its_own_transmission(tmp_path, backend, choice):
    """Scan 3 alone, and scans 1–3 as one result (a run mixing both kinds): each output equals the one whose monitor
    column holds each frame's divisor."""
    form = _transm_form(tmp_path / "transm", backend)
    _fixed_transmission(form.spec_path)
    transm = _stitched(_choice(form, choice))
    column = _stitched(_column(_transm_form(tmp_path / "column", backend), "divFE" if choice == "fe" else "divMF"))
    assert len(transm) == len(column) == 2
    for (_, made), (_, expected) in zip(transm, column, strict=True):
        for name in ("intensity", "coverage", "normalization"):
            np.testing.assert_array_equal(getattr(made, name), getattr(expected, name))


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_stitch_plan_records_the_column_only_when_one_of_its_scans_records_it(tmp_path, backend):
    from xrd_tools.analysis.stitch_operation import StitchOperationRequest, _REQUEST_FACTORY
    form = _transm_form(tmp_path, backend)
    _fixed_transmission(form.spec_path)

    def checked(request):
        return StitchOperationRequest(
            request.module, request.plan, request.manifest, request.provenance_json, _REQUEST_FACTORY)

    unnamed = _requests(_choice(form, "fe", transmission=False))
    assert checked(unnamed[1]).manifest.fingerprint == unnamed[1].manifest.fingerprint
    named = _requests(_choice(form, "fe"))
    # scan 3 records no transm: its plan, identity and provenance are the ones it had
    assert named[0].plan.foil_normalization.transmission_selector is None
    assert named[0].plan.fingerprint == unnamed[0].plan.fingerprint
    assert named[0].provenance_json == unnamed[0].provenance_json
    # scans 1 and 2 record it: the combined result's plan names the column, and its identity is another
    record = json.loads(named[1].provenance_json)["plan"]["foil_normalization"]
    assert record["transmission_selector"] == {"name": "transm", "occurrence": 0}
    assert "transmission_selector" not in json.loads(unnamed[1].provenance_json)["plan"]["foil_normalization"]
    assert named[1].plan.fingerprint != unnamed[1].plan.fingerprint
    # each scan's recorded columns say which source it used
    members = json.loads(named[1].provenance_json)["source"]["input_manifest"]["members"]
    recorded = [{value["name"] for value in member["contributions"][0]["values"]} for member in members]
    assert [("transm" in names, "foil status" in names) for names in recorded] == [
        (True, False), (True, False), (False, True)]
    # The stricter request constructor independently requalifies the same mixed projection.
    assert checked(named[1]).manifest.fingerprint == named[1].manifest.fingerprint


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_stitch_preflight_refuses_duplicate_physical_transmission_columns(tmp_path, backend):
    from xrd_tools.analysis.stitch_values import StitchToolPreflightRefused
    form = _transm_form(tmp_path, backend, scans="1")
    _duplicate_transmission(form.spec_path)
    assert len(_requests(_choice(form, "fe", transmission=False))) == 1
    with pytest.raises(StitchToolPreflightRefused) as refused:
        _requests(_choice(form, "fe"))
    assert refused.value.code == "TRANSMISSION_COLUMN_AMBIGUOUS"
    assert "'transm'" in str(refused.value)


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
@pytest.mark.parametrize("value", (0.0, 1.5, "1e400"))  # 1e400: a token the SPEC reader admits, read as inf
def test_a_stitch_transmission_outside_zero_to_one_is_refused_before_any_integration(tmp_path, backend, value):
    """One stable code naming the column, for each way a transm can be wrong (a SPEC reader refuses a nan or inf
    token in any column, naming it, as before)."""
    from xrd_tools.analysis.stitch_values import StitchToolPreflightRefused
    rows = {**_SCANS, 1: (_SCANS[1][0], _SCANS[1][1][:3] + (value,))}
    form = _choice(_transm_form(tmp_path, backend, scans="[1,2,3]", rows=rows), "fe")
    with pytest.raises(StitchToolPreflightRefused) as refused:
        _requests(form)
    assert refused.value.code == "TRANSMISSION_INVALID" and "'transm'" in str(refused.value)
    assert not list(Path(form.output_path).parent.glob("*.nexus"))


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_stitch_transmission_is_checked_in_the_owners_order(tmp_path, backend):
    """Stitch checks a recorded transm before it captures the scan's record, in the owner's order: a counting time that
    is not positive is named before a transm above 1, as it is before the foil codes (review event 1)."""
    from xrd_tools.analysis.stitch_values import StitchToolPreflightRefused
    rows = {**_SCANS, 1: (_SCANS[1][0], (5.0, 0.0, 0.0, 1.5))}
    form = _choice(_transm_form(tmp_path, backend, scans="[1,2,3]", rows=rows), "fe")
    with pytest.raises(StitchToolPreflightRefused) as refused:
        _requests(form)
    assert refused.value.code == "EXPOSURE_INVALID"


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
@pytest.mark.parametrize("code", (None, 12.5))  # no foil status column; one holding no foil code
def test_a_stitched_scan_recording_transm_is_never_refused_over_its_foil_column(tmp_path, backend, code):
    rows = {**_SCANS, 1: tuple((monitor, code, seconds, transm) for monitor, _code, seconds, transm in _SCANS[1])}
    transm = _stitched(_choice(_transm_form(tmp_path / "transm", backend, scans="1", rows=rows), "fe"))
    column = _stitched(_column(_transm_form(tmp_path / "column", backend, scans="1", rows=rows), "divFE"))
    np.testing.assert_array_equal(transm[0][1].intensity, column[0][1].intensity)


def _views(result):
    """Each saved frame's one-frame view (its I(q, χ)), replayed from the result's own plan."""
    views = []
    for row in result.payload.contributing_frames:
        scan, frame = row["key"].split("/")
        views.append(read_stitch_contributor_view(result.payload, int(frame[6:]), scan=scan[5:]).intensity_2d)
    return views


def _two_d(form):
    return replace(form, mode="2d", output_path=Path(form.output_path).with_name("sample_stitch2d.nexus"))


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_saved_frame_replays_with_the_transmission_its_result_used(tmp_path, backend):
    (transm, _), = _stitched(_two_d(_choice(_transm_form(tmp_path / "transm", backend, scans="[1,2,3]"), "fe")))
    (column, _), = _stitched(_two_d(_column(_transm_form(tmp_path / "column", backend, scans="[1,2,3]"), "divFE")))
    for made, expected in zip(_views(transm), _views(column), strict=True):
        np.testing.assert_array_equal(made, expected)


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_result_made_without_the_column_replays_with_its_foil_codes(tmp_path, backend):
    """A result made as before 1.2.29 from scans that record transm (no transmission column in its plan) replays each
    saved frame with the foil codes it was divided by."""
    (old, _), = _stitched(_two_d(_choice(_transm_form(tmp_path / "old", backend, scans="[1,2,3]"), "fe",
                                         transmission=False)))
    (column, _), = _stitched(_two_d(_column(_transm_form(tmp_path / "column", backend, scans="[1,2,3]"), "divCE")))
    for made, expected in zip(_views(old), _views(column), strict=True):
        np.testing.assert_array_equal(made, expected)


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_append_makes_again_a_stitch_made_without_the_column_its_scans_record(tmp_path, backend):
    """The maintainer's call (2026-12-07, "Remake with transm"): Append skips a result made with these settings and
    frames, and makes again one made before 1.2.29 from scans that record transm. Scan 3 records none: its result keeps
    its identity, and Append skips it."""
    old = _transm_form(tmp_path / "old", backend)
    _stitched(_choice(old, "fe", transmission=False))
    assert [stitch_output_current(request) for request in _requests(_choice(old, "fe"))] == [True, False]
    new = _choice(_transm_form(tmp_path / "new", backend), "fe")
    _stitched(new)
    assert [stitch_output_current(request) for request in _requests(new)] == [True, True]


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
@pytest.mark.parametrize("mode", ("1d", "2d"))
def test_the_stitch_live_preview_integrates_each_scans_own_transmission(tmp_path, backend, mode):
    from xrd_tools.analysis.live_preview import PreviewGroup
    from xrd_tools.analysis.live_preview_stitch import StitchPreviewWork
    from xrd_tools.analysis.stitch_native_values import _read_options
    from xrd_tools.analysis.stitch_sources import list_planned_stitch_groups
    from xrd_tools.sources.live_preview import observe_spec_member

    form = _transm_form(tmp_path, backend, scans="[1,2,3]")
    if mode == "2d":
        form = _two_d(form)
    _fixed_transmission(form.spec_path)
    planned, = list_planned_stitch_groups(form.source_selection)
    members = tuple(observe_spec_member(member, form.source_selection, _read_options(form))
                    for member in planned.members)
    assert [len(member.points) for member in members] == [2, 2, 2]
    points = tuple((member, point) for member in members for point in member.points)
    assert points[-1][1].metadata["transm"] == 0.875
    assert "transm" not in dict(points[-1][1].columns)
    group = PreviewGroup(planned, (0,), members, points, ended=True)

    def snapshot(configured):
        result = StitchPreviewWork(configured).run(group, lambda: False, lambda: False, lambda *_: None)
        assert result is not None
        assert result.intensity.ndim == int(mode[0]) and np.isfinite(result.intensity).any()
        return result

    expected = snapshot(_column(form, "divFE"))
    actual = snapshot(_choice(form, "fe"))
    np.testing.assert_array_equal(actual.intensity, expected.intensity)
    np.testing.assert_array_equal(actual.normalization, expected.normalization)


def _recorded_names(provenance_json):
    """Every column a result's frames recorded, across its scans."""
    manifest = json.loads(provenance_json)["source"]["input_manifest"]
    return {value["name"] for member in manifest.get("members", (manifest,))
            for item in member["contributions"] for value in item["values"]}


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
@pytest.mark.parametrize("choice", ("monitor", "none"))
def test_monitor_and_none_never_read_transm(tmp_path, backend, choice):
    """Monitor (after the foils) and None have no transmission factor: the three scans with and without the column
    stitch to the same numbers under the same plan record, which names no transmission, and none records transm."""
    without = {scan: tuple((monitor, code, seconds, None) for monitor, code, seconds, _transm in frames)
               for scan, frames in _SCANS.items()}

    def chosen(form):
        return (_column(form, "I0") if choice == "monitor"
                else replace(form, monitor_selector=None, foil_normalization=None))
    recorded, plain = chosen(_transm_form(tmp_path / "a", backend)), chosen(_transm_form(tmp_path / "b", backend,
                                                                                         rows=without))
    for (_, made), (_, expected) in zip(_stitched(recorded), _stitched(plain), strict=True):
        for name in ("intensity", "coverage", "normalization"):
            np.testing.assert_array_equal(getattr(made, name), getattr(expected, name))
    for request, other in zip(_requests(recorded), _requests(plain), strict=True):
        made, expected = (json.loads(item.provenance_json)["plan"] for item in (request, other))
        for key in ("plan_fingerprint", "asset_receipt_fingerprint"):  # they bind the fixture's root
            made.pop(key, None), expected.pop(key, None)
        assert made == expected and "transmission_selector" not in json.dumps(made)
        assert "transm" not in _recorded_names(request.provenance_json)


# --- RSM ---

_MEMBERS = (  # per frame: Seconds, the monitor (the second Seconds), foil status (None: no column), transm (None: none)
    ((1.0, 10.0, 0.0, 0.5), (2.0, 20.0, 0.0, 0.125)),      # the new controls: foil status 0, transm changing
    ((1.0, 10.0, 1101.0, 0.25), (2.0, 20.0, 20.0, 1.0)),   # both recorded: transm wins
    ((1.0, 10.0, 101.0, None), (2.0, 20.0, 110.0, None)),  # no transm: its foil codes, as before
)


def _member(root, ordinal, rows):
    """RSM's synthetic member (``_write_member``) with these normalization columns."""
    from tests.core.test_rsm_operation_r2 import _write_member
    member = _write_member(root, ordinal)
    spec = Path(member.spec_path)
    text = spec.read_text()
    code, transm = rows[0][2] is not None, rows[0][3] is not None
    names = ["eta", "Seconds", "Seconds", *(["foil status"] if code else []), *(["transm"] if transm else [])]
    lines = [f"#N {len(names)}", "#L " + "  ".join(names)]
    for index, (seconds, monitor, foil, value) in enumerate(rows):
        cells = [seconds, monitor, *([foil] if code else []), *([value] if transm else [])]
        lines.append(f"{ordinal + index}.0 " + " ".join(
            cell if isinstance(cell, str) else repr(float(cell)) for cell in cells))
    spec.write_text(text[:text.index("#N ")] + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return member


def _policy(choice, *, transmission=True):
    kwargs = dict(transmission_selector=TRANSM) if transmission else {}
    if choice == "fe":
        return RSMNormalizationPolicy(RSMNormalizationMode.FOIL_TRANSMISSION_EXPOSURE, FOIL, SECONDS, LENGTHS,
                                      **kwargs)
    return RSMNormalizationPolicy(RSMNormalizationMode.MONITOR_FOIL_TRANSMISSION, FOIL, None, LENGTHS,
                                  monitor_selector=MetadataColumnSelector("Seconds", 1), **kwargs)


def _rsm_form(root, members, choice, *, transmission=True):
    from tests.core.test_rsm_operation_r2 import _form
    root.mkdir(parents=True, exist_ok=True)
    built = tuple(_member(root, ordinal, rows) for ordinal, rows in members)
    return replace(_form(root, built), normalization=_policy(choice, transmission=transmission),
                   overwrite=AnalysisArtifactOverwrite.REPLACE)


def _rsm_request(form):
    from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
    return prepare_rsm_tool_v2(form).request


@pytest.mark.parametrize("choice", ("fe", "mf"))
def test_each_rsm_member_divides_by_its_own_transmission(tmp_path, choice):
    form = _rsm_form(tmp_path, tuple(enumerate(_MEMBERS)), choice, transmission=False)
    _fixed_transmission(form.members[-1].spec_path)
    request = _rsm_request(replace(form, normalization=_policy(choice)))
    for member, rows in zip(request.preflight.members, _MEMBERS, strict=True):
        assert [item.normalization_divisor for item in member.contributions] == [
            _divisor(monitor, code, seconds, transm, choice) for seconds, monitor, code, transm in rows]


def test_an_rsm_plan_records_the_column_only_when_a_member_records_it(tmp_path):
    coded = _rsm_form(tmp_path / "coded", ((0, _MEMBERS[2]),), "fe", transmission=False)
    _fixed_transmission(coded.members[0].spec_path)
    named, unnamed = _rsm_request(replace(coded, normalization=_policy("fe"))), _rsm_request(coded)
    # no member records transm: the plan, identity and provenance it had
    assert named.plan.normalization.transmission_selector is None
    assert named.plan.fingerprint == unnamed.plan.fingerprint and named.provenance_json == unnamed.provenance_json
    mixed = _rsm_form(tmp_path / "mixed", ((0, _MEMBERS[0]), (1, _MEMBERS[2])), "fe")
    named, unnamed = _rsm_request(mixed), _rsm_request(replace(mixed, normalization=_policy("fe", transmission=False)))
    assert named.plan.normalization.transmission_selector == TRANSM
    assert named.plan.fingerprint != unnamed.plan.fingerprint
    assert named.provenance["normalization"]["transmission_selector"] == {"name": "transm", "occurrence": 0}
    assert "transmission_selector" not in unnamed.provenance["normalization"]
    # each member's recorded columns say which source it used
    recorded = [{name for name, _occurrence, _value in member.contributions[0].values}
                for member in named.preflight.members]
    assert [("transm" in names, "foil status" in names) for names in recorded] == [(True, False), (False, True)]


def test_rsm_preflight_refuses_duplicate_physical_transmission_columns(tmp_path):
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused
    form = _rsm_form(tmp_path, ((0, _MEMBERS[0]),), "fe", transmission=False)
    _duplicate_transmission(form.members[0].spec_path)
    assert len(_rsm_request(form).preflight.members) == 1
    with pytest.raises((RSMToolPreflightRefused, RSMOperationRefused)) as refused:
        _rsm_request(replace(form, normalization=_policy("fe")))
    assert refused.value.code == "TRANSMISSION_COLUMN_AMBIGUOUS"
    assert "'transm'" in str(refused.value)


def test_an_rsm_nexus_member_uses_its_recorded_transmission_without_a_foil_column(tmp_path):
    import h5py
    from tests.core.test_rsm_nexus_members import _form, _write_rsm_nexus
    from xrd_tools.analysis.rsm_geometry_asset import install_canonical_rsm_geometry_asset
    from xrd_tools.analysis.rsm_operation import RSMCoordinateFrame

    install_canonical_rsm_geometry_asset(project_root=tmp_path)
    source = _write_rsm_nexus(tmp_path / "member.nxs", ub=False)
    times, transmissions = ([2.0, 0.5, 3.0, 1.0, 4.0], [0.125, 0.25, 0.5, 1.0, 0.0625])
    with h5py.File(source, "r+") as stream:
        for name, values in (("Seconds", times), ("transm", transmissions)):
            stream["entry/data"].create_dataset(name, data=values)
            group = stream["entry/instrument/positioners"].create_group(name)
            group.attrs["NX_class"] = "NXpositioner"
            group.create_dataset("value", data=values)
    form = _form(tmp_path, source.name, frame=RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU)
    baseline, = _rsm_request(form).preflight.members
    assert len(baseline.contributions) == 5
    member, = _rsm_request(replace(form, normalization=_policy("fe"))).preflight.members
    assert [item.normalization_divisor for item in member.contributions] == [
        value * time for value, time in zip(transmissions, times, strict=True)]
    assert all("foil status" not in {name for name, _, _ in item.values} for item in member.contributions)


def test_the_rsm_preset_keeps_its_existing_unnamed_policy():
    from xrd_tools.analysis.rsm_values import rsm_tool_preset
    preset = rsm_tool_preset()
    assert getattr(preset.normalization, "transmission_selector", None) is None
    assert preset.plan().normalization == preset.normalization
    assert preset.plan().fingerprint == "0b23376663006cd9d9d3f05654ad2080e069544bbc27e64a0cdc8d367fd9e82a"


def test_an_rsm_v1_plan_refuses_an_explicit_recorded_transmission_policy():
    from xrd_tools.analysis.rsm_values import rsm_tool_preset
    plan = rsm_tool_preset().plan()
    policy = _policy("fe")
    with pytest.raises(ValueError, match="recorded transmission requires RSM v2"):
        replace(plan, normalization=policy)


@pytest.mark.parametrize("value", (0.0, 1.5, "1e400"))  # 1e400: a token the SPEC reader admits, read as inf
def test_an_rsm_transmission_outside_zero_to_one_is_refused_at_preview(tmp_path, value):
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused
    rows = (_MEMBERS[0][0], _MEMBERS[0][1][:3] + (value,))
    form = _rsm_form(tmp_path, ((0, rows),), "fe")
    with pytest.raises((RSMToolPreflightRefused, RSMOperationRefused)) as refused:
        _rsm_request(form)
    assert refused.value.code == "TRANSMISSION_INVALID" and "'transm'" in str(refused.value)
    assert not Path(form.output_path).exists()


def test_rsm_refuses_a_non_finite_transmission_with_the_shared_code():
    with pytest.raises(RSMOperationRefused) as refused:
        rsm_normalization_divisors(_policy("fe"), 2, transmission=np.array([np.nan, 0.5]),
                                   exposure_seconds=np.array([1.0, 2.0]))
    assert refused.value.code == "TRANSMISSION_INVALID" and "'transm'" in str(refused.value)


@pytest.mark.parametrize("code", (None, 12.5))
def test_an_rsm_member_recording_transm_is_never_refused_over_its_foil_column(tmp_path, code):
    rows = tuple((seconds, monitor, code, transm) for seconds, monitor, _code, transm in _MEMBERS[0])
    member, = _rsm_request(_rsm_form(tmp_path, ((0, rows),), "fe")).preflight.members
    assert [item.normalization_divisor for item in member.contributions] == [0.5 * 1.0, 0.125 * 2.0]


@pytest.mark.parametrize("choice", ("monitor", "none"))
def test_rsm_monitor_and_none_never_read_transm(tmp_path, choice):
    policy = (RSMNormalizationPolicy(RSMNormalizationMode.MONITOR, None, None, (0.0, 0.0, 0.0, 0.0),
                                     monitor_selector=MetadataColumnSelector("Seconds", 1))
              if choice == "monitor" else RSMNormalizationPolicy.identity())
    form = replace(_rsm_form(tmp_path, tuple(enumerate(_MEMBERS)), "fe", transmission=False), normalization=policy)
    request = _rsm_request(form)
    for member, rows in zip(request.preflight.members, _MEMBERS, strict=True):
        assert [item.normalization_divisor for item in member.contributions] == [
            monitor if choice == "monitor" else 1.0 for _seconds, monitor, _code, _transm in rows]
        assert "transm" not in {name for item in member.contributions for name, _occurrence, _value in item.values}
    assert "transmission_selector" not in json.dumps(request.provenance["normalization"])


def _gridded(monkeypatch, form):
    import xrd_tools.analysis.rsm_operation as rsm_operation
    from xrd_tools.analysis.rsm_operation import run_rsm_operation_v2
    from xrd_tools.sources.spec import SpecSource
    monkeypatch.setattr(rsm_operation, "_resolve_exact_rsm_q_bounds_active",
                        lambda *_args, **_kwargs: ((-8.0, 8.0), (-8.0, 8.0), (-8.0, 8.0)))
    monkeypatch.setattr(SpecSource, "load_frame",
                        lambda self, index: np.full((195, 487), 10.0 + int(index), dtype=np.float64))
    result = run_rsm_operation_v2(_rsm_request(form))
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal


def test_append_makes_again_an_rsm_made_without_the_column_its_members_record(tmp_path, monkeypatch):
    """The maintainer's call (2026-12-07): an RSM made before 1.2.29 from members that record transm is made again;
    one made with transm, or from members that record none, is skipped."""
    recorded = ((0, _MEMBERS[0]), (1, _MEMBERS[1]))
    old = _rsm_form(tmp_path / "old", recorded, "fe", transmission=False)
    _gridded(monkeypatch, old)
    assert not rsm_output_current(_rsm_request(replace(old, normalization=_policy("fe"))))
    new = _rsm_form(tmp_path / "new", recorded, "fe")
    _gridded(monkeypatch, new)
    assert rsm_output_current(_rsm_request(new))
    coded = _rsm_form(tmp_path / "coded", ((0, _MEMBERS[2]),), "fe", transmission=False)
    _gridded(monkeypatch, coded)  # made before 1.2.29 from a member that records no transm: still current
    assert rsm_output_current(_rsm_request(replace(coded, normalization=_policy("fe"))))


def _preview_point(*columns, fixed=None):
    from types import MappingProxyType
    from xrd_tools.sources.live_preview import PreviewPoint

    physical = {}
    for name, value in columns:
        physical.setdefault(name, value)
    motors = {} if fixed is None else {"transm": fixed}
    metadata = {**motors, **physical}
    return PreviewPoint(0, MappingProxyType(metadata), columns, (), None, (), (9, 13), "uint16", 0, 0, 234)


def test_the_rsm_live_preview_divides_each_point_by_its_own_transmission():
    from xrd_tools.analysis.live_preview_rsm import RSMPreviewKernel
    from xrd_tools.corrections.normalization import BeamNormalizationRefused

    recorded = _preview_point(("Seconds", 2.0), ("Seconds", 20.0), ("foil status", 1101.0), ("transm", 0.25))
    coded = _preview_point(("Seconds", 2.0), ("Seconds", 20.0), ("foil status", 20.0), fixed=0.875)
    assert RSMPreviewKernel.point_divisors(_policy("fe"), recorded).tolist() == [0.25 * 2.0]
    assert RSMPreviewKernel.point_divisors(_policy("mf"), recorded).tolist() == [20.0 * 0.25]
    assert RSMPreviewKernel.point_divisors(_policy("fe"), coded).tolist() == [_codes(20.0) * 2.0]
    assert RSMPreviewKernel.point_divisors(_policy("fe", transmission=False), recorded).tolist() == [
        _codes(1101.0) * 2.0]  # a form without the column: the foil codes, as before
    with pytest.raises((BeamNormalizationRefused, RSMOperationRefused)) as refused:
        RSMPreviewKernel.point_divisors(
            _policy("fe"), _preview_point(("Seconds", 2.0), ("transm", 0.5), ("transm", 0.25)))
    assert refused.value.code == "TRANSMISSION_COLUMN_AMBIGUOUS"


def test_the_rsm_live_grid_applies_the_recorded_divisor(tmp_path):
    from tests.core.test_rsm_fourc_1230 import _synthetic_fourc_form
    from xrd_tools.analysis.live_preview_rsm import RSMPreviewKernel, RSMPreviewOptions, _MemberCoordinates
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections, _rsm_v2_contribution_angles

    form = _synthetic_fourc_form(tmp_path, "vertical", RSMFrameCorrections())
    source, = form.members
    member, = _rsm_request(form).preflight.members
    angles = _rsm_v2_contribution_angles(member, member.contributions[:1])
    coordinates = _MemberCoordinates(member.energy_eV, np.asarray(member.ub))
    options = RSMPreviewOptions(
        project_root=form.project_root, geometry_asset=form.geometry_asset,
        coordinate_frame=form.coordinate_frame, conditioning=form.conditioning, normalization=form.normalization,
        bins=form.bins, max_frame_bytes=form.max_frame_bytes, max_chunk_bytes=form.max_chunk_bytes,
        corrections=form.corrections, ub=form.ub, motor_selectors=source.motor_selectors,
        detector_shape=source.detector_shape, raw_dtype=source.raw_dtype)
    image = np.full(source.detector_shape, 20, dtype=np.uint16)
    point = _preview_point(("Seconds", 2.0), ("transm", 0.125), ("divisor", 0.25))

    def volume(normalization):
        kernel = RSMPreviewKernel(replace(options, normalization=normalization), difference=False)
        with kernel.runtime() as session:
            grid = kernel.new_grid(kernel.footprint(angles, coordinates, session), session)
            kernel.add(grid, point, kernel.condition(point, (image,)), angles, coordinates, None, session)
            return kernel.volume(grid, session)

    monitor = RSMNormalizationPolicy(
        RSMNormalizationMode.MONITOR, None, None, (0.0,) * 4,
        monitor_selector=MetadataColumnSelector("divisor"))
    expected = volume(monitor)
    assert np.any(expected.intensity > 0)
    np.testing.assert_array_equal(volume(_policy("fe")).intensity, expected.intensity)


# --- the exported notebook ---

def test_a_notebook_keeps_the_column_and_one_exported_before_keeps_the_foil_codes(tmp_path):
    from xrd_tools.notebooks.operation_replay import _restore_forms, capture_rsm_forms, capture_stitch_form
    stitch = _choice(_transm_form(tmp_path / "stitch", "multigeometry", scans="1"), "fe")
    rsm = _rsm_form(tmp_path / "rsm", ((0, _MEMBERS[0]),), "fe")
    for mode, form, captured, field in (
            ("stitch", stitch, capture_stitch_form(stitch), "foil_normalization"),
            ("rsm", rsm, capture_rsm_forms((rsm,)), "normalization")):
        root = Path(form.project_root)
        restored, = _restore_forms(mode, captured, data_root=root, output_root=root / "replay")
        assert getattr(restored, field) == getattr(form, field)
        assert getattr(restored, field).transmission_selector == TRANSM
        old = json.loads(json.dumps(captured))
        _drop(old, "transmission_selector")
        restored, = _restore_forms(mode, old, data_root=root, output_root=root / "replay")
        assert getattr(restored, field).transmission_selector is None  # exported before 1.2.29: the foil codes
    unnamed = _choice(stitch, "fe", transmission=False)
    assert "transmission_selector" not in json.dumps(capture_stitch_form(unnamed))  # the payload it had
    unnamed_rsm = replace(rsm, normalization=_policy("fe", transmission=False))
    assert "transmission_selector" not in json.dumps(capture_rsm_forms((unnamed_rsm,)))


def _drop(value, key):
    """Remove ``key`` from every mapping in a captured payload (a notebook exported before 1.2.29)."""
    if isinstance(value, dict):
        value.pop(key, None)
        for item in value.values():
            _drop(item, key)
    elif isinstance(value, list):
        for item in value:
            _drop(item, key)
