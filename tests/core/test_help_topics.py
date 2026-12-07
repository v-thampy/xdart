"""Frozen H1/H2/H7: public offline catalogue and literal diagnostic presentation."""
import subprocess
import sys

import pytest

IDS = (
    "calibration.multi-step", "calibration.frame-choice", "geometry.orientation",
    "calibration.diagnostics", "corrections.existing", "analysis.plot-roi",
    # PHASE-ANALYSIS-128 (2026-10-29): one topic per section of the Phase Analysis window, appended.
    "phase-analysis.phases", "phase-analysis.peak-shape", "phase-analysis.background",
    "phase-analysis.constraints", "phase-analysis.batch",
    # NEXT-128-PEAK-FIT (2026-10-31): one topic per group of Peak Fitter options, appended.
    "peak-fit.model", "peak-fit.background", "peak-fit.peaks", "peak-fit.range", "peak-fit.weighting",
    # NEXT-128-HELP-FOLLOWUPS (2026-10-31): the Strain Analysis topic that opens the Strain guide, appended.
    "strain.sin2psi",
    # NEXT-128-WINDOW-POLISH item 11 (2026-11-03): the fit windows' Source card, appended.
    "fit.source",
    # GI-CORRECTIONS-1222 (2026-11-28): the grazing-incidence optics and depth topics (stage 1), then the
    # corrections group's topic (2c), appended.
    "gi_corrections.optics", "gi_corrections.depth", "gi_corrections.factors",
    # NEXT-1212-RSM-FITTING H1 (2026-12-04): one topic per group of region fit options, appended.
    "region-fit.start", "region-fit.box", "region-fit.components", "region-fit.profile", "region-fit.background",
    "region-fit.weighting", "region-fit.batch", "region-fit.results",
    # RSM-FIT-WINDOWS-UI-1229 A3 (2026-12-06): Peak Fit's Fit all card, appended.
    "peak-fit.batch",
    # RSM-RANGES-FROM-VIEW-1229 (2026-12-07): the plots' Follow view switch, appended.
    "fit.follow-view",
)
CODES = (
    "ROI_RAW_UNAVAILABLE", "ROI_RAW_SHAPE_INVALID", "ROI_PREVIEW_LIMIT_EXCEEDED",
    "ROI_IDENTITY_MISMATCH", "ROI_SIGNAL_COUNT_INVALID", "ROI_RAW_UNAVAILABLE_ALL",
    "ROI_INVALID_MASK_IGNORED", "ROI_RESULT_LIMIT_EXCEEDED",
)


def test_six_immutable_topics_cover_the_frozen_scientific_questions():
    """The six frozen topics, then PHASE-ANALYSIS-128's five and NEXT-128-PEAK-FIT's five, each in the same
    ten-heading shape."""
    from xrd_tools.help_topics import TOPICS, get_topic
    from dataclasses import FrozenInstanceError
    assert tuple(t.identifier for t in TOPICS) == IDS
    concepts = (
        ("Stitch", "RSM", "global", "refine", "overwrite"),
        ("three to five", "coverage", "completed", "identifiability"),
        ("row", "column", "(x, y)", "corner", "once", "azimuth"),
        ("RMS", "Å", "condition", "correlation", "residual"),
        ("dark", "flat", "solid angle", "polarization", "parallax", "normalization"),
        ("mean", "sum", "max", "min", "std", "subtract", "divide", "stale", "Log"),
        ("include", "calibrant", "library", "minimum", "legend", "colour", "fitted"),
        ("profile", "Caglioti", "Scherrer", "March", "free", "σ"),
        ("SNIP", "Chebyshev", "substrate", "template", "amorphous", "flat"),
        ("lattice", "q-shift", "cross-phase", "fit range", "iterations", "uncertainties"),
        ("Batch", "Sequential", "seed", "trend", "settings", "notebook"),
        ("pseudo-Voigt", "Gaussian", "Lorentzian", "Voigt", "Pearson VII", "split pseudo-Voigt", "fraction"),
        ("linear", "Chebyshev", "template", "NeXus", ".xye", "unit", "changed", "conditional"),
        ("Auto", "count", "centers", "σ", "bounds", "iterations"),
        ("range", "drag", "Full", "finite"),
        ("uncertainties", "σ", "weights", "unweighted"),
        ("sin²ψ", "d0", "ψ*", "branch", "equibiaxial", "elastic", "apparent", "χ²"),
        ("Int's display", "NeXus", ".xye", "frame", "Batch", "stored", "display-only", "notebook"),
        ("δ", "β", "formula", "density", "xrayutilities", "1 eV", "edge", "critical angle"),
        ("1/e", "normal", "evanescent", "λ/(4παc)", "estimate", "substrate", "tilt"),
        # GI-CORRECTIONS-1222 2c: the corrections group's topic
        ("footprint", "Fresnel", "Absorption", "substrate", "horizon", "Background", "OK", "1/sin αi"),
        # NEXT-1212-RSM-FITTING H1: the region fit windows' topics
        ("Brightest spot", "Main view", "3×3×3", "46³", "100,000", "FIT_INPUT_EMPTY"),
        ("bin centres", "six significant", "Plane normal", "Slice index", "FIT_REGION_EMPTY", "box edge"),
        ("Advanced", "seed", "initial FWHM", "SEED_OUTSIDE_REGION", "34 parameters"),
        ("Gaussian", "Lorentzian²", "pseudo-Voigt", "ellipsoid", "1/κ", "1/HWHM", "0.64"),
        ("linear", "constant", "none", "bg.offset", "S/B", "FIT_EVALUATION_LIMIT"),
        ("Use admitted uncertainties", "1/σ", "WEIGHTS_UNUSABLE", "unweighted"),
        ("Fit all", "Typed values", "Temperature (K)", "Pause", "Reload", "refused"),
        ("p1.xi_i", "p1.signal_to_background", "RECIPROCAL_TRANSFORM_REQUIRED", "resolution", "notebook",
         "lower bound"),
        # RSM-FIT-WINDOWS-UI-1229 A3: Peak Fit's Fit all card, Full per result
        ("Fit all", "Trend column", "Typed values", "Full", "own finite extent", "INVALID_PEAK_PLAN"),
        # RSM-RANGES-FROM-VIEW-1229: Follow view, its settled gestures, View all and the kept fit
        ("Follow view", "settles", "bin centres", "View all", "Full", "Next fit", "Fit all"),
    )
    for topic, words in zip(TOPICS, concepts, strict=True):
        assert get_topic(topic.identifier) is topic
        for heading in ("Purpose", "Required inputs", "Steps", "Units and conventions",
                        "Assumptions", "Expected observations", "Diagnostics",
                        "Common mistakes", "Worked example", "References"):
            assert heading in topic.text
        for word in words:
            assert word.casefold() in topic.text.casefold(), (topic.identifier, word)
        assert "/Users/" not in topic.text and "H26" not in topic.text
        with pytest.raises(FrozenInstanceError):
            topic.title = "changed"
    assert get_topic("unpublished.β") is None


def test_search_is_ordered_casefolded_and_matches_every_term_in_id_title_or_body():
    from xrd_tools.help_topics import TOPICS, search_topics
    assert search_topics("  \t") == TOPICS
    assert [t.identifier for t in search_topics("GEOMETRY.ORIENTATION")] == [IDS[2]]
    assert IDS[4] in [t.identifier for t in search_topics("POLARIZATION flat")]
    assert search_topics("unfindable_calibrant") == ()
    assert search_topics("polarization unfindable_calibrant") == ()
    for query in ("geometry", "ROI", "calibration", "frame"):
        selected = search_topics(query)
        assert selected == tuple(t for t in TOPICS if query.casefold() in
                                 f"{t.identifier} {t.title} {t.text}".casefold())


def test_region_fit_main_view_help_explains_the_recorded_source():
    from xrd_tools.help_topics import get_topic, guide_path

    topic = get_topic("region-fit.start")
    for text in (topic.text, guide_path(topic.identifier).read_text(encoding="utf-8")):
        assert "recorded linear" in " ".join(text.split())
        assert "Set BG" in text


def test_peak_fit_batch_help_names_native_axis_bounds_in_the_refusal():
    from xrd_tools.help_topics import get_topic

    diagnostics = get_topic("peak-fit.batch").text.split("Diagnostics", 1)[1].split("Common mistakes", 1)[0]
    assert "INVALID_PEAK_PLAN" in diagnostics
    assert "native axis" in " ".join(diagnostics.split())


def test_import_is_headless_and_import_light():
    result = subprocess.run([sys.executable, "-c",
        "import sys; import xrd_tools.help_topics; "
        "assert not any(k.split('.')[0] in "
        "{'PySide6','PyQt6','pyqtgraph','numpy','pyFAI','h5py','matplotlib'} for k in sys.modules)"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("code", CODES)
def test_each_existing_diagnostic_has_additive_guidance(code):
    from xrd_tools.help_topics import diagnostic_text
    text = diagnostic_text(code)
    assert text.startswith(code)
    assert "Next action:" in text and len(text) > len(code) + 80
    if "LIMIT" in code:
        assert "64 MiB" in text
    if "PREVIEW_LIMIT" in code:
        assert "rectangle" in text and "whole" in text


def test_literal_codes_and_details_precede_guidance_without_reclassification():
    from xrd_tools.help_topics import diagnostic_text
    details = ("ROI_INVALID_MASK_IGNORED", "unknown_β\nline two", "ROI_RAW_UNAVAILABLE_ALL")
    text = diagnostic_text("OK", details)
    assert text.startswith("OK\nROI_INVALID_MASK_IGNORED\nunknown_β\nline two\nROI_RAW_UNAVAILABLE_ALL")
    assert text.index("unknown_β") < text.index("Next action:")
    assert diagnostic_text("UNKNOWN\nβ", ("raw detail",)) == "UNKNOWN\nβ\nraw detail"
