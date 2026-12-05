"""The one Corrections row group (G8c unit 4c), Qt-free: its rows in order, as Stitch's and RSM's Advanced lay them
out, and a page's own sentence on a tip."""
import pytest

from xdart.gui.tools import correction_values as corrections


def test_the_group_declares_its_rows_once_in_order():
    rows = corrections.correction_rows()
    assert [(row.key, row.label, row.value, row.choices, row.browse) for row in rows] == [
        ("solid_angle", "Solid angle", "On", ("On", "Off"), False),
        ("polarization", "Polarization", "0.99", (), False),
        ("dark_path", "Dark", "", (), True),
        ("flat_path", "Flat field", "", (), True),
        ("flat_cutoff", "Flat cutoff (% of median)", "10", (), False),
        # HOT-PIXEL-MASK-1229: both masks on by default (the maintainer, 2026-12-03 and 2026-12-04)
        ("hot_pixels", "Mask hot pixels", "On", ("On", "Off"), False),
        ("hot_cutoff", "Hot-pixel cutoff", "100", (), False),
        ("dead_pixels", "Mask dead pixels", "On", ("On", "Off"), False),
        ("unchanged_frames", "Unchanged frames", "10", (), False)]
    assert tuple(row.tip for row in rows) == tuple(corrections.TIPS[key] for key in corrections.CORRECTION_KEYS)
    assert "Difference points" in corrections.TIPS["dead_pixels"]  # a scan of them looks for hot pixels only
    noted = corrections.correction_rows({"solid_angle": "Keep on."})
    assert noted[0].tip == corrections.TIPS["solid_angle"] + " Keep on." and noted[1:] == rows[1:]
    with pytest.raises(KeyError, match="no Corrections row error_model"):
        corrections.correction_rows({"error_model": "Stitch's own"})


@pytest.mark.parametrize(("rows", "expected"), (
    (("On", "100", "On", "10"), (100., True, 10)),
    (("On", " 250 ", "Off", "12"), (250., False, 12)),
    (("Off", "100", "On", "5"), (None, True, 5)),
    (("Off", "oops", "Off", "oops"), (None, False, 10)),  # neither mask on: neither entry is read
))
def test_the_four_masking_rows_parse_for_either_page(rows, expected):
    assert corrections.bad_pixel_values(*rows) == expected


@pytest.mark.parametrize(("rows", "message"), (
    (("On", "0", "Off", "10"), "Hot-pixel cutoff must be a positive number"),
    (("Off", "100", "On", "4"), "Unchanged frames must be a whole number, at least 5"),
    (("On", "100", "Off", "2.5"), "Unchanged frames must be a whole number, at least 5"),
))
def test_a_bad_masking_entry_is_named(rows, message):
    with pytest.raises(ValueError, match=message):
        corrections.bad_pixel_values(*rows)
