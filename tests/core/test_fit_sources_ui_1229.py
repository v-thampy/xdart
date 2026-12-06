"""RSM-FIT-WINDOWS-UI-1229 frozen headless rows (frozen on a5e0ab100 before any src edit; HANDOFF.md in the task
folder).

The maintainer's pick for the 2-D region window, "Fit main view's map now (Recommended)": the window fits the map the
RSM page draws, which in its default "Mean over range" is the mean of the finite voxels along the plane normal over
the page's range. E4: the region snapshot's mean is the RSM viewer's own mean over range, with its refusals. E5: a
notebook replays the mean, and a recipe without it still replays its plane.
"""
import numpy as np
import pytest

from tests.core.test_fit_sources_1230 import rsm_payload
from xrd_tools.analysis.fit_snapshot import FitInputKey
from xrd_tools.analysis.fit_sources import rsm_region_snapshot


def _axes(shape, lows=(-1.0, -1.5, 0.5), highs=(1.0, 1.0, 2.5)):
    """Float32-exact coordinates, as an RSM result's axes come back."""
    return tuple(np.linspace(low, high, count).astype(np.float32).astype(float)
                 for low, high, count in zip(lows, highs, shape))


def _sparse(axes, centre=(0.2, -0.4, 1.4)):
    """A peak on a sloped base, empty (NaN) outside a footprint that changes along l, as recorded coverage does, and one
    whole l plane empty."""
    h, k, l = np.meshgrid(*axes, indexing="ij")
    data = 2.0 + 0.5 * h + 150.0 * np.exp(-0.5 * (((h - centre[0]) / 0.25) ** 2 + ((k - centre[1]) / 0.3) ** 2
                                                  + ((l - centre[2]) / 0.4) ** 2))
    data[h + 0.3 * (l - 1.5) > 0.7] = np.nan
    data[k < -1.2] = np.nan
    data[:, :, 3] = np.nan
    return data


def _key(payload, selection=()):
    path = payload.inspection.path
    return FitInputKey(path, path, payload.result_fingerprint, 1, selection=selection)


def _finite_mean(cube):
    """The test's own mean of the finite voxels along the last axis, NaN where none is finite."""
    finite = np.isfinite(cube)
    counts = finite.sum(axis=2)
    sums = np.where(finite, cube, 0.0).sum(axis=2)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def _bounds(axes, h=(2, 17), k=(1, 20), l=(2, 14)):
    return tuple((name, (float(axis[first]), float(axis[last])))
                 for name, axis, (first, last) in zip("hkl", axes, (h, k, l)))


def test_e4_the_mean_map_is_the_rsm_viewers_mean_over_range(tmp_path):
    from xrd_tools.session.rsm_viewer_model import RSMViewerModel, make_rsm_viewer_values, rsm_viewer_layout
    payload = rsm_payload(tmp_path, _axes((20, 22, 18)), _sparse(_axes((20, 22, 18))))
    axes = tuple(np.asarray(values, dtype=float) for _name, values in payload.axes)
    bounds = _bounds(axes)
    snapshot = rsm_region_snapshot(payload, _key(payload), bounds=bounds, plane="l", mean=True)
    assert [axis.name for axis in snapshot.axes] == ["h", "k"]
    np.testing.assert_array_equal(snapshot.axes[0].values, axes[0][2:18])
    np.testing.assert_array_equal(snapshot.axes[1].values, axes[1][1:21])
    values = np.asarray(snapshot.values, dtype=float)
    cube = np.asarray(payload.intensity, dtype=float)[2:18, 1:21, 2:15]
    np.testing.assert_allclose(values, _finite_mean(cube), rtol=1e-6, equal_nan=True)
    assert np.isnan(values).any() and np.isfinite(values).any()  # the footprint's empty corner stays empty
    # the RSM page's own Mean over range over the same ranges: the map the 2-D window now fits
    viewer_values = make_rsm_viewer_values(payload)
    view = RSMViewerModel().snapshot(viewer_values, projection=True,
                                     coordinate_ranges=tuple(pair for _name, pair in bounds))
    hk = view.product(rsm_viewer_layout(viewer_values.coordinate_frame)[0][0])
    np.testing.assert_allclose(values, np.asarray(hk.values, dtype=float).T, rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize(("choice", "code"),
                         [("empty", "FIT_REGION_EMPTY"), ("index", "FIT_SLICE_INDEX_INVALID"),
                          ("coordinate", "FIT_SLICE_INDEX_INVALID")])
def test_e4_a_mean_maps_refusals_name_their_code(tmp_path, choice, code):
    axes = _axes((20, 22, 18))
    payload = rsm_payload(tmp_path, axes, _sparse(axes))
    bounds = dict(_bounds(axes))
    step = float(axes[2][1] - axes[2][0])
    between = (float(axes[2][5]) + step / 4, float(axes[2][5]) + step / 2)  # no l bin centre inside
    extra = {}
    if choice == "empty":
        bounds["l"] = between
    elif choice == "index":
        extra["index"] = 4
    else:
        extra["coordinate"] = float(axes[2][4])
    with pytest.raises(ValueError, match=code):
        rsm_region_snapshot(payload, _key(payload), bounds=tuple(bounds.items()), plane="l", mean=True, **extra)


def _reference(payload, selection):
    from xrd_tools.notebooks.inputs import SourceReference
    path = payload.inspection.path
    return SourceReference(path, "rsm_region", path, payload.result_fingerprint, payload.inspection.request_fingerprint,
                           selection=selection, original_path=path)


def test_e5_a_notebook_replays_the_mean_map(tmp_path):
    from xrd_tools.notebooks.inputs import load_snapshot
    from xrd_tools.notebooks.recipe import FitNotebookRecipe, recipe_from_json, recipe_to_json

    axes = _axes((20, 22, 18))
    payload = rsm_payload(tmp_path, axes, _sparse(axes))
    bounds = _bounds(tuple(np.asarray(values, dtype=float) for _name, values in payload.axes))
    selection = (("bounds", bounds), ("plane", "l"), ("mean", True))
    recipe = FitNotebookRecipe("region2d", _reference(payload, selection))
    restored = recipe_from_json(recipe_to_json(recipe))
    assert dict(restored.input.selection)["mean"] is True
    replayed = load_snapshot(restored.input, bundle_root=tmp_path)
    direct = rsm_region_snapshot(payload, _key(payload, selection), bounds=bounds, plane="l", mean=True)
    np.testing.assert_allclose(np.asarray(replayed.values, dtype=float), np.asarray(direct.values, dtype=float),
                               rtol=0, equal_nan=True)


def test_e5_guard_a_recipe_without_the_mean_replays_its_plane(tmp_path):
    from xrd_tools.notebooks.inputs import load_snapshot
    axes = _axes((20, 22, 18))
    payload = rsm_payload(tmp_path, axes, _sparse(axes))
    stored = tuple(np.asarray(values, dtype=float) for _name, values in payload.axes)
    bounds = _bounds(stored)
    selection = (("bounds", bounds), ("plane", "l"), ("coordinate", float(stored[2][7])))
    replayed = load_snapshot(_reference(payload, selection), bundle_root=tmp_path)
    np.testing.assert_allclose(np.asarray(replayed.values, dtype=float),
                               np.asarray(payload.intensity, dtype=float)[2:18, 1:21, 7], rtol=0, equal_nan=True)


# ---- H: help for what this lane adds (rule 14: every GUI addition has help and a tooltip) ---------------------------

def test_h_peak_fits_fit_all_card_has_its_own_topic_in_the_peak_fit_guide():
    from xrd_tools.help_topics import get_topic, guide_path
    topic = get_topic("peak-fit.batch")
    assert topic is not None and guide_path("peak-fit.batch").name == "peak-fit.html"
    text = topic.text.lower()
    assert "fit all" in text and "trend" in text and "column" in text


def test_h_the_region_fit_help_says_main_view_fits_the_map_the_page_draws():
    from xrd_tools.help_topics import get_topic
    start = get_topic("region-fit.start").text.lower()
    assert "mean over range" in start and "single plane" in start and "main view" in start
    results = get_topic("region-fit.results").text.lower()
    assert "averaged" in results or "mean" in results  # widths and xi of an l-averaged map
    assert "in-plane" in results and "width" in results and ("ξ" in results or "xi" in results)


def test_h_the_surface_toggle_and_the_3d_viewer_are_in_the_region_fit_help_and_guide():
    from xrd_tools.help_topics import GUIDE_DIR, search_topics
    for words in ("surface rotate", "3d viewer"):
        assert any(topic.identifier.startswith("region-fit.") for topic in search_topics(words)), words
    guide = (GUIDE_DIR / "region-fit.html").read_text("utf-8")
    assert "Surface" in guide and "3D Viewer" in guide and "mean over" in guide.lower()
