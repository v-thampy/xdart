"""Small immutable recipes that call the existing public analyzers; no independent fitting policy."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .inputs import SkippedReference, SnapshotReference, SourceReference, load_snapshot


def _plain(value):
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) in {list, tuple}:
        return tuple(_plain(item) for item in value)
    raise TypeError("notebook settings contain only finite primitive values and sequences")


@dataclass(frozen=True, slots=True)
class FitNotebookRecipe:
    tool: str
    input: SnapshotReference | SourceReference
    settings: tuple[tuple[str, object], ...] = ()
    #: Fit all's inputs in its order; one it skipped is a ``SkippedReference`` in its place (FIT-ALL-SELECTION-1230)
    batch: tuple[SnapshotReference | SourceReference | SkippedReference, ...] = ()
    title: str = "Exported current fit request"
    # Native->Cartesian transform for HKL region fits, explicit primitive rows; no inferred lattice metric.
    reciprocal_transform: tuple[tuple[float, ...], ...] | None = None
    orthonormal: bool = False
    trend_column: str = ""
    #: a Fit all's typed trend x (NEXT-1212-RSM-FITTING item 11): its label, and each batch reference's x by label
    x_label: str = ""
    typed_x: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if self.tool not in {"peak", "phase", "region2d", "region3d"}:
            raise ValueError("notebook tool is peak, phase, region2d or region3d")
        if type(self.input) not in {SnapshotReference, SourceReference} or type(self.title) is not str:
            raise TypeError("notebook input is a snapshot/source reference and title is text")
        if type(self.trend_column) is not str:
            raise TypeError("a notebook trend column is text")
        if type(self.x_label) is not str:
            raise TypeError("a notebook x label is text")
        typed = tuple(tuple(item) for item in (self.typed_x.items() if type(self.typed_x) is dict else self.typed_x))
        if any(len(item) != 2 or type(item[0]) is not str or type(item[1]) not in {int, float}
               or not math.isfinite(item[1]) for item in typed):
            raise ValueError("typed notebook x values are finite numbers named by their input's label")
        object.__setattr__(self, "typed_x", tuple((label, float(x)) for label, x in typed))
        pairs = self.settings.items() if type(self.settings) is dict else self.settings
        settings = tuple((name, _plain(value)) for name, value in pairs)
        if any(type(name) is not str for name, _ in settings) or len(dict(settings)) != len(settings):
            raise ValueError("each notebook setting has one text name")
        object.__setattr__(self, "settings", settings)
        batch = tuple(self.batch)
        if any(type(item) not in {SnapshotReference, SourceReference, SkippedReference} for item in batch):
            raise TypeError("a notebook batch keeps cheap input references, not hydrated arrays")
        object.__setattr__(self, "batch", batch)
        object.__setattr__(self, "reciprocal_transform", _plain(self.reciprocal_transform))


def loadable_inputs(recipe: FitNotebookRecipe) -> tuple[tuple[int, SnapshotReference | SourceReference], ...]:
    """``(place, reference)`` for the recipe's input (place 0) and each batch input that can be read, places counting
    the input then the batch, as the notebooks' pickers index them: a skipped one (``SkippedReference``) is left
    out."""
    return tuple((place, reference) for place, reference in enumerate((recipe.input, *recipe.batch))
                 if type(reference) is not SkippedReference)


def recipe_to_json(recipe: FitNotebookRecipe) -> str:
    def reference(item):
        from dataclasses import asdict
        values = asdict(item)
        if type(item) is SourceReference:
            if not item.metric_sha256:
                del values["metric_sha256"]
            return {"kind": "source", **values}
        if type(item) is SkippedReference:  # written only in a batch that skipped one: other recipes are unchanged
            return {"kind": "skipped", **values}
        return {"kind": "snapshot", **values}
    value = {"schema": "fit-notebook-recipe-v1", "tool": recipe.tool, "input": reference(recipe.input),
             "settings": dict(recipe.settings), "batch": [reference(item) for item in recipe.batch],
             "title": recipe.title, "reciprocal_transform": recipe.reciprocal_transform,
             "orthonormal": recipe.orthonormal, "trend_column": recipe.trend_column}
    if recipe.x_label or recipe.typed_x:  # written only when set: an older reader's recipe is unchanged
        value.update(x_label=recipe.x_label, typed_x=[list(item) for item in recipe.typed_x])
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def recipe_from_json(text: str) -> FitNotebookRecipe:
    value = json.loads(text)
    if value.pop("schema") != "fit-notebook-recipe-v1":
        raise ValueError("unsupported fit notebook recipe")
    def reference(item):
        kind = item.pop("kind", "snapshot")
        if kind == "source":
            item["selection"] = tuple((name, _plain(setting)) for name, setting in item["selection"])
            item["file_facts"] = None if item["file_facts"] is None else tuple(item["file_facts"])
            return SourceReference(**item)
        if kind == "skipped":
            return SkippedReference(**item)
        if kind != "snapshot":
            raise ValueError("unsupported notebook input reference")
        return SnapshotReference(**item)
    value["input"] = reference(value["input"])
    value["batch"] = tuple(reference(item) for item in value["batch"])
    return FitNotebookRecipe(**value)


def _rooted_template_source(settings, data_root):
    """A file template named relative to the notebook's DATA_ROOT, as CIF paths are (NEXT-128-PEAK-FIT); a malformed
    source is left for the fit to refuse by name."""
    pairs = settings.get("background_template_source")
    if pairs is None:
        return
    from dataclasses import replace
    from xrd_tools.analysis.background_template import BackgroundTemplateRefused, BackgroundTemplateSource
    try:
        source = BackgroundTemplateSource.from_pairs(pairs)
    except BackgroundTemplateRefused:
        return
    if not Path(source.path).expanduser().is_absolute():
        settings["background_template_source"] = replace(source, path=str(Path(data_root) / source.path)).to_pairs()


def recipe_analyzer(recipe: FitNotebookRecipe, *, data_root: str | Path):
    """Public analyzer with literal admitted settings; external CIF and template paths have an explicit root."""
    from xrd_tools.analysis.runner import DisplayedPeakFitAnalyzer, DisplayedPhaseFitAnalyzer
    settings = dict(recipe.settings)
    if recipe.tool in {"peak", "phase"}:
        _rooted_template_source(settings, data_root)
    if recipe.tool == "peak":
        return DisplayedPeakFitAnalyzer(settings)
    if recipe.tool == "phase":
        settings.pop("fit_bounds", None)  # a native selection mask, applied before central phase conversion
        sequential = bool(settings.pop("sequential", False))  # an analyzer option: it seeds across a batch
        paths = settings.get("cif_paths", ())
        settings["cif_paths"] = tuple(Path(path) if Path(path).is_absolute() else Path(data_root) / path for path in paths)
        return DisplayedPhaseFitAnalyzer(settings, sequential=sequential)
    return region_analyzer(recipe.tool, settings)


def region_analyzer(tool: str, settings, *, cancel_token=None):
    """The public region analyzer of ``tool`` (region2d or region3d) with literal settings: one factory for a fit
    window's fits and a notebook's replay (NEXT-1212-RSM-FITTING item 10), so both give the same numbers. Seed tuples:
    stable ID, centre, optional FWHMs, optional height, all native coordinates."""
    from xrd_tools.analysis.fitting.region import PeakSeed
    from xrd_tools.analysis.fitting.region_analyzers import Region2DFitAnalyzer, Region3DFitAnalyzer
    settings = dict(settings)
    seeds = tuple(PeakSeed(*seed) for seed in settings.pop("seeds", ()))
    settings.pop("region_bounds", None)
    analyzer = Region2DFitAnalyzer if tool == "region2d" else Region3DFitAnalyzer
    return analyzer(seeds=seeds, cancel_token=cancel_token, **settings)


def native_fit_range(settings, snapshot):
    """A notebook slider's bounds in its input's native axis; legacy bounds are already native."""
    import numpy as np
    from xrd_tools.analysis.axis_units import canonical_q_unit
    from xrd_tools.core.containers import convert_radial_axis
    bounds = settings.get("fit_range")
    if bounds is None:
        return settings.get("fit_bounds")
    unit = canonical_q_unit(snapshot.axes[0].unit)
    converted = convert_radial_axis(np.asarray(bounds), settings.get("fit_range_unit", "q_A^-1"),
                                    unit, snapshot.wavelength_angstrom)
    return tuple(float(value) for value in converted)


def apply_native_fit_range(settings, bounds, snapshot):
    """Commit a native slider edit without mixing legacy pre-crop and phase solve-mask semantics."""
    from xrd_tools.analysis.axis_units import canonical_q_unit
    settings = dict(settings)
    if "fit_range" in settings:
        settings.pop("fit_bounds", None)
        settings.update(fit_range=tuple(bounds), fit_range_unit=canonical_q_unit(snapshot.axes[0].unit))
    else:
        settings["fit_bounds"] = tuple(bounds)
    return settings


def analyze_recipe_snapshot(recipe, snapshot, *, data_root, analyzer=None):
    """Adapt native selection coordinates through the shared source owner, then call the public analyzer
    (``analyzer``: a batch's one analyzer, so a Sequential batch carries its seed)."""
    from dataclasses import replace
    from xrd_tools.analysis.runner import Overlay
    import numpy as np
    native = snapshot
    if recipe.tool == "phase":
        from xrd_tools.analysis.fit_sources import phase_fit_snapshot
        settings = dict(recipe.settings)
        if settings.get("fit_bounds") is not None and settings.get("fit_range") is not None:
            raise ValueError("FIT_RANGE_AMBIGUOUS: a phase recipe gives fit_bounds (a native mask) or fit_range "
                             "(the solve's interval), not both")
        bounds = settings.get("fit_bounds")
        if bounds is not None:
            if len(bounds) != 2 or not bounds[0] < bounds[1]:
                raise ValueError("FIT_BOUNDS_INVALID: native low must be less than high")
            axis = snapshot.axes[0].values
            valid = np.ones(axis.shape, dtype=bool) if snapshot.mask is None else snapshot.mask
            snapshot = replace(snapshot, mask=valid & (axis >= bounds[0]) & (axis <= bounds[1]))
        snapshot = phase_fit_snapshot(snapshot)
    analyzer = recipe_analyzer(recipe, data_root=data_root) if analyzer is None else analyzer
    outcome = analyzer.analyze(_region_input(recipe, snapshot) if recipe.tool.startswith("region") else snapshot)
    if recipe.tool == "phase" and native.axes[0].unit in {"2th_deg", "2th_rad"} and outcome.overlay is not None:
        from xrd_tools.core.containers import convert_radial_axis
        overlay = outcome.overlay
        convert = lambda values: convert_radial_axis(np.asarray(values), "q_A^-1", native.axes[0].unit,
                                                     native.wavelength_angstrom)
        outcome = replace(outcome, overlay=Overlay(convert(overlay.x), overlay.traces,
                                                   list(convert(overlay.markers))))
    return outcome


def _region_input(recipe, snapshot):
    return region_fit_input(recipe.tool, snapshot, bounds=dict(recipe.settings).get("region_bounds"),
                            fallback_transform=recipe.reciprocal_transform, fallback_orthonormal=recipe.orthonormal)


def region_fit_input(tool: str, snapshot, *, bounds=None, fallback_transform=None, fallback_orthonormal=False):
    """A region fit's analyzer input from its snapshot (a fit window's and a notebook's, one conversion), optionally
    cropped to native ``bounds``; its metric is the snapshot's own statement, the fallback only for a snapshot that
    states nothing (a sidecar captured before region fits recorded their metric)."""
    from xrd_tools.analysis.fitting.region import RegionAxis
    from xrd_tools.analysis.fitting.region_analyzers import REGION_2D_KEY, REGION_3D_KEY, Region2DInput, Region3DInput
    from xrd_tools.analysis.runner import AnalysisInput
    import numpy as np
    from dataclasses import replace
    from xrd_tools.analysis.fit_snapshot import FitAxis
    if bounds is not None:
        bounds = dict(bounds)
        selectors, selected_axes = [], []
        for axis in snapshot.axes:
            lo, hi = bounds[axis.name]
            if not lo < hi:
                raise ValueError("FIT_REGION_EMPTY: native axis low must be less than high")
            indices = np.flatnonzero((axis.values >= lo) & (axis.values <= hi))
            if indices.size < 2:
                raise ValueError(f"FIT_REGION_EMPTY: {axis.name} needs at least two native bins")
            selectors.append(slice(int(indices[0]), int(indices[-1]) + 1))
            selected_axes.append(FitAxis(axis.name, axis.unit, axis.values[selectors[-1]]))
        selectors = tuple(selectors)
        snapshot = replace(snapshot, axes=tuple(selected_axes), values=snapshot.values[selectors],
                           mask=None if snapshot.mask is None else snapshot.mask[selectors],
                           sigma=None if getattr(snapshot, "sigma", None) is None else snapshot.sigma[selectors])
    axes = tuple(RegionAxis(axis.name, axis.values, axis.unit) for axis in snapshot.axes)
    mask = None if snapshot.mask is None else ~snapshot.mask  # snapshot True includes; region True excludes
    sigma = getattr(snapshot, "sigma", None)
    transform, orthonormal = _replay_metric(fallback_transform, fallback_orthonormal, snapshot, len(axes))
    reason = getattr(snapshot, "reciprocal_reason", "")
    if tool == "region2d":
        if len(axes) != 2:
            raise ValueError("region2d recipe requires a selected two-dimensional slice")
        key, region = REGION_2D_KEY, Region2DInput(snapshot.values, *axes, mask, sigma, transform,
                                                reciprocal_reason=reason)
    else:
        if len(axes) != 3:
            raise ValueError("region3d recipe requires a selected fitting box")
        key, region = REGION_3D_KEY, Region3DInput(snapshot.values, axes, mask, sigma, transform, orthonormal,
                                                reciprocal_reason=reason)
    return AnalysisInput(snapshot.key.result_identity, np.empty(0), np.empty(0), metadata={key: region})


def _replay_metric(fallback_transform, fallback_orthonormal, snapshot, ndim):
    """Each input replays with its own snapshot's metric statement (review 1 F1): its columns, or none when it states
    why it has none. The recipe's explicit transform (a volume's) is only the fallback for a snapshot that states
    nothing, a sidecar captured before region fits recorded their metric."""
    import numpy as np
    own = getattr(snapshot, "reciprocal_transform", None)
    if own is not None:
        return np.asarray(own, dtype=float), False
    if getattr(snapshot, "reciprocal_reason", ""):
        return None, False
    if ndim == 3:
        return (None if fallback_transform is None else np.asarray(fallback_transform), fallback_orthonormal)
    return None, False


def run_recipe(recipe: FitNotebookRecipe, *, bundle_root: str | Path, data_root: str | Path | None = None,
               reference: SnapshotReference | SourceReference | None = None, loader=load_snapshot):
    """Execute one current request normally, including headless/script runs with no Fit click."""
    kwargs = {"data_root": data_root} if loader is load_snapshot else {}
    snapshot = loader(reference or recipe.input, bundle_root=bundle_root, **kwargs)
    return analyze_recipe_snapshot(recipe, snapshot, data_root=bundle_root if data_root is None else data_root)


def run_recipe_batch(recipe: FitNotebookRecipe, references=None, *, bundle_root: str | Path,
                     data_root: str | Path | None = None, loader=load_snapshot, on_progress=None,
                     should_cancel=None, on_frame=None):
    """Lazy hydrate-fit-release batch using the existing compact runner; no arrays retained in descriptors."""
    from xrd_tools.analysis.runner import run_batch
    root = bundle_root if data_root is None else data_root
    shared = recipe_analyzer(recipe, data_root=root)  # one analyzer for the batch (Sequential seeds across it)
    class RecipeAnalyzer:
        unit = "frame"
        kind = recipe.tool
        def analyze(self, snapshot):
            return analyze_recipe_snapshot(recipe, snapshot, data_root=root, analyzer=shared)
    analyzer = RecipeAnalyzer()
    def descriptor(reference):
        def load():
            if type(reference) is SkippedReference:  # skipped by the window's Fit all: reported in its place
                raise ValueError(reference.reason)
            kwargs = {"data_root": data_root} if loader is load_snapshot else {}
            snapshot = loader(reference, bundle_root=bundle_root, **kwargs)
            return snapshot
        load.label = reference.label
        return load
    descriptors = tuple(descriptor(reference) for reference in (recipe.batch if references is None else references))
    return run_batch(analyzer, descriptors, compact=True, on_progress=on_progress,
                     should_cancel=should_cancel, on_frame=on_frame)
