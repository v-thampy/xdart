"""The shared-component fence: page modules build no display or editor widgets of their own.

Policy: xdart_docs ``docs/design/architecture.md`` "Reusable GUI components" (maintainer, 2026-09-24;
tightened 2026-10-01, after the native RSM page's first stage built its own result view, browser menus and
Advanced dialog). A page mounts Int's owners and drives them with its own projections; where an owner falls
short, the owner is extended, with tests for every consumer. A recorded reason does not license a copy.

``_DEBT`` is the copies that existed when this fence landed (``stitch2d`` at ``3de62e92``), and, for a construct
fenced later, the copies that existed when it was fenced (FIT-TOOLS-2026-10 added tables and rectangles). Each count
is an upper bound for its file, to be lowered as the copy moves onto its owner and never raised. A new page has no
entry: its module builds none of these.

Int's own package ``tabs/scattering`` holds the shared owners and Int's page beside them. Only the owner modules
in ``_OWNER_MODULES`` build these constructs; every other module there is fenced like a page (1.2.10 review M3:
excluding the whole package hid a settings dialog, a results table and Int's asset editor). A class that subclasses
a fenced construct builds one too.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GUI = ROOT / "src" / "xdart" / "gui"
#: Int's shared owners live in ``widgets``, ``themes`` and these modules of ``tabs/scattering`` (the catalogue in
#: architecture.md "Reusable GUI components"); everything else that builds a page, a tool, a dialog or an analysis
#: window is fenced, Int's own page and dialogs included.
_OWNER_MODULES = frozenset({
    "tabs/scattering/advanced_editor.py",
    "tabs/scattering/browser_view.py",
    "tabs/scattering/fit_view.py",
    "tabs/scattering/results_table.py",
    "tabs/scattering/scientific_curves.py",
    "tabs/scattering/scientific_plot_options.py",
    "tabs/scattering/scientific_view.py",
    "tabs/scattering/shell_widgets.py",
    # RSM-FIT-WINDOWS-UI-1229 (the maintainer's surf-plot toggle): the one surface owner, beside the 3D Viewer's
    "tabs/scattering/surface_view.py",
    "tabs/scattering/trend_view.py",
    "tabs/scattering/volume_view.py",
})

_DISPLAY_OWNER = (
    "ScientificView (tabs/scattering/scientific_view.py): mount it and drive reconcile(); extend it for a "
    "new layout, or add a shared display component beside it"
)
_EDITOR_OWNER = (
    "ControlsPanel FormRow/RangeRow (widgets/controls_panel.py) or the Advanced editor "
    "(tabs/scattering/advanced_editor.py)"
)
_BROWSER_OWNER = "BrowserView (tabs/scattering/browser_view.py)"
_BROWSE_OWNER = "file_dialogs (widgets/file_dialogs.py)"
#: Codex's combined stage-2b review F2: a Preview, a provenance record or a fit's summary is read-only text
_TEXT_OWNER = "ReadOnlyTextPane or ReadOnlyTextWindow (widgets/read_only_text.py)"
#: FIT-TOOLS-2026-10 (Codex's design review F8): a fit's result rows, and a rectangle on an image
_TABLE_OWNER = "ResultsTable (tabs/scattering/results_table.py)"
_REGION_OWNER = "ScientificView's typed rectangle (set_keyed_region, RectRegion: tabs/scattering/scientific_view.py)"

#: The constructs a page must not build, with the owner that provides them.
_CALLS: dict[str, str] = {
    **dict.fromkeys(
        (
            "PlotWidget", "PlotItem", "ImageView", "ImageItem", "GraphicsLayoutWidget", "GraphicsView",
            "HistogramLUTWidget", "HistogramLUTItem", "ColorBarItem", "PlotDataItem", "PlotCurveItem",
            "ScatterPlotItem", "InfiniteLine", "LinearRegionItem", "LegendItem", "TextItem",
            "GLViewWidget", "GLVolumeItem", "GLSurfacePlotItem", "GLLinePlotItem", "ScientificImagePane",
            "ImageWidget", "PlotCursorReadout",
            "IntensityControls", "getFromMatplotlib",
        ),
        _DISPLAY_OWNER,
    ),
    **dict.fromkeys(
        ("QSpinBox", "QDoubleSpinBox", "QLineEdit", "QComboBox", "QSlider", "QCheckBox"), _EDITOR_OWNER,
    ),
    "QListWidget": _BROWSER_OWNER,
    **dict.fromkeys(("QPlainTextEdit", "QTextEdit", "QTextBrowser"), _TEXT_OWNER),
    **dict.fromkeys(("QTableWidget", "QTableView"), _TABLE_OWNER),
    "RectROI": _REGION_OWNER,
}
#: RSM-RANGES-FROM-VIEW-1229: a settled zoom or pan read as ranges is the views' Follow view; a page that reads
#: pyqtgraph's gesture signal or the plot's "A" button keeps its own copy of that rule
_FOLLOW_OWNER = ("Follow view: ScientificView.offer_follow_view and keyedViewSettled, FitView(follow_view=...) and "
                 "viewFollowed (tabs/scattering), over FollowGestures (gui_utils.py)")
_NAMES: dict[str, str] = {"matplotlib_colormaps": _DISPLAY_OWNER,
                          **dict.fromkeys(("sigRangeChangedManually", "autoBtn", "sigViewAll"), _FOLLOW_OWNER)}
#: Literal markers of a copied Data Browser header and menus.
_STRINGS: dict[str, str] = dict.fromkeys(
    ("DATA BROWSER", "fileMenuButton", "configMenuButton", "helpMenuButton"), _BROWSER_OWNER,
)

_DEBT: dict[str, dict[str, int]] = {}  # Int's page's eight file choosers moved onto file_dialogs.ask (1.2.10)


def _fenced_modules() -> list[Path]:
    roots = [GUI / "pages", GUI / "tools", GUI / "analysis"]
    roots += [path for path in sorted((GUI / "tabs").iterdir()) if path.is_dir() and path.name != "__pycache__"]
    return [path for root in roots for path in sorted(root.rglob("*.py"))
            if path.relative_to(GUI).as_posix() not in _OWNER_MODULES]


def _owner(construct: str) -> str:
    if construct.startswith("QFileDialog"):
        return _BROWSE_OWNER
    if construct.startswith("str:"):
        return _STRINGS[construct[4:]]
    return _CALLS.get(construct) or _NAMES[construct]


def _constructs(path: Path) -> Counter:
    found: Counter = Counter()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ClassDef):  # a subclass of a fenced construct builds one
            for base in node.bases:
                name = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", None)
                if name in _CALLS:
                    found[name] += 1
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in _CALLS:
                found[name] += 1
            elif name == "QFileDialog":
                found["QFileDialog"] += 1
            if isinstance(func, ast.Attribute) and isinstance(func.value, (ast.Attribute, ast.Name)):
                base = func.value.attr if isinstance(func.value, ast.Attribute) else func.value.id
                if base == "QFileDialog":
                    found[f"QFileDialog.{func.attr}"] += 1
        elif isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in _NAMES:
                found[name] += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in _STRINGS:
            found[f"str:{node.value}"] += 1
    return found


def test_page_modules_build_no_display_or_editor_widgets_of_their_own():
    offenders = []
    for path in _fenced_modules():
        key = path.relative_to(GUI).as_posix()
        allowed = _DEBT.get(key, {})
        for construct, count in sorted(_constructs(path).items()):
            if count > allowed.get(construct, 0):
                offenders.append(
                    f"{key}: {construct} x{count} (debt allows {allowed.get(construct, 0)}) -> use "
                    f"{_owner(construct)}"
                )
    assert not offenders, (
        "A page module builds what a shared owner provides. Mount the owner, or extend it with tests for "
        "every consumer (architecture.md 'Reusable GUI components'); a recorded reason does not license a "
        "copy, and _DEBT is never raised:\n" + "\n".join(offenders)
    )


def test_debt_names_only_copies_that_still_exist():
    retired = []
    for key, allowed in sorted(_DEBT.items()):
        path = GUI / key
        found = _constructs(path) if path.exists() else Counter()
        retired += [f"{key}: {construct} (debt {count}, found {found[construct]})"
                    for construct, count in sorted(allowed.items()) if found[construct] < count]
    assert not retired, "Retired copies: remove their _DEBT entries so they cannot return:\n" + "\n".join(retired)


def test_fence_covers_every_page_package_and_no_new_page_has_debt():
    fenced = {path.relative_to(GUI).as_posix() for path in _fenced_modules()}
    assert "tabs/stitch/page.py" in fenced
    assert {"tabs/scattering/page.py", "tabs/scattering/analysis_mount.py",
            "tabs/scattering/performance_diagnostics.py"} <= fenced
    assert all((GUI / key).is_file() for key in _OWNER_MODULES) and not fenced & _OWNER_MODULES
    pages = {path.name for path in (GUI / "tabs").iterdir()
             if path.is_dir() and path.name != "scattering" and path.name != "__pycache__"}
    # stitch: the fence's first debt; calibration: its two tables, fenced later (FIT-TOOLS-2026-10); scattering:
    # Int's page's own file choosers, fenced in 1.2.10
    assert {key.split("/")[1] for key in _DEBT if key.startswith("tabs/")} <= {"stitch", "calibration", "scattering"}
    assert {"stitch", "calibration"} <= pages


def test_a_copied_table_or_rectangle_is_refused_with_its_owner_named(tmp_path):
    """FIT-TOOLS-2026-10 (Codex's design review F8): a page's own table or rectangle is caught, as its plots are."""
    page = tmp_path / "page.py"
    page.write_text("from pyqtgraph.Qt import QtWidgets\nimport pyqtgraph as pg\n"
                    "table = QtWidgets.QTableWidget(0, 3)\nview = QtWidgets.QTableView()\n"
                    "box = pg.RectROI((0, 0), (1, 1))\n", encoding="utf-8")
    found = _constructs(page)
    assert (found["QTableWidget"], found["QTableView"], found["RectROI"]) == (1, 1, 1)
    assert _owner("QTableWidget") == _owner("QTableView") == _TABLE_OWNER and _owner("RectROI") == _REGION_OWNER


def test_a_page_reading_view_gestures_is_refused_with_the_follow_owner_named(tmp_path):
    """RSM-RANGES-FROM-VIEW-1229 F1: the gesture rule (a settled zoom, View all) lives once, in the shared owners."""
    page = tmp_path / "page.py"
    page.write_text("def wire(box, plot):\n    box.sigRangeChangedManually.connect(print)\n"
                    "    plot.autoBtn.clicked.connect(print)\n    box.sigViewAll.connect(print)\n", encoding="utf-8")
    found = _constructs(page)
    assert (found["sigRangeChangedManually"], found["autoBtn"], found["sigViewAll"]) == (1, 1, 1)
    assert {_owner(name) for name in found} == {_FOLLOW_OWNER}


def test_a_subclassed_editor_or_table_is_refused_like_a_constructed_one(tmp_path):
    """1.2.10 review M3: the fence matched constructor calls only, so ``class Box(QtWidgets.QComboBox)`` passed."""
    page = tmp_path / "page.py"
    page.write_text("from pyqtgraph.Qt import QtWidgets\n"
                    "class Box(QtWidgets.QComboBox):\n    pass\n"
                    "class Table(QTableWidget):\n    pass\n", encoding="utf-8")
    found = _constructs(page)
    assert (found["QComboBox"], found["QTableWidget"]) == (1, 1)


def test_only_the_shared_gi_corrections_group_builds_a_gi_corrections_row():
    """F (GI-CORRECTIONS-1222 T1, "the GUI reuse fence names it; no page owns a GI row"): the grazing-incidence
    corrections rows (their path, ``advanced_editor._GI_PATH``) are built by ``GICorrectionsGroup`` alone; Int's
    dialog, Stitch's page and RSM's page (M1) mount the group, and no other GUI module spells the rows' path."""
    gui = ROOT / "src" / "xdart" / "gui"
    from xdart.gui.tabs.scattering.advanced_editor import _GI_PATH, GICorrectionsGroup  # noqa: F401
    spelled = sorted(str(path.relative_to(gui)) for path in gui.rglob("*.py")
                     if repr(_GI_PATH)[1:-1] in path.read_text(encoding="utf-8"))
    assert spelled == ["tabs/scattering/advanced_editor.py"], spelled
    stitch = (gui / "tabs" / "stitch" / "page.py").read_text(encoding="utf-8")
    assert "GICorrectionsGroup(" in stitch  # the page mounts the owner
    rsm = (gui / "tabs" / "rsm" / "page.py").read_text(encoding="utf-8")
    assert "GICorrectionsGroup(" in rsm  # M1: RSM mounts the same owner, with no Grazing toggle
