"""Figures for the illustrated physics guides, drawn by xdart's own code (NEXT-128-HELP-GUIDES).

The maintainer chose "Generate from xdart's code" (2026-10-31): each computed figure in a guide
(``src/xrd_tools/assets/help/*.html``) is drawn here with xrd_tools' real models and written as static SVG between
``<!-- figure:name -->`` and ``<!-- /figure -->``. The models are the peak profiles (``fit.get_peak_model``), the
fitter (``fit.fit_peaks``, ``fit.peak_component_curves``), the template background, Phase Analysis's width models
and texture correction, and its phase engine. The shared stylesheet sits between ``<!-- style -->`` and
``<!-- /style -->`` in every guide. The pages run no script; their CSS colours the SVG through classes, in light and
dark.

``render_guide(text)`` regenerates every figure and the stylesheet of a guide's text. tests/core/test_help_guides.py
fails when a shipped guide no longer matches the code. ``python -m xrd_tools.guide_figures`` rewrites the shipped
guides in place. Noise comes from seeded legacy generators (stable across numpy versions), a fit's free values are
rounded to four significant figures before drawing, no threshold falls on a sample, and coordinates are rounded to
0.1 px to suppress small numerical differences. The exact regeneration test detects remaining drift, including
changes in a scientific dependency's model; rounding is not a guarantee against every future library change.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from html import escape
from pathlib import Path
import re

import numpy as np

from xrd_tools.help_topics import GUIDE_DIR

__all__ = ["GUIDE_CSS", "FIGURES", "correlation_length", "gi_depth", "gi_field", "gi_pose", "region_profiles",
           "region_widths", "region_xi", "render_guide", "signal_background", "strain_fit",
           "strain_scatter", "template_fit", "williamson_hall", "write_guides"]

#: the stylesheet every guide carries (one source, so the guides never drift apart): xdart's plot colours, light and
#: dark, offline system fonts
GUIDE_CSS = """
:root {
  --bg: #f3f5f8; --panel: #ffffff; --fg: #1b2230; --muted: #566273; --rule: #d6dce5; --soft: #eceff5;
  --accent: #555f99; --data: #3f4859; --fit: #7446d0; --bgc: #23845a; --tmpl: #8a8f99;
  --c1: #c2571a; --c2: #1f72ad; --c3: #b02f72; --c4: #7a6a12; --resid: #c0405f; --range: rgba(116, 70, 208, .09);
  --good: #23845a; --bad: #b3262f;
  --display: "Iowan Old Style", "Palatino Linotype", Palatino, "Book Antiqua", Georgia, serif;
  --body: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #12161d; --panel: #19202a; --fg: #e3e8ef; --muted: #9aa6b4; --rule: #2b3543; --soft: #202a36;
    --accent: #a7afd6; --data: #d2d2dc; --fit: #bd93f9; --bgc: #82c8a0; --tmpl: #8d96a3;
    --c1: #f0a35e; --c2: #6fb7e8; --c3: #f08cb8; --c4: #e3cf6e; --resid: #e68597; --range: rgba(189, 147, 249, .11);
    --good: #82c8a0; --bad: #f07a7a; color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #12161d; --panel: #19202a; --fg: #e3e8ef; --muted: #9aa6b4; --rule: #2b3543; --soft: #202a36;
  --accent: #a7afd6; --data: #d2d2dc; --fit: #bd93f9; --bgc: #82c8a0; --tmpl: #8d96a3;
  --c1: #f0a35e; --c2: #6fb7e8; --c3: #f08cb8; --c4: #e3cf6e; --resid: #e68597; --range: rgba(189, 147, 249, .11);
  --good: #82c8a0; --bad: #f07a7a; color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.6 var(--body);
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 28px 56px; }
main { max-width: 860px; margin: 0 auto; display: flex; flex-direction: column; gap: 30px; }
h1, h2 { font-family: var(--display); font-weight: 650; line-height: 1.2; margin: 0; text-wrap: balance; }
h1 { font-size: clamp(27px, 4.6vw, 38px); }
h2 { font-size: 22px; }
p { margin: 0; max-width: 68ch; }
.eyebrow { font: 500 12px var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
.lead { font-size: 17px; }
.group { font: 600 12px var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--accent);
  border-top: 1px solid var(--rule); padding-top: 14px; margin-bottom: -16px; }
header, section { display: flex; flex-direction: column; gap: 12px; }
figure { margin: 0; background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 14px;
  display: flex; flex-direction: column; gap: 10px; }
.plot { overflow-x: auto; }
svg { display: block; width: 100%; height: auto; min-width: 340px; }
svg.wide { min-width: 640px; }
figcaption { font-size: 13.5px; color: var(--muted); max-width: 74ch; }
code, .mono { font-family: var(--mono); font-size: .9em; }
.key { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: var(--muted); }
.key span { display: inline-flex; align-items: center; gap: 6px; }
.key i { display: inline-block; width: 18px; height: 0; border-top: 2.5px solid currentColor; }
.key i.dash { border-top-style: dashed; }
.key i.dot { width: 7px; height: 7px; border: 0; border-radius: 50%; background: currentColor; }
.k-data { color: var(--data); } .k-fit { color: var(--fit); } .k-bg { color: var(--bgc); } .k-res { color: var(--resid); }
.k-c1 { color: var(--c1); } .k-c2 { color: var(--c2); } .k-c3 { color: var(--c3); } .k-c4 { color: var(--c4); }
.k-tm { color: var(--tmpl); } .k-half { color: var(--muted); }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; }
.fact { background: var(--soft); border-radius: 5px; padding: 9px 11px; font-size: 13px; color: var(--muted); min-width: 0; }
.fact b { display: block; color: var(--fg); font: 600 14px var(--body); }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; min-width: 520px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }
th { font: 600 12px var(--mono); letter-spacing: .05em; text-transform: uppercase; color: var(--muted); }
td.yes { color: var(--good); font-weight: 600; white-space: nowrap; } td.no { color: var(--bad); font-weight: 600; white-space: nowrap; }
ul { margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 4px; max-width: 70ch; }
footer { font-size: 13px; color: var(--muted); border-top: 1px solid var(--rule); padding-top: 14px; }
a { color: var(--accent); }
svg text { font: 12px var(--body); fill: var(--muted); }
svg text.axis { font-size: 12.5px; fill: var(--fg); }
svg text.note { font-style: italic; }
svg text.lab { font-size: 13px; fill: var(--fg); }
svg text.eq { font: 16px var(--display); fill: var(--fg); }
svg text.strong { fill: var(--bgc); font-weight: 600; }
svg text.bt { font-weight: 600; fill: var(--fg); font-size: 13px; }
svg .plotbox { fill: none; stroke: var(--rule); }
svg .grid { stroke: var(--rule); stroke-width: .6; opacity: .7; }
svg .tick { stroke: var(--muted); }
svg .range, svg .area { fill: var(--range); stroke: none; }
svg .pt { fill: var(--data); }
svg .pt-open { fill: var(--panel); stroke: var(--data); stroke-width: 1.4; }
svg .fit { fill: none; stroke: var(--fit); stroke-width: 2.2; }
svg .bgc { fill: none; stroke: var(--bgc); stroke-width: 1.6; stroke-dasharray: 7 5; }
svg .tmpl { fill: none; stroke: var(--tmpl); stroke-width: 1.4; stroke-dasharray: 2 4; }
svg .c1, svg .c2, svg .c3, svg .c4 { fill: none; stroke-width: 1.5; }
svg .c1 { stroke: var(--c1); } svg .c2 { stroke: var(--c2); } svg .c3 { stroke: var(--c3); } svg .c4 { stroke: var(--c4); }
svg .stick { stroke: var(--accent); stroke-width: 1.6; }
svg .marker { stroke: var(--accent); stroke-width: 1; stroke-dasharray: 2 3; }
svg .resid { fill: none; stroke: var(--resid); stroke-width: 1.2; }
svg .zero, svg .half { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 4; }
svg .err { stroke: var(--data); stroke-width: 1; opacity: .6; }
svg .ann { stroke: var(--fg); stroke-width: 1.1; fill: none; }
svg .mk { fill: var(--fg); } svg .mk-beam { fill: var(--c2); } svg .mk-q { fill: var(--fit); } svg .mk-flow { fill: var(--muted); }
svg .plane { stroke: var(--muted); stroke-width: 1.4; }
svg .beam { stroke: var(--c2); stroke-width: 2.2; fill: none; }
svg .qvec { stroke: var(--fit); stroke-width: 3; fill: none; }
svg .box { fill: var(--panel); stroke: var(--rule); stroke-width: 1.2; }
svg .box.good { stroke: var(--good); } svg .box.bad { stroke: var(--bad); } svg .box.quiet { stroke-dasharray: 4 3; }
svg .flow { stroke: var(--muted); stroke-width: 1.4; fill: none; }
"""


def _f(value: float) -> str:
    """A coordinate as SVG text: 0.1 px, never "-0.0" (the same digits on every platform)."""
    text = f"{round(float(value), 1):.1f}"
    return "0.0" if text == "-0.0" else text


def _num(value: float) -> str:
    """A tick label: an integer above 100, else at most two decimals."""
    value = float(value)
    if abs(value) < 1e-9:
        return "0"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.2f}".rstrip("0").rstrip(".")


def _ticks(lo: float, hi: float, count: int) -> list[float]:
    raw = (hi - lo) / count
    magnitude = 10.0 ** np.floor(np.log10(raw))
    step = next(s * magnitude for s in (1, 2, 2.5, 5, 10) if s * magnitude >= raw * (1 - 1e-12))
    first = np.ceil(lo / step - 1e-9) * step
    return [round(float(t), 9) for t in np.arange(first, hi + step * 1e-6, step)]


class _Svg:
    """One figure's SVG: elements in drawing order, styled by class (the guide's stylesheet colours them)."""

    def __init__(self, width: int, height: int, label: str, *, wide: bool = False):
        self.width, self.height, self.label, self.wide = width, height, label, wide
        self.parts: list[str] = []

    def add(self, tag: str, attrs: dict, text: str | None = None) -> None:
        rendered = " ".join(f'{key}="{escape(str(value), quote=True)}"' for key, value in attrs.items())
        self.parts.append(f"<{tag} {rendered}></{tag}>" if text is None else
                          f"<{tag} {rendered}>{escape(text, quote=False)}</{tag}>")

    def text(self, x, y, text, cls=None, anchor=None, **attrs):
        values = {"x": _f(x), "y": _f(y), **attrs}
        if cls:
            values["class"] = cls
        if anchor:
            values["text-anchor"] = anchor
        self.add("text", values, text)

    def line(self, x1, y1, x2, y2, cls, **attrs):
        self.add("line", {"x1": _f(x1), "y1": _f(y1), "x2": _f(x2), "y2": _f(y2), "class": cls, **attrs})

    def path(self, d: str, cls: str, **attrs):
        self.add("path", {"d": d, "class": cls, **attrs})

    def arrow_marker(self, name: str, cls: str = "mk") -> str:
        """A one-figure arrowhead (ids are page-wide, so each figure names its own); returns its url()."""
        self.parts.append(f'<defs><marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
                          f'markerHeight="6" orient="auto-start-reverse"><path class="{cls}" d="M0 0 L10 5 L0 10 z">'
                          f'</path></marker></defs>')
        return f"url(#{name})"

    def render(self) -> str:
        cls = ' class="wide"' if self.wide else ""
        return (f'<svg{cls} viewBox="0 0 {self.width} {self.height}" role="img" '
                f'aria-label="{escape(self.label, quote=True)}">' + "".join(self.parts) + "</svg>")


@dataclass(frozen=True)
class _Frame:
    box: tuple[float, float, float, float]
    xr: tuple[float, float]
    yr: tuple[float, float]

    def X(self, x):
        bx, _by, bw, _bh = self.box
        return bx + (float(x) - self.xr[0]) / (self.xr[1] - self.xr[0]) * bw

    def Y(self, y):
        _bx, by, _bw, bh = self.box
        return by + bh - (float(y) - self.yr[0]) / (self.yr[1] - self.yr[0]) * bh

    def d(self, xs, ys) -> str:
        return " ".join(f"{'L' if i else 'M'}{_f(self.X(x))} {_f(self.Y(y))}" for i, (x, y) in enumerate(zip(xs, ys)))


def _frame(svg: _Svg, box, xr, yr, *, nx=6, ny=4, xlabel="", ylabel="", xlabels=True, ylabels=True) -> _Frame:
    """Axes with a light grid, ticks and labels; returns the panel's scale."""
    frame = _Frame(tuple(box), tuple(xr), tuple(yr))
    bx, by, bw, bh = box
    for t in _ticks(xr[0], xr[1], nx):
        svg.line(frame.X(t), by, frame.X(t), by + bh, "grid")
        svg.line(frame.X(t), by + bh, frame.X(t), by + bh + 4, "tick")
        if xlabels:
            svg.text(frame.X(t), by + bh + 17, _num(t), anchor="middle")
    for t in _ticks(yr[0], yr[1], ny):
        svg.line(bx, frame.Y(t), bx + bw, frame.Y(t), "grid")
        svg.line(bx - 4, frame.Y(t), bx, frame.Y(t), "tick")
        if ylabels:
            svg.text(bx - 7, frame.Y(t) + 4, _num(t), anchor="end")
    svg.add("rect", {"x": _f(bx), "y": _f(by), "width": _f(bw), "height": _f(bh), "class": "plotbox"})
    if xlabel:
        svg.text(bx + bw / 2, by + bh + 35, xlabel, "axis", "middle")
    if ylabel:
        cy = by + bh / 2
        svg.text(15, cy, ylabel, "axis", "middle", transform=f"rotate(-90 15 {_f(cy)})")
    return frame


def _dots(svg: _Svg, frame: _Frame, xs, ys, r=2.0):
    for x, y in zip(xs, ys):
        svg.add("circle", {"cx": _f(frame.X(x)), "cy": _f(frame.Y(y)), "r": _f(r), "class": "pt"})


def _noise(seed: int, size: int) -> np.ndarray:
    return np.random.RandomState(seed).standard_normal(size)  # the legacy generator's stream never changes


def _pseudo_voigt(x, center, fwhm, height, fraction=0.5):
    """xdart's pseudo-Voigt profile (lmfit's, through fit.get_peak_model; FWHM = 2σ) scaled to ``height``."""
    from xrd_tools.analysis.fitting.fit import get_peak_model
    y = get_peak_model("pseudovoigt").eval(x=np.asarray(x, dtype=float), amplitude=1.0, center=center,
                                           sigma=fwhm / 2.0, fraction=fraction)
    peak = get_peak_model("pseudovoigt").eval(x=np.array([center]), amplitude=1.0, center=center, sigma=fwhm / 2.0,
                                              fraction=fraction)[0]
    return height * y / peak


def _settled(fit_result):
    """A fit's parameters with each free value rounded to four significant figures, and a value within 10⁻⁴ of its
    bound's span pinned to that bound (where a solver stops near a bound depends on its path). The figures draw from
    these to suppress changes in a fit's last digits across platforms and library builds. G6 checks the resulting
    SVG against the shipped figure; changes that cross a rounding boundary remain detectable."""
    params = fit_result.params.copy()
    for parameter in params.values():
        if parameter.expr is not None:
            continue
        value, low, high = float(parameter.value), float(parameter.min), float(parameter.max)
        span = high - low if np.isfinite(low) and np.isfinite(high) else max(abs(value), 1.0)
        for bound in (low, high):
            if np.isfinite(bound) and abs(value - bound) <= 1e-4 * span:
                value = bound
        parameter.set(value=float(f"{value:.4g}"))
    return params


# ---- the Peak Fitter's figures ------------------------------------------------------------------------------

def _measures() -> str:
    """One peak and the three numbers that carry its physics: position, width at half maximum, area."""
    svg = _Svg(680, 290, "One peak annotated with its position, width at half maximum and area")
    head = svg.arrow_marker("ga-measures")
    q0, fwhm, height = 2.0, 0.05, 600.0
    xs = np.linspace(1.8, 2.2, 401)
    base = 80.0 + 20.0 * xs
    peak = _pseudo_voigt(xs, q0, fwhm, height)
    frame = _frame(svg, (64, 16, 596, 222), (1.8, 2.2), (0, 760), nx=8, xlabel="q (Å⁻¹)", ylabel="Intensity")
    upper = frame.d(xs, base + peak)
    lower = " ".join(f"L{_f(frame.X(x))} {_f(frame.Y(y))}" for x, y in zip(xs[::-1], base[::-1]))
    svg.path(f"{upper} {lower} Z", "area")
    svg.path(frame.d(xs, base), "bgc")
    svg.path(frame.d(xs, base + peak), "fit")
    top = 80.0 + 20.0 * q0 + height
    svg.line(frame.X(q0), frame.Y(top), frame.X(q0), 16 + 222, "marker")
    svg.text(frame.X(q0) + 8, frame.Y(top) + 4, "position q₀ → d = 2π/q₀", "lab")
    half = 80.0 + 20.0 * q0 + height / 2
    left, right = q0 - fwhm / 2, q0 + fwhm / 2  # the profile's own width at half maximum
    svg.path(f"M{_f(frame.X(left))} {_f(frame.Y(half))} L{_f(frame.X(right))} {_f(frame.Y(half))}", "ann",
             **{"marker-start": head, "marker-end": head})
    svg.text(frame.X(right) + 8, frame.Y(half) + 4, "width Δq → size and microstrain", "lab")
    svg.text(frame.X(q0 - 0.125), frame.Y(80.0 + 20.0 * (q0 - 0.125)) - 34, "area → amount, |F|², texture", "lab",
             "middle")
    return svg.render()


@dataclass(frozen=True)
class WilliamsonHall:
    """The Williamson-Hall figure's numbers, from Phase Analysis's own Scherrer width model."""

    k: float
    size_angstrom: float
    strain: float
    svg: str


def williamson_hall() -> WilliamsonHall:
    """Six reflections' widths from ``phase_fitting._scherrer_sigma`` (size 40 nm, microstrain 0.2 %, 2 % scatter);
    xdart adds size and strain in quadrature, FWHM² = (2πK/D)² + (2εq)², so FWHM² against q² is a line whose
    intercept gives the size and whose slope gives the strain."""
    from xrd_tools.analysis.fitting.phase_fitting import _SCHERRER_K, _scherrer_sigma
    size, strain = 400.0, 0.002
    qs = np.array([1.8, 2.6, 3.1, 3.7, 4.5, 5.2])
    widths = 2.0 * _scherrer_sigma(qs, size, strain) * (1.0 + 0.02 * _noise(31, qs.size))
    slope, intercept = np.polyfit(qs ** 2, widths ** 2, 1)
    size_fit, strain_fit = 2 * np.pi * _SCHERRER_K / np.sqrt(intercept), np.sqrt(slope) / 2
    svg = _Svg(680, 270, "Williamson-Hall plot: width squared against q squared for six reflections, a line whose "
                         "intercept gives the crystallite size and slope the microstrain")
    scale = 1e4  # FWHM² in 10⁻⁴ Å⁻²
    frame = _frame(svg, (76, 16, 584, 196), (0, 30), (0, 8), nx=6, ny=4, xlabel="q² (Å⁻²)",
                   ylabel="FWHM² (10⁻⁴ Å⁻²)")
    line_x = np.array([0.0, 30.0])
    svg.path(frame.d(line_x, scale * (intercept + slope * line_x)), "fit")
    _dots(svg, frame, qs ** 2, scale * widths ** 2, r=4)
    svg.line(frame.X(0), frame.Y(scale * intercept), frame.X(5), frame.Y(scale * intercept), "half")
    svg.text(frame.X(0.6), frame.Y(scale * intercept) + 20,
             f"intercept (2πK/D)²: size D = {size_fit / 10:.0f} nm", "lab")
    svg.text(frame.X(29.5), frame.Y(3.0), f"slope (2ε)²: microstrain ε = {100 * strain_fit:.2f} %", "lab", "end")
    return WilliamsonHall(float(_SCHERRER_K), float(size_fit), float(strain_fit), svg.render())


def _anatomy() -> str:
    """A real fit by xdart's fitter: three pseudo-Voigt peaks on a sloped background, inside a fit range."""
    from xrd_tools.analysis.fitting.fit import fit_peaks, peak_component_curves
    centres, heights, fwhms = (1.9, 2.45, 3.1), (520.0, 360.0, 260.0), (0.06, 0.07, 0.08)
    xs = np.linspace(1.4, 3.6, 221)
    truth = 120.0 + 40.0 * xs + sum(_pseudo_voigt(xs, c, w, h) for c, h, w in zip(centres, heights, fwhms))
    ys = truth + np.sqrt(truth) * 1.1 * _noise(7, xs.size)
    lo, hi = 1.605, 3.445  # between samples, so no point sits on the range's edge
    inside = (xs >= lo) & (xs <= hi)
    x_in, y_in = xs[inside], ys[inside]
    result = fit_peaks(x_in, y_in, positions=list(centres), model="pseudovoigt", background="linear")
    fitted = _settled(result.fit_result)
    names = tuple(fitted)
    values = tuple(float(fitted[name].value) for name in names)
    components = peak_component_curves("pseudovoigt", names, values, x_in)
    model = result.fit_result.model
    background = np.asarray(model.eval_components(params=fitted, x=x_in)["bg_"], dtype=float)
    best = np.asarray(model.eval(fitted, x=x_in), dtype=float)
    svg = _Svg(680, 360, "A fit by xdart's fitter: data points, the total fit, a sloped background and three peak "
                         "components over the fit range, with the residual below")
    upper = _frame(svg, (64, 14, 596, 214), (1.4, 3.6), (0, 900), nx=11, ylabel="Intensity", xlabels=False)
    svg.add("rect", {"x": _f(upper.X(lo)), "y": "14.0", "width": _f(upper.X(hi) - upper.X(lo)), "height": "214.0",
                     "class": "range"})
    svg.text((upper.X(lo) + upper.X(hi)) / 2, 29, "fit range: drag it on the plot, or type it", "note", "middle")
    for index, (_name, curve) in enumerate(components):
        svg.path(upper.d(x_in, curve), f"c{index + 1}")
    svg.path(upper.d(x_in, background), "bgc")
    _dots(svg, upper, xs, ys)
    svg.path(upper.d(x_in, best), "fit")
    for index in range(len(centres)):
        centre = fitted[f"p{index}_center"].value
        svg.line(upper.X(centre), 36, upper.X(centre), 228, "marker")
    lower = _frame(svg, (64, 256, 596, 62), (1.4, 3.6), (-90, 90), nx=11, ny=4, xlabel="q (Å⁻¹)")
    svg.line(64, lower.Y(0), 660, lower.Y(0), "zero")
    svg.path(lower.d(x_in, y_in - best), "resid")
    svg.text(15, 287, "residual", "axis", "middle", transform="rotate(-90 15 287.0)")
    return svg.render()


def _profiles() -> str:
    """Five of xdart's peak models, each scaled to height 1 and to its own width at half maximum (the model's
    ``fwhm``)."""
    from xrd_tools.analysis.fitting.fit import get_peak_model
    specs = (("gaussian", {"sigma": 1.0}, "c2"), ("lorentzian", {"sigma": 1.0}, "c1"),
             ("pseudovoigt", {"sigma": 1.0, "fraction": 0.5}, "fit"), ("pearson7", {"sigma": 1.0, "expon": 1.5}, "c4"),
             ("split_pseudovoigt", {"sigma": 0.7, "sigma_r": 1.4, "fraction": 0.5}, "c3"))
    svg = _Svg(680, 300, "Five peak profiles with the same height and the same full width at half maximum")
    frame = _frame(svg, (60, 14, 600, 222), (-2.5, 2.5), (0, 1.05), nx=10, ny=4,
                   xlabel="distance from the centre, in widths at half maximum", ylabel="height, scaled to 1")
    svg.line(60, frame.Y(0.5), 660, frame.Y(0.5), "half")
    svg.text(654, frame.Y(0.5) - 6, "half maximum", "note", "end")
    xs = np.linspace(-2.5, 2.5, 501)
    for name, values, cls in specs:
        model = get_peak_model(name)
        params = model.make_params(amplitude=1.0, center=0.0, **values)
        width = float(params["fwhm"].value)  # the model's own width at half maximum
        height = float(model.eval(params, x=np.array([0.0]))[0])  # each profile peaks at its centre
        svg.path(frame.d(xs, np.asarray(model.eval(params, x=xs * width), dtype=float) / height), cls)
    return svg.render()


@dataclass(frozen=True)
class TemplateFit:
    """The template figure's fit: the scale xdart's fitter found for the substrate's pattern."""

    amplitude: float
    svg: str


def template_fit() -> TemplateFit:
    """A glass-like substrate pattern scaled by 1.6 under three sharp peaks, fitted with background="template"."""
    from xrd_tools.analysis.fitting.fit import fit_peaks
    xs = np.linspace(1.0, 5.0, 241)
    template = 30.0 + 55.0 * np.exp(-(((xs - 2.2) / 0.9) ** 2)) + 8.0 * np.sin(3.0 * xs)
    centres, heights, fwhms = (1.8, 3.0, 4.1), (180.0, 140.0, 90.0), (0.05, 0.06, 0.07)
    truth = 1.6 * template + sum(_pseudo_voigt(xs, c, w, h) for c, h, w in zip(centres, heights, fwhms))
    ys = truth + np.sqrt(truth) * 0.9 * _noise(11, xs.size)
    result = fit_peaks(xs, ys, positions=list(centres), model="pseudovoigt", background="template",
                       background_template=(xs, template))
    fitted = _settled(result.fit_result)
    amplitude = float(fitted["bg_A"].value)
    svg = _Svg(680, 300, "A measured substrate pattern, the same pattern scaled by the fitted bg_A, and the sample's "
                         "data and fit")
    frame = _frame(svg, (64, 14, 596, 222), (1, 5), (0, 360), nx=8, xlabel="q (Å⁻¹)", ylabel="Intensity")
    svg.path(frame.d(xs, template), "tmpl")
    svg.path(frame.d(xs, amplitude * template), "bgc")
    _dots(svg, frame, xs, ys, r=1.9)
    svg.path(frame.d(xs, np.asarray(result.fit_result.model.eval(fitted, x=xs), dtype=float)), "fit")
    at = int(np.argmin(np.abs(xs - 4.7)))
    svg.text(frame.X(4.95), frame.Y(template[at]) + 18, "measured substrate (the template)", "note", "end")
    svg.text(frame.X(2.4), frame.Y(185), f"template × bg_A = {amplitude:.2f}", "note strong", "middle")
    return TemplateFit(amplitude, svg.render())


def _weights() -> str:
    """Points with their measured σ around one peak, fitted with weights 1/σ by xdart's fitter."""
    from xrd_tools.analysis.fitting.fit import fit_peaks
    xs = np.linspace(1.6, 2.4, 33)
    truth = 40.0 + _pseudo_voigt(xs, 2.0, 0.12, 300.0, fraction=0.4)
    sigma = np.sqrt(truth) * 1.3
    ys = truth + sigma * _noise(23, xs.size)
    result = fit_peaks(xs, ys, positions=[2.0], model="pseudovoigt", background="constant", weights=1.0 / sigma)
    fine = np.linspace(1.6, 2.4, 161)
    svg = _Svg(680, 220, "Data points with their uncertainties around one peak, and the weighted fit")
    frame = _frame(svg, (64, 12, 596, 150), (1.6, 2.4), (0, 440), nx=8, ny=4, xlabel="q (Å⁻¹)", ylabel="Intensity")
    for x, y, s in zip(xs, ys, sigma):
        svg.line(frame.X(x), frame.Y(y - s), frame.X(x), frame.Y(y + s), "err")
    _dots(svg, frame, xs, ys, r=2.4)
    svg.path(frame.d(fine, np.asarray(result.fit_result.model.eval(_settled(result.fit_result), x=fine),
                                      dtype=float)), "fit")
    return svg.render()


# ---- Phase Analysis's figures -------------------------------------------------------------------------------

_CSCL = """data_CsCl
_symmetry_space_group_name_H-M   'P m -3 m'
_cell_length_a   4.12000000
_cell_length_b   4.12000000
_cell_length_c   4.12000000
_cell_angle_alpha   90.00000000
_cell_angle_beta   90.00000000
_cell_angle_gamma   90.00000000
_symmetry_Int_Tables_number   221
loop_
 _symmetry_equiv_pos_as_xyz
  'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Cs  Cs0  0.00000000  0.00000000  0.00000000  1
  Cl  Cl1  0.50000000  0.50000000  0.50000000  1
"""
#: rock salt written out site by site (P 1), so no symmetry expansion is involved
_NACL = """data_NaCl
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   5.64000000
_cell_length_b   5.64000000
_cell_length_c   5.64000000
_cell_angle_alpha   90.00000000
_cell_angle_beta   90.00000000
_cell_angle_gamma   90.00000000
_symmetry_Int_Tables_number   1
loop_
 _symmetry_equiv_pos_as_xyz
  'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Na  Na0  0.0  0.0  0.0  1
  Na  Na1  0.0  0.5  0.5  1
  Na  Na2  0.5  0.0  0.5  1
  Na  Na3  0.5  0.5  0.0  1
  Cl  Cl0  0.5  0.5  0.5  1
  Cl  Cl1  0.5  0.0  0.0  1
  Cl  Cl2  0.0  0.5  0.0  1
  Cl  Cl3  0.0  0.0  0.5  1
"""
#: Å: peak positions in q do not depend on it; the intensities carry the Lorentz-polarization factor, evaluated at
#: each reflection's angle for this wavelength
_WAVELENGTH = 1.0


def _phase(cif: str, name: str, q_range):
    from xrd_tools.analysis.phase_references import PhaseEntry, phase_model
    entry = PhaseEntry(hashlib.sha256(cif.encode()).hexdigest(), name, "cif", cif.encode())
    return phase_model(entry, wavelength_angstrom=_WAVELENGTH, q_range=q_range)


def _phase_patterns(models, q, scales, sigma=0.012):
    """Each phase's pattern on ``q`` from xdart's phase engine (a fixed Gaussian width), and their sum."""
    from xrd_tools.analysis.fitting.phase_fitting import PhaseFitter
    fitter = PhaseFitter(q, np.zeros_like(q))
    extent = (float(q.min()), float(q.max()))
    for model in models:
        fitter.add_phase(model, q_range=extent, min_intensity=0.0)
    params = fitter.build_parameters(phase_profile="gaussian", width_model="fixed")
    params["q_shift"].set(value=0.0)
    for index, scale in enumerate(scales):
        params[f"p{index}_scale"].set(value=scale)
        params[f"p{index}_sigma"].set(value=sigma)
    parts = [np.asarray(fitter.eval_phase(index, params), dtype=float) for index in range(len(models))]
    return parts, np.asarray(fitter.eval_model(params), dtype=float)


def _pattern() -> str:
    """CsCl's pattern from its structure: positions from the lattice, heights from the structure factor."""
    q = np.linspace(1.0, 6.0, 1001)
    model = _phase(_CSCL, "CsCl", (1.0, 6.0))
    (part,), _total = _phase_patterns((model,), q, (1.0,))
    top = float(part.max())
    svg = _Svg(680, 290, "CsCl's diffraction pattern computed from its crystal structure, with each reflection's "
                         "indices")
    frame = _frame(svg, (64, 14, 596, 222), (1.0, 6.0), (0, 1.15), nx=10, ny=4, xlabel="q (Å⁻¹)",
                   ylabel="Intensity, scaled to 1")
    svg.path(frame.d(q, part / top), "fit")
    heights = {peak.q: float(np.interp(peak.q, q, part)) / top for peak in model.peaks if 1.0 <= peak.q <= 6.0}
    placed: list[float] = []
    for peak in sorted(model.peaks, key=lambda p: -heights.get(p.q, 0.0)):  # the strongest first; none overlap
        height = heights.get(peak.q, 0.0)
        if height < 0.08 or any(abs(frame.X(peak.q) - x) < 40 for x in placed):
            continue
        placed.append(frame.X(peak.q))
        label = "(" + "".join(str(i) for i in sorted((abs(i) for i in peak.hkl), reverse=True)) + ")"  # cubic family
        svg.text(frame.X(peak.q), frame.Y(height) - 6, label, "lab", "middle")
    return svg.render()


def _widths() -> str:
    """Peak width against q from Phase Analysis's two width models: Caglioti (the instrument) and Scherrer (size and
    microstrain), xdart's own functions."""
    from xrd_tools.analysis.fitting.phase_fitting import _caglioti_sigma, _scherrer_sigma
    q = np.linspace(0.5, 6.0, 221)
    caglioti = 1e3 * np.asarray(_caglioti_sigma(q, 4e-6, 0.0, 2.5e-5), dtype=float)
    scherrer = 1e3 * np.asarray(_scherrer_sigma(q, 300.0, 0.0015), dtype=float)
    svg = _Svg(680, 270, "Peak width against q from the Caglioti instrument model and the Scherrer size and strain "
                         "model")
    frame = _frame(svg, (70, 14, 590, 200), (0.5, 6.0), (0, 16), nx=11, ny=4, xlabel="q (Å⁻¹)",
                   ylabel="width σ (10⁻³ Å⁻¹)")
    svg.path(frame.d(q, caglioti), "c2")
    svg.path(frame.d(q, scherrer), "c1")
    svg.text(frame.X(0.6), frame.Y(3.0), "Caglioti: the instrument", "lab")
    svg.text(frame.X(0.6), frame.Y(14.0), "Scherrer: crystallite size and microstrain", "lab")
    return svg.render()


def _texture() -> str:
    """The March-Dollase factor from Phase Analysis's own correction, against the angle between a reflection's normal
    and the texture axis."""
    from xrd_tools.analysis.fitting.phase_fitting import _march_dollase
    angle = np.linspace(0.0, 90.0, 181)
    directions = np.column_stack([np.sin(np.radians(angle)), np.zeros_like(angle), np.cos(np.radians(angle))])
    svg = _Svg(680, 270, "March-Dollase intensity factor against the angle between a reflection's normal and the "
                         "texture axis, for plate-like, random and needle-like texture")
    frame = _frame(svg, (64, 14, 596, 200), (0, 90), (0, 4.8), nx=9, ny=4,
                   xlabel="angle between the reflection's normal and the texture axis (°)",
                   ylabel="intensity factor")
    for r, cls in ((0.6, "c1"), (1.0, "zero"), (1.6, "c2")):
        factor = np.asarray(_march_dollase(directions, np.eye(3), np.array([0.0, 0.0, 1.0]), r), dtype=float)
        svg.path(frame.d(angle, factor), cls)
    svg.text(frame.X(26), frame.Y(2.5), "r = 0.6: plate-like", "lab")
    svg.text(frame.X(3), frame.Y(1.0) - 8, "r = 1: random powder", "lab")
    svg.text(frame.X(88), frame.Y(1.6 ** 1.5) - 8, "r = 1.6: needle-like", "lab", "end")
    return svg.render()


def _mixture() -> str:
    """Two phases' patterns from xdart's phase engine and their sum, shifted up so each phase's own curve shows: what
    Phase Analysis fits, with one scale per phase."""
    q = np.linspace(1.0, 6.0, 1001)
    models = (_phase(_CSCL, "CsCl", (1.0, 6.0)), _phase(_NACL, "NaCl", (1.0, 6.0)))
    parts, total = _phase_patterns(models, q, (1.0, 0.6))
    top = float(total.max())
    shift = 1.2
    svg = _Svg(680, 320, "A two-phase pattern: the CsCl and NaCl patterns from their structures, and their sum drawn "
                         "above them")
    frame = _frame(svg, (64, 14, 596, 252), (1.0, 6.0), (0, 2.3), nx=10, ny=4, xlabel="q (Å⁻¹)",
                   ylabel="Intensity", ylabels=False)
    svg.path(frame.d(q, parts[0] / top), "c2")
    svg.path(frame.d(q, parts[1] / top), "c1")
    svg.path(frame.d(q, shift + total / top), "fit")
    svg.text(frame.X(5.95), frame.Y(shift + 0.62), "their sum, what is fitted", "note", "end")
    svg.text(frame.X(5.95), frame.Y(0.62), "each phase's pattern × its scale", "note", "end")
    return svg.render()


# ---- Strain Analysis's figures ------------------------------------------------------------------------------

_PT111_D0 = 3.9231 / np.sqrt(3.0)  # Å, platinum's 111 spacing (a = 3.9231 Å)
_PT_E, _PT_NU = 168e9, 0.38  # Pa; platinum's isotropic constants, the assumption ElasticConstants.from_E_nu names
_STRESS = 1.0e9  # Pa, equibiaxial in-plane tension
#: degrees, each branch's sectors, above the missing wedge (|χ| below about the Bragg angle, 12.7° for Pt 111 at 1 Å)
_PSI_PLUS = (16.0, 22.0, 28.0, 34.0, 40.0, 46.0, 52.0, 58.0, 64.0, 70.0)
_PSI_MINUS = (19.0, 25.0, 31.0, 37.0, 43.0, 49.0, 55.0, 61.0, 67.0)
_D_ERR = 2.0e-5  # Å, each sector's d error


@dataclass(frozen=True)
class StrainFigure:
    """A Strain guide figure's numbers, from Strain Analysis's own regression (``strain.strain_regression``)."""

    stress: float
    psi_star_deg: float
    reduced_chi_squared: float | None
    notice: str
    svg: str


def _strain_points(seed: int, scatter: float):
    """Synthetic Pt 111 sectors on both χ branches under 1 GPa of equibiaxial stress at a free surface, where
    ε(ψ) = ½s2·σ·sin²ψ + 2·s1·σ; each d scatters ``scatter`` times its error."""
    from xrd_tools.analysis.strain import ElasticConstants, StrainPoint
    elastic = ElasticConstants.from_E_nu((1, 1, 1), E=_PT_E, nu=_PT_NU)
    psi = np.array(_PSI_PLUS + _PSI_MINUS)
    sin2 = np.sin(np.radians(psi)) ** 2
    strain = elastic.half_s2 * _STRESS * sin2 + 2.0 * elastic.s1 * _STRESS
    d = _PT111_D0 * (1.0 + strain) + scatter * _D_ERR * _noise(seed, psi.size)
    branches = (1,) * len(_PSI_PLUS) + (-1,) * len(_PSI_MINUS)
    return tuple(StrainPoint(psi=float(a), d=float(b), d_err=_D_ERR, branch=c)
                 for a, b, c in zip(psi, d, branches)), elastic


def _strain_figure(seed: int, scatter: float, draw) -> StrainFigure:
    from xrd_tools.analysis.strain import D0Reference, strain_regression
    points, elastic = _strain_points(seed, scatter)
    fit = strain_regression(points, d0=D0Reference.typed(_PT111_D0), elastic=elastic)
    star = float(np.degrees(np.arcsin(np.sqrt(fit.sin2psi_star))))
    return StrainFigure(float(fit.stress), star, fit.reduced_chi_squared, fit.notice, draw(points, fit, star))


def _strain_dots(svg: _Svg, frame: _Frame, points, values):
    for point, value in zip(points, values):
        svg.add("circle", {"cx": _f(frame.X(point.sin2psi)), "cy": _f(frame.Y(value)), "r": "3.6",
                           "class": "pt" if point.branch > 0 else "pt-open"})


def strain_fit() -> StrainFigure:
    """Strain against sin²ψ: the sectors of both branches, the regression's line, ε = 0 at d0, and ψ*."""
    def draw(points, fit, star):
        svg = _Svg(680, 300, "Strain against sin squared psi for platinum 111 sectors on both chi branches, the fitted "
                             "line, the strain-free spacing d0 and the strain-free direction psi star")
        frame = _frame(svg, (76, 16, 584, 222), (0.0, 0.9), (-5.0, 3.0), nx=9, ny=4, xlabel="sin²ψ",
                       ylabel="strain (d − d₀)/d₀ (10⁻³)")
        scale = 1e3 / _PT111_D0
        line_x = np.array([0.0, 0.9])
        svg.path(frame.d(line_x, scale * (fit.intercept + fit.slope * line_x - _PT111_D0)), "fit")
        svg.line(76, frame.Y(0.0), 660, frame.Y(0.0), "half")
        svg.text(654, frame.Y(0.0) + 16, "ε = 0: d = d₀", "note", "end")
        x_star = fit.sin2psi_star
        svg.line(frame.X(x_star), frame.Y(-5.0), frame.X(x_star), frame.Y(0.0), "marker")
        svg.text(frame.X(x_star) + 6, frame.Y(-4.4), f"ψ* = {star:.1f}°: sin²ψ* = 2ν/(1+ν)", "lab")
        _strain_dots(svg, frame, points, [scale * (point.d - _PT111_D0) for point in points])
        svg.text(frame.X(0.03), frame.Y(2.3), f"d-fit slope m_d → σ = m_d/(½s₂·d₀) = {fit.stress / 1e9:.2f} GPa", "lab")
        return svg.render()
    return _strain_figure(41, 1.0, draw)


def strain_scatter() -> StrainFigure:
    """The fit's residuals when the sectors scatter four times their error bars, with the formal ±1σ band of the
    fitted line and the reduced χ² that names the excess scatter."""
    def draw(points, fit, star):
        svg = _Svg(680, 280, "Residuals of a sin squared psi fit scattering four times their error bars, with the "
                             "narrow formal one-sigma band of the fitted line")
        frame = _frame(svg, (76, 16, 584, 202), (0.0, 0.9), (-30.0, 30.0), nx=9, ny=4, xlabel="sin²ψ",
                       ylabel="d − fit (10⁻⁵ Å)")
        scale = 1e5
        cov = np.array(fit.cov)
        xs = np.linspace(0.0, 0.9, 91)
        band = scale * np.sqrt(np.maximum(cov[0, 0] * xs ** 2 + 2.0 * cov[0, 1] * xs + cov[1, 1], 0.0))
        upper = frame.d(xs, band)
        lower = " ".join(f"L{_f(frame.X(x))} {_f(frame.Y(-b))}" for x, b in zip(xs[::-1], band[::-1]))
        svg.path(f"{upper} {lower} Z", "area")
        svg.line(76, frame.Y(0.0), 660, frame.Y(0.0), "fit")
        residuals = [scale * (point.d - (fit.intercept + fit.slope * point.sin2psi)) for point in points]
        for point, value in zip(points, residuals):
            svg.line(frame.X(point.sin2psi), frame.Y(value - scale * _D_ERR), frame.X(point.sin2psi),
                     frame.Y(value + scale * _D_ERR), "err")
        _strain_dots(svg, frame, points, residuals)
        svg.text(frame.X(0.03), frame.Y(25.0), f"χ²_red = {fit.reduced_chi_squared:.0f}: the points scatter beyond "
                                              "their error bars", "lab")
        svg.text(frame.X(0.03), frame.Y(-25.0), "the formal ±1σ band of the line, thinner than the line here, leaves "
                                               "that scatter out", "note")
        return svg.render()
    return _strain_figure(43, 4.0, draw)


# ---- GI-CORRECTIONS-1222: the grazing-incidence corrections guide ------------------------------------------------
#: CXRO's delta and beta at 10 keV (Si 2.33 g/cm3; HfO2 9.68 g/cm3), typed so the figures never need xrayutilities
_GI_ENERGY_EV = 10000.0
_GI_SI = (4.88892465e-06, 7.37899413e-08)
_GI_HFO2 = (1.51052745e-05, 1.90960441e-06)


def _gi_constants(delta: float, beta: float):
    from xrd_tools.corrections.optics import OpticalMaterial, optical_constants
    return optical_constants(OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=_GI_ENERGY_EV), _GI_ENERGY_EV)


@dataclass(frozen=True)
class GIDepthFigure:
    critical_deg: float
    floor_nm: float
    svg: str


def gi_depth() -> GIDepthFigure:
    """Silicon's 1/e intensity depth against incidence at 10 keV (log scale), with the straight-path depth sin αi/μ,
    the critical angle and the evanescent floor λ/(4παc), all from xdart's correction owner."""
    from xrd_tools.corrections.grazing import penetration_depth_1e
    si = _gi_constants(*_GI_SI)
    alphas = np.linspace(0.01, 0.8, 159)
    depth = penetration_depth_1e(np.radians(alphas), si) * 1e9
    straight = np.sin(np.radians(alphas)) / si.mu_per_m * 1e9
    floor = si.wavelength_m / (4.0 * np.pi * si.alpha_c_rad) * 1e9
    critical = float(np.degrees(si.alpha_c_rad))
    svg = _Svg(680, 300, "The one over e intensity depth of silicon at 10 keV against the incidence angle on a log scale, "
                         "with the straight-path depth, the critical angle and the evanescent floor")
    frame = _frame(svg, (76, 16, 584, 222), (0.0, 0.8), (0.0, 4.0), nx=8, ny=4, xlabel="incidence αi (°)",
                   ylabel="1/e depth (nm, log)", ylabels=False)
    for exponent in range(5):
        svg.text(69, frame.Y(exponent) + 4, f"{10 ** exponent:g}", anchor="end")
    keep = straight >= 1.0
    svg.path(frame.d(alphas[keep], np.log10(straight[keep])), "bgc")
    svg.path(frame.d(alphas, np.log10(depth)), "fit")
    svg.line(frame.X(critical), frame.Y(0.0), frame.X(critical), frame.Y(4.0), "marker")
    svg.text(frame.X(critical) + 6, frame.Y(3.6), f"αc = {critical:.3f}°", "lab")
    svg.line(76, frame.Y(np.log10(floor)), 660, frame.Y(np.log10(floor)), "half")
    svg.text(654, frame.Y(np.log10(floor)) - 6, f"λ/(4παc) = {floor:.2f} nm", "note", "end")
    svg.text(frame.X(0.42), frame.Y(1.2), "far below αc: depth approaches the floor", "note")
    return GIDepthFigure(critical, floor, svg.render())


def gi_field() -> str:
    """|E(z)|² in 20 nm of HfO2 on Si at 10 keV for three incidences, from xdart's film-field owner."""
    from xrd_tools.corrections.grazing import film_field
    film, substrate = _gi_constants(*_GI_HFO2), _gi_constants(*_GI_SI)
    thickness = 20e-9
    z = np.linspace(0.0, thickness, 201)
    svg = _Svg(680, 300, "The field intensity in a 20 nanometre hafnium oxide film on silicon at 10 keV against depth, "
                         "for an incidence below both critical angles, between them, and above both")
    frame = _frame(svg, (76, 16, 584, 222), (0.0, 20.0), (0.0, 3.0), nx=4, ny=6, xlabel="depth z in the film (nm)",
                   ylabel="|E(z)|² / incident intensity")
    for angle, cls, label_z in ((0.15, "c2", 3.0), (0.30, "c1", 9.0), (0.45, "c3", 15.0)):
        intensity = np.abs(film_field(z, np.radians(angle), film, thickness, substrate)) ** 2
        svg.path(frame.d(z * 1e9, intensity), cls)
        index = int(round(label_z / 20.0 * 200))
        svg.text(frame.X(label_z), frame.Y(float(intensity[index])) - 7, f"αi = {angle:.2f}°", "lab")
    svg.line(frame.X(20.0), frame.Y(0.0), frame.X(20.0), frame.Y(3.0), "marker")
    svg.text(frame.X(19.6), frame.Y(2.3), "Si substrate", "note", "end")
    return svg.render()


def gi_pose() -> str:
    """The physical incidence asin(sin θ cos t) of a pose with θ = 1° against its tilt t (xdart's pose owner)."""
    from xrd_tools.corrections.grazing import physical_incidence
    tilts = np.linspace(0.0, 30.0, 121)
    physical = np.array([np.degrees(physical_incidence(np.radians(1.0), np.radians(t))) for t in tilts])
    svg = _Svg(680, 260, "The physical incidence of a sample pitched by one degree against its tilt, falling below the "
                         "pitch as the tilt grows")
    frame = _frame(svg, (76, 16, 584, 182), (0.0, 30.0), (0.85, 1.0), nx=6, ny=3, xlabel="tilt t (°)",
                   ylabel="incidence (°)")
    svg.line(76, frame.Y(1.0), 660, frame.Y(1.0), "half")
    svg.text(654, frame.Y(1.0) + 16, "θ = 1° (the pose's pitch)", "note", "end")
    svg.path(frame.d(tilts, physical), "fit")
    seven = float(np.degrees(physical_incidence(np.radians(1.0), np.radians(7.0))))
    svg.add("circle", {"cx": _f(frame.X(7.0)), "cy": _f(frame.Y(seven)), "r": "3.6", "class": "pt"})
    svg.text(frame.X(7.0) - 8, frame.Y(seven) + 18, f"t = 7°: {seven:.5f}°", "lab", "end")
    return svg.render()


@dataclass(frozen=True)
class GIFresnelFigure:
    film_peak: float
    film_peak_deg: float
    substrate_peak: float
    substrate_peak_deg: float
    svg: str


def gi_fresnel() -> GIFresnelFigure:
    """|T(α)|² of HfO2 and Si at 10 keV against the angle, from xdart's Fresnel owner."""
    from xrd_tools.corrections.grazing import fresnel_transmission
    film, substrate = _gi_constants(*_GI_HFO2), _gi_constants(*_GI_SI)
    alphas = np.linspace(0.004, 0.8, 1991)
    svg = _Svg(680, 300, "The Fresnel transmission intensity of hafnium oxide and silicon at 10 keV against the angle, "
                         "rising from near zero to a peak near each critical angle and falling back towards one")
    frame = _frame(svg, (76, 16, 584, 222), (0.0, 0.8), (0.0, 4.0), nx=8, ny=4, xlabel="angle α (°)",
                   ylabel="|T(α)|²")
    peaks = []
    for constants, cls, label in ((film, "fit", "HfO2"), (substrate, "c2", "Si")):
        intensity = np.abs(fresnel_transmission(np.radians(alphas), constants)) ** 2
        svg.path(frame.d(alphas, intensity), cls)
        index = int(np.argmax(intensity))
        peaks.append((round(float(intensity[index]), 2), round(float(alphas[index]), 3)))
        critical = float(np.degrees(constants.alpha_c_rad))
        svg.line(frame.X(critical), frame.Y(0.0), frame.X(critical), frame.Y(4.0), "marker")
        svg.text(frame.X(critical) + 5, frame.Y(intensity[index]) - 8, f"{label}: {peaks[-1][0]:.2f} near αc",
                 "lab")
    svg.line(76, frame.Y(1.0), 660, frame.Y(1.0), "half")
    svg.text(654, frame.Y(1.0) + 16, "far above αc: |T|² → 1", "note", "end")
    return GIFresnelFigure(peaks[0][0], peaks[0][1], peaks[1][0], peaks[1][1], svg.render())


@dataclass(frozen=True)
class GIAbsorptionFigure:
    incidence_deg: float
    thick_nm: float
    finite_nm: float
    low_exit_deg: float
    low_exit_nm: float
    svg: str


def gi_absorption() -> GIAbsorptionFigure:
    """The absorption factor against the exit angle at one incidence, HfO2 at 10 keV: a thick film (Λ) and a 20 nm
    film (Λ(1 − e^(−t/Λ))), from xdart's film-field factor."""
    from xrd_tools.corrections.grazing import film_field_factor
    film = _gi_constants(*_GI_HFO2)
    incidence = 0.5
    exits = np.linspace(0.011, 2.0, 400)
    thick = film_field_factor(np.radians(incidence), np.radians(exits), film=film, fresnel=False, absorption=True)
    finite = film_field_factor(np.radians(incidence), np.radians(exits), film=film, thickness_m=20e-9,
                               fresnel=False, absorption=True)
    svg = _Svg(680, 300, "The absorption factor of hafnium oxide at 10 keV against the exit angle at half a degree of "
                         "incidence, for a thick film and a 20 nanometre film, both rising from about two nanometres")
    frame = _frame(svg, (76, 16, 584, 222), (0.0, 2.0), (0.0, 40.0), nx=8, ny=4, xlabel="exit angle αf (°)",
                   ylabel="absorption factor (nm)")
    svg.path(frame.d(exits, thick), "fit")
    svg.path(frame.d(exits, finite), "c1")
    critical = float(np.degrees(film.alpha_c_rad))
    svg.line(frame.X(critical), frame.Y(0.0), frame.X(critical), frame.Y(40.0), "marker")
    svg.text(frame.X(critical) + 5, frame.Y(36.0), f"film αc = {critical:.3f}°", "lab")
    svg.text(frame.X(1.98), frame.Y(float(thick[-1])) - 8, f"thick film: Λ = {thick[-1]:.1f} nm", "lab", "end")
    svg.text(frame.X(1.98), frame.Y(float(finite[-1])) + 18, f"t = 20 nm: {finite[-1]:.1f} nm", "lab", "end")
    svg.text(frame.X(0.36), frame.Y(4.5), "near the horizon: small effective thickness", "note")
    return GIAbsorptionFigure(incidence, round(float(thick[-1]), 1), round(float(finite[-1]), 1),
                              float(exits[0]), round(float(thick[0]), 1), svg.render())


def gi_film_g() -> str:
    """G against the exit angle for 20 nm of HfO2 on Si at 10 keV, three incidences (xdart's linked film field)."""
    from xrd_tools.corrections.grazing import film_field_factor
    film, substrate = _gi_constants(*_GI_HFO2), _gi_constants(*_GI_SI)
    exits = np.linspace(0.011, 2.0, 400)
    svg = _Svg(680, 300, "The film factor G of 20 nanometres of hafnium oxide on silicon at 10 keV against the exit "
                         "angle, for three incidences, each peaking near the film's critical angle")
    frame = _frame(svg, (76, 16, 584, 222), (0.0, 2.0), (0.0, 25.0), nx=8, ny=5, xlabel="exit angle αf (°)",
                   ylabel="G (nm)")
    for incidence, cls in ((0.15, "c2"), (0.30, "c1"), (0.45, "c3")):  # the field figure's three incidences
        g = film_field_factor(np.radians(incidence), np.radians(exits), film=film, thickness_m=20e-9,
                              substrate=substrate, fresnel=True, absorption=True)
        svg.path(frame.d(exits, g), cls)
        svg.text(frame.X(1.98), frame.Y(float(g[-1])) - 7, f"αi = {incidence:.2f}°", "lab", "end")
    critical = float(np.degrees(film.alpha_c_rad))
    svg.line(frame.X(critical), frame.Y(0.0), frame.X(critical), frame.Y(25.0), "marker")
    svg.text(frame.X(critical) - 5, frame.Y(23.5), "film αc", "lab", "end")
    return svg.render()


@dataclass(frozen=True)
class GIFringeFigure:
    rough_percent: float
    mixed_share: float
    mixed_at_low: float
    low_exit_deg: float
    svg: str


def gi_fringe() -> GIFringeFigure:
    """What dividing by the flat-interface G does to counts it does not describe, 20 nm HfO2 on Si at 10 keV, αi =
    0.45°: a rough film (its own field without the substrate's coherent reflection) and counts with a substrate
    share, each as corrected over true."""
    from xrd_tools.corrections.grazing import film_field_factor
    film, substrate = _gi_constants(*_GI_HFO2), _gi_constants(*_GI_SI)
    incidence = np.radians(0.45)
    exits = np.linspace(0.111, 2.0, 380)
    linked = film_field_factor(incidence, np.radians(exits), film=film, thickness_m=20e-9, substrate=substrate,
                               fresnel=True, absorption=True)
    separate = film_field_factor(incidence, np.radians(exits), film=film, thickness_m=20e-9, fresnel=True,
                                 absorption=True)
    rough = separate / linked
    share = 0.05
    reference_g = float(np.mean(linked[exits >= 0.5]))
    # the substrate-share curve starts at a fixed exit angle, so no threshold on a sampled value picks its first point
    start = 0.18
    exits_mixed = np.linspace(start, 2.0, 365)
    mixed = 1.0 + share * reference_g / film_field_factor(incidence, np.radians(exits_mixed), film=film,
                                                          thickness_m=20e-9, substrate=substrate)
    svg = _Svg(680, 300, "Corrected intensity relative to true film intensity. The no-reflection example retains "
                         "inverted fringes. A constant extra signal produces a larger error towards the horizon.")
    frame = _frame(svg, (76, 16, 584, 222), (0.0, 2.0), (0.8, 1.3), nx=8, ny=5, xlabel="exit angle αf (°)",
                   ylabel="corrected / true film")
    svg.line(76, frame.Y(1.0), 660, frame.Y(1.0), "half")
    svg.text(654, frame.Y(1.27), "dashed: the model's own film, exactly 1", "note", "end")
    svg.path(frame.d(exits, rough), "fit")
    svg.path(frame.d(exits_mixed, mixed), "c1")
    svg.text(frame.X(start) + 8, frame.Y(1.27), f"{share:.0%} extra counts at reference", "lab")
    amplitude = round(float(np.max(np.abs(rough - 1.0))) * 100.0, 1)
    svg.text(frame.X(1.98), frame.Y(0.86), f"no coherent reflection: up to {amplitude:.1f}% error", "lab", "end")
    return GIFringeFigure(amplitude, share, round(float(mixed[0]), 2), start, svg.render())


@dataclass(frozen=True)
class GIFootprintFigure:
    beam_um: float
    sample_mm: float
    crossover_deg: float
    low_deg: float
    unbounded_low: float
    top_hat_low: float
    gaussian_low: float
    high_deg: float
    unbounded_high: float
    gaussian_high: float
    gaussian_limit: float
    length_mm: float
    svg: str


def gi_footprint() -> GIFootprintFigure:
    """The footprint factor against the incidence (log scale) for xdart's three models, from the footprint owner: the
    unbounded sample's 1/sin αi, and a 10 mm sample lit by a 100 µm top-hat or Gaussian (FWHM) beam, with the top-hat
    crossover at sin αi = h/L. The sampled grid (0.005° steps) misses the crossover; the quoted values are at fixed
    angles."""
    from xrd_tools.corrections.grazing import Footprint
    beam, sample = 100.0, 10.0  # µm, mm
    unbounded = Footprint("unbounded")
    top_hat = Footprint("finite", beam_height_m=beam * 1e-6, sample_length_m=sample * 1e-3)
    gaussian = Footprint("finite", beam_height_m=beam * 1e-6, sample_length_m=sample * 1e-3, profile="gaussian")
    alphas = np.linspace(0.05, 2.0, 391)
    svg = _Svg(680, 300, "The footprint factor against the incidence on a log scale for three models. The unbounded "
                         "sample's one over sine of the incidence falls from over a thousand at 0.05 degrees. A 10 mm "
                         "sample under a 100 micrometre top-hat beam stays at 100 until the crossover near 0.57 degrees "
                         "and then follows the unbounded curve; a Gaussian beam of that width stays below the top-hat "
                         "throughout")
    frame = _frame(svg, (76, 16, 584, 222), (0.0, 2.0), (1.0, 3.5), nx=8, ny=5, xlabel="incidence αi (°)",
                   ylabel="footprint factor (log)", ylabels=False)
    for exponent in (1, 2, 3):
        svg.text(69, frame.Y(exponent) + 4, f"{10 ** exponent:g}", anchor="end")
    curves = ((unbounded, "c2", "unbounded sample: 1/sin αi"), (top_hat, "c1", "top-hat: min(1/sin αi, L/h)"),
              (gaussian, "c3", "Gaussian: erf(L sin αi √ln2 / h)/sin αi"))
    for row, (model, cls, label) in enumerate(curves):
        factor = np.array([model.factor(np.radians(a)) for a in alphas])
        svg.path(frame.d(alphas, np.log10(factor)), cls)
        y = 30 + 17 * row
        svg.line(frame.X(1.02), y - 4, frame.X(1.14), y - 4, cls)
        svg.text(frame.X(1.17), y, label, "lab")
    crossover = float(np.degrees(np.arcsin(beam * 1e-6 / (sample * 1e-3))))
    svg.line(frame.X(crossover), frame.Y(1.0), frame.X(crossover), frame.Y(2.6), "marker")
    svg.text(frame.X(crossover) + 5, frame.Y(1.12), f"sin αi = h/L ({crossover:.3f}°)", "lab")
    low, high = 0.2, 1.0
    for model in (unbounded, top_hat, gaussian):
        value = model.factor(np.radians(low))
        svg.add("circle", {"cx": _f(frame.X(low)), "cy": _f(frame.Y(np.log10(value))), "r": "3.2", "class": "pt"})
    values = [round(float(model.factor(np.radians(low))), 1) for model in (unbounded, top_hat, gaussian)]
    svg.text(frame.X(low) + 9, frame.Y(np.log10(values[0])) - 6, f"αi = {low:g}°: {values[0]:.1f}", "lab")
    svg.text(frame.X(low) + 9, frame.Y(np.log10(values[2])) + 16, f"{values[1]:.1f} and {values[2]:.1f}", "lab")
    gaussian_limit = 2.0 * float(np.sqrt(np.log(2.0) / np.pi)) * sample * 1e-3 / (beam * 1e-6)
    return GIFootprintFigure(
        beam, sample, round(crossover, 3), low, values[0], values[1], values[2], high,
        round(float(unbounded.factor(np.radians(high))), 1), round(float(gaussian.factor(np.radians(high))), 1),
        round(gaussian_limit, 1), round(beam * 1e-3 * float(unbounded.factor(np.radians(low))), 1), svg.render())


@dataclass(frozen=True)
class GIRefractionFigure:
    energy_keV: float
    incidence_deg: float
    film_sign_change_deg: float
    substrate_sign_change_deg: float
    film_critical_deg: float
    substrate_critical_deg: float
    film_shift_at_one_percent: float
    substrate_shift_at_one_percent: float
    film_shift_at_five: float
    substrate_shift_at_five: float
    svg: str


def gi_refraction() -> GIRefractionFigure:
    """Refraction from the shared kernel, for 20 nm-independent HfO2 and Si optics at 10 keV (CXRO δ, β): q_oop'
    against the measured q_oop at αi = 0.2° (left), and each film's exit-leg shift k0 [Re q1(αf) − sin αf] against
    αf on a log axis (right), negative where β² < 2δ sin²αf and positive closer to the horizon."""
    from xrd_tools.corrections.grazing import refracted_normal_sine
    energy = 10000.0
    k0 = 2.0 * np.pi / (1.239841984e-6 / energy * 1e10)  # per Angstrom
    films = (("HfO2", 1.51052745e-05, 1.90960441e-06, "c3"), ("Si", 4.88892465e-06, 7.37899413e-08, "c2"))
    incidence = 0.2
    si = float(np.sin(np.radians(incidence)))
    svg = _Svg(700, 300, "Refraction for HfO2 and Si at 10 keV. Left: the refracted out-of-plane q against the "
                         "measured one at 0.2 degrees incidence, well below the diagonal for HfO2, whose critical "
                         "angle is above the incidence. Right: the exit leg's shift against the exit angle on a log "
                         "scale, most negative near each critical angle and turning positive just above the horizon")
    left = _frame(svg, (70, 16, 240, 220), (0.0, 0.3), (0.0, 0.3), nx=3, ny=3, xlabel="measured q_oop (1/Å)",
                  ylabel="refracted q_oop' (1/Å)")
    svg.line(left.X(0.0), left.Y(0.0), left.X(0.3), left.Y(0.3), "zero")
    exits = np.linspace(0.0005, 3.0, 600)
    sf = np.sin(np.radians(exits))
    for name, delta, beta, cls in films:
        refracted = k0 * (float(refracted_normal_sine(si, delta, beta)) + refracted_normal_sine(sf, delta, beta))
        svg.path(left.d(k0 * (si + sf), refracted), cls)
    svg.text(left.X(0.01), left.Y(0.28), "dashed: q_oop' = q_oop", "lab")
    right = _frame(svg, (430, 16, 250, 220), (-3.0, 0.5), (-25.0, 5.0), nx=4, ny=6, xlabels=False,
                   xlabel="exit angle αf (°, log)")
    for exponent, label in ((-3, "0.001"), (-2, "0.01"), (-1, "0.1"), (0, "1")):
        svg.text(right.X(exponent), 236 + 17, label, anchor="middle")
    cy = 16 + 110
    svg.text(392, cy, "exit-leg shift (10⁻³ /Å)", "axis", "middle", transform=f"rotate(-90 392 {_f(cy)})")
    svg.line(right.X(-3.0), right.Y(0.0), right.X(0.5), right.Y(0.0), "zero")
    logs = np.linspace(-3.0, 0.5, 351)
    sines = np.sin(np.radians(10.0 ** logs))
    sign_changes, criticals = {}, {}
    for row, (name, delta, beta, cls) in enumerate(films):
        shift = 1e3 * k0 * (refracted_normal_sine(sines, delta, beta) - sines)
        svg.path(right.d(logs, np.clip(shift, -25.0, 5.0)), cls)
        sign_changes[name] = float(np.degrees(np.arcsin(beta / np.sqrt(2.0 * delta))))
        criticals[name] = float(np.degrees(np.sqrt(2.0 * delta)))
        y = 30 + 17 * row
        svg.line(right.X(-2.9), y + 170, right.X(-2.5), y + 170, cls)
        svg.text(right.X(-2.45), y + 174, name, "lab")
    change = sign_changes["HfO2"]
    svg.add("circle", {"cx": _f(right.X(np.log10(change))), "cy": _f(right.Y(0.0)), "r": "3.2", "class": "pt"})
    svg.text(right.X(np.log10(change)) + 8, right.Y(3.0), f"sign change {change:.4f}°", "lab")
    for name in ("HfO2", "Si"):
        svg.line(right.X(np.log10(criticals[name])), right.Y(-25.0), right.X(np.log10(criticals[name])),
                 right.Y(-20.0), "marker")
    svg.text(right.X(np.log10(criticals["Si"])) - 5, right.Y(-22.5), "αc (Si, HfO2)", "lab", "end")

    def relative(delta, beta, exit_deg):
        sf_one = float(np.sin(np.radians(exit_deg)))
        moved = (float(refracted_normal_sine(si, delta, beta)) - si) + (float(refracted_normal_sine(sf_one, delta, beta))
                                                                         - sf_one)
        return moved / (si + sf_one)

    def both_at(delta, beta, angle):
        s = float(np.sin(np.radians(angle)))
        return 2.0 * (float(refracted_normal_sine(s, delta, beta)) - s) / (2.0 * s)
    (_, d_film, b_film, _), (_, d_sub, b_sub, _) = films
    return GIRefractionFigure(
        energy / 1000.0, incidence, round(sign_changes["HfO2"], 4), round(sign_changes["Si"], 5),
        round(criticals["HfO2"], 3), round(criticals["Si"], 3),
        round(100.0 * relative(d_film, b_film, 1.0), 1), round(100.0 * relative(d_sub, b_sub, 1.0), 1),
        both_at(d_film, b_film, 5.0), both_at(d_sub, b_sub, 5.0), svg.render())


@dataclass(frozen=True)
class GISpecularFigure:
    distance_mm: float
    incidence_deg: float
    height_mm: float
    offset_deg: float
    shift_mm: float
    shift_px: float
    svg: str


def gi_specular() -> GISpecularFigure:
    """The specular geometry the incidence check uses (a side view, angles drawn larger than life): the beam meets the
    surface at the incidence, the specular ray leaves 2 αi from the beam, and its spot sits D tan 2αi above the direct
    beam on a detector D away. The numbers are for D = 500 mm, αi = 1.2 degrees and 172 µm pixels."""
    distance, incidence, offset, pixel = 500.0, 1.2, 0.05, 0.172
    height = distance * float(np.tan(np.radians(2.0 * incidence)))
    shift = distance * float(np.tan(np.radians(2.0 * (incidence + offset)))) - height
    svg = _Svg(700, 300, "Side view of the specular reflection: a horizontal beam meets a tilted surface at the "
                         "incidence angle, the specular ray leaves at twice that angle from the beam, and its spot sits "
                         "above the direct beam on a detector some distance away; angles drawn larger than life")
    drawn = 7.0  # degrees, for the drawing only
    ox, oy, dx = 150.0, 230.0, 600.0
    svg.line(30, oy, ox, oy, "c2")                                     # the incident beam
    svg.line(ox, oy, dx, oy, "zero")                                   # the direct beam's continuation
    surface = np.radians(drawn)
    svg.line(ox - 110 * np.cos(surface), oy + 110 * np.sin(surface), ox + 260 * np.cos(surface),
             oy - 260 * np.sin(surface), "fit")                        # the sample surface
    reflected = np.radians(2.0 * drawn)
    top = oy - (dx - ox) * np.tan(reflected)
    svg.line(ox, oy, dx, top, "c3")                                    # the specular ray
    svg.line(dx, oy + 40, dx, top - 40, "marker")                      # the detector
    svg.add("circle", {"cx": _f(dx), "cy": _f(top), "r": "4", "class": "pt"})
    svg.add("circle", {"cx": _f(dx), "cy": _f(oy), "r": "3", "class": "pt"})
    svg.text(dx + 10, top + 4, "specular spot", "lab")
    svg.text(dx + 10, oy + 4, "direct beam", "lab")
    svg.text(ox + 150, oy - 4, "αi", "lab")                           # in the wedge under the surface
    svg.text(ox + 340, oy - 40, "2αi", "lab")                         # between the direct beam and the specular ray
    svg.text(ox + 264 * np.cos(surface), oy - 260 * np.sin(surface) + 18, "sample surface", "lab")
    svg.text((ox + dx) / 2, oy + 24, f"D = {distance:g} mm", "lab", "middle")
    svg.text(dx - 8, (oy + top) / 2, f"h = D tan 2αi = {height:.2f} mm", "lab", "end")
    svg.text(30, oy - 14, "beam", "lab")
    return GISpecularFigure(distance, incidence, round(height, 2), offset, round(shift, 2),
                            round(shift / pixel, 1), svg.render())


@dataclass(frozen=True)
class GICutFigure:
    incidence_deg: float
    beam_row: int
    horizon_row: int
    specular_row: int
    excluded_rows: int
    footprint: float
    svg: str


def gi_cut() -> GICutFigure:
    """One frame's divisor f·G along the detector column through the direct beam: 20 nm HfO2 on Si at 10 keV,
    αi = 0.2°, a 172 µm pixel 0.25 m away. Each row's exit angle comes from its q_oop by xdart's pose owner; rows at
    or below the sample horizon are left out."""
    from xrd_tools.corrections.grazing import Footprint, film_field_factor, physical_exit_from_qoop
    film, substrate = _gi_constants(*_GI_HFO2), _gi_constants(*_GI_SI)
    incidence, distance, pixel, beam_row = 0.2, 0.25, 172e-6, 20
    rows = np.arange(0, 121)
    elevation = np.arctan((rows - beam_row) * pixel / distance)  # above the direct beam, in the vertical plane
    k0_per_A = 2.0 * np.pi / (film.wavelength_m * 1e10)
    ai = np.radians(incidence)
    q_oop = k0_per_A * (np.sin(elevation - ai) + np.sin(ai))  # the out-of-plane q of a ray at that elevation
    exits = physical_exit_from_qoop(q_oop, theta_rad=ai, tilt_rad=0.0, wavelength_m=film.wavelength_m)
    above = exits > 0.0
    footprint = Footprint("unbounded").factor(ai)
    divisor = np.full(rows.shape, np.nan)
    divisor[above] = footprint * film_field_factor(ai, exits[above], film=film, thickness_m=20e-9,
                                                   substrate=substrate, fresnel=True, absorption=True)
    horizon_row = int(rows[above][0])
    specular_row = int(beam_row + round(np.tan(2.0 * ai) * distance / pixel))
    svg = _Svg(680, 300, "The product of footprint and optical factors along the detector column through the direct "
                         "beam on a log scale. Rows at or below the sample horizon are left out, and the product peaks a few rows "
                         "above the specular row, where the exit angle passes the film's critical angle")
    frame = _frame(svg, (76, 16, 584, 222), (0.0, 120.0), (0.0, 4.0), nx=6, ny=4, xlabel="detector row (172 µm)",
                   ylabel="divisor f·G (nm, log)", ylabels=False)
    for exponent in range(5):
        svg.text(69, frame.Y(exponent) + 4, f"{10 ** exponent:g}", anchor="end")
    svg.add("rect", {"x": _f(frame.X(0.0)), "y": _f(frame.Y(4.0)), "width": _f(frame.X(horizon_row - 0.5) - frame.X(0.0)),
                     "height": _f(frame.Y(0.0) - frame.Y(4.0)), "class": "area"})
    svg.text(frame.X(1.0), frame.Y(3.6), "left out", "note")
    svg.path(frame.d(rows[above], np.log10(divisor[above])), "fit")
    for row, label, y, anchor in ((beam_row, "direct beam", 0.35, "end"), (horizon_row, "first row above the horizon", 3.75, None),
                                  (specular_row, "specular", 0.35, None)):
        svg.line(frame.X(row), frame.Y(0.0), frame.X(row), frame.Y(4.0), "marker")
        svg.text(frame.X(row) + (-4 if anchor else 4), frame.Y(y), f"{label} (row {row})", "lab", anchor)
    return GICutFigure(incidence, beam_row, horizon_row, specular_row, int(np.count_nonzero(~above)),
                       round(float(footprint), 1), svg.render())


# ---- S/B and the correlation length (NEXT-1212-RSM-FITTING: Peak Fit and the region fit windows) -------------------

def _sig(value: float, digits: int = 4) -> float:
    """A fitted value rounded to ``digits`` significant figures before drawing (as ``_settled`` does for lmfit)."""
    return float(f"{float(value):.{digits}g}")


def _displayed_fit(x, y, settings: dict, *, name: str = "q", unit: str = "A^-1", scale: float | None = None):
    """One trace fitted by the Peak Fitter's own analyzer (S/B, and ξ when the trace carries an axis scale)."""
    from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputKey, FitInputSnapshot
    from xrd_tools.analysis.runner import DisplayedPeakFitAnalyzer
    column = None if scale is None else np.array([[0.0], [0.0], [float(scale)]])
    snapshot = FitInputSnapshot(FitInputKey("guide", "guide", "guide", 1), (FitAxis(name, unit, x),), y,
                                reciprocal_transform=column)
    outcome = DisplayedPeakFitAnalyzer(settings).analyze(snapshot)
    if not outcome.ok:
        raise RuntimeError(outcome.message)
    return outcome


def _displayed_curve(model: str, params: dict, x) -> tuple[np.ndarray, float]:
    """The fitted peak plus its constant background, from the settled parameters, and that background."""
    from xrd_tools.analysis.fitting.fit import get_peak_model
    background = _sig(params["bg_c"])
    peak = get_peak_model(model).eval(x=np.asarray(x, dtype=float), amplitude=_sig(params["amplitude_0"]),
                                      center=_sig(params["center_0"]), sigma=_sig(params["sigma_0"]))
    return background + np.asarray(peak, dtype=float), background


@dataclass(frozen=True)
class SignalBackground:
    """The S/B figure's two fits: the same reflection over a high background and with the background suppressed."""

    ratios: tuple[float, float]
    svg: str


def signal_background() -> SignalBackground:
    """S/B = fitted height over the fitted background at the peak's centre, from the Peak Fitter's own analyzer."""
    xs = np.linspace(1.7, 2.3, 121)
    cases = (("a high background", 260.0, 500.0, 51, 900.0), ("background suppressed (an analyzer)", 6.0, 160.0, 52,
                                                              220.0))
    svg = _Svg(680, 290, "The same reflection fitted over a high background and with the background suppressed: S/B "
                         "is the fitted height over the fitted background at the peak's centre")
    head = svg.arrow_marker("ga-sb")
    ratios = []
    for index, (title, level, height, seed, top) in enumerate(cases):
        truth = level + height * np.exp(-0.5 * ((xs - 2.0) / 0.03) ** 2)
        ys = truth + np.sqrt(truth) * _noise(seed, xs.size)
        outcome = _displayed_fit(xs, ys, {"model": "gaussian", "background": "constant", "sigma_init": 0.03})
        params = outcome.params
        ratios.append(_sig(params["sb_0"], 3))
        x0 = 64 + index * 330
        frame = _frame(svg, (x0, 30, 266, 200), (1.7, 2.3), (0, top), nx=6, ny=4, xlabel="q (Å⁻¹)",
                       ylabel="Intensity" if index == 0 else "")
        fine = np.linspace(1.7, 2.3, 121)
        curve, background = _displayed_curve("gaussian", params, fine)
        svg.path(frame.d(fine, np.full_like(fine, background)), "bgc")
        _dots(svg, frame, xs, ys, r=1.6)
        svg.path(frame.d(fine, curve), "fit")
        centre = _sig(params["center_0"])
        peak_top = background + _sig(params["height_0"])
        svg.path(f"M{_f(frame.X(centre))} {_f(frame.Y(background))} L{_f(frame.X(centre))} {_f(frame.Y(peak_top))}",
                 "ann", **{"marker-start": head, "marker-end": head})
        svg.path(f"M{_f(frame.X(2.2))} {_f(frame.Y(0))} L{_f(frame.X(2.2))} {_f(frame.Y(background))}", "ann",
                 **{"marker-start": head, "marker-end": head})
        svg.text(frame.X(centre) + 7, (frame.Y(background) + frame.Y(peak_top)) / 2, "h", "lab")
        short = frame.Y(0) - frame.Y(background) < 30  # a low background: label above the line, clear of the data
        svg.text(frame.X(2.2) + 6, frame.Y(background) - 22 if short else (frame.Y(0) + frame.Y(background)) / 2 + 4,
                 "B(q₀)", "lab")
        svg.text(x0 + 133, 22, title, "bt", "middle")
        svg.text(x0 + 8, 48, f"S/B = h / B(q₀) = {ratios[-1]:g}", "note strong")
    return SignalBackground((ratios[0], ratios[1]), svg.render())


@dataclass(frozen=True)
class CorrelationLength:
    """The 1-D correlation-length figure: two lineouts along L, each ξ = 1/HWHM in Å from the analyzer."""

    xi: tuple[float, float]
    svg: str


#: the lineouts' axis scale: L in r.l.u. of a lattice with c = 20 Å, so 1 r.l.u. = 2π/c Å⁻¹
_GUIDE_C = 20.0


def correlation_length() -> CorrelationLength:
    """A sharp and a broad Lorentzian along L, fitted by the analyzer with the lineout's axis scale (its metric)."""
    scale = 2.0 * np.pi / _GUIDE_C
    cases = (("long-range order", 0.006, 0.1, 61), ("short-range correlations", 0.08, 0.5, 62))
    svg = _Svg(680, 290, "A sharp and a broad peak along L: each half width at half maximum, converted to inverse "
                         "angstroms by the lineout's metric, gives the correlation length xi = 1/HWHM")
    head = svg.arrow_marker("ga-xi1")
    values = []
    for index, (title, hwhm, span, seed) in enumerate(cases):
        xs = np.linspace(-span, span, 161)
        truth = 20.0 + 400.0 / (1.0 + (xs / hwhm) ** 2)
        ys = truth + np.sqrt(truth) * _noise(seed, xs.size)
        outcome = _displayed_fit(xs, ys, {"model": "lorentzian", "background": "constant"}, name="L",
                                 unit="r.l.u.", scale=scale)
        params = outcome.params
        x0 = 64 + index * 330
        frame = _frame(svg, (x0, 30, 266, 200), (-span, span), (0, 560), nx=4, ny=4, xlabel="L − L₀ (r.l.u.)",
                       ylabel="Intensity" if index == 0 else "")
        fine = np.linspace(-span, span, 161)
        curve, background = _displayed_curve("lorentzian", params, fine)
        svg.path(frame.d(fine, np.full_like(fine, background)), "bgc")
        _dots(svg, frame, xs, ys, r=1.6)
        svg.path(frame.d(fine, curve), "fit")
        centre, half = _sig(params["center_0"]), _sig(params["fwhm_0"]) / 2.0
        level = background + _sig(params["height_0"]) / 2.0
        svg.path(f"M{_f(frame.X(centre))} {_f(frame.Y(level))} L{_f(frame.X(centre + half))} {_f(frame.Y(level))}",
                 "ann", **{"marker-end": head})
        hwhm_q, xi = _sig(params["hwhm_q_0"], 3), _sig(params["xi_0"], 3)
        values.append(xi)
        svg.text(x0 + 133, 22, title, "bt", "middle")
        svg.text(x0 + 8, 48, f"HWHM = {hwhm_q:g} Å⁻¹", "note")
        svg.text(x0 + 8, 64, f"ξ = 1/HWHM = {xi:.0f} Å", "note strong")
    return CorrelationLength((values[0], values[1]), svg.render())


def _region_shape(outcome, index: int = 0):
    """A region component's settled height, centre, native covariance and pseudo-Voigt fraction, and the settled
    background as a function of the native coordinates."""
    component = outcome.components[index]
    centre = np.array([_sig(e.value) for e in component.center])
    covariance = np.vectorize(_sig)(np.asarray(component.covariance, dtype=float))
    fraction = None if component.fraction is None else _sig(component.fraction.value)
    background = outcome.background
    offset = _sig(background.offset.value)
    slopes = [_sig(e.value) for e in background.slopes]
    reference = np.asarray(background.reference, dtype=float)

    def base(*coordinates):
        return offset + sum(s * (np.asarray(c, dtype=float) - r) for s, c, r in zip(slopes, coordinates, reference))

    return _sig(component.height.value), centre, covariance, fraction, base


def _region_curve(outcome, *coordinates, index: int = 0) -> np.ndarray:
    """The settled region model at native coordinates, through region.py's own profile."""
    from xrd_tools.analysis.fitting.region import _profile
    height, centre, covariance, fraction, base = _region_shape(outcome, index)
    z = np.stack([np.asarray(c, dtype=float) - m for c, m in zip(coordinates, centre)], axis=-1)
    r2 = np.einsum("...i,ij,...j->...", z, np.linalg.inv(covariance), z)
    return base(*coordinates) + height * _profile(outcome.profile, r2, fraction)[0]


def region_profiles() -> str:
    """The region fit's three profiles from region.py's ``_profile``, each scaled to its own half height at one HWHM:
    linear near the centre, and logarithmic to show the tails."""
    from xrd_tools.analysis.fitting.region import _HALF_HEIGHT_RADIUS, _profile
    specs = (("gaussian", None, "c2"), ("lorentzian2", None, "c1"), ("pseudovoigt", 0.5, "fit"))
    svg = _Svg(680, 290, "The region fit's three profiles, Gaussian, squared Lorentzian and pseudo-Voigt, with the "
                         "same half width at half maximum, on a linear and a logarithmic scale")
    linear = _frame(svg, (64, 16, 266, 214), (0, 3), (0, 1.05), nx=6, ny=4, xlabel="distance from the centre (HWHM)",
                    ylabel="height, scaled to 1")
    svg.line(64, linear.Y(0.5), 330, linear.Y(0.5), "half")
    svg.text(324, linear.Y(0.5) - 6, "half maximum", "note", "end")
    log = _frame(svg, (394, 16, 266, 214), (0, 8), (-4, 0), nx=8, ny=4, xlabel="distance from the centre (HWHM)",
                 ylabels=False)
    for exponent in range(-4, 1):
        svg.text(388, log.Y(exponent) + 4, "1" if exponent == 0 else f"10{'⁻' + '⁰¹²³⁴'[-exponent]}", anchor="end")
    for name, fraction, cls in specs:
        r_half = _HALF_HEIGHT_RADIUS[name]
        near = np.linspace(0.0, 3.0, 121)
        svg.path(linear.d(near, _profile(name, (near * r_half) ** 2, fraction)[0]), cls)
        far = np.linspace(0.0, 8.0, 161)
        values = np.log10(np.maximum(_profile(name, (far * r_half) ** 2, fraction)[0], 1e-4))
        keep = values > -4.0
        svg.path(log.d(far[keep], values[keep]), cls)
    return svg.render()


@dataclass(frozen=True)
class RegionWidths:
    """The 2-D fit figure's numbers: principal FWHM (r.l.u.), HWHM (Å⁻¹), ξ (Å) and S/B, from region.py."""

    fwhm: tuple[float, float]
    hwhm_q: tuple[float, float]
    xi: tuple[float, float]
    signal_to_background: float
    svg: str


#: the region figures' plane: h and k in r.l.u. of a square lattice with a = 5.5 Å (1 r.l.u. = 2π/a Å⁻¹)
_GUIDE_A = 5.5


def _guide_plane(seed: int, truth_of):
    from xrd_tools.analysis.fitting.region import RegionAxis
    axis = np.linspace(-0.08, 0.08, 33)
    h, k = np.meshgrid(axis, axis, indexing="ij")
    truth = truth_of(h, k)
    data = truth + np.sqrt(truth) * _noise(seed, truth.size).reshape(truth.shape)
    scale = 2.0 * np.pi / _GUIDE_A
    transform = np.array([[scale, 0.0], [0.0, scale], [0.0, 0.0]])
    return axis, data, (RegionAxis("h", axis, "r.l.u."), RegionAxis("k", axis, "r.l.u.")), transform


def region_widths() -> RegionWidths:
    """A tilted Gaussian on a sloped background, fitted by ``fit_2d_region`` with the plane's metric: the half-height
    contour, its principal axes, a cut through the centre and S/B."""
    from xrd_tools.analysis.fitting.region import _HALF_HEIGHT_RADIUS, fit_2d_region
    angle = np.radians(30.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    inverse = np.linalg.inv(rotation @ np.diag([0.022 ** 2, 0.009 ** 2]) @ rotation.T)

    def truth(h, k):
        z = np.stack([h, k], axis=-1)
        return 40.0 + 60.0 * h + 400.0 * np.exp(-0.5 * np.einsum("...i,ij,...j->...", z, inverse, z))

    axis, data, axes, transform = _guide_plane(41, truth)
    outcome = fit_2d_region(data, *axes, profile="gaussian", background="linear", reciprocal_transform=transform)
    component = outcome.components[0]
    height, centre, covariance, _fraction, base = _region_shape(outcome)
    fwhm = tuple(_sig(e.value, 3) for e in component.principal_fwhm)
    hwhm_q = tuple(_sig(e.value, 3) for e in component.physical.principal_hwhm)
    xi = tuple(_sig(e.value, 3) for e in component.physical.correlation_length)
    ratio = _sig(component.signal_to_background.value, 3)
    svg = _Svg(680, 356, "A tilted 2-D peak fitted by the region fit: the data, the fitted half-height contour and its "
                         "principal axes, and a cut through the centre with the background and S/B")
    head = svg.arrow_marker("ga-region")
    plane = _frame(svg, (64, 16, 250, 250), (-0.08, 0.08), (-0.08, 0.08), nx=4, ny=4, xlabel="h (r.l.u.)",
                   ylabel="k (r.l.u.)")
    signal = np.maximum(data - base(*np.meshgrid(axis, axis, indexing="ij")), 0.0)
    for i in range(0, axis.size, 2):
        for j in range(0, axis.size, 2):
            radius = 0.6 + 4.4 * np.sqrt(signal[i, j] / signal.max())
            svg.add("circle", {"cx": _f(plane.X(axis[i])), "cy": _f(plane.Y(axis[j])), "r": _f(radius),
                               "class": "pt"})
    r_half = _HALF_HEIGHT_RADIUS["gaussian"]
    turn = np.linspace(0.0, 2.0 * np.pi, 121)
    contour = centre[:, None] + r_half * np.linalg.cholesky(covariance) @ np.stack([np.cos(turn), np.sin(turn)])
    svg.path(plane.d(contour[0], contour[1]) + " Z", "fit")
    eigenvalues, vectors = np.linalg.eigh(covariance)
    for number, column in ((1, 1), (2, 0)):
        tip = centre + r_half * np.sqrt(eigenvalues[column]) * vectors[:, column]
        svg.path(f"M{_f(plane.X(centre[0]))} {_f(plane.Y(centre[1]))} L{_f(plane.X(tip[0]))} {_f(plane.Y(tip[1]))}",
                 "ann", **{"marker-end": head})
        svg.text(plane.X(tip[0]) + 4, plane.Y(tip[1]) - 4, str(number), "lab")
    row = int(np.argmin(np.abs(axis - centre[1])))
    cut = _frame(svg, (394, 16, 266, 250), (-0.08, 0.08), (0, 520), nx=4, ny=4, xlabel=f"h at k = {axis[row]:.2f}")
    fine = np.linspace(-0.08, 0.08, 121)
    level = base(fine, np.full_like(fine, axis[row]))
    svg.path(cut.d(fine, level), "bgc")
    _dots(svg, cut, axis, data[:, row], r=2.2)
    svg.path(cut.d(fine, _region_curve(outcome, fine, np.full_like(fine, axis[row]))), "fit")
    under = float(base(centre[0], centre[1]))
    svg.path(f"M{_f(cut.X(centre[0]))} {_f(cut.Y(under))} L{_f(cut.X(centre[0]))} {_f(cut.Y(under + height))}", "ann",
             **{"marker-start": head, "marker-end": head})
    svg.text(cut.X(centre[0]) + 7, cut.Y(under + height / 2), "h", "lab")
    svg.text(402, 34, f"S/B = {ratio:g}", "note strong")
    svg.text(64, 330, f"principal FWHM {fwhm[0]:g} and {fwhm[1]:g} r.l.u.; through the metric, HWHM {hwhm_q[0]:g} and "
                      f"{hwhm_q[1]:g} Å⁻¹", "lab")
    svg.text(64, 348, f"ξ₁ = {xi[0]:.1f} Å along axis 1, ξ₂ = {xi[1]:.1f} Å along axis 2 (ξ = 1/HWHM for a Gaussian)",
             "lab")
    return RegionWidths(fwhm, hwhm_q, xi, ratio, svg.render())


@dataclass(frozen=True)
class RegionXi:
    """One squared-Lorentzian peak fitted with each profile: ξ₁ (Å) per profile, and the peak's own 1/κ."""

    xi: dict
    true_xi: float
    svg: str


def region_xi() -> RegionXi:
    """A squared-Lorentzian peak (exponential correlations) fitted by ``fit_2d_region`` with each of the three
    profiles: the cut through the centre, and each fit's ξ₁ against the peak's own 1/κ."""
    from xrd_tools.analysis.fitting.region import fit_2d_region
    kappa = 0.012  # r.l.u.

    def truth(h, k):
        return 30.0 + 500.0 / (1.0 + (h / kappa) ** 2 + (k / kappa) ** 2) ** 2

    axis, data, axes, transform = _guide_plane(43, truth)
    scale = 2.0 * np.pi / _GUIDE_A
    true_xi = _sig(1.0 / (kappa * scale), 3)
    specs = (("gaussian", "Gaussian", "1/HWHM", "c2"), ("lorentzian2", "Lorentzian²", "1/κ", "c1"),
             ("pseudovoigt", "pseudo-Voigt", "1/HWHM", "fit"))
    svg = _Svg(680, 290, "One squared-Lorentzian peak fitted with each region profile: a cut through the centre, and "
                         "the correlation length each fit reports beside the peak's own 1/kappa")
    row = int(np.argmin(np.abs(axis)))
    cut = _frame(svg, (64, 16, 266, 214), (-0.08 * scale, 0.08 * scale), (0, 560), nx=4, ny=4, xlabel="Q (Å⁻¹)",
                 ylabel="Intensity")
    _dots(svg, cut, axis * scale, data[:, row], r=2.2)
    fine = np.linspace(-0.08, 0.08, 121)
    values = {}
    for name, label, rule, cls in specs:
        outcome = fit_2d_region(data, *axes, profile=name, background="constant", reciprocal_transform=transform)
        values[label] = (_sig(outcome.components[0].physical.correlation_length[0].value, 3), rule, cls)
        svg.path(cut.d(fine * scale, _region_curve(outcome, fine, np.zeros_like(fine))), cls)
    bars = _frame(svg, (470, 16, 190, 214), (0, 140), (0, 3), nx=4, ny=3, xlabel="ξ₁ (Å)", ylabels=False)
    for place, (label, (xi, rule, cls)) in enumerate(values.items()):
        y = bars.Y(2.5 - place)
        svg.line(bars.X(0), y, bars.X(xi), y, cls, style="stroke-width: 9")  # inline: the class sets 1.5
        svg.text(464, y - 2, label, "lab", "end")
        svg.text(464, y + 13, f"ξ = {rule}", "note", "end")
        svg.text(bars.X(xi) + 5, y + 4, f"{xi:.0f}")
    svg.line(bars.X(true_xi), 16, bars.X(true_xi), 230, "marker")
    svg.text(bars.X(true_xi) + 4, 28, f"1/κ = {true_xi:.0f} Å", "note")
    return RegionXi({label: value[0] for label, value in values.items()}, true_xi, svg.render())


#: each figure's builder, by the name its marker carries
FIGURES = {
    "gi-depth": lambda: gi_depth().svg, "gi-field": gi_field, "gi-pose": gi_pose,
    "gi-fresnel": lambda: gi_fresnel().svg, "gi-absorption": lambda: gi_absorption().svg, "gi-film-g": gi_film_g,
    "gi-fringe": lambda: gi_fringe().svg, "gi-footprint": lambda: gi_footprint().svg, "gi-cut": lambda: gi_cut().svg,
    "gi-refraction": lambda: gi_refraction().svg, "gi-specular": lambda: gi_specular().svg,
    "measures": _measures, "williamson-hall": lambda: williamson_hall().svg, "anatomy": _anatomy,
    "profiles": _profiles, "template": lambda: template_fit().svg, "weights": _weights,
    "pattern": _pattern, "widths": _widths, "texture": _texture, "mixture": _mixture,
    "sin2psi": lambda: strain_fit().svg, "scatter": lambda: strain_scatter().svg,
    "signal-background": lambda: signal_background().svg, "correlation-length": lambda: correlation_length().svg,
    "region-profiles": region_profiles, "region-widths": lambda: region_widths().svg,
    "region-xi": lambda: region_xi().svg,
}

_FIGURE = re.compile(r"(<!-- figure:([a-z0-9-]+) -->)(.*?)(<!-- /figure -->)", re.S)
_STYLE = re.compile(r"(<!-- style -->)(.*?)(<!-- /style -->)", re.S)


def render_guide(text: str) -> str:
    """``text`` with every figure redrawn by the code and the shared stylesheet restored."""
    cache: dict[str, str] = {}

    def figure(match):
        name = match.group(2)
        if name not in cache:
            cache[name] = FIGURES[name]()
        return f"{match.group(1)}\n{cache[name]}\n{match.group(4)}"

    text = _FIGURE.sub(figure, text)
    return _STYLE.sub(lambda match: f"{match.group(1)}\n<style>{GUIDE_CSS}</style>\n{match.group(3)}", text)


def write_guides(folder: Path = GUIDE_DIR) -> list[Path]:
    """Rewrite every shipped guide with the code's figures; returns those that changed."""
    changed = []
    for path in sorted(Path(folder).glob("*.html")):
        text = path.read_text(encoding="utf-8")
        fresh = render_guide(text)
        if fresh != text:
            path.write_text(fresh, encoding="utf-8")
            changed.append(path)
    return changed


if __name__ == "__main__":  # python -m xrd_tools.guide_figures
    for path in write_guides():
        print(f"updated {path}")
