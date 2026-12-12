"""Fit all's words on a results page (FIT-ALL-SELECTION-1230).

The maintainer, 2026-12-11: "perhaps the fit all should ignore the highlighted/selected result if there is only one
selected." His pick, "Your rule + count (Recommended)": "One highlighted result counts as none, so Fit all fits every
listed result; two or more fits just those. The button says what it will fit, e.g. Fit all (12) or Fit 3 selected."
The rule itself is ``BrowserView.fit_all_scope``; these are its words, the one place Stitch's Peak Fit and Phase
Analysis, the RSM lineout and both RSM region windows take them from. Int's Fit all fits a scan's frames and keeps its
own words.
"""
from __future__ import annotations

#: the rule, as every results window's Fit all tip and the help say it
RULE = ("One highlighted result counts as none, so Fit all fits every listed result; highlight two or more to fit "
        "just those.")


def fit_all_words(count, selected, page, detail="", waiting=""):
    """A results window's Fit all button text and tooltip, ``(text, tip)``: ``count`` results on ``page`` ("Stitch",
    "RSM"), the highlighted ones when ``selected``, with the window's own ``detail`` sentence. With no results
    (``count`` 0 or None) the button reads "Fit all" and its tip says why it waits (``waiting``, else that nothing is
    listed)."""
    detail = f" {detail}" if detail else ""
    if not count:
        reason = waiting or f"Nothing is listed on the {page} page yet."
        return "Fit all", f"Fit all fits the results listed on the {page} page. {RULE} {reason}{detail}"
    if selected:
        return (f"Fit {count} selected",
                f"Fit {count} selected: the {count} results highlighted on the {page} page. {RULE}{detail}")
    noun = "result" if count == 1 else "results"
    return f"Fit all ({count})", f"Fit all ({count}): the {count} {noun} listed on the {page} page. {RULE}{detail}"
