"""One process-wide lock for the pyFAI work that reaches numexpr.

numexpr 2.14 no longer serializes concurrent ``evaluate`` calls (``necompiler.evaluate_lock`` is
commented out), and four of Int's reduction workers under ``OMP_NUM_THREADS=1`` corrupted the heap
inside numexpr while building their integrators' geometry (2026-09-02). pyFAI reaches numexpr in a
unit's formula (a centre array), the polarization array, a GI fiber unit and its window, and a merge
of results (2026.9 also recomputes a single frame's means); its integration engines run in C,
without the GIL and without numexpr, so threads share those.

Every thread that does such work while others may hold this lock for it: Int's reduction workers
while they build an integrator's geometry, and Stitch's frame workers, its merge and its scouting
passes (``xrd_tools.integrate.multi``).
"""
from __future__ import annotations

import functools
import inspect
import threading
from types import SimpleNamespace

PYFAI_NUMEXPR_LOCK = threading.RLock()


def guard_fiber_worker_formulas():
    """Guard the pinned pyFAI call sites that run outside the fiber center method.

    Keep pyFAI's formula and caller variables, and leave the histogram outside
    the lock. Install only in the affected pyFAI modules.
    """
    with PYFAI_NUMEXPR_LOCK:
        import numexpr
        from pyFAI import units
        from pyFAI.geometry import core
        from pyFAI.integrator import fiber

        # pyFAI's range admits 2026.9 patch releases: guard each module that still holds NumExpr and skip any that no
        # longer does, so a changed pyFAI never fails this import (numexpr itself is pinned at 2.14.2)
        modules = tuple(module for module in (core, units, fiber) if getattr(module, "numexpr", None) is numexpr)
        if not modules:
            return
        depth = inspect.signature(numexpr.necompiler.evaluate).parameters["_frame_depth"].default

        def evaluate(*args, _frame_depth=depth, **kwargs):
            with PYFAI_NUMEXPR_LOCK:
                return numexpr.evaluate(*args, _frame_depth=_frame_depth + 1, **kwargs)

        def compile_formula(*args, **kwargs):
            with PYFAI_NUMEXPR_LOCK:
                return numexpr.NumExpr(*args, **kwargs)

        guarded = SimpleNamespace(evaluate=evaluate, NumExpr=compile_formula, necompiler=numexpr.necompiler)
        for module in modules:
            module.numexpr = guarded


def guard_result_means():
    """Guard 2026.9's shared compiled expressions, keeping its integration engines parallel.

    Install lazily before Stitch starts workers. Union and GI paths already hold the same lock;
    reentrancy lets their result merge use this guard too. No upstream package files are edited.
    """
    with PYFAI_NUMEXPR_LOCK:
        import pyFAI
        if pyFAI.version != "2026.9.0":
            return
        from pyFAI.containers import IntegrateResult
        original = IntegrateResult.__recalculate_means__
        if getattr(original, "_xdart_numexpr_guard", False):
            return

        @functools.wraps(original)
        def guarded(result):
            with PYFAI_NUMEXPR_LOCK:
                return original(result)

        guarded._xdart_numexpr_guard = True
        IntegrateResult.__recalculate_means__ = guarded


__all__ = ["PYFAI_NUMEXPR_LOCK", "guard_fiber_worker_formulas", "guard_result_means"]
