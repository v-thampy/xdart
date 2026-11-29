"""Project-owned pyFAI FiberIntegrator policy.

Imported lazily by :mod:`xrd_tools.integrate.gid` so importing the public
headless module does not select a Qt binding through pyFAI.
"""

from pyFAI.integrator.fiber import FiberIntegrator

from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK


class _XrdToolsFiberIntegrator(FiberIntegrator):
    """Apply the shared pyFAI geometry and reset policies to the GI producer."""

    def center_array(self, shape=None, unit="2th_deg", scale=True):
        # The full-χ radial fast path asks for centers inside integrate1d.
        # A cold center evaluates a shared NumExpr expression; the subsequent
        # histogram engine stays outside the lock.
        with PYFAI_NUMEXPR_LOCK:
            return super().center_array(shape, unit, scale)

    def reset(self, collect_garbage: bool = True) -> None:
        # ``collect_garbage`` is intentionally ignored for this project-owned
        # integrator.  super().reset(False) still calls Geometry.reset() and
        # resets/pops every cached integration engine; ordinary Python GC owns
        # eventual cyclic-object collection without serializing every frame.
        super().reset(collect_garbage=False)


__all__: list[str] = []
