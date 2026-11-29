"""Project-owned pyFAI FiberIntegrator policy.

Imported lazily by :mod:`xrd_tools.integrate.gid` so importing the public
headless module does not select a Qt binding through pyFAI.
"""

from contextlib import nullcontext

import numpy
from pyFAI.integrator.fiber import FiberIntegrator
from pyFAI.units import UnitFiber, to_unit

from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK, guard_fiber_worker_formulas

guard_fiber_worker_formulas()


#: pyFAI's centre arrays that depend on the detector geometry and wavelength alone, never on the sample pose (its own
#: cache keys; a wavelength change rescales or clears them and a chi seam change clears chi, as pyFAI keeps them).
#: A GI worker keeps at most the 2theta, q and chi centres (8 B a pixel each; 226 MB at 9.4 Mpixel), counted with
#: pyFAI's other cached arrays in the memory plan's per-worker integrator reserve (GI-CORRECTIONS-1222 choice 4;
#: tests/core/test_gi_memory.py bounds them across every GI mode).
_POSE_FREE_CENTRES = ("2th_center", "q_center", "chi_center", "r_center", "d*2_center")


class _XrdToolsFiberIntegrator(FiberIntegrator):
    """Apply the shared pyFAI geometry and reset policies to the GI producer."""

    def reset_integrator(self, incident_angle, tilt_angle, sample_orientation):
        # A new pose resets every cached array, but only the fiber units depend on it: keep the pose-free centres,
        # which a variable-angle series would otherwise rebuild for every frame (positions included), one worker at a
        # time under the NumExpr lock below (GI-CORRECTIONS-1222 P3: +48 % on a 16-pose 9.4 Mpixel series).
        kept = {key: value for key in _POSE_FREE_CENTRES
                if (value := self._cached_array.get(key)) is not None}
        before = self._cached_array
        super().reset_integrator(incident_angle, tilt_angle, sample_orientation)
        if kept and self._cached_array is not before:  # the pose changed: only its own arrays went
            self._cached_array.update(kept)

    def center_array(self, shape=None, unit="2th_deg", scale=True):
        # pyFAI's own centre computation (Geometry.center_array, as pinned: its cache key, positions, equation and chi
        # seam) with only the shared NumExpr equation under the lock: a cold centre evaluates a compiled NumExpr
        # expression that parallel workers must not share (native aborts), while the positions come from pyFAI's
        # reentrant compiled geometry (55 ms of the 63 at 9.4 Mpixel) and the histogram engine stays outside too.
        unit = to_unit(unit)
        key = f"{unit.space}_center"
        shape = self.get_shape(shape)
        ary = self._cached_array.get(key)
        if ary is None or ary.shape != shape:
            # positions are pyFAI's compiled geometry, except that its sensor-parallax correction evaluates NumExpr
            with PYFAI_NUMEXPR_LOCK if getattr(self, "_parallax", None) is not None else nullcontext():
                pos = self.position_array(shape, corners=False)
            x, y, z = pos[..., 2], pos[..., 1], pos[..., 0]
            # the project's refracted units lock their own stock NumExpr calls and keep their shift outside the lock
            with nullcontext() if getattr(unit, "locks_numexpr", False) else PYFAI_NUMEXPR_LOCK:
                if isinstance(unit, UnitFiber):
                    ary = unit.equation(x, y, z, self.wavelength, unit.incident_angle, unit.tilt_angle,
                                        unit.sample_orientation)
                else:
                    ary = unit.equation(x, y, z, self.wavelength)
            del pos, x, y, z
            if unit.space == "chi" and not self.chiDiscAtPi:
                numpy.mod(ary, 2.0 * numpy.pi, out=ary)
            self._cached_array[key] = ary
        return ary * unit.scale if scale and unit else ary

    def corner_array(self, shape=None, unit=None, use_cython=True, scale=True):
        # pyFAI's fallback calls the unit's compiled formula directly.
        with PYFAI_NUMEXPR_LOCK:
            return super().corner_array(shape, unit, use_cython, scale)

    def enable_parallax(self, activate=True, sensor_material=None, sensor_thickness=None):
        # Constructing the sensor and its lookup table uses NumExpr as well.
        with PYFAI_NUMEXPR_LOCK:
            return super().enable_parallax(activate, sensor_material, sensor_thickness)

    def reset(self, collect_garbage: bool = True) -> None:
        # ``collect_garbage`` is intentionally ignored for this project-owned
        # integrator.  super().reset(False) still calls Geometry.reset() and
        # resets/pops every cached integration engine; ordinary Python GC owns
        # eventual cyclic-object collection without serializing every frame.
        super().reset(collect_garbage=False)


__all__: list[str] = []
