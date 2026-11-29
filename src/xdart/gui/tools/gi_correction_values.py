"""The grazing-incidence corrections group of an Advanced dialog (GI-CORRECTIONS-1222, DESIGN §6).

Qt-free, as ``correction_values``: the rows' keys, labels, kinds, choices and tips are declared here once, with an exact
format and parse between those rows and the authored ``GICorrections``, each row's state (shown, enabled, the missing
input named), the read-only readouts and the Controls summary line. Each page lays the rows out with the shared rows
under its own path (Int now; Stitch and RSM mount the same declaration in their stages).

The parse is exact: a value shown and accepted unedited comes back as the same float (a film thickness in nm becomes
metres by a decimal shift, never a binary multiplication), and spec fields without a row here are carried from the
spec the rows were made from.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
import math
from typing import Any

#: The group's rows, in order (a page prefixes its own path).
GI_KEYS = (
    "film_kind", "film_formula", "film_density", "film_delta", "film_beta", "film_thickness",
    "substrate_kind", "substrate_formula", "substrate_density", "substrate_delta", "substrate_beta",
    "typed_energy", "footprint", "beam_height", "sample_length", "beam_profile", "fresnel", "absorption", "refraction",
    "specular_check",
)
NONE, FORMULA, TYPED, CRYSTAL = "None", "Formula", "Typed δ, β", "Crystal (saved)"
MATERIAL_CHOICES = (NONE, FORMULA, TYPED)
FOOTPRINT_CHOICES = ("Off", "Unbounded", "Finite")
#: What the footprint choices show (DESIGN §3.4: without h and L, Unbounded is labelled as ignoring spillover).
FOOTPRINT_LABELS = (("Off", "Off"), ("Unbounded", "Unbounded sample: spillover ignored"), ("Finite", "Finite sample"))
PROFILE_CHOICES = ("Top-hat", "Gaussian")
_PROFILES = {"Top-hat": "top_hat", "Gaussian": "gaussian"}
BOOL_KEYS = ("fresnel", "absorption", "refraction", "specular_check")
COMBO_KEYS = ("film_kind", "substrate_kind", "footprint", "beam_profile")
LABELS = {
    "film_kind": "Film optics", "film_formula": "Film formula", "film_density": "Film density (g/cm³)",
    "film_delta": "Film δ", "film_beta": "Film β", "film_thickness": "Film thickness (nm)",
    "substrate_kind": "Substrate optics", "substrate_formula": "Substrate formula",
    "substrate_density": "Substrate density (g/cm³)", "substrate_delta": "Substrate δ", "substrate_beta": "Substrate β",
    "typed_energy": "Typed δ, β at (eV)", "footprint": "Footprint", "beam_height": "Beam height (µm)",
    "sample_length": "Sample length (mm)", "beam_profile": "Beam profile", "fresnel": "Fresnel transmission",
    "absorption": "Absorption", "refraction": "Refraction", "specular_check": "Check the incidence angle on the specular spot",
}
TIPS = {
    "film_kind": "The film's refractive index n = 1 − δ + iβ: from a chemical formula and its density "
                 "(xrayutilities' tables at each frame's energy), or δ and β typed with the energy they hold at.",
    "film_formula": "The film's chemical formula, for example HfO2.",
    "film_density": "The film's mass density in g/cm³ (HfO2 about 9.68).",
    "film_delta": "The film's refractive decrement δ (dimensionless, of order 1e-6 to 1e-5).",
    "film_beta": "The film's absorption index β (dimensionless; μ = 4πβ/λ).",
    "film_thickness": "The film's thickness in nm. Blank: a thick film, absorbing all the way down.",
    "substrate_kind": "Optionally the substrate under the film, whose reflection shapes the field in the film. "
                      "A substrate needs the film's thickness.",
    "substrate_formula": "The substrate's chemical formula, for example Si.",
    "substrate_density": "The substrate's mass density in g/cm³ (Si about 2.33).",
    "substrate_delta": "The substrate's refractive decrement δ.",
    "substrate_beta": "The substrate's absorption index β.",
    "typed_energy": "The energy (eV) typed δ and β hold at. Blank: the Run's acquisition energy, bound once for "
                    "each output; typed values then hold for frames within 1 eV of it.",
    "footprint": "Each frame is divided by its footprint factor. Unbounded: the lit strip h/sin αi always lies on "
                 "the sample (1/sin αi; spillover ignored). Finite: a sample of length L, min(1/sin αi, L/h) for a "
                 "top-hat beam. Both assume the beam centred on a flat sample, uniform across its width.",
    "beam_height": "The beam's height at the sample in µm (the FWHM for a Gaussian profile). A slit gap such as "
                   "v1gap is not the beam height.",
    "sample_length": "The sample's length along the beam, in mm.",
    "beam_profile": "Top-hat: a uniform beam of height h. Gaussian: a beam whose FWHM is h, "
                    "erf(L sin αi √ln2 / h)/sin αi.",
    "fresnel": "The Fresnel transmission of the surface on the way in and on the way out, |T(αi)|²·|T(αf)|².",
    "absorption": "Absorption on the way in and on the way out, summed over the film's depth (a length in nm).",
    "refraction": "Moves each pixel's out-of-plane q to where the film refracts it, q_oop' = q_oop + "
                  "k0 [Re q1(αi) − sin αi + Re q1(αf) − sin αf] with q1 = √(sin²α − 2δ + 2iβ); q_ip is kept and |q| and "
                  "χ_GI come from both. Only pixels above the horizon enter a refracted output; q_ip and the exit "
                  "angles stay measured. Needs the film's optics.",
    "specular_check": "Advisory, per frame: finds the specular spot near where the recorded incidence reflects the "
                      "beam and records the physical incidence it implies (half the spot's scattering angle) and the "
                      "offset from the recorded one, or why no spot was accepted. It changes no reduction; the Run's "
                      "status sums it up.",
}
#: The read-only rows under the group's inputs.
READOUT_KEYS = ("critical_angle", "depth", "incidence", "near_edge", "uncertainty")
READOUT_LABELS = {"critical_angle": "Critical angle αc", "depth": "1/e depth", "incidence": "Physical incidence",
                  "near_edge": "Absorption edge", "uncertainty": "Uncertainty"}
READOUT_TIPS = {
    "critical_angle": "αc = √(2δ) of the film (and substrate), at the energy named; a formula is evaluated there.",
    "depth": "The film's 1/e intensity depth along the surface normal at the physical incidence, single interface; "
             "per frame when the incidence varies or comes from a motor.",
    "incidence": "The physical incidence asin(sin θ · cos t) of a tilted sample, which every correction uses.",
    "near_edge": "Within 100 eV of an element's absorption edge the tabulated δ and β are estimates: measured "
                 "values serve better there.",
    "uncertainty": "A refracted total-q profile is binned by pyFAI's fiber path, which gives no uncertainty, and "
                   "its angular coverage is not computed on the refracted projection.",
}
#: The uncertainty readout's text, when refraction is on and the 1-D output is total q.
REFRACTED_TOTAL_Q_NOTICE = "refracted total q: no uncertainty and no angular coverage"


class GIValueError(ValueError):
    """A row's value the spec cannot take; ``key`` names the row."""

    def __init__(self, key: str, message: str):
        super().__init__(message)
        self.key = key


@dataclass(frozen=True)
class GICorrectionValues:
    """The group's row values (text, or a bool for a toggle) and the spec they were made from (``base``)."""

    texts: tuple[tuple[str, Any], ...]
    base: Any = None

    def __getitem__(self, key: str) -> Any:
        return dict(self.texts)[key]

    def as_dict(self) -> dict[str, Any]:
        return dict(self.texts)

    def with_value(self, key: str, value: Any) -> "GICorrectionValues":
        if key not in GI_KEYS:
            raise KeyError(key)
        return replace(self, texts=tuple((name, value if name == key else old) for name, old in self.texts))


def _number_text(value: float | None) -> str:
    return "" if value is None else repr(float(value))


def _shift_text(metres: float | None, exponent: int) -> str:
    """Metres as text in 10^-exponent metres, by a decimal shift (exact: it parses back to the same float)."""
    if metres is None:
        return ""
    text = format(Decimal(repr(float(metres))).scaleb(exponent).normalize(), "f")
    return text[:-2] if text.endswith(".0") else text


def _nm_text(metres: float | None) -> str:
    return _shift_text(metres, 9)


def _shifted(values: Mapping[str, Any], key: str, what: str, exponent: int) -> float:
    """A row's positive length in 10^-exponent metres, as metres by a decimal shift."""
    text = str(values[key]).strip()
    if not text:
        raise GIValueError(key, f"Give the {what}.")
    try:
        number = Decimal(text)
    except InvalidOperation:
        raise GIValueError(key, f"The {what} must be a number.") from None
    if not number.is_finite() or number <= 0:
        raise GIValueError(key, f"The {what} must be a positive number.")
    return float(number.scaleb(-exponent))


def _material_texts(material) -> tuple[str, str, str, str, str]:
    """(kind, formula, density, delta, beta) of one optical material (None: no material)."""
    if material is None:
        return NONE, "", "", "", ""
    if material.kind == "crystal":
        return CRYSTAL, "", "", "", ""
    if material.kind == "formula":
        return FORMULA, material.formula, _number_text(material.density_g_cm3), "", ""
    return TYPED, "", "", _number_text(material.delta), _number_text(material.beta)


def gi_values_from_spec(spec) -> GICorrectionValues:
    """The rows' values for an authored spec (None: nothing authored)."""
    film = None if spec is None else spec.film
    substrate = None if spec is None else spec.substrate
    film_kind, film_formula, film_density, film_delta, film_beta = _material_texts(film)
    sub_kind, sub_formula, sub_density, sub_delta, sub_beta = _material_texts(substrate)
    typed = [m for m in (film, substrate) if m is not None and m.kind == "typed"]
    energy = "" if not typed or typed[0].energy_policy == "acquisition" else _number_text(typed[0].reference_energy_eV)
    model = "off" if spec is None else spec.footprint.model
    footprint = {"off": "Off", "unbounded": "Unbounded", "finite": "Finite"}[model]
    shown = None if spec is None else spec.footprint  # its parameters show under any model (inactive ones kept)
    values = {
        "film_kind": film_kind, "film_formula": film_formula, "film_density": film_density,
        "film_delta": film_delta, "film_beta": film_beta,
        "film_thickness": "" if spec is None else _nm_text(spec.film_thickness_m),
        "substrate_kind": sub_kind, "substrate_formula": sub_formula, "substrate_density": sub_density,
        "substrate_delta": sub_delta, "substrate_beta": sub_beta, "typed_energy": energy, "footprint": footprint,
        "beam_height": "" if shown is None else _shift_text(shown.beam_height_m, 6),
        "sample_length": "" if shown is None else _shift_text(shown.sample_length_m, 3),
        "beam_profile": "Gaussian" if shown is not None and shown.profile == "gaussian" else "Top-hat",
        "fresnel": bool(spec is not None and spec.fresnel), "absorption": bool(spec is not None and spec.absorption),
        "refraction": bool(spec is not None and spec.refraction),
        "specular_check": bool(spec is not None and spec.specular_check),
    }
    return GICorrectionValues(tuple((key, values[key]) for key in GI_KEYS), spec)


def _number(values: Mapping[str, Any], key: str, what: str, *, positive: bool = True) -> float:
    text = str(values[key]).strip()
    if not text:
        raise GIValueError(key, f"Give the {what}.")
    try:
        number = float(text)
    except ValueError:
        raise GIValueError(key, f"The {what} must be a number.") from None
    if not math.isfinite(number) or (number <= 0.0 if positive else number < 0.0):
        raise GIValueError(key, f"The {what} must be a {'positive' if positive else 'non-negative'} number.")
    return number


#: The rows each material is shown in (the typed energy row is shared by both materials).
_MATERIAL_ROWS = ("kind", "formula", "density", "delta", "beta")


def _material(values: Mapping[str, Any], role: str, base_material, energy, base_texts=None):
    from xrd_tools.corrections.optics import OpticalMaterial  # noqa: PLC0415
    if base_material is not None and base_texts is not None and all(
            values[key] == base_texts[key] for key in (*(f"{role}_{row}" for row in _MATERIAL_ROWS), "typed_energy")):
        return base_material  # its own rows untouched: the material itself, whatever one shared row cannot show
    kind = values[f"{role}_kind"]
    if kind == NONE:
        return None
    if kind == CRYSTAL:
        if base_material is None or base_material.kind != "crystal":
            raise GIValueError(f"{role}_kind", f"Choose the {role}'s optics.")
        return base_material
    if kind == FORMULA:
        formula = str(values[f"{role}_formula"]).strip()
        if not formula:
            raise GIValueError(f"{role}_formula", f"Give the {role}'s chemical formula.")
        density = _number(values, f"{role}_density", f"{role}'s density in g/cm³")
        return OpticalMaterial(formula=formula, density_g_cm3=density)
    if kind == TYPED:
        delta = _number(values, f"{role}_delta", f"{role}'s δ", positive=False)
        beta = _number(values, f"{role}_beta", f"{role}'s β", positive=False)
        if (base_material is not None and base_material.kind == "typed" and base_texts is not None
                and values["typed_energy"] == base_texts["typed_energy"]):
            return replace(base_material, delta=delta, beta=beta)
        if energy is None:
            return OpticalMaterial(delta=delta, beta=beta, energy_policy="acquisition")
        return OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=energy, energy_policy="literal")
    raise GIValueError(f"{role}_kind", f"Unknown {role} optics {kind!r}.")


def gi_spec_from_values(values: GICorrectionValues):
    """The authored spec the rows describe, or None when they author nothing; raises ``GIValueError`` naming the row.

    Spec fields without a row (a saved crystal, the footprint's finite parameters) come from ``values.base``; an
    inactive spec with its optics filled stays authored (DESIGN §5: inactive values are preserved)."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections  # noqa: PLC0415
    from xrd_tools.corrections.optics import OpticalInputError  # noqa: PLC0415
    rows = values.as_dict()
    base = values.base
    base_texts = None if base is None else gi_values_from_spec(base).as_dict()
    if base_texts is not None and rows == base_texts:
        return base  # an unedited group is the spec it was made from
    typed = TYPED in (rows["film_kind"], rows["substrate_kind"])
    energy = None
    if typed and str(rows["typed_energy"]).strip():
        energy = _number(rows, "typed_energy", "energy typed δ and β hold at, in eV")
    film = _material(rows, "film", None if base is None else base.film, energy, base_texts)
    substrate = None if film is None else _material(rows, "substrate", None if base is None else base.substrate,
                                                    energy, base_texts)
    thickness = None
    if base_texts is not None and film is not None and rows["film_thickness"] == base_texts["film_thickness"]:
        thickness = base.film_thickness_m
    elif film is not None and str(rows["film_thickness"]).strip():
        text = str(rows["film_thickness"]).strip()
        try:
            nm = Decimal(text)
        except InvalidOperation:
            raise GIValueError("film_thickness", "The film thickness must be a number of nm.") from None
        if not nm.is_finite() or nm <= 0:
            raise GIValueError("film_thickness", "The film thickness must be a positive number of nm.")
        thickness = float(nm.scaleb(-9))
    if substrate is not None and thickness is None:
        raise GIValueError("film_thickness", "A substrate needs the film's thickness.")
    footprint_rows = ("footprint", "beam_height", "sample_length", "beam_profile")
    if base_texts is not None and all(rows[key] == base_texts[key] for key in footprint_rows):
        footprint = base.footprint  # its rows untouched: the footprint itself
    elif rows["footprint"] == "Finite":
        footprint = Footprint("finite", beam_height_m=_shifted(rows, "beam_height", "beam height in µm", 6),
                              sample_length_m=_shifted(rows, "sample_length", "sample length in mm", 3),
                              profile=_PROFILES.get(rows["beam_profile"], "top_hat"))
    else:
        # the finite rows are hidden: what they hold is kept as an inactive authored value (DESIGN §5) when it is a
        # valid length, and dropped when not (no reason can name a hidden row)
        def inactive(key, what, exponent):
            try:
                return _shifted(rows, key, what, exponent)
            except GIValueError:
                return None
        footprint = Footprint("unbounded" if rows["footprint"] == "Unbounded" else "off",
                              beam_height_m=inactive("beam_height", "beam height", 6),
                              sample_length_m=inactive("sample_length", "sample length", 3),
                              profile=_PROFILES.get(rows["beam_profile"], "top_hat"))
    fresnel, absorption = bool(rows["fresnel"]), bool(rows["absorption"])
    refraction, specular = bool(rows["refraction"]), bool(rows["specular_check"])
    if film is None and (fresnel or absorption or refraction):
        raise GIValueError("fresnel" if fresnel else "absorption" if absorption else "refraction",
                           "Fresnel transmission, absorption and refraction need the film's optics.")
    if substrate is not None and fresnel != absorption:
        raise GIValueError("absorption", "With a substrate, Fresnel transmission and absorption are one calculation: "
                                         "turn both on or both off.")
    if film is None and footprint == Footprint("off") and not specular:
        return None  # nothing authored (an Off footprint holding finite values is kept: an inactive spec)
    try:
        return GICorrections(film=film, film_thickness_m=thickness, substrate=substrate, footprint=footprint,
                             fresnel=fresnel, absorption=absorption, refraction=refraction, specular_check=specular)
    except (OpticalInputError, ValueError) as error:
        raise GIValueError("film_kind", str(error)) from error


@dataclass(frozen=True)
class GIRowState:
    """Whether a row shows, whether it can be edited, and (when it cannot) the reason naming the missing input."""

    visible: bool = True
    enabled: bool = True
    reason: str = ""


def gi_row_states(values: GICorrectionValues) -> dict[str, GIRowState]:
    """Each row's state: a kind shows only its own inputs, the factors name the missing optics, and with a substrate
    Absorption follows Fresnel (one linked calculation)."""
    rows = values.as_dict()
    film, substrate = rows["film_kind"], rows["substrate_kind"]
    has_film = film != NONE
    states = {key: GIRowState() for key in GI_KEYS}
    for role, kind, shown in (("film", film, True), ("substrate", substrate, has_film)):
        states[f"{role}_kind"] = GIRowState(visible=shown)
        states[f"{role}_formula"] = states[f"{role}_density"] = GIRowState(visible=shown and kind == FORMULA)
        states[f"{role}_delta"] = states[f"{role}_beta"] = GIRowState(visible=shown and kind == TYPED)
    states["film_thickness"] = GIRowState(visible=has_film)
    states["typed_energy"] = GIRowState(visible=film == TYPED or (has_film and substrate == TYPED))
    for key in ("beam_height", "sample_length", "beam_profile"):
        states[key] = GIRowState(visible=rows["footprint"] == "Finite")
    missing = "Needs the film's optics: choose Formula or Typed δ, β under Film optics."
    states["fresnel"] = GIRowState(enabled=has_film, reason="" if has_film else missing)
    linked = has_film and substrate != NONE
    states["absorption"] = GIRowState(
        enabled=has_film and not linked,
        reason=missing if not has_film else ("With a substrate, absorption is computed with Fresnel transmission "
                                             "in one calculation: it follows Fresnel." if linked else ""))
    states["refraction"] = GIRowState(enabled=has_film, reason="" if has_film else missing)
    return states


def _fmt_angle(radians: float) -> str:
    return f"{math.degrees(radians):.3f}°"


def gi_readouts(values: GICorrectionValues, *, energy_eV: float | None, energy_origin: str = "the PONI",
                incidence_deg: float | None = None, tilt_deg: float = 0.0,
                mode_1d: str | None = None, energy_needed: str = "choose a PONI") -> dict[str, tuple[str, bool]]:
    """The read-only rows' (text, shown): the critical angle, the 1/e depth and, with a tilt, the physical incidence;
    the uncertainty notice when refraction is on and the Run's 1-D output (``mode_1d``) is total q.

    Evaluated on committed values only; a formula needs xrayutilities and an energy (named when missing).
    ``incidence_deg`` None means the incidence comes from a motor or varies (the depth is then per frame).
    ``energy_needed`` says where the page's energy comes from when it has none (Int: a PONI; Stitch: a calibration)."""
    from xrd_tools.corrections.grazing import penetration_depth_1e, physical_incidence  # noqa: PLC0415
    from xrd_tools.corrections.optics import OpticalInputError, optical_constants  # noqa: PLC0415
    out = {key: ("", False) for key in READOUT_KEYS}
    try:
        spec = gi_spec_from_values(values)
    except GIValueError as error:
        out["critical_angle"] = (str(error), True)
        return out
    if spec is not None and spec.refraction and str(mode_1d or "") == "q_total":
        out["uncertainty"] = (REFRACTED_TOTAL_Q_NOTICE, True)
    film = None if spec is None else spec.film
    if film is None:
        return out
    where = "" if energy_eV is None else f" at {energy_eV / 1000:.3f} keV ({energy_origin})"
    constants = {}
    typed_references = {}
    try:
        for role, material in (("film", film), ("substrate", spec.substrate)):
            if material is None:
                continue
            if material.kind == "typed" and material.reference_energy_eV is not None:
                constants[role] = optical_constants(material, material.reference_energy_eV)
                typed_references[role] = f"{material.reference_energy_eV / 1000:.3f} keV (typed reference)"
            elif energy_eV is not None:
                constants[role] = optical_constants(material.bind_reference_energy(energy_eV)
                                                    if material.kind == "typed" else material, energy_eV)
            elif material.kind == "typed":
                constants[role] = None  # αc from δ alone; no energy for the depth
            else:
                raise OpticalInputError(f"needs the Run's energy ({energy_needed})")
    except (OpticalInputError, ImportError, ValueError) as error:
        out["critical_angle"] = (f"cannot evaluate: {error}", True)
        return out
    parts = []
    for role, material in (("film", film), ("substrate", spec.substrate)):
        if material is None:
            continue
        suffix = where if typed_references else ""
        if role in typed_references:
            suffix = f" at {typed_references[role]}"
        if constants.get(role) is not None:
            parts.append(f"{role} {_fmt_angle(constants[role].alpha_c_rad)}{suffix}")
        elif material.kind == "typed":
            parts.append(f"{role} {_fmt_angle(math.sqrt(2.0 * material.delta))}{suffix}")
    out["critical_angle"] = (", ".join(parts) + ("" if typed_references else where), True)
    if energy_eV is not None:
        from xrd_tools.corrections.optics import near_absorption_edge  # noqa: PLC0415
        near = [role for role, material in (("film", film), ("substrate", spec.substrate))
                if material is not None and material.kind == "formula" and near_absorption_edge(material, energy_eV)]
        if near:
            out["near_edge"] = (f"the {' and '.join(near)}'s tabulated δ and β are estimates here", True)
    tilt = float(tilt_deg or 0.0)
    if incidence_deg is None:
        out["depth"] = ("per frame (the incidence comes from a motor)", True)
        return out
    incidence = physical_incidence(math.radians(float(incidence_deg)), math.radians(tilt))
    if tilt:
        out["incidence"] = (f"{math.degrees(incidence):.5f}° (θ {float(incidence_deg):g}°, tilt {tilt:g}°)", True)
    if constants.get("film") is None or not 0.0 < incidence < math.pi / 2:
        out["depth"] = ("needs the Run's energy" if constants.get("film") is None else "", constants.get("film") is None)
        return out
    depth = float(penetration_depth_1e(incidence, constants["film"]))
    reference = typed_references.get("film")
    out["depth"] = (("unbounded (no absorption)" if math.isinf(depth) else f"{depth * 1e9:.3g} nm")
                    + f" at {math.degrees(incidence):.4g}°"
                    + (f" and {reference}" if reference is not None else ""), True)
    return out


def gi_summary(spec) -> tuple[str, str]:
    """The Controls summary line (text, tooltip): what the corrections do, or that they are off."""
    if spec is None or not spec.active:
        return ("GI corrections: off", "No grazing-incidence correction is applied. Set them in Advanced.")
    footprint = spec.footprint
    if footprint.model == "finite":
        shape = "Gaussian" if footprint.profile == "gaussian" else "top-hat"
        footprint_name = (f"finite footprint ({_shift_text(footprint.beam_height_m, 6)} µm {shape} beam, "
                          f"{_shift_text(footprint.sample_length_m, 3)} mm sample)")
    else:
        footprint_name = "unbounded-sample footprint"
    factors = [name for name, on in ((footprint_name, footprint.model != "off"), ("Fresnel", spec.fresnel),
                                     ("absorption", spec.absorption), ("refraction", spec.refraction),
                                     ("specular check", spec.specular_check)) if on]

    def material(m, role):
        if m is None:
            return ""
        if m.kind == "formula":
            return m.formula
        if m.kind == "crystal":
            return m.crystal
        return f"typed {role}"
    layers = material(spec.film, "film")
    if spec.film_thickness_m is not None:
        layers += f" {_nm_text(spec.film_thickness_m)} nm"
    if spec.substrate is not None:
        layers += f" on {material(spec.substrate, 'substrate')}"
    text = "GI corrections: " + ", ".join(factors) + (f" ({layers.strip()})" if layers.strip() else "")
    tip = ("Each frame's footprint and each pixel's optical factor are divided out before binning; the result "
           "records them per frame. Change them in Advanced.")
    if footprint.model != "off":
        tip += (" The footprint assumes the beam centred on a flat sample, uniform across its width; a slit gap such as "
                "v1gap is not the beam height.")
    return (text, tip)


__all__ = [
    "BOOL_KEYS", "COMBO_KEYS", "CRYSTAL", "FOOTPRINT_CHOICES", "FOOTPRINT_LABELS", "FORMULA", "GI_KEYS",
    "GICorrectionValues", "PROFILE_CHOICES",
    "GIRowState", "GIValueError", "LABELS", "MATERIAL_CHOICES", "NONE", "READOUT_KEYS", "READOUT_LABELS",
    "READOUT_TIPS", "TIPS", "TYPED", "gi_readouts", "gi_row_states", "gi_spec_from_values", "gi_summary",
    "gi_values_from_spec",
]
