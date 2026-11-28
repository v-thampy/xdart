"""GI-CORRECTIONS-1222 stage 1: optical inputs, the tilted pose, depth and the film field.

Frozen oracle rows O1-O9 and O10's vector/horizon half (DESIGN.md v2.1, section 10). Independent
references are pinned literals from CXRO (henke.lbl.gov) and NIST, fetched 2026-11-28; the task folder's
references/REFERENCES.md lists each URL and the SHA-256 of the fetched file:

- CXRO getdb.pl, Si density 2.33, 10000 eV: delta 4.88892465E-06, beta 7.37899413E-08
  (si_10keV_index.dat, sha256 70b0cd0f6df7ca9439fce8cc2d532c11999ba095e014bdba0003300631aacd7f)
- CXRO getdb.pl, HfO2 density 9.68, 10000 eV: delta 1.51052745E-05, beta 1.90960441E-06
  (hfo2_10keV_index.dat, sha256 f7abaed3e5470a3506f57cd0a6b9ffe8e6e39abaa7a900232816693e54499d99)
- CXRO atten.pl, Si 2.33 at 10000 eV, attenuation length vs grazing angle
  (si_10keV_angle.dat, sha256 936b9e93e85e0cbdf9e1e263a62ab67a9d5cf24f3e1d1a747dcade53c3490cd1)
- CXRO multi.pl, 20 nm HfO2 (9.68) on Si (2.33), 10000 eV, Pol=1, reflectivity vs grazing angle
  (hfo2_20nm_on_si_10keV_R.dat, sha256 456bdbc004bb3d2266d45ee1f43dc20a2bc94f62479cca8b9d23df5834d72ecc)
- NIST X-Ray Mass Attenuation Coefficients (Hubbell and Seltzer), silicon, 1.00000E-02 MeV: mu/rho 3.389E+01 cm2/g
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

HC_EV_M = 1.239841984e-6
R_E_M = 2.8179403262e-15
N_A = 6.02214076e23

CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)
CXRO_SI_ATTENUATION_UM = (
    (5.000000e-02, 3.277784e-03), (0.100000, 3.818396e-03), (0.150000, 5.713450e-03),
    (0.200000, 0.206557), (0.250000, 0.407734), (0.300000, 0.561631), (0.350000, 0.701655),
    (0.400000, 0.834816), (0.450000, 0.962856), (0.500000, 1.08954),
)
CXRO_HFO2_20NM_ON_SI_R = (
    (5.000000e-02, 0.960537), (9.750000e-02, 0.921704), (0.145000, 0.877892), (0.192500, 0.823680),
    (0.240000, 0.745851), (0.287500, 0.595863), (0.335000, 0.229394), (0.382500, 7.699064e-02),
    (0.430000, 5.591732e-02), (0.477500, 7.456490e-03), (0.525000, 2.147606e-02), (0.572500, 1.259479e-02),
    (0.620000, 1.581751e-03), (0.667500, 6.299352e-03), (0.715000, 5.958886e-03), (0.762500, 9.307932e-04),
    (0.810000, 1.556352e-03), (0.857500, 3.083032e-03), (0.905000, 1.211747e-03), (0.952500, 2.298287e-04),
    (1.00000, 1.287934e-03),
)
NIST_SI_MU_RHO_10KEV_CM2_G = 33.89


def _typed(delta, beta, energy=10000.0):
    from xrd_tools.corrections.optics import OpticalMaterial
    return OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=energy)


def _constants(delta, beta, energy=10000.0):
    from xrd_tools.corrections.optics import optical_constants
    return optical_constants(_typed(delta, beta, energy), energy)


# ---------------------------------------------------------------------------- O1, O2: optical inputs

def test_o1_formula_density_equals_xrayutilities_and_closed_forms():
    xu = pytest.importorskip("xrayutilities")
    from xrd_tools.corrections.optics import OpticalMaterial, optical_constants

    material = OpticalMaterial(formula="Hf0.5Zr0.5O2", density_g_cm3=8.0)
    constants = optical_constants(material, 10000.0)
    reference = xu.materials.Amorphous("Hf0.5Zr0.5O2", 8000.0)
    assert constants.delta == reference.delta(10000.0)
    assert constants.beta == reference.ibeta(10000.0)
    assert constants.alpha_c_rad == pytest.approx(np.sqrt(2.0 * constants.delta), rel=1e-15)
    assert constants.wavelength_m == pytest.approx(HC_EV_M / 10000.0, rel=1e-15)
    assert constants.mu_per_m == pytest.approx(4.0 * np.pi * constants.beta / constants.wavelength_m, rel=1e-15)
    assert material.density_kg_m3 == 8000.0
    assert OpticalMaterial.from_dict(material.to_dict()) == material
    assert "xrayutilities" in constants.origin


def test_o2_silicon_against_cxro_nist_and_free_electron():
    pytest.importorskip("xrayutilities")
    from xrd_tools.corrections.optics import OpticalMaterial, optical_constants

    constants = optical_constants(OpticalMaterial(formula="Si", density_g_cm3=2.33), 10000.0)
    assert constants.delta == pytest.approx(CXRO_SI[0], rel=0.005)
    assert constants.beta == pytest.approx(CXRO_SI[1], rel=0.05)
    mu_rho_cm2_g = constants.mu_per_m / 2330.0 * 10.0
    assert mu_rho_cm2_g == pytest.approx(NIST_SI_MU_RHO_10KEV_CM2_G, rel=0.05)
    atoms_per_m3 = 2.33 * N_A / 28.0855 * 1.0e6
    free_electron_delta = R_E_M * (HC_EV_M / 10000.0) ** 2 * atoms_per_m3 * 14 / (2.0 * np.pi)
    assert constants.delta == pytest.approx(free_electron_delta, rel=0.03)


# ---------------------------------------------------------------------------- O3, O4: depth

def test_o3_depth_with_cxro_constants_matches_cxro_attenuation_length():
    from xrd_tools.corrections.grazing import penetration_depth_1e

    constants = _constants(*CXRO_SI)
    for angle_deg, depth_um in CXRO_SI_ATTENUATION_UM:
        depth_m = penetration_depth_1e(np.radians(angle_deg), constants)
        assert depth_m * 1.0e6 == pytest.approx(depth_um, rel=0.02), angle_deg


def test_o4_depth_limits_symmetry_and_refusals():
    from xrd_tools.corrections.grazing import penetration_depth_1e, scattering_depth
    from xrd_tools.corrections.optics import OpticalInputError, OpticalMaterial

    constants = _constants(4.889642e-06, 7.594406e-08)
    ac = constants.alpha_c_rad
    high = 20.0 * ac
    assert penetration_depth_1e(high, constants) == pytest.approx(np.sin(high) / constants.mu_per_m, rel=0.002)
    floor = constants.wavelength_m / (4.0 * np.pi * ac)
    assert penetration_depth_1e(1.0e-4 * ac, constants) == pytest.approx(floor, rel=0.001)
    ai, af = np.radians(0.21), np.radians(0.73)
    assert scattering_depth(ai, af, constants) == pytest.approx(scattering_depth(af, ai, constants), rel=1e-15)
    assert scattering_depth(ai, ai, constants) == pytest.approx(penetration_depth_1e(ai, constants) / 2.0, rel=1e-14)
    for bad in (0.0, -1.0e-3, np.pi / 2.0, 2.0, np.nan, np.inf):
        with pytest.raises(OpticalInputError):
            penetration_depth_1e(bad, constants)
    for kwargs in (
        dict(delta=-1.0e-6, beta=1.0e-8, reference_energy_eV=1.0e4),
        dict(delta=1.0e-6, beta=-1.0e-8, reference_energy_eV=1.0e4),
        dict(delta=np.nan, beta=1.0e-8, reference_energy_eV=1.0e4),
        dict(delta=1.0e-6, beta=1.0e-8, reference_energy_eV=0.0),
        dict(formula="Si", density_g_cm3=0.0),
        dict(formula="Si", density_g_cm3=-2.33),
        dict(formula="", density_g_cm3=2.33),
        dict(formula="Si", density_g_cm3=2.33, delta=1.0e-6, beta=1.0e-8),
        dict(),
    ):
        with pytest.raises(OpticalInputError):
            OpticalMaterial(**kwargs)


def test_o4_film_geometry_refusals():
    from xrd_tools.corrections.grazing import film_field_factor
    from xrd_tools.corrections.optics import OpticalInputError

    film = _constants(*CXRO_HFO2)
    substrate = _constants(*CXRO_SI)
    ai, af = np.radians(0.3), np.radians(1.0)
    with pytest.raises(OpticalInputError, match="thickness"):
        film_field_factor(ai, af, film=film, thickness_m=None, substrate=substrate)
    for thickness in (0.0, -1.0e-9, np.nan):
        with pytest.raises(OpticalInputError):
            film_field_factor(ai, af, film=film, thickness_m=thickness)
    with pytest.raises(OpticalInputError, match="linked"):
        film_field_factor(ai, af, film=film, thickness_m=20e-9, substrate=substrate, fresnel=True, absorption=False)


# ---------------------------------------------------------------------------- O5: no xrayutilities

def test_o5_typed_optics_work_without_xrayutilities(tmp_path):
    src = os.path.join(os.path.dirname(__file__), "..", "..", "src")
    script = textwrap.dedent(
        """
        import sys
        sys.modules["xrayutilities"] = None
        import numpy as np
        from xrd_tools.corrections.optics import OpticalInputError, OpticalMaterial, optical_constants
        from xrd_tools.corrections.grazing import penetration_depth_1e
        typed = OpticalMaterial(delta=4.88892465e-06, beta=7.37899413e-08, reference_energy_eV=10000.0)
        constants = optical_constants(typed, 10000.0)
        assert abs(constants.alpha_c_rad - np.sqrt(2 * 4.88892465e-06)) < 1e-15
        depth = penetration_depth_1e(np.radians(0.2), constants)
        assert 2.0e-7 < depth < 2.2e-7, depth
        try:
            optical_constants(OpticalMaterial(formula="Si", density_g_cm3=2.33), 10000.0)
        except OpticalInputError as exc:
            message = str(exc)
            assert "xrayutilities" in message and "xdart[rsm]" in message and "type" in message, message
            print("REFUSED-OK")
        else:
            raise SystemExit("formula optics did not refuse without xrayutilities")
        """
    )
    env = dict(os.environ, PYTHONPATH=os.path.abspath(src), XDART_SESSION_FILE=str(tmp_path / "session.json"))
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REFUSED-OK" in result.stdout


# ---------------------------------------------------------------------------- O6: typed reference energy

def test_o6_typed_reference_energy_binding_and_one_ev_boundary():
    from xrd_tools.corrections.optics import OpticalInputError, OpticalMaterial, optical_constants

    literal = OpticalMaterial(delta=1.5e-5, beta=1.9e-6, reference_energy_eV=10000.0)
    assert optical_constants(literal, 10001.0).delta == 1.5e-5
    assert optical_constants(literal, 9999.0).beta == 1.9e-6
    with pytest.raises(OpticalInputError, match="eV"):
        optical_constants(literal, 10002.0)

    authored = OpticalMaterial(delta=1.5e-5, beta=1.9e-6, energy_policy="acquisition")
    with pytest.raises(OpticalInputError, match="reference energy"):
        optical_constants(authored, 10000.0)
    first = authored.bind_reference_energy(11270.0)
    second = authored.bind_reference_energy(12700.0)
    assert first.reference_energy_eV == 11270.0 and second.reference_energy_eV == 12700.0
    assert first.energy_policy == second.energy_policy == "acquisition"
    assert first.to_dict() != second.to_dict() and first.to_dict() != authored.to_dict()
    assert OpticalMaterial.from_dict(first.to_dict()) == first
    assert first.bind_reference_energy(13000.0) == first  # bound once; a bound default never rebinds
    assert literal.bind_reference_energy(13000.0) == literal  # a literal energy is the user's
    with pytest.raises(OpticalInputError):
        OpticalMaterial(delta=1.5e-5, beta=1.9e-6, energy_policy="literal")


# ---------------------------------------------------------------------------- O7: the film field

def _quadrature_factor(ai, af, film, thickness_m, substrate):
    """Independent adaptive Gauss-Kronrod integration of the stable field (a 4001-node trapezoid is only
    good to about 2e-6 below the critical angle, where the field decays over a few nm)."""
    from scipy.integrate import quad

    from xrd_tools.corrections.grazing import film_field

    def integrand(z):
        point = np.array([z])
        return (abs(film_field(point, ai, film, thickness_m, substrate)[0]) ** 2
                * abs(film_field(point, af, film, thickness_m, substrate)[0]) ** 2)

    value, _error = quad(integrand, 0.0, thickness_m, epsabs=0.0, epsrel=1e-12, limit=500)
    return value * 1.0e9  # nm


def test_o7_index_matched_substrate_is_the_finite_single_interface():
    from xrd_tools.corrections.grazing import film_field_factor, fresnel_transmission, scattering_depth

    film = _constants(*CXRO_HFO2)
    ai, af, t = np.radians(0.25), np.radians(0.6), 20e-9
    matched = film_field_factor(ai, af, film=film, thickness_m=t, substrate=film)
    lam = scattering_depth(ai, af, film)
    expected = (abs(fresnel_transmission(ai, film)) ** 2 * abs(fresnel_transmission(af, film)) ** 2
                * lam * -np.expm1(-t / lam) * 1.0e9)
    assert matched == pytest.approx(expected, rel=1e-9)
    assert film_field_factor(ai, af, film=film, thickness_m=t) == pytest.approx(expected, rel=1e-9)


def test_o7_closed_form_matches_quadrature_with_a_mismatched_absorbing_substrate():
    from xrd_tools.corrections.grazing import film_field_factor

    film = _constants(*CXRO_HFO2)
    substrate = _constants(*CXRO_SI)
    t = 20e-9
    for ai_deg, af_deg in ((0.12, 0.2), (0.25, 0.6), (0.33, 0.33), (0.5, 3.0), (0.2, 15.0)):
        ai, af = np.radians(ai_deg), np.radians(af_deg)
        closed = film_field_factor(ai, af, film=film, thickness_m=t, substrate=substrate)
        assert closed == pytest.approx(_quadrature_factor(ai, af, film, t, substrate), rel=1e-6), (ai_deg, af_deg)


def test_o7_thin_thick_and_lossless_limits():
    from xrd_tools.corrections.grazing import film_field_factor, fresnel_transmission, scattering_depth

    film = _constants(*CXRO_HFO2)
    substrate = _constants(*CXRO_SI)
    ai, af = np.radians(0.25), np.radians(0.6)
    # thin film: G/t -> the bare substrate's surface field |1 + R_sub|^2 on both legs
    t_thin = 0.001e-9

    def surface(alpha):
        s = np.sin(alpha)
        from xrd_tools.corrections.grazing import passive_q
        q2 = passive_q(alpha, substrate.delta, substrate.beta)
        return abs(1.0 + (s - q2) / (s + q2)) ** 2

    thin = film_field_factor(ai, af, film=film, thickness_m=t_thin, substrate=substrate)
    assert thin / (t_thin * 1.0e9) == pytest.approx(surface(ai) * surface(af), rel=1e-3)
    # thick lossy film: t = 100 x max(depths) -> the semi-infinite single interface
    from xrd_tools.corrections.grazing import penetration_depth_1e
    t_thick = 100.0 * max(penetration_depth_1e(ai, film), penetration_depth_1e(af, film))
    thick = film_field_factor(ai, af, film=film, thickness_m=t_thick, substrate=substrate)
    semi = film_field_factor(ai, af, film=film, thickness_m=None)
    assert thick == pytest.approx(semi, rel=1e-6)
    expected = (abs(fresnel_transmission(ai, film)) ** 2 * abs(fresnel_transmission(af, film)) ** 2
                * scattering_depth(ai, af, film) * 1.0e9)
    assert semi == pytest.approx(expected, rel=1e-12)
    # finite lossless film, index-matched: G = |T|^2 |T|^2 t exactly
    lossless = _constants(CXRO_HFO2[0], 0.0)
    ai_p, af_p = np.radians(0.5), np.radians(2.0)
    t = 20e-9
    finite = film_field_factor(ai_p, af_p, film=lossless, thickness_m=t)
    assert finite == pytest.approx(abs(fresnel_transmission(ai_p, lossless)) ** 2
                                   * abs(fresnel_transmission(af_p, lossless)) ** 2 * t * 1.0e9, rel=1e-12)


def test_o7_lossless_flux_conservation_and_divergent_refusal():
    from xrd_tools.corrections.grazing import film_field, film_field_factor, film_reflectivity, passive_q
    from xrd_tools.corrections.optics import OpticalInputError

    film = _constants(CXRO_HFO2[0], 0.0)
    substrate = _constants(CXRO_SI[0], 0.0)
    t = 20e-9
    for angle_deg in (0.36, 0.5, 1.0, 3.0):
        alpha = np.radians(angle_deg)
        s = np.sin(alpha)
        q1 = passive_q(alpha, film.delta, film.beta)
        q2 = passive_q(alpha, substrate.delta, substrate.beta)
        # the downward wave transmitted into the substrate at z = t, from the field and its derivative there
        e_t = film_field(np.array([t]), alpha, film, t, substrate)[0]
        flux = film_reflectivity(alpha, film, t, substrate) + np.real(q2) / s * abs(e_t) ** 2
        assert np.real(q1) > 0
        assert flux == pytest.approx(1.0, abs=1e-12), angle_deg
    with pytest.raises(OpticalInputError, match="diverge"):
        film_field_factor(np.radians(0.5), np.radians(2.0), film=film, thickness_m=None)


def test_o7_lossless_critical_legs_are_continuous():
    from xrd_tools.corrections.grazing import film_field, film_field_factor

    film = _constants(CXRO_HFO2[0], 0.0)
    substrate = _constants(CXRO_SI[0], CXRO_SI[1])
    matched_substrate = _constants(CXRO_HFO2[0], 0.0)
    t = 20e-9
    critical = float(np.arcsin(np.sqrt(2.0 * film.delta)))
    other = np.radians(1.0)
    k0 = film.k0_per_m
    from xrd_tools.corrections.grazing import passive_q
    q0 = np.sin(critical)
    q2 = passive_q(critical, substrate.delta, substrate.beta)
    z = np.linspace(0.0, t, 2001)
    limit = 2.0 * q0 * (1.0 - 1j * k0 * q2 * (t - z)) / (q0 + q2 - 1j * k0 * q0 * q2 * t)
    assert np.allclose(film_field(z, critical, film, t, substrate), limit, rtol=1e-9, atol=1e-12)
    # arcsin(sqrt(2 delta)) leaves |q1| ~ 3e-11 in floating point, so the matched field is 2 q0/(q0 + q1)
    # exp(i k0 q1 z), within ~1e-7 of the exact critical limit 2
    assert np.allclose(film_field(z, critical, film, t, matched_substrate), 2.0, rtol=1e-6, atol=1e-6)
    for ai, af in ((critical, other), (critical, critical), (other, critical)):
        at = film_field_factor(ai, af, film=film, thickness_m=t, substrate=substrate)
        assert at == pytest.approx(_quadrature_factor(ai, af, film, t, substrate), rel=1e-6)
    for eps in (1e-7, 1e-9):
        below = film_field_factor(critical * (1 - eps), other, film=film, thickness_m=t, substrate=substrate)
        above = film_field_factor(critical * (1 + eps), other, film=film, thickness_m=t, substrate=substrate)
        at = film_field_factor(critical, other, film=film, thickness_m=t, substrate=substrate)
        assert below == pytest.approx(at, rel=1e-5) and above == pytest.approx(at, rel=1e-5)


def test_o7_fresnel_only_is_dimensionless_and_absorption_only_is_the_depth():
    from xrd_tools.corrections.grazing import film_field_factor, fresnel_transmission, scattering_depth

    film = _constants(*CXRO_SI)
    ai, af = np.radians(0.2), np.radians(0.9)
    fresnel = film_field_factor(ai, af, film=film, fresnel=True, absorption=False)
    assert fresnel == pytest.approx(abs(fresnel_transmission(ai, film)) ** 2 * abs(fresnel_transmission(af, film)) ** 2,
                                    rel=1e-15)
    depth_only = film_field_factor(ai, af, film=film, fresnel=False, absorption=True)
    assert depth_only == pytest.approx(scattering_depth(ai, af, film) * 1.0e9, rel=1e-15)


# ---------------------------------------------------------------------------- O8: reflectivity

def test_o8_two_interface_reflectivity_matches_cxro():
    from xrd_tools.corrections.grazing import film_reflectivity

    film = _constants(*CXRO_HFO2)
    substrate = _constants(*CXRO_SI)
    for angle_deg, reflectivity in CXRO_HFO2_20NM_ON_SI_R:
        assert film_reflectivity(np.radians(angle_deg), film, 20e-9, substrate) == pytest.approx(
            reflectivity, rel=0.04), angle_deg


# ---------------------------------------------------------------------------- O9: near-edge flag

def test_o9_near_absorption_edge_flag():
    pytest.importorskip("xrayutilities")
    from xrd_tools.corrections.optics import OpticalMaterial, near_absorption_edge

    assert near_absorption_edge(OpticalMaterial(formula="HfO2", density_g_cm3=9.68), 11270.0) is True
    assert near_absorption_edge(OpticalMaterial(formula="Hf0.5Zr0.5O2", density_g_cm3=8.0), 11270.0) is True
    assert near_absorption_edge(OpticalMaterial(formula="Si", density_g_cm3=2.33), 10000.0) is False
    assert near_absorption_edge(_typed(*CXRO_SI), 10000.0) is None


# ---------------------------------------------------------------------------- O10: the tilted pose

_ORIENTATION_MAP = {  # pyFAI MAPS_SAMPLE_ORIENTATION, written out (detector x, y) -> oriented (x, y)
    1: lambda x, y: (x, y), 2: lambda x, y: (-x, y), 3: lambda x, y: (-x, -y), 4: lambda x, y: (x, -y),
    5: lambda x, y: (-y, -x), 6: lambda x, y: (-y, x), 7: lambda x, y: (y, x), 8: lambda x, y: (y, -x),
}


@pytest.mark.parametrize("orientation", [1, 6])
@pytest.mark.parametrize("tilt_deg", [0.0, 7.0, 20.0])
def test_o10_physical_angles_equal_independent_vector_projections(orientation, tilt_deg):
    import pyFAI.units as U
    from xrd_tools.corrections.grazing import physical_exit_from_qoop, physical_incidence

    rng = np.random.default_rng(orientation * 100 + int(tilt_deg))
    x = rng.uniform(-0.08, 0.08, 400)
    y = rng.uniform(-0.03, 0.12, 400)
    z = np.full(400, 0.2)
    wavelength = 1.0e-10
    theta, tilt = np.radians(0.8), np.radians(tilt_deg)
    q_oop_per_A = 0.1 * U.eq_qoop(x, y, z, wavelength=wavelength, incident_angle=theta, tilt_angle=tilt,
                                  sample_orientation=orientation)
    xo, yo = _ORIENTATION_MAP[orientation](x, y)
    r = np.sqrt(xo * xo + yo * yo + z * z)
    normal = (-np.sin(theta) * np.cos(tilt), -np.sin(tilt), np.cos(theta) * np.cos(tilt))  # (beam, x, y)
    expected_exit = np.arcsin((z * normal[0] + xo * normal[1] + yo * normal[2]) / r)
    assert physical_incidence(theta, tilt) == pytest.approx(np.arcsin(-normal[0]), abs=1e-15)
    exit_angle = physical_exit_from_qoop(q_oop_per_A, theta_rad=theta, tilt_rad=tilt, wavelength_m=wavelength)
    np.testing.assert_allclose(exit_angle, expected_exit, rtol=0, atol=1e-12)


def test_o10_horizon_uses_the_physical_projection():
    import pyFAI.units as U
    from xrd_tools.corrections.grazing import physical_exit_angle_from_qoop, physical_exit_from_qoop

    theta, tilt, wavelength = np.radians(1.0), np.radians(7.0), 1.0e-10
    # a ray whose old (sin theta) exit is below zero while its physical exit is above zero
    x, z = np.array([0.0]), np.array([0.2])
    k0 = 2 * np.pi / (wavelength * 1e10)
    for y_value in np.linspace(0.0, 0.01, 20001):
        y = np.array([y_value])
        q = 0.1 * U.eq_qoop(x, y, z, wavelength=wavelength, incident_angle=theta, tilt_angle=tilt, sample_orientation=1)
        old = q / k0 - np.sin(theta)
        new = q / k0 - np.sin(theta) * np.cos(tilt)
        if old[0] < 0.0 < new[0]:
            break
    else:
        pytest.fail("no ray found between the two horizon definitions")
    assert physical_exit_from_qoop(q, theta_rad=theta, tilt_rad=tilt, wavelength_m=wavelength)[0] > 0.0
    assert physical_exit_angle_from_qoop(q, incident_angle_rad=theta, wavelength_m=wavelength)[0] < 0.0
