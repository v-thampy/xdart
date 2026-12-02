"""GI-CORRECTIONS-1222 2c (I13, Int's half): the grazing-incidence corrections group of Int's Advanced editor.

Round trips first (the advisor's order): a fresh intent and an authored spec come back from an unedited OK unchanged,
to the float (a 20 nm film's metres included, or an Append would refuse), and spec fields without a row survive.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest

from xrd_tools.session.intent_store import RunIntentStore
from xrd_tools.session.run_configuration import GIIntent, RunIntent

CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)


def _intent(spec=None, *, grazing=True) -> RunIntent:
    values = dict(processing_mode="Int 1D", bai_1d_args={"npt": 40, "unit": "q_A^-1"},
                  bai_2d_args={"npt_rad": 30, "npt_azim": 24},
                  gi=GIIntent(enabled=grazing, incidence_motor="Manual", th_val=0.2, mode_1d="q_oop",
                              mode_2d="qip_qoop"))
    if spec is not None:
        values["gi_corrections"] = spec
    return RunIntent(**values)


def _typed(delta, beta, *, energy=None):
    from xrd_tools.corrections.optics import OpticalMaterial
    if energy is None:
        return OpticalMaterial(delta=delta, beta=beta, energy_policy="acquisition")
    return OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=energy, energy_policy="literal")


#: The specs the round trips use, by name (resolved inside each row, so this file collects on the parent too)
SPEC_NAMES = ("typed film on substrate", "literal typed, thick", "formula, finite", "footprint only", "inactive optics",
              "refraction on", "saved crystal", "finite Gaussian", "finite top-hat optics", "inactive finite values",
              "inactive values only", "mixed energy policies")


class _Specs(Mapping):
    """The specs by name, each built when asked for: a parent that lacks a model still builds the others."""

    def __init__(self, builders):
        self._builders = builders

    def __getitem__(self, name):
        return self._builders[name]()

    def __iter__(self):
        return iter(self._builders)

    def __len__(self):
        return len(self._builders)


def _specs():
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    return _Specs({
        "typed film on substrate": lambda: GICorrections(film=_typed(*CXRO_HFO2), film_thickness_m=20e-9,
                                                 substrate=_typed(*CXRO_SI), footprint=Footprint("unbounded"),
                                                 fresnel=True, absorption=True),
        "literal typed, thick": lambda: GICorrections(film=_typed(*CXRO_HFO2, energy=12700.0), fresnel=True),
        "formula, finite": lambda: GICorrections(film=OpticalMaterial(formula="HfO2", density_g_cm3=9.68),
                                         film_thickness_m=17.3e-9, absorption=True),
        "footprint only": lambda: GICorrections(footprint=Footprint("unbounded")),
        "inactive optics": lambda: GICorrections(film=_typed(*CXRO_HFO2), film_thickness_m=1.234567e-8),
        "refraction on": lambda: GICorrections(film=_typed(*CXRO_HFO2), refraction=True),
        "saved crystal": lambda: GICorrections(film=OpticalMaterial(crystal="Si"), fresnel=True),
        "finite Gaussian": lambda: GICorrections(footprint=Footprint("finite", beam_height_m=100e-6, sample_length_m=10e-3,
                                                             profile="gaussian")),
        "finite top-hat optics": lambda: GICorrections(film=_typed(*CXRO_HFO2), film_thickness_m=20e-9,
                                               footprint=Footprint("finite", beam_height_m=1.234e-5,
                                                                   sample_length_m=0.0125), fresnel=True),
        "inactive finite values": lambda: GICorrections(footprint=Footprint("unbounded", beam_height_m=5e-5,
                                                                    sample_length_m=0.02, profile="gaussian")),
        "inactive values only": lambda: GICorrections(footprint=Footprint("off", beam_height_m=5e-5,
                                                                          sample_length_m=0.02)),
        # one typed-energy row cannot show a film on the acquisition default over a substrate at a literal energy
        "mixed energy policies": lambda: GICorrections(film=_typed(*CXRO_HFO2), film_thickness_m=20e-9,
                                               substrate=_typed(*CXRO_SI, energy=10000.0), fresnel=True,
                                               absorption=True),
    })


@pytest.mark.parametrize("name", SPEC_NAMES)
def test_2c_a_spec_survives_its_rows_exactly(name):
    """F: every spec, shown in the rows and parsed back unedited, is the same spec, float for float."""
    from xdart.gui.tools.gi_correction_values import gi_spec_from_values, gi_values_from_spec
    spec = _specs()[name]
    assert gi_spec_from_values(gi_values_from_spec(spec)) == spec


def test_2c_a_fresh_intent_is_unchanged_by_an_unedited_ok():
    """P: Advanced opened and accepted on a fresh intent changes nothing (no spec, the same profile)."""
    from xdart.gui.tabs.scattering.controls_editing import (
        EditNoChange, advanced_settings_values, reduce_advanced_settings)
    from xrd_tools.session.run_intent_profile import dump_run_intent_profile
    intent = _intent()
    store = RunIntentStore(intent)
    snapshot = store.snapshot()
    before = dump_run_intent_profile(snapshot.thaw())
    assert type(reduce_advanced_settings(snapshot, advanced_settings_values(snapshot))) is EditNoChange
    assert dump_run_intent_profile(store.snapshot().thaw()) == before


@pytest.mark.parametrize("name", SPEC_NAMES)
def test_2c_an_authored_spec_is_unchanged_by_an_unedited_ok(name):
    """F: an authored spec (20 nm and CXRO's δ among them) survives an unedited OK: no change, the same
    fingerprint."""
    from xdart.gui.tabs.scattering.controls_editing import (
        EditNoChange, advanced_settings_values, reduce_advanced_settings)
    spec = _specs()[name]
    store = RunIntentStore(_intent(spec))
    snapshot = store.snapshot()
    values = advanced_settings_values(snapshot)
    assert values.gi_corrections is not None
    assert type(reduce_advanced_settings(snapshot, values)) is EditNoChange
    assert snapshot.thaw().gi_corrections == spec


def test_2c_an_edit_reaches_the_intent_and_its_identity():
    """F: turning Fresnel on in the rows installs the spec the rows describe; the frozen fingerprint moves."""
    from xdart.gui.tabs.scattering.controls_editing import advanced_settings_values, reduce_advanced_settings
    from xrd_tools.corrections.grazing import GICorrections
    spec = _specs()["inactive optics"]
    store = RunIntentStore(_intent(spec))
    snapshot = store.snapshot()
    values = advanced_settings_values(snapshot)
    edited = replace(values, gi_corrections=values.gi_corrections.with_value("fresnel", True))
    candidate = reduce_advanced_settings(snapshot, edited)
    assert type(candidate) is RunIntent
    assert candidate.gi_corrections == GICorrections(film=spec.film, film_thickness_m=spec.film_thickness_m,
                                                     fresnel=True)
    before = snapshot.thaw().clone_candidate().freeze(generation=1).fingerprint
    after = candidate.clone_candidate().freeze(generation=1).fingerprint
    assert before != after


def test_2c_the_editor_accepts_zero_typed_delta_and_beta():
    from xdart.gui.tabs.scattering.controls_editing import advanced_settings_values, reduce_advanced_settings
    from xdart.gui.tools.gi_correction_values import TYPED

    snapshot = RunIntentStore(_intent()).snapshot()
    values = advanced_settings_values(snapshot)
    rows = (values.gi_corrections.with_value("film_kind", TYPED).with_value("film_delta", "0")
            .with_value("film_beta", "0").with_value("refraction", True))
    result = reduce_advanced_settings(snapshot, replace(values, gi_corrections=rows))
    assert type(result) is RunIntent
    assert result.gi_corrections.refraction
    assert result.gi_corrections.film.delta == result.gi_corrections.film.beta == 0


@pytest.mark.parametrize(("row", "value", "message"), [
    ("film_density", "", "Give the film's density in g/cm³."),
    ("film_formula", " ", "Give the film's chemical formula."),
    ("film_thickness", "-3", "The film thickness must be a positive number of nm."),
])
def test_2c_half_filled_optics_refuse_naming_the_row(row, value, message):
    """F: a formula without a density (which the spec cannot hold) and other half-filled inputs refuse, naming
    what is missing, instead of being dropped."""
    from xdart.gui.tabs.scattering.controls_editing import (
        EditRefusal, advanced_settings_values, reduce_advanced_settings)
    from xdart.gui.tools.gi_correction_values import FORMULA
    store = RunIntentStore(_intent(_specs()["formula, finite"]))
    snapshot = store.snapshot()
    values = advanced_settings_values(snapshot)
    rows = values.gi_corrections.with_value("film_kind", FORMULA).with_value(row, value)
    result = reduce_advanced_settings(snapshot, replace(values, gi_corrections=rows))
    assert type(result) is EditRefusal and result.reason == f"GI corrections: {message}"


# ---- the dialog: Int's modal Advanced editor with the group, shared rows from the one declaration --------------------

def _app():
    from pyqtgraph.Qt import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dialog(spec=None, *, grazing=True, incidence=0.2, tilt=0.0, energy=10000.0):
    from xdart.gui.tabs.scattering.advanced_editor import AdvancedSettingsDialog
    from xdart.gui.tabs.scattering.controls_editing import advanced_settings_values
    _app()
    store = RunIntentStore(_intent(spec, grazing=grazing))
    dialog = AdvancedSettingsDialog(gi_energy=lambda _snapshot: (energy, "the PONI"))
    dialog._gi_context = (energy, "the PONI", incidence, tilt)
    dialog.load_values(advanced_settings_values(store.snapshot()))
    return dialog, store


def _set(dialog, key, value):
    """Edit one row as a user does (the editor's own signal, so the row commits through its normal path)."""
    from pyqtgraph.Qt import QtTest
    row = dialog._gi_rows[key]
    if isinstance(value, bool):
        if row.editor.isChecked() != value:
            row.editor.click()
    elif row.editor.metaObject().className().endswith("ComboBox"):
        index = row.editor.findData(value) if row._choice_labels else row.editor.findText(value)
        assert index >= 0, (key, value)
        row.editor.setCurrentIndex(index)
        row.editor.textActivated.emit(row.editor.itemText(index))  # a user's choice: committed on the next turn
        _app().processEvents()
    else:
        row.editor.setFocus()
        row.editor.selectAll()
        QtTest.QTest.keyClicks(row.editor, value)
        row.editor.editingFinished.emit()


def test_2c_the_group_is_the_declaration_s_shared_rows_each_with_its_tooltip():
    """F: one card of shared FormRows, in the declaration's order, labels and tips; the readouts too; the card names
    its help topic."""
    from xdart.gui.tools import gi_correction_values as gv
    from xdart.gui.widgets.controls_panel import FormRow
    dialog, _store = _dialog(_specs()["typed film on substrate"])
    try:
        assert tuple(dialog._gi_rows) == gv.GI_KEYS
        for key, row in dialog._gi_rows.items():
            assert type(row) is FormRow and row.label.text() == gv.LABELS[key]
            assert row._purpose_tooltip == gv.TIPS[key], key
        for key, row in dialog._gi_readouts.items():
            assert type(row) is FormRow and row._purpose_tooltip == gv.READOUT_TIPS[key], key
        card = dialog.gi_corrections_card
        assert card.toolTip() and card.help_button.isEnabled()
    finally:
        dialog.close()


def test_2c_the_group_shows_only_in_grazing():
    """F: Grazing-gated (Standard hides the group; its saved values stay as they were)."""
    shown, _store = _dialog(_specs()["typed film on substrate"])
    hidden, store = _dialog(_specs()["typed film on substrate"], grazing=False)
    try:
        assert not shown.gi_corrections_card.isHidden() and hidden.gi_corrections_card.isHidden()
        from xdart.gui.tabs.scattering.controls_editing import EditNoChange, reduce_advanced_settings
        assert type(reduce_advanced_settings(store.snapshot(), hidden.values())) is EditNoChange
    finally:
        shown.close()
        hidden.close()


def test_2c_factors_name_the_missing_optics_and_absorption_follows_fresnel():
    """F: without the film's optics the factor toggles are disabled with the missing input named; with a substrate
    Absorption follows Fresnel (one linked calculation)."""
    from xdart.gui.tools import gi_correction_values as gv
    dialog, _store = _dialog(None)
    try:
        for key in ("fresnel", "absorption"):
            row = dialog._gi_rows[key]
            assert not row.editor.isEnabled() and "film's optics" in row.toolTip(), key
        _set(dialog, "film_kind", gv.TYPED)
        _set(dialog, "film_delta", "1.5e-05")
        _set(dialog, "film_beta", "1.9e-06")
        assert dialog._gi_rows["fresnel"].editor.isEnabled() and dialog._gi_rows["absorption"].editor.isEnabled()
        _set(dialog, "film_thickness", "20")
        _set(dialog, "substrate_kind", gv.TYPED)
        absorption = dialog._gi_rows["absorption"]
        assert not absorption.editor.isEnabled() and "follows Fresnel" in absorption.toolTip()
        _set(dialog, "fresnel", True)
        assert absorption.current_value() is True
        _set(dialog, "fresnel", False)
        assert absorption.current_value() is False
    finally:
        dialog.close()


def test_2c_ok_takes_an_uncommitted_draft_and_cancel_drops_it():
    """F: a thickness still being typed when OK is pressed is the value accepted; Cancel drops it, and the group
    re-opens on the saved values."""
    from pyqtgraph.Qt import QtTest
    from xdart.gui.tabs.scattering.controls_editing import advanced_settings_values, reduce_advanced_settings
    spec = _specs()["typed film on substrate"]
    dialog, store = _dialog(spec)
    try:
        row = dialog._gi_rows["film_thickness"]
        row.editor.setFocus()
        row.editor.selectAll()
        QtTest.QTest.keyClicks(row.editor, "25")  # typed, never committed
        candidate = reduce_advanced_settings(store.snapshot(), dialog.values())
        assert candidate.gi_corrections.film_thickness_m == 25e-9
        dialog.reject()
        dialog.load_values(advanced_settings_values(store.snapshot()))
        assert dialog._gi_rows["film_thickness"].current_value() == "20"
    finally:
        dialog.close()


def test_2c_ok_with_half_filled_optics_stays_open_and_keeps_what_was_typed():
    """F: a formula without its density cannot be a spec: OK keeps the dialog open with the reason in the group's
    status, and the formula typed stays."""
    from xdart.gui.tools import gi_correction_values as gv
    dialog, _store = _dialog(None)
    try:
        dialog.show()
        _set(dialog, "film_kind", gv.FORMULA)
        _set(dialog, "film_formula", "HfO2")
        dialog.accept()
        assert dialog.isVisible() and dialog.result() != dialog.DialogCode.Accepted
        assert dialog.gi_corrections_card.status.text() == "Give the film's density in g/cm³."
        assert dialog._gi_rows["film_formula"].current_value() == "HfO2"
    finally:
        dialog.close()


def test_int_advanced_ok_applies_turning_off_its_last_gi_correction():
    from xdart.gui.tabs.scattering.controls_editing import reduce_advanced_settings

    dialog, store = _dialog(_specs()["footprint only"])
    try:
        dialog.show()
        _set(dialog, "footprint", "Off")
        dialog.buttons.button(dialog.buttons.StandardButton.Ok).click()
        assert dialog.result() == dialog.DialogCode.Accepted
        assert not dialog.isVisible()
        candidate = reduce_advanced_settings(store.snapshot(), dialog.values())
        assert candidate.gi_corrections is None
    finally:
        dialog.close()


def test_2c_the_group_s_help_opens_with_the_modal_up():
    """F: the card's ? opens the offline help on the group's topic, by a real click, with the dialog shown."""
    from pyqtgraph.Qt import QtCore, QtTest
    from xdart.gui.widgets.context_help import owner_for
    dialog, _store = _dialog(_specs()["typed film on substrate"])
    try:
        dialog.show()
        button = dialog.gi_corrections_card.help_button
        QtTest.QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
        assert owner_for(dialog).window.topic_id == "gi_corrections.factors"
    finally:
        window = getattr(owner_for(dialog), "window", None)
        if window is not None:
            window.close()
        dialog.close()


# ---- the summary line: projected from the intent snapshot, rendered by the shared Controls panel ----------------------

def _projection(intent):
    from xdart.gui.tabs.scattering.controls_projection import project_controls
    from xdart.gui.tabs.scattering.state_machine import RunPhase
    return project_controls(RunIntentStore(intent).snapshot(), None, RunPhase.IDLE)


def _summary_field(projection):
    from xdart.gui.tabs.scattering.controls_inventory import GI_CORRECTIONS_SUMMARY
    matches = [field for field in projection.fields if field.path == GI_CORRECTIONS_SUMMARY]
    return matches[0] if matches else None


def test_2c_the_summary_line_follows_the_intent():
    """F: Grazing shows one read-only line saying what the corrections do (its tooltip says where to change them);
    Standard shows none; an edit through Advanced changes it on the next projection."""
    from xdart.gui.tabs.scattering.controls_editing import advanced_settings_values, reduce_advanced_settings
    from xdart.gui.tools.gi_correction_values import gi_summary
    spec = _specs()["typed film on substrate"]
    line = _summary_field(_projection(_intent(spec)))
    assert line is not None and not line.enabled
    assert (line.value, line.reason) == gi_summary(spec)
    assert line.value == ("GI corrections: unbounded-sample footprint, Fresnel, absorption (typed film 20 nm on "
                          "typed substrate)")
    assert _summary_field(_projection(_intent(spec, grazing=False))) is None
    assert _summary_field(_projection(_intent())).value == "GI corrections: off"
    store = RunIntentStore(_intent(spec))
    values = advanced_settings_values(store.snapshot())
    rows = values.gi_corrections.with_value("fresnel", False).with_value("absorption", False)
    candidate = reduce_advanced_settings(store.snapshot(), replace(values, gi_corrections=rows))
    assert _summary_field(_projection(candidate)).value == ("GI corrections: unbounded-sample footprint (typed film 20 nm "
                                                            "on typed substrate)")


def test_2c_the_controls_panel_shows_the_summary_as_its_own_row():
    """F: the shared panel renders the line as a full-width read-only row under the θ controls, with its tooltip."""
    from pyqtgraph.Qt import QtWidgets
    from xdart.gui.tabs.scattering.controls_inventory import GI_CORRECTIONS_SUMMARY
    from xdart.gui.widgets.controls_panel import ControlsPanel, FormRow
    _app()
    panel = ControlsPanel()
    try:
        panel.reconcile(_projection(_intent(_specs()["typed film on substrate"])))
        rows = [row for row in panel.findChildren(FormRow) if row.path == GI_CORRECTIONS_SUMMARY]
        assert len(rows) == 1
        row = rows[0]
        assert not row.editor.isEnabled() and row.current_value().startswith("GI corrections: unbounded-sample footprint")
        assert "Advanced" in row.editor.toolTip()
        panel.reconcile(_projection(_intent(_specs()["typed film on substrate"], grazing=False)))
        assert not [row for row in panel.findChildren(FormRow) if row.path == GI_CORRECTIONS_SUMMARY
                    and not row.isHidden() and row.window() is panel.window()]
    finally:
        panel.close()
        panel.deleteLater()
        QtWidgets.QApplication.instance().processEvents()


def test_2c_a_formula_near_an_absorption_edge_says_so():
    """F: the near-edge notice: HfO2 at 11.27 keV sits on hafnium's L1 edge; at 10 keV it does not."""
    pytest.importorskip("xrayutilities")
    from xdart.gui.tools.gi_correction_values import gi_readouts, gi_values_from_spec
    from xrd_tools.corrections.grazing import GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    values = gi_values_from_spec(GICorrections(film=OpticalMaterial(formula="HfO2", density_g_cm3=9.68),
                                               fresnel=True))
    on_edge = gi_readouts(values, energy_eV=11270.0, incidence_deg=0.2)
    off_edge = gi_readouts(values, energy_eV=10000.0, incidence_deg=0.2)
    assert on_edge["near_edge"] == ("the film's tabulated δ and β are estimates here", True)
    assert off_edge["near_edge"] == ("", False)
    assert on_edge["critical_angle"][0].endswith("at 11.270 keV (the PONI)")


def test_2c_the_spec_names_are_the_specs():
    """The parametrized names cover every spec the rows build."""
    assert tuple(_specs()) == SPEC_NAMES



def test_2c_readouts_name_each_layers_own_optical_energy():
    from xdart.gui.tools.gi_correction_values import gi_readouts, gi_values_from_spec

    mixed = _specs()["mixed energy policies"]
    readouts = gi_readouts(gi_values_from_spec(mixed), energy_eV=11000.0, incidence_deg=0.2)
    film, substrate = readouts["critical_angle"][0].split(", ")
    assert film.startswith("film ") and film.endswith("at 11.000 keV (the PONI)")
    assert substrate.startswith("substrate ") and substrate.endswith("at 10.000 keV (typed reference)")

    literal = _specs()["literal typed, thick"]
    readouts = gi_readouts(gi_values_from_spec(literal), energy_eV=11000.0, incidence_deg=0.2)
    assert readouts["critical_angle"][0].endswith("at 12.700 keV (typed reference)")
    assert readouts["depth"][0].endswith("and 12.700 keV (typed reference)")


def test_2c_an_unrelated_edit_keeps_what_the_rows_cannot_show():
    """F: turning the footprint on keeps a substrate at its literal energy beside a film on the acquisition default,
    though one typed-energy row cannot show both."""
    from xdart.gui.tools.gi_correction_values import gi_spec_from_values, gi_values_from_spec
    spec = _specs()["mixed energy policies"]
    edited = gi_spec_from_values(gi_values_from_spec(spec).with_value("footprint", "Unbounded"))
    assert edited.substrate == spec.substrate and edited.film == spec.film
    assert edited.footprint.model == "unbounded"


def test_2c_editing_typed_constants_preserves_an_unchanged_layer_energy_policy():
    from dataclasses import replace

    from xdart.gui.tools.gi_correction_values import gi_spec_from_values, gi_values_from_spec

    spec = _specs()["mixed energy policies"]
    for layers in (spec, replace(spec, film=spec.substrate, substrate=spec.film)):
        values = gi_values_from_spec(layers).with_value("substrate_beta", "2e-6")
        edited = gi_spec_from_values(values)
        assert edited.film == layers.film
        assert edited.substrate == replace(layers.substrate, beta=2e-6)

    values = gi_values_from_spec(spec).with_value("typed_energy", "12000")
    edited = gi_spec_from_values(values)
    assert edited.film.reference_energy_eV == edited.substrate.reference_energy_eV == 12000
    assert edited.film.energy_policy == edited.substrate.energy_policy == "literal"


def test_2c_the_summary_row_follows_a_new_spec_and_keeps_its_tooltip_during_a_run():
    """F: reconciling the panel with another spec changes the summary row's text in place; while a Run locks the
    controls the read-only summary keeps its own tooltip."""
    from pyqtgraph.Qt import QtWidgets
    from xdart.gui.tabs.scattering.controls_inventory import GI_CORRECTIONS_SUMMARY
    from xdart.gui.tabs.scattering.controls_projection import project_controls
    from xdart.gui.tabs.scattering.state_machine import RunPhase
    from xdart.gui.widgets.controls_panel import ControlsPanel, FormRow
    from xdart.gui.tools.gi_correction_values import gi_summary
    _app()
    panel = ControlsPanel()
    try:
        def summary_row():
            rows = [row for row in panel.findChildren(FormRow) if row.path == GI_CORRECTIONS_SUMMARY]
            return rows[-1]
        panel.reconcile(_projection(_intent(_specs()["typed film on substrate"])))
        first = summary_row().current_value()
        panel.reconcile(_projection(_intent(_specs()["footprint only"])))
        assert summary_row().current_value() != first
        assert summary_row().current_value() == gi_summary(_specs()["footprint only"])[0]
        running = project_controls(RunIntentStore(_intent(_specs()["footprint only"])).snapshot(), None,
                                   RunPhase.RUNNING)
        (line,) = [field for field in running.fields if field.path == GI_CORRECTIONS_SUMMARY]
        assert line.reason == gi_summary(_specs()["footprint only"])[1]
    finally:
        panel.close()
        panel.deleteLater()
        QtWidgets.QApplication.instance().processEvents()


# ---- stage 3 (C2b): the finite footprint's rows ----------------------------------------------------------------------

FINITE_ROWS = ("beam_height", "sample_length", "beam_profile")


def test_3_the_finite_rows_show_only_for_the_finite_model():
    """F: beam height, sample length and profile show only while Footprint is Finite; the footprint's choices say what
    the unbounded model ignores, each committing its stored choice."""
    dialog, _store = _dialog(_specs()["footprint only"])
    try:
        dialog.show()
        assert not any(dialog._gi_rows[key].isVisible() for key in FINITE_ROWS)
        combo = dialog._gi_rows["footprint"].editor
        assert [combo.itemText(index) for index in range(combo.count())] == [
            "Off", "Unbounded sample: spillover ignored", "Finite sample"]
        assert dialog._gi_rows["footprint"].current_value() == "Unbounded"
        _set(dialog, "footprint", "Finite")
        assert all(dialog._gi_rows[key].isVisible() for key in FINITE_ROWS)
        assert dialog._gi_rows["footprint"].current_value() == "Finite"
        _set(dialog, "footprint", "Off")
        assert not any(dialog._gi_rows[key].isVisible() for key in FINITE_ROWS)
    finally:
        dialog.close()


def test_3_typed_finite_values_reach_the_intent_exactly():
    """F: 100 µm, 10 mm and Gaussian typed in the rows become exactly 1e-4 m and 1e-2 m (decimal shifts) with the
    Gaussian profile, and the frozen fingerprint moves from the unbounded spec's."""
    from xdart.gui.tabs.scattering.controls_editing import reduce_advanced_settings
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    dialog, store = _dialog(_specs()["footprint only"])
    try:
        dialog.show()
        _set(dialog, "footprint", "Finite")
        _set(dialog, "beam_height", "100")
        _set(dialog, "sample_length", "10")
        _set(dialog, "beam_profile", "Gaussian")
        candidate = reduce_advanced_settings(store.snapshot(), dialog.values())
        assert candidate.gi_corrections == GICorrections(
            footprint=Footprint("finite", beam_height_m=1e-4, sample_length_m=1e-2, profile="gaussian"))
        before = store.snapshot().thaw().clone_candidate().freeze(generation=1).fingerprint
        assert candidate.clone_candidate().freeze(generation=1).fingerprint != before
    finally:
        dialog.close()


@pytest.mark.parametrize(("row", "value", "message"), [
    ("beam_height", "", "Give the beam height in µm."),
    ("sample_length", "0", "The sample length in mm must be a positive number."),
    ("beam_height", "wide", "The beam height in µm must be a number."),
])
def test_3_a_finite_footprint_without_its_lengths_refuses_naming_the_row(row, value, message):
    """F: the finite model is unavailable without a positive finite beam height and sample length (F2): OK keeps the
    dialog open naming the row, and what was typed stays."""
    dialog, _store = _dialog(_specs()["finite Gaussian"])
    try:
        dialog.show()
        _set(dialog, row, value) if value else dialog._gi_rows[row].editor.clear()
        dialog._gi_rows[row].editor.editingFinished.emit()
        dialog.accept()
        assert dialog.isVisible() and dialog.result() != dialog.DialogCode.Accepted
        assert dialog.gi_corrections_card.status.text() == message
    finally:
        dialog.close()


def test_3_leaving_finite_keeps_its_values_inactive_and_out_of_the_identity():
    """F (DESIGN §5): switching a finite footprint to Unbounded keeps the beam height, sample length and profile as
    inactive authored values (the rows show them again on Finite); the Run's fingerprint is the unbounded spec's."""
    from xdart.gui.tabs.scattering.controls_editing import advanced_settings_values, reduce_advanced_settings
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    store = RunIntentStore(_intent(_specs()["finite Gaussian"]))
    snapshot = store.snapshot()
    values = advanced_settings_values(snapshot)
    candidate = reduce_advanced_settings(snapshot, replace(
        values, gi_corrections=values.gi_corrections.with_value("footprint", "Unbounded")))
    assert candidate.gi_corrections == GICorrections(
        footprint=Footprint("unbounded", beam_height_m=1e-4, sample_length_m=1e-2, profile="gaussian"))
    plain = RunIntentStore(_intent(_specs()["footprint only"])).snapshot().thaw()
    assert (candidate.clone_candidate().freeze(generation=1).fingerprint
            == plain.clone_candidate().freeze(generation=1).fingerprint)
    back = advanced_settings_values(RunIntentStore(candidate).snapshot()).gi_corrections.as_dict()
    assert (back["beam_height"], back["sample_length"], back["beam_profile"]) == ("100", "10", "Gaussian")


def test_3_the_summary_names_the_finite_model_and_its_regime():
    """F: the summary line names the model and its numbers; its tooltip states the qualified regime, including that a
    slit gap is not the beam height."""
    from xdart.gui.tools.gi_correction_values import gi_summary
    text, tip = gi_summary(_specs()["finite Gaussian"])
    assert text == "GI corrections: finite footprint (100 µm Gaussian beam, 10 mm sample)"
    assert "centred on a flat sample" in tip and "slit gap such as v1gap is not the beam height" in tip
    assert gi_summary(_specs()["inactive finite values"])[0] == "GI corrections: unbounded-sample footprint"


# ---- stage 4 (C3): the Refraction row and the refracted total-q notice -----------------------------------------------

def test_4_refraction_is_a_factor_row_that_names_the_missing_optics():
    """F: Refraction shows beside Fresnel and Absorption, disabled without a film with the missing input named, enabled
    with one; turning it on reaches the intent (Int applies it since stage 4)."""
    from xdart.gui.tabs.scattering.controls_editing import reduce_advanced_settings
    dialog, _store = _dialog(_specs()["footprint only"])
    try:
        dialog.show()
        row = dialog._gi_rows["refraction"]
        assert row.isVisible() and not row.editor.isEnabled()
        assert "film's optics" in row.editor.toolTip() or "film's optics" in row.toolTip()
    finally:
        dialog.close()
    dialog, store = _dialog(_specs()["typed film on substrate"])
    try:
        dialog.show()
        row = dialog._gi_rows["refraction"]
        assert row.isVisible() and row.editor.isEnabled()
        _set(dialog, "refraction", True)
        candidate = reduce_advanced_settings(store.snapshot(), dialog.values())
        assert candidate.gi_corrections.refraction is True
    finally:
        dialog.close()


def test_4_the_uncertainty_notice_shows_for_a_refracted_total_q_only():
    """F: with refraction on, the uncertainty row says a refracted total-q profile has no uncertainty and no angular
    coverage when the Run's 1-D output is total q, and stays hidden for q_oop."""
    from xdart.gui.tools import gi_correction_values as gv
    spec = replace(_specs()["typed film on substrate"], refraction=True)
    values = gv.gi_values_from_spec(spec)
    shown = gv.gi_readouts(values, energy_eV=10000.0, incidence_deg=0.2, mode_1d="q_total")["uncertainty"]
    hidden = gv.gi_readouts(values, energy_eV=10000.0, incidence_deg=0.2, mode_1d="q_oop")["uncertainty"]
    off = gv.gi_readouts(gv.gi_values_from_spec(_specs()["typed film on substrate"]), energy_eV=10000.0,
                         incidence_deg=0.2, mode_1d="q_total")["uncertainty"]
    assert shown == (gv.REFRACTED_TOTAL_Q_NOTICE, True) and hidden[1] is False and off[1] is False
    dialog, _store = _dialog(spec)
    try:
        dialog.show()
        dialog._gi_mode_1d = "q_total"
        dialog._gi_refresh()
        assert dialog._gi_readouts["uncertainty"].isVisible()
        assert dialog._gi_readouts["uncertainty"].current_value() == gv.REFRACTED_TOTAL_Q_NOTICE
    finally:
        dialog.close()


# ---- stage 5 (C1a): the specular check's row ------------------------------------------------------------------------

def test_5_the_specular_check_is_a_row_with_the_design_s_option_text():
    """F: the specular check is a plain row (no longer shown only to be turned off), labelled as DESIGN §3.6 names
    Int's option, and turning it on reaches the intent."""
    from xdart.gui.tabs.scattering.controls_editing import reduce_advanced_settings
    from xdart.gui.tools import gi_correction_values as gv
    assert gv.LABELS["specular_check"] == "Check the incidence angle on the specular spot"
    dialog, store = _dialog(_specs()["footprint only"])
    try:
        dialog.show()
        row = dialog._gi_rows["specular_check"]
        assert row.isVisible() and row.editor.isEnabled()
        _set(dialog, "specular_check", True)
        candidate = reduce_advanced_settings(store.snapshot(), dialog.values())
        assert candidate.gi_corrections.specular_check is True
    finally:
        dialog.close()
