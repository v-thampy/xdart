"""GI-CORRECTIONS-1222 stage 7 (DESIGN v2.2 section 10, row M1, the GUI half): RSM's Advanced mounts Int's GI
corrections group (the shared owner, ``advanced_editor.GICorrectionsGroup``) with no Grazing toggle, since RSM has
none. Real edits commit as they are made, and the run's corrections carry the spec. An incomplete row, or refraction
(which would move q in 3-D), makes Run wait with its reason. Settings keep the spec in its own schema.
"""
from __future__ import annotations

import json

import pytest

from tests.xdart.pages.test_rsm_page import _Status, _close, _wait, qapp  # noqa: F401 (the fixture)


def _set_row(row, value):
    """Edit one shared row as a user does (the editor's own signal, as Stitch's T1 rows; kept here so the rows collect
    against the fail-before parent, which predates them)."""
    from pyqtgraph.Qt import QtTest, QtWidgets
    app = QtWidgets.QApplication.instance()
    if isinstance(value, bool):
        if row.editor.isChecked() != value:
            row.editor.click()
    elif row.editor.metaObject().className().endswith("ComboBox"):
        index = row.editor.findData(value) if row._choice_labels else row.editor.findText(value)
        assert index >= 0, value
        row.editor.setCurrentIndex(index)
        row.editor.textActivated.emit(row.editor.itemText(index))
        app.processEvents()
    else:
        row.editor.setFocus()
        row.editor.selectAll()
        QtTest.QTest.keyClicks(row.editor, value)
        row.editor.editingFinished.emit()
    app.processEvents()


def _page():
    from xdart.gui.pages.services import empty_host_services
    from xdart.gui.tabs.rsm.page import RSMPage
    return RSMPage(empty_host_services(_Status()))


def _typed_film(group):
    from xdart.gui.tools import gi_correction_values as gv
    for key, value in (("film_kind", gv.TYPED), ("film_delta", "15.1052745"), ("film_beta", "1.90960441"),
                       ("typed_energy", ""), ("footprint", "Unbounded"), ("fresnel", True)):
        _set_row(group.rows[key], value)


def test_m1_rsm_mounts_int_s_gi_corrections_group_without_a_grazing_toggle_and_its_spec_reaches_the_run(qapp,
                                                                                                      tmp_path):
    """F: RSM's Advanced mounts the shared group (its declaration's rows, each with its tooltip; Int's specular check
    is not offered), shown whatever the page's state, since RSM has no Grazing toggle. Real edits commit as they are
    made, and the run's corrections carry the spec. An incomplete row makes Run wait with its reason, never on a stale
    spec; refraction makes Run wait as well, naming why."""
    from xdart.gui.tabs.scattering.advanced_editor import GICorrectionsGroup
    from xdart.gui.tools import gi_correction_values as gv
    page = _page()
    try:
        group = page._gi_corrections
        assert type(group) is GICorrectionsGroup and set(group.rows) == set(gv.GI_KEYS) - {"specular_check"}
        assert all(row._purpose_tooltip == gv.TIPS[key] for key, row in group.rows.items())
        assert group.card.isVisibleTo(page.advanced)
        assert page._corrections(tmp_path).gi_corrections is None
        _typed_film(group)
        expected = gv.gi_spec_from_values(group.current())
        assert expected.fresnel and expected.footprint.model == "unbounded" and not expected.refraction
        assert page._corrections(tmp_path).gi_corrections == expected.effective()
        _set_row(group.rows["film_kind"], gv.FORMULA)  # a formula without its density: incomplete
        reason = group.card.status.text()
        assert reason
        _wait(page, qapp, lambda: f"complete GI corrections ({reason})" in page.run_bar.readinessLabel.toolTip()
              or f"complete GI corrections ({reason})" in page.run_bar.readinessLabel.full_text())
        with pytest.raises(ValueError, match="Complete the GI corrections"):
            page._corrections(tmp_path)
        _set_row(group.rows["film_kind"], gv.TYPED)
        assert not page._gi_corrections_error
        assert page._corrections(tmp_path).gi_corrections == expected.effective()
        _set_row(group.rows["refraction"], True)
        assert page._gi_corrections_spec.refraction
        _wait(page, qapp, lambda: "without refraction" in page.run_bar.readinessLabel.toolTip()
              or "without refraction" in page.run_bar.readinessLabel.full_text())
    finally:
        _close(page, qapp)


def test_m1_rsm_settings_keep_the_gi_corrections_and_older_settings_load_unchanged(qapp):
    """F: RSM's settings document is JSON and keeps the applied spec in its own schema; a fresh page restored from it
    shows the same spec in the shared group and its run corrections; a document without the section (older xdart)
    restores no GI corrections (P)."""
    from xdart.gui.tabs.rsm.settings import apply_page_settings, page_settings
    from xdart.gui.tools import gi_correction_values as gv
    page = _page()
    pages = [page]
    try:
        assert page_settings(page)["gi_corrections"] == {}
        _typed_film(page._gi_corrections)
        spec = page._gi_corrections_spec
        assert spec is not None and spec.fresnel
        document = json.loads(json.dumps(page_settings(page)))
        assert document["gi_corrections"] == spec.to_dict()
        restored = _page()
        pages.append(restored)
        apply_page_settings(restored, document)
        assert restored._gi_corrections_spec == spec
        assert gv.gi_spec_from_values(restored._gi_corrections.current()).effective() == spec.effective()
        older = {key: value for key, value in document.items() if key != "gi_corrections"}
        plain = _page()
        pages.append(plain)
        apply_page_settings(plain, older)
        assert plain._gi_corrections_spec is None
    finally:
        for value in pages:
            _close(value, qapp)


def test_rsm_can_turn_off_its_last_gi_correction(qapp, tmp_path):
    page = _page()
    try:
        footprint = page._gi_corrections.rows["footprint"]
        _set_row(footprint, "Unbounded")
        assert page._corrections(tmp_path).gi_corrections.footprint.model == "unbounded"
        _set_row(footprint, "Off")
        assert page._corrections(tmp_path).gi_corrections is None
        assert "complete GI corrections" not in page.run_bar.readinessLabel.full_text()
    finally:
        _close(page, qapp)
