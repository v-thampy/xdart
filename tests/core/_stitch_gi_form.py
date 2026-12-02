"""A native Stitch form with psic's sample circles and a GI value, for headless and page tests alike.

It lives in tests/core so the headless core suite, which installs no GUI extra, can build it: the GUI-side
modules that used to define it import Qt at module level."""
from dataclasses import replace
from pathlib import Path
import re

from tests.core.test_stitch_operation import _native_form

_SAMPLE = (("mu", "mu"), ("phi", "phi"))


def _gi_form(tmp_path, backend, gi):
    """The native form's SPEC with psic's sample circles in its header, as 17-2's files have them
    (#P: eta 0.3, mu 0, chi 90, phi -1.7), and the GI value."""
    form = _native_form(tmp_path, backend, scans="1")
    spec = Path(form.spec_path)
    text = re.sub(r"^(#O0 .*)$", r"\1  eta  mu  chi  phi", spec.read_text(), flags=re.M)
    spec.write_text(re.sub(r"^(#P0 .*)$", r"\1 0.3 0 90 -1.7", text, flags=re.M))
    return replace(form, gi=gi)
