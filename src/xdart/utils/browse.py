# -*- coding: utf-8 -*-
"""One shared "last browsed directory" for every Browse button.

Rule (maintainer, 2026-07-13): a file dialog opens in the directory of the
LAST successful pick — any field, any wrangler, any mode — persisted across
sessions (``session.json`` key ``last_browse_dir``).  Fallbacks: the current
field's own folder, then the caller's fallback (e.g. the Project Folder),
then Qt's default.  Every dialog SEEDS from :func:`browse_start_dir` and
RECORDS its pick with :func:`remember_browse_path`; the rule lives here only.
One exception (maintainer, 2026-12-03): the SPEC picker opens beside the file
its field holds, before the last pick (``field_file_first``).

Qt-free on purpose: dialogs stay at the call sites, persistence rides the
existing merge-on-write :mod:`xdart.utils.session` store.
"""

import logging
import os

from xdart.utils.session import load_session, save_session

logger = logging.getLogger(__name__)

_SESSION_KEY = 'last_browse_dir'
# A fresh session never reads/writes the saved session, but its successive dialogs
# still share the last pick. Redirected sessions keep separate transient history.
_FRESH_LAST_DIRS: dict[str, str] = {}


def _existing_dir_of(path) -> str:
    """The path itself when it is a directory, else its parent — '' if neither
    exists (a vanished directory must never seed a dialog)."""
    p = str(path or '').strip()
    if not p:
        return ''
    d = p if os.path.isdir(p) else os.path.dirname(p)
    return d if d and os.path.isdir(d) else ''


def last_browse_dir() -> str:
    """The persisted last-picked directory, '' when unset or vanished."""
    try:
        value = (_FRESH_LAST_DIRS.get(os.environ.get('XDART_SESSION_FILE', 'default'))
                 if os.environ.get('XDART_SESSION_FRESH') else load_session().get(_SESSION_KEY))
        return _existing_dir_of(value)
    except Exception:
        logger.debug("last_browse_dir read failed", exc_info=True)
        return ''


def remember_browse_path(path) -> None:
    """Record a successful pick (file or directory) as the shared last dir."""
    d = _existing_dir_of(path)
    if d:
        if os.environ.get('XDART_SESSION_FRESH'):
            _FRESH_LAST_DIRS[os.environ.get('XDART_SESSION_FILE', 'default')] = d
        else:
            save_session({_SESSION_KEY: d})


def browse_start_dir(current='', fallback='', *, field_file_first=False) -> str:
    """Start directory for a file dialog: last pick > current field's folder
    > ``fallback`` (expanded) > '' (Qt decides).

    ``field_file_first``: a field that holds an existing file opens in that
    file's folder before the last pick. The SPEC picker asks for this
    (SPEC-PICKER-FREEZE-1228), so it opens beside the SPEC file, not in the
    last folder picked, often a big images folder."""
    held = str(current or '').strip()
    if field_file_first and held and os.path.isfile(held):
        folder = _existing_dir_of(held)  # '' for a bare relative name: the shared rule then decides
        if folder:
            return folder
    last = last_browse_dir()
    if last:
        return last
    cur = _existing_dir_of(current)
    if cur:
        return cur
    return _existing_dir_of(os.path.expanduser(str(fallback or '').strip()))


def suggest_save_path(filename) -> str:
    """A save-dialog seed: the suggested ``filename`` inside the start dir
    (bare ``filename`` when no start dir is known — Qt then decides)."""
    start = browse_start_dir()
    name = str(filename or '')
    return os.path.join(start, name) if start else name
