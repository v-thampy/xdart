# -*- coding: utf-8 -*-
"""
@author: walroth, vthampy
"""
# Top level script for running gui based program

# Standard library imports
import sys
import gc
import os
import signal
import time
from threading import Event, Thread
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import faulthandler

# NOTE: no import-time side effects here.  faulthandler.enable(), the SIGUSR1
# stack-dump hook, the MPLBACKEND/QtAgg backend flip, and the hard
# PYQTGRAPH_QT_LIB pin all moved into run() — importing this module (tests,
# headless tools, embedding hosts) must not hijack process-global state.  The
# QtAgg flip at import broke headless CI collection outright ("Cannot load
# backend 'QtAgg' ... as 'headless' is currently running"), and a mid-session
# import flipped the whole remaining offscreen suite from Agg to QtAgg.
# pyqtgraph binding safety on import is already covered by xdart/__init__'s
# setdefault pins.

# Default root logging level — INFO is what every wrangler log line
# currently uses, so basicConfig(INFO) is enough to surface them.
# The DEBUG line below opts specific loggers into more verbose output;
# the basicConfig must happen first so the handler's threshold is open.
if sys.stderr is not None:
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s:%(name)s:%(message)s',
    )
else:
    # pythonw (the Windows no-console interpreter, used by the Start-menu
    # shortcut) sets sys.stderr to None.  basicConfig would then build a
    # StreamHandler whose stream is None, and every root record would be
    # eaten by that broken handler's error path.  Skip the console handler
    # entirely and just open the root at INFO so records reach the rotating
    # file handler installed in run().
    logging.getLogger().setLevel(logging.INFO)

# Suppress pyFAI INFO logs (e.g. "No sensor configuration provided").
logging.getLogger('pyFAI').setLevel(logging.WARNING)
logging.getLogger('pyFAI.gui.matplotlib').setLevel(logging.ERROR)
# Suppress silx's "pyOpenCL has been imported but can't be used here"
# warning — OpenCL is optional and the message has no user action.
logging.getLogger('silx.opencl').setLevel(logging.ERROR)
# Suppress numexpr's "NumExpr defaulting to N threads." at each launch.
logging.getLogger('numexpr').setLevel(logging.WARNING)


def _resolve_log_file():
    """Discoverable, platform-appropriate path for the rotating log file.

    Overridable with ``XDART_LOG_FILE`` (full path) or ``XDART_LOG_DIR`` (dir).
    Defaults follow each OS's convention so the file is easy to find and tail:
    macOS ``~/Library/Logs/xdart``, Windows ``%LOCALAPPDATA%\\xdart\\Logs``,
    Linux ``$XDG_STATE_HOME/xdart`` (else ``~/.local/state/xdart``).
    """
    override = os.environ.get('XDART_LOG_FILE')
    if override:
        return Path(override).expanduser()
    base = os.environ.get('XDART_LOG_DIR')
    if base:
        d = Path(base).expanduser()
    elif sys.platform == 'darwin':
        d = Path.home() / 'Library' / 'Logs' / 'xdart'
    elif os.name == 'nt':
        d = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'xdart' / 'Logs'
    else:
        d = Path(os.environ.get('XDG_STATE_HOME')
                 or (Path.home() / '.local' / 'state')) / 'xdart'
    return d / 'xdart.log'


#: Absolute path of the active rotating log file, set by
#: :func:`_install_file_log_handler` (None if it could not be created).  The
#: Help ▸ Open Log Location action and the startup banner read this.
LOG_FILE_PATH = None
_FILE_LOG_HANDLER = None

#: Diagnostic switches that xdart reads at each use, so Config ▸ Debug ▸
#: Debug Logging takes effect mid-session without a restart.
DEBUG_LOGGING_FLAGS = ("XDART_VIEWER_DEBUG", "XDART_METADATA_DEBUG", "XDART_DEBUG_PRERUN", "XDART_LIVE_READINESS_DEBUG",
                       "XDART_OVERLAY_DEBUG", "XDART_CLEANUP_DEBUG")


def set_debug_logging(enabled: bool) -> None:
    """Write DEBUG records from xdart and xrd_tools, plus the per-use debug
    switches, to the log file; off restores INFO."""
    level = logging.DEBUG if enabled else logging.INFO
    for name in ("xdart", "xrd_tools"):
        logging.getLogger(name).setLevel(logging.DEBUG if enabled else logging.NOTSET)
    if _FILE_LOG_HANDLER is not None:
        _FILE_LOG_HANDLER.setLevel(level)
    LOG_FEED.setLevel(level)  # the log panel (Show log) lists what the file gets
    for flag in DEBUG_LOGGING_FLAGS:
        if enabled:
            os.environ[flag] = "1"
        else:
            os.environ.pop(flag, None)
    logging.getLogger(__name__).warning("Debug logging %s", "on" if enabled else "off")


#: Config ▸ Debug ▸ Performance Monitoring's switches: xdart reads them at each use, and a Run's processing at its
#: start. ``XDART_PERF_QUARTILES`` is Config ▸ Performance Diagnostics…'s within-run quartile timing.
PERFORMANCE_FLAGS = ("XDART_PERF", "XDART_PERF_QUARTILES")


def set_performance_monitoring(enabled: bool) -> None:
    """Write timing and resource measurements (the [PERF] lines and each Run's diagnostics) to the log, and time
    garbage collections; off stops them, the within-run quartile timing included (maintainer, 2026-10-24: "add an
    option to turn on the perf monitoring in the config with debug as well")."""
    if enabled:
        os.environ["XDART_PERF"] = "1"
    else:
        for flag in PERFORMANCE_FLAGS:
            os.environ.pop(flag, None)
    if enabled and _time_garbage_collections not in gc.callbacks:
        gc.callbacks.append(_time_garbage_collections)
    elif not enabled and _time_garbage_collections in gc.callbacks:
        gc.callbacks.remove(_time_garbage_collections)
    logging.getLogger(__name__).warning("Performance monitoring %s", "on" if enabled else "off")


_GC_STARTED = [0.0]


def _time_garbage_collections(phase, info):
    """PERF-3 diagnostic (performance monitoring only): time garbage collections. CPython 3.12 GC is
    stop-the-world, so a gen-2 sweep over the large frame/publication graph could freeze the GUI -- a candidate for
    the end-of-run ~3s recurring stalls the heartbeat catches. Logs each non-trivial collection's duration so ONE run
    confirms or refutes GC (a STW pause is exactly what a stack sampler reads ambiguously)."""
    try:
        if phase == "start":
            _GC_STARTED[0] = time.perf_counter()
        elif phase == "stop":
            dt_ms = (time.perf_counter() - _GC_STARTED[0]) * 1000.0
            gen = info.get("generation", -1)
            if dt_ms >= 100.0 or gen >= 2:
                logger.info(
                    "[PERF] gc: gen=%d elapsed=%.0fms collected=%d "
                    "uncollectable=%d", gen, dt_ms,
                    info.get("collected", 0),
                    info.get("uncollectable", 0))
    except Exception:
        pass


def _install_file_log_handler():
    """Route root logging to a rotating file so output survives a windowless
    launch (``pixi global`` / the menuinst shortcut have no attached terminal,
    so the stderr StreamHandler goes nowhere).  Best-effort: any failure here
    must never stop the GUI from starting."""
    global LOG_FILE_PATH, _FILE_LOG_HANDLER
    if LOG_FILE_PATH is not None:                 # idempotent
        return LOG_FILE_PATH
    try:
        path = _resolve_log_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding='utf-8')
        handler.setLevel(logging.INFO)
        handler.setFormatter(EventFormatter(LOG_FORMAT))  # Run and scan banners alone on their lines
        logging.getLogger().addHandler(handler)
        _FILE_LOG_HANDLER = handler
        LOG_FILE_PATH = path
    except Exception:
        logging.getLogger(__name__).warning(
            'could not open a log file for writing', exc_info=True)
    return LOG_FILE_PATH


#: Open handle of the faulthandler side file used on windowless launches.
#: Module global ON PURPOSE: faulthandler keeps writing to this fd for the
#: rest of the process, so the file object must never be garbage-collected
#: (a collected handle closes the fd and the next crash dump goes nowhere).
_FAULTHANDLER_FILE = None


def _stderr_has_fileno():
    """True when ``sys.stderr`` exists and exposes a real OS fd.

    pythonw (the Windows no-console interpreter) sets it to None; captured /
    in-memory stderrs (pytest capsys, StringIO) raise on ``fileno()``.  Both
    are unusable for faulthandler, which writes straight to the fd."""
    stderr = sys.stderr
    if stderr is None:
        return False
    try:
        stderr.fileno()
    except Exception:
        return False
    return True


def _enable_faulthandler():
    """Enable faulthandler (crash tracebacks + the SIGUSR1 stack dump) without
    EVER raising — a diagnostic must never stop the GUI from starting.

    Normal console: plain ``faulthandler.enable()`` to stderr, as before.
    Windowless launch (the Windows Start-menu shortcut runs ``pythonw.exe``,
    whose ``sys.stderr`` is None — bare ``enable()`` raises RuntimeError there
    and killed the app before the QApplication existed): dump to a dedicated
    ``faulthandler.log`` next to the rotating log file, truncated per launch.
    Deliberately NOT the RotatingFileHandler's own stream — rotation closes
    that fd underneath faulthandler.  No usable stderr and no log dir: skip.
    """
    global _FAULTHANDLER_FILE
    try:
        side_file = None                       # None -> dump to real stderr
        if not _stderr_has_fileno():
            if LOG_FILE_PATH is None:
                logger.debug(
                    "faulthandler disabled: no usable stderr and no log file")
                return
            side_file = open(Path(LOG_FILE_PATH).parent / 'faulthandler.log',
                             'w', encoding='utf-8')
        if side_file is None:
            faulthandler.enable()
        else:
            faulthandler.enable(file=side_file)
        if hasattr(signal, "SIGUSR1"):
            # Live-freeze diagnostic (POSIX-only): `kill -USR1 <pid>` dumps
            # every thread's Python stack — to stderr, or to the side file on
            # a windowless launch — even while the GUI thread is busy (the
            # dump runs in the C signal handler, no GIL needed).  No root
            # required, unlike py-spy on macOS.
            if side_file is None:
                faulthandler.register(signal.SIGUSR1, all_threads=True)
            else:
                faulthandler.register(signal.SIGUSR1, file=side_file,
                                      all_threads=True)
        old = _FAULTHANDLER_FILE
        _FAULTHANDLER_FILE = side_file
        if old is not None and old is not side_file:
            try:
                old.close()                    # re-enable (tests): drop the stale handle
            except Exception:
                pass
    except Exception:
        logger.debug("could not enable faulthandler", exc_info=True)


# pyqtgraph's log-axis tick painter computes 10**range while the histogram
# axis still holds the previous LINEAR image's extent for one paint after a
# Log toggle (e.g. Eiger counts ~4e9 -> 10**4e9).  Harmless — the inf is
# clamped on the next paint — but it logged a RuntimeWarning on every
# toggle.  Scoped to exactly that message and module.
import warnings
warnings.filterwarnings(
    'ignore', message='overflow encountered in power',
    category=RuntimeWarning, module=r'pyqtgraph\.graphicsItems\.AxisItem')

logger = logging.getLogger(__name__)

# Qt imports
from typing import TYPE_CHECKING, Any
if TYPE_CHECKING:
    QtCore: Any = None
    QtGui: Any = None
    QtWidgets: Any = None
else:
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

# This module imports
from xdart.gui.mainWindow import Ui_MainWindow
from xdart.gui.pages.catalog import (
    BUILTIN_DESCRIPTORS,
    DEFAULT_PAGE_KEY,
    SCATTERING_WORKSPACE_PAGE,
)
from xdart.gui.pages.descriptors import PageDescriptor, ToolDescriptor
from xdart.gui.pages.handle import validate_page_handle, validate_tool_handle
from xdart.gui.pages.registry import PageRegistry
from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import (
    ActionCompleted,
    ActionRefused,
    CAPABILITY_UNAVAILABLE,
    CLEANUP_PENDING,
    EXIT_ONLY_PAGE,
    PAGE_ACTIVE,
    UNKNOWN_PAGE,
    PageCapability,
    PageCleanup,
    PageKey,
    PageLifecycle,
)
from xdart.gui.themes.typography import (
    FONT_SCALE_MENU,
    FONT_SCALE_SETTINGS_KEY,
    application_settings as _app_settings,
    capture_application_baseline,
    normalize_font_scale,
    resolve_font_scale,
)
from xdart.gui.themes.accent import (
    ACCENT_COLOR_MENU,
    ACCENT_COLOR_SETTINGS_KEY,
    normalize_accent_color,
    resolve_accent_color,
)
from xdart.gui.themes.spacing import (
    SPACING_MENU,
    SPACING_SETTINGS_KEY,
    normalize_spacing,
    resolve_spacing,
)
from xdart.gui.themes.corners import (
    CONTROLS_CARD_CORNERS_SETTINGS_KEY,
    normalize_controls_card_corners,
    resolve_controls_card_corners,
)
from xdart.gui.widgets.log_panel import LOG_FEED, LOG_FORMAT, install_log_feed
from xdart.utils.log_events import EventFormatter


QMainWindow = QtWidgets.QMainWindow


def _resolve_theme(settings):
    """The saved theme, defaulting anything unrecognised to ``dark``."""
    theme = settings.value("theme", "dark")
    return theme if theme in ("dark", "light") else "dark"


# One modal error dialog in flight at a time.  A repeating error source (e.g. a
# timer/paint slot that raises every tick) would otherwise schedule an unbounded
# stack of QMessageBoxes; every exception is still logged, only the dialog is
# coalesced until the current one is dismissed.
_error_dialog_pending = False


def _xdart_excepthook(exc_type, exc, tb):
    """Log uncaught GUI-slot exceptions without terminating the process."""
    global _error_dialog_pending
    if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
        sys.__excepthook__(exc_type, exc, tb)
        return
    logger.error("Unhandled exception in xdart GUI", exc_info=(exc_type, exc, tb))
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    if _error_dialog_pending:
        # Already showing/queuing a dialog — the exception is logged above; don't
        # pile up another modal for a fast-repeating error source.
        return
    _error_dialog_pending = True

    def _show_error():
        global _error_dialog_pending
        try:
            QtWidgets.QMessageBox.critical(
                None,
                "xdart error",
                f"{exc_type.__name__}: {exc}\n\n"
                "The error was logged; the application will stay open.",
            )
        except Exception:
            logger.debug("Could not show GUI exception dialog", exc_info=True)
        finally:
            _error_dialog_pending = False

    try:
        QtCore.QTimer.singleShot(0, _show_error)
    except Exception:
        logger.debug("Could not schedule GUI exception dialog", exc_info=True)
        _error_dialog_pending = False


#: Help ▸ Check for Updates at Startup (default on); the explicit startup offer; how long the app waits for the
#: progress window and the update helper to report that they run before it closes (Windows PowerShell loads WPF and
#: compiles the helper's job code first, slowly on a cold or busy PC); how long after the window shows the startup check
#: starts.
_UPDATES_AT_STARTUP_KEY = "updates.check_at_startup"
_UPDATE_HANDSHAKE_S = 60.0
_STARTUP_CHECK_DELAY_MS = 2000


class _UpdateCheckRelay(QtCore.QObject):
    """Carries one update check's result from its worker thread to the GUI thread (a queued signal)."""
    result_ready = QtCore.Signal(object, int)   # updater.UpdateCheck, generation
    notes_ready = QtCore.Signal(object, int)


def _run_update_check(relay, kind, generation):
    """Worker body: the network check never runs on the GUI thread (updater spec section 4). It runs on a daemon
    thread, so Quit never waits for it, and a result whose generation was invalidated meanwhile is ignored."""
    from xdart.modules import updater
    try:
        result = updater.check_for_update(kind)
    except Exception:
        logger.debug("Update check failed", exc_info=True)
        result = updater.UpdateCheck("unreachable")
    try:
        relay.result_ready.emit(result, generation)
    except RuntimeError:
        pass  # the window closed first


def _settle_update_at_startup():
    """Before the window exists: when this install's update helper is still running, say so and quit (a second
    xdart must not use the environment the update is changing); otherwise settle the previous attempt, whose note
    the window shows once it is up."""
    try:
        from xdart.modules import updater
        from xdart._updater import _pid_alive
        kind = updater.install_kind()
        state_dir = updater.state_dir_for(kind)
        if state_dir is None:
            return None
        outcome, attempt = updater.settle_previous_attempt(
            state_dir, install=updater.install_identity(), current=updater.current_version(), alive=_pid_alive)
    except Exception:
        logger.exception("[UPDATE] could not read the previous update attempt")
        return None
    if outcome == "active":
        logger.info("[UPDATE] this install is being updated; this start quits")
        blocked = ((attempt or {}).get("helper") or {}).get("state") == "blocked"
        text = ("The previous update could not confirm that all its processes stopped. xdart stays closed to protect "
                f"the environment. See {attempt.get('log')}. After those update processes have ended, move "
                f"{state_dir} to a different name and start xdart again." if blocked else
                updater.updating_text())
        QtWidgets.QMessageBox.information(
            None, "xdart update needs recovery" if blocked else "xdart is updating", text)
        return "active"
    return (outcome, attempt, kind) if outcome in ("updated", "incomplete") else None


class _StatusBarPresenter:
    def __init__(self, window):
        self._window = window

    def show(self, text, timeout_ms=0):
        self._window.statusBar().showMessage(text, timeout_ms)


#: Closing waits at most this long for a page or tool whose cleanup stays pending, then closes anyway (maintainer's
#: pick 2026-10-26, "Add the time limit": closing xdart had retried a failed Run's cleanup until it was killed).
_CLOSE_PENDING_LIMIT_S = 10.0


class Main(QMainWindow):
    def __init__(
        self,
        *,
        page_descriptors=None,
        host_services=None,
        selected_page_key=None,
    ):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.setWindowTitle('xdart')
        self.ui.actionOpen.triggered.connect(self.openFile)
        self.ui.actionExit.triggered.connect(self.exit)
        self._menus_initialized = False
        self._close_retry_scheduled = False
        self._process_exit_requested = False
        # Since when closing has found a page or tool cleanup pending (closeEvent's _CLOSE_PENDING_LIMIT_S), and
        # whether this window's close ends the process once it outlasts that (the real app's, set by run()).
        self._close_pending_since = None
        self._ends_process = False
        self._close_accepted = False  # a retry scheduled before the window closed does nothing after
        self._close_deadline_thread = None
        # In-app updater: one check at a time, identified by its generation; a Run, an admitted update or closing
        # bumps it, so a late result or closed offer does nothing.
        self._update_relay = _UpdateCheckRelay(self)
        self._update_relay.result_ready.connect(self._on_update_check)
        self._update_relay.notes_ready.connect(self._on_update_notes)
        self._update_generation = 0
        self._update_kind = self._update_source = None
        self._update_skipped = set()       # Cancel: skipped until xdart next starts
        self._update_dialog = None
        self._update_busy = False
        self._update_reservation = None
        self._update_attempt_id = None
        self._update_authorized = False
        self._update_context = None
        self._tool_handles = {}
        self._tool_actions = {}
        self._page_handles = {}
        self._page_stack = QtWidgets.QStackedWidget(self)
        self.setCentralWidget(self._page_stack)

        descriptors = tuple(
            BUILTIN_DESCRIPTORS
            if page_descriptors is None
            else page_descriptors
        )
        self.page_registry = PageRegistry(descriptors).freeze()
        default = self.page_registry.get(DEFAULT_PAGE_KEY)
        if not isinstance(default, PageDescriptor):
            default = next(
                (item for item in self.page_registry
                 if isinstance(item, PageDescriptor)),
                None,
            )
        if default is None:
            raise ValueError("the page catalog contains no page descriptor")
        self._default_page_key = default.key
        self._host_services = host_services or empty_host_services(
            _StatusBarPresenter(self))
        persisted = (
            selected_page_key if selected_page_key is not None
            else _app_settings().value("page.selected")
        )
        descriptor = self.page_registry.select(persisted, self._default_page_key)
        self._mount_page(descriptor)
        self._init_shortcut_actions()
        self._init_theme_menu()
        self._menus_initialized = True
        self._attach_application_menus()
        self._sync_capability_actions()

        # Default size: 90% of the available screen, centered (was a fixed
        # 1600x920, whose width clamped the middle display panels below
        # their intended 57% share).  setGeometry rather than resize() --
        # a post-show resize was unreliable for width on macOS.
        self.show()
        try:
            avail = self.screen().availableGeometry()
            w = int(avail.width() * 0.95)
            h = int(avail.height() * 0.90)
            self.setGeometry(avail.x() + (avail.width() - w) // 2,
                             avail.y() + (avail.height() - h) // 2, w, h)
        except Exception:
            self.resize(1600, 920)

    def _mount_page(self, descriptor):
        handle = self._page_handles.get(descriptor.key)
        if handle is None:
            services = self._host_services.for_page(descriptor.key)
            handle = descriptor.build(services, self)
            validate_page_handle(descriptor, handle)
            self._page_stack.addWidget(handle.widget)
            self._page_handles[descriptor.key] = handle
        self.page_descriptor = descriptor
        self.page_handle = handle
        self.selected_page_key = descriptor.key
        # Compatibility name for consumers that need the mounted root widget;
        # host behavior routes only through the typed handle below.
        self.main_widget = handle.widget
        self._page_stack.setCurrentWidget(handle.widget)
        self.ui.statusbar.setHidden(
            descriptor.lifecycle is PageLifecycle.RETAINED
        )
        if self._menus_initialized:
            self._attach_application_menus()
            self._sync_capability_actions()

    def _init_theme_menu(self):
        """Build the one application-owned Config/Help action set."""
        settings = _app_settings()
        current = _resolve_theme(settings)
        font_scale = resolve_font_scale(settings)
        accent_color = resolve_accent_color(settings)
        spacing = resolve_spacing(settings)
        controls_card_corners = resolve_controls_card_corners(settings)
        self.host_config_menu = QtWidgets.QMenu("Config", self.ui.menubar)
        self.host_config_menu.setObjectName("menuConfig")
        self.host_help_menu = QtWidgets.QMenu("Help", self.ui.menubar)
        self.host_help_menu.setObjectName("menuHelp")
        self.ui.menubar.addAction(self.host_config_menu.menuAction())
        self.ui.menubar.addAction(self.host_help_menu.menuAction())
        self._config_separator = QtGui.QAction(self)
        self._config_separator.setSeparator(True)
        self.themeMenu = QtWidgets.QMenu("Theme", self)
        group = QtGui.QActionGroup(self)
        group.setExclusive(True)
        for name, label in (("dark", "Dark"), ("light", "Light")):
            action = QtGui.QAction(label, self)
            action.setCheckable(True)
            action.setChecked(name == current)
            action.triggered.connect(
                lambda _checked=False, n=name: self._set_theme(n))
            group.addAction(action)
            self.themeMenu.addAction(action)
        # ONE application-wide preference, five exclusive tiers.  The menu is
        # generated from the theme layer's table so a tier cannot exist in the
        # contract and be missing here (or vice versa).
        self.fontSizeMenu = QtWidgets.QMenu("Font Size", self)
        font_group = QtGui.QActionGroup(self)
        font_group.setExclusive(True)
        self.fontSizeActions = {}
        for scale, label in FONT_SCALE_MENU:
            action = QtGui.QAction(label, self)
            action.setCheckable(True)
            action.setChecked(scale == font_scale)
            action.triggered.connect(
                lambda _checked=False, s=scale:
                    self._set_application_font_size(s))
            font_group.addAction(action)
            self.fontSizeMenu.addAction(action)
            self.fontSizeActions[scale] = action
        self.accentColorMenu = QtWidgets.QMenu("Accent Color", self)
        accent_group = QtGui.QActionGroup(self)
        accent_group.setExclusive(True)
        self.accentColorActions = {}
        for choice, label in ACCENT_COLOR_MENU:
            action = QtGui.QAction(label, self)
            action.setCheckable(True)
            action.setChecked(choice == accent_color)
            action.triggered.connect(
                lambda _checked=False, value=choice:
                    self._set_accent_color(value)
            )
            accent_group.addAction(action)
            self.accentColorMenu.addAction(action)
            self.accentColorActions[choice] = action
        self.spacingMenu = QtWidgets.QMenu("Spacing", self)
        spacing_group = QtGui.QActionGroup(self)
        spacing_group.setExclusive(True)
        self.spacingActions = {}
        for choice, label in SPACING_MENU:
            action = QtGui.QAction(label, self)
            action.setCheckable(True)
            action.setChecked(choice == spacing)
            action.triggered.connect(
                lambda _checked=False, value=choice:
                    self._set_spacing(value)
            )
            spacing_group.addAction(action)
            self.spacingMenu.addAction(action)
            self.spacingActions[choice] = action
        self.actionRoundedCorners = QtGui.QAction(
            "Rounded Corners",
            self,
        )
        self.actionRoundedCorners.setCheckable(True)
        self.actionRoundedCorners.setChecked(controls_card_corners)
        self.actionRoundedCorners.triggered.connect(
            self._set_rounded_corners
        )
        self.debugMenu = QtWidgets.QMenu("Debug", self)
        self.actionDebugWindowState = QtGui.QAction("Window State", self)
        self.actionDebugWindowState.triggered.connect(self._log_window_state)
        self.debugMenu.addAction(self.actionDebugWindowState)
        self.actionDebugLogging = QtGui.QAction("Debug Logging", self)
        self.actionDebugLogging.setCheckable(True)
        self.actionDebugLogging.setToolTip(
            "Write detailed diagnostics to the log file (Help ▸ Open Log Location). "
            "Takes effect at once and is remembered; turn it off when done.")
        debug_logging = _app_settings().value("debug.logging", False, type=bool)
        self.actionDebugLogging.setChecked(bool(debug_logging))
        if debug_logging:
            set_debug_logging(True)
        self.actionDebugLogging.toggled.connect(self._set_debug_logging)
        self.debugMenu.addAction(self.actionDebugLogging)
        self.actionPerformanceMonitoring = QtGui.QAction("Performance Monitoring", self)
        self.actionPerformanceMonitoring.setCheckable(True)
        self.actionPerformanceMonitoring.setToolTip(
            "Write timing and resource measurements ([PERF] lines) to the log and xdart.log: display updates at "
            "once, processing from the next Run. Remembered; it adds a little work, so turn it off when done.")
        self.actionPerformanceMonitoring.setChecked(bool(os.environ.get("XDART_PERF")))  # run() applied the setting
        self.actionPerformanceMonitoring.toggled.connect(self._set_performance_monitoring)
        self.debugMenu.addAction(self.actionPerformanceMonitoring)
        # Config ▸ Performance Diagnostics… turns monitoring on too: the menu shows what is on when it opens
        self.debugMenu.aboutToShow.connect(self._show_performance_monitoring)
        self.actionCheckForUpdates = QtGui.QAction("Check for Updates…", self)
        self.actionCheckForUpdates.setToolTip(
            "Look for a newer xdart now. A pixi install updates in one click: xdart closes, a window shows the update, "
            "then choose Restart xdart when it finishes.")
        self.actionCheckForUpdates.triggered.connect(self._check_for_updates)
        self.actionCheckUpdatesAtStartup = QtGui.QAction("Check for Updates at Startup", self)
        self.actionCheckUpdatesAtStartup.setCheckable(True)
        self.actionCheckUpdatesAtStartup.setChecked(
            _app_settings().value(_UPDATES_AT_STARTUP_KEY, True, type=bool))
        self.actionCheckUpdatesAtStartup.setToolTip(
            "When xdart starts, show newer versions and their release notes. Choose Update or Cancel; nothing "
            "installs automatically.")
        self.actionCheckUpdatesAtStartup.toggled.connect(self._set_update_check_at_startup)
        self.actionOpenLogLocation = QtGui.QAction("Open Log Location", self)
        self.actionOpenLogLocation.triggered.connect(self._open_log_location)
        from xdart.gui.widgets.context_help import owner_for
        self._help_owner = owner_for(self)
        self.actionHelpIndex = QtGui.QAction("Scientific help (F1)", self)
        self.actionHelpIndex.setToolTip("Open the offline scientific help index; F1 uses the focused control's topic.")
        self.actionHelpIndex.triggered.connect(self._help_owner.show_index)
        self.application_config_actions = (
            self._config_separator,
            self.themeMenu.menuAction(),
            self.fontSizeMenu.menuAction(),
            self.accentColorMenu.menuAction(),
            self.spacingMenu.menuAction(),
            self.actionRoundedCorners,
            self.debugMenu.menuAction(),
        )
        self.application_help_actions = (
            self.actionHelpIndex,
            self.actionCheckForUpdates,
            self.actionCheckUpdatesAtStartup,
            self.actionOpenLogLocation,
        )
        self._attached_config_menu = None
        self._attached_help_menu = None
        self._attached_analysis_menu = None
        self._attached_tool_requested = None
        self._attached_mode_requested = None

    def _attach_application_menus(self):
        if PageCapability.APP_MENU_HOSTS in self.page_descriptor.capabilities:
            points = self.page_handle.app_menus.mount_points()
            config_menu, help_menu = points.config_menu, points.help_menu
            analysis_menu = points.analysis_menu
            tool_requested = points.tool_requested
            mode_requested = points.mode_requested
        else:
            config_menu, help_menu = self.host_config_menu, self.host_help_menu
            analysis_menu = None
            tool_requested = mode_requested = None
        try:
            if self._attached_tool_requested is not None:
                self._attached_tool_requested.disconnect(self.open_tool)
            if self._attached_mode_requested is not None:
                self._attached_mode_requested.disconnect(self.open_page_mode)
            if self._attached_config_menu is not None:
                for action in self.application_config_actions:
                    self._attached_config_menu.removeAction(action)
            if self._attached_help_menu is not None:
                self._attached_help_menu.aboutToShow.disconnect(self._help_owner.preserve_draft)
                for action in self.application_help_actions:
                    self._attached_help_menu.removeAction(action)
            if self._attached_analysis_menu is not None:
                for action in self._tool_actions.values():
                    self._attached_analysis_menu.removeAction(action)
        except RuntimeError:
            pass  # a CLEAN page may already have destroyed its menu host
        for action in self.application_config_actions:
            config_menu.addAction(action)
            action.setEnabled(True)
        for action in self.application_help_actions:
            if action is self.actionHelpIndex and help_menu.actions():
                help_menu.insertAction(help_menu.actions()[0], action)
            else:
                help_menu.addAction(action)
            action.setEnabled(True)
        if analysis_menu is not None:
            for action in self._tool_actions.values():
                analysis_menu.addAction(action)
                action.setEnabled(True)
        self._attached_config_menu = config_menu
        self._attached_help_menu = help_menu
        help_menu.aboutToShow.connect(self._help_owner.preserve_draft)
        self._attached_analysis_menu = analysis_menu
        if tool_requested is not None:
            tool_requested.connect(self.open_tool)
        self._attached_tool_requested = tool_requested
        if mode_requested is not None:
            mode_requested.connect(self.open_page_mode)
        self._attached_mode_requested = mode_requested

    def _set_debug_logging(self, enabled):
        set_debug_logging(bool(enabled))
        _app_settings().setValue("debug.logging", bool(enabled))

    def _set_performance_monitoring(self, enabled):
        set_performance_monitoring(bool(enabled))
        _app_settings().setValue("debug.performance", bool(enabled))

    def _show_performance_monitoring(self):
        action = self.actionPerformanceMonitoring
        blocked = action.blockSignals(True)
        action.setChecked(bool(os.environ.get("XDART_PERF")))
        action.blockSignals(blocked)

    def _open_log_location(self):
        """Help ▸ Open Log Location — reveal the rotating log file in the OS file
        manager (macOS Finder / Windows Explorer / Linux folder), falling back to
        a dialog that shows the path so it is always copyable + tail-able."""
        import subprocess
        path = LOG_FILE_PATH
        if path is None or not os.path.exists(path):
            QtWidgets.QMessageBox.information(
                self, "Log Location",
                "No log file has been created yet." if path is None
                else "Log file (not written yet):\n%s" % path)
            return
        try:
            p = str(path)
            if sys.platform == "darwin":
                subprocess.run(["open", "-R", p], check=False)
            elif os.name == "nt":
                subprocess.run(["explorer", "/select,", p], check=False)
            else:
                subprocess.run(["xdg-open", str(path.parent)], check=False)
        except Exception:
            QtWidgets.QMessageBox.information(self, "Log Location", str(path))

    # ── In-app updater (Help → Check for Updates…) — spec section 4 ───────────
    def _page_run_active(self, *, require_known=False):
        """Query selected-page activity without inspecting its widget."""
        if PageCapability.RUN_ACTIVITY not in self.page_descriptor.capabilities:
            return bool(require_known)
        try:
            return bool(self.page_handle.activity.active())
        except Exception:
            logger.exception("Selected page activity query failed")
            return True

    def _tool_run_active(self):
        for key, handle in tuple(self._tool_handles.items()):
            if handle.activity is None:
                continue
            try:
                if handle.activity.active():
                    return True
            except Exception:
                logger.exception("Tool %s activity query failed", key)
                return True
        return False

    def _run_active(self, *, require_known=False):
        """Aggregate every retained page and constructed tool's activity."""
        for key, handle in tuple(self._page_handles.items()):
            if handle.activity is None:
                if require_known:
                    return True
                continue
            try:
                if handle.activity.active():
                    return True
            except Exception:
                logger.exception("Page %s activity query failed", key)
                return True
        return self._tool_run_active()

    def _set_update_check_at_startup(self, enabled):
        _app_settings().setValue(_UPDATES_AT_STARTUP_KEY, bool(enabled))
        if not enabled:
            self._invalidate_update_check()

    def _check_for_updates(self):
        from xdart.modules import updater
        if self._run_active():
            QtWidgets.QMessageBox.information(
                self, "Check for Updates",
                "A processing run is active — finish or stop it before updating.")
            return
        kind = updater.install_kind()
        if kind == "editable":
            QtWidgets.QMessageBox.information(
                self, "Check for Updates",
                "This is a development checkout. Update with git, not the in-app "
                "updater.")
            return
        self._begin_update_check(kind, "help")

    def _begin_update_check(self, kind, source):
        """Start one check off the GUI thread; its result reaches _on_update_check unless superseded."""
        self._update_generation += 1
        self._update_kind, self._update_source = kind, source
        logger.info("[UPDATE] checking for a newer xdart (%s install, from %s)", kind, source)
        Thread(target=_run_update_check, args=(self._update_relay, kind, self._update_generation),
               name="xdart-update-check", daemon=True).start()

    def _invalidate_update_check(self):
        """A Run starting, an admitted update or closing makes a pending check or offer moot."""
        self._update_generation += 1
        box, self._update_dialog = self._update_dialog, None
        if box is not None:
            box.close()

    def _on_update_check(self, result, generation):
        if generation != self._update_generation or self._close_accepted:
            return
        from xdart.modules import updater
        kind, from_help = self._update_kind, self._update_source == "help"
        current = updater.current_version()
        logger.info("[UPDATE] check: status=%s latest=%s current=%s automatic=%s %s",
                    result.status, result.latest, current, result.automatic, result.reason)
        if result.status in ("unreachable", "absent"):
            if from_help:
                self.statusBar().showMessage(
                    "Could not check for updates (offline, or the update channel did not answer).", 8000)
            return
        if result.status == "unsupported":
            if from_help:
                self._show_copyable_update(kind, None, current, result.reason)
            return
        latest = result.latest
        if not updater.update_available(current, latest):
            if from_help:
                QtWidgets.QMessageBox.information(
                    self, "Check for Updates", f"xdart is up to date (version {current}).")
            return
        if kind in ("pixi", "pixi-global") and not result.automatic:
            if from_help:
                self._show_copyable_update(kind, latest, current,
                                           result.reason or "The install's constraints need a manual update.")
            return
        meta = updater.resolve_update_meta(kind) if kind in ("pixi", "pixi-global") else None
        if meta is None:
            if from_help:
                self._show_copyable_update(kind, latest, current, "")
            return
        # The startup offer appears only on a validated install, never for a version skipped this session (Cancel, or
        # an update to it reported as incomplete at this start) or while anything is running.
        if not from_help and (not result.automatic or latest in self._update_skipped or self._run_active()):
            return
        self._show_update_dialog(kind, meta, latest)

    def _show_copyable_update(self, kind, latest, current, reason):
        from xdart.modules import updater
        command = updater.copyable_update_command(kind)
        if latest:
            text = f"xdart {latest} is available (you have {current}).\n\n"
            text += f"{reason}\n\n" if reason else ""
        else:
            text = f"The in-app updater cannot update this install: {reason}.\n\n"
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Update available" if latest else "Check for Updates")
        box.setIcon(QtWidgets.QMessageBox.Icon.Information)
        box.setText(f"{text}Update it with:\n\n    {command}\n\nthen restart xdart.")
        box.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        box.setToolTip("Select the command to copy it.")
        box.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _on_update_notes(self, notes, generation):
        if generation == self._update_generation and self._update_dialog is not None:
            self._update_dialog.set_notes(notes)

    def _show_update_dialog(self, kind, meta, target):
        """Explicit consent, shared by startup and Help; there is no automatic-update timer."""
        from xdart.gui.widgets.update_dialog import UpdateDialog
        from xdart.modules import update_launch, updater, update_notes
        if self._update_dialog is not None:
            self._update_dialog.close()
        generation = self._update_generation
        current = updater.current_version()
        box = UpdateDialog(current, target, self, progress_window=update_launch.has_progress_window())
        self._update_dialog = box
        timer = QtCore.QTimer(box)
        timer.setInterval(250)

        def activity_changed():
            if generation != self._update_generation or self._update_dialog is not box:
                timer.stop()
                box.close()
            elif self._run_active(require_known=True):
                self._update_skipped.add(target)
                box.reject()
                self.statusBar().showMessage(
                    f"Update to xdart {target} postponed because a Run started; offered at the next start.", 10000)

        def finished(result):
            timer.stop()
            if self._update_dialog is not box:
                return
            self._update_dialog = None
            if generation != self._update_generation:
                return
            if result == QtWidgets.QDialog.DialogCode.Accepted and not self._run_active(require_known=True):
                self._admit_update(kind, meta, target)
            else:
                self._update_skipped.add(target)

        def load_notes():
            notes = update_notes.fetch_release_notes(current, target)
            try:
                self._update_relay.notes_ready.emit(notes, generation)
            except RuntimeError:
                pass

        box.finished.connect(finished)
        timer.timeout.connect(activity_changed)
        box.show()
        timer.start()
        Thread(target=load_notes, name="xdart-release-notes", daemon=True).start()

    def _admit_update(self, kind, meta, target):
        """The one admission for Help and the startup update: re-check activity and the install, record the attempt,
        start the helper in its window, and close once the helper reports that it runs."""
        from xdart.modules import update_launch, updater
        if self._update_busy:
            return
        if self._run_active(require_known=True):
            QtWidgets.QMessageBox.information(
                self, "Update", "A processing run is now active, so xdart was not updated.")
            return
        if updater.install_kind() != kind:
            return
        current, install = updater.current_version(), updater.install_identity()
        state_dir = updater.update_state_dir(meta)
        log = state_dir / updater.LOG_FILE
        try:
            self._update_reservation = updater.reserve_update(state_dir)
            previous = updater.begin_attempt(state_dir, install=install, current=current, target=target, log=log)
        except (OSError, updater.UpdateInProgress) as exc:
            self._release_update_reservation()
            self._show_copyable_update(kind, target, current, f"The update could not be recorded ({exc}).")
            return
        attempt = updater.load_update_state(state_dir, install)["attempt"]
        self._update_attempt_id = attempt["id"]
        self._update_context = state_dir, previous
        job = {"parent_pid": os.getpid(), "install": install, "from": current, "target": target,
               "attempt_id": attempt["id"],
               "update_cmd": list(meta["update_cmd"]), "update_env": dict(meta.get("update_env") or {}),
               "relaunch_cmd": list(meta["relaunch_cmd"]), "env_prefix": meta.get("env_prefix") or sys.prefix,
               "log": str(log), "time_limit_s": updater.UPDATE_TIME_LIMIT_S, "grace_s": updater.STOP_GRACE_S,
               "parent_wait_s": updater.PARENT_WAIT_S, "env_wait_s": updater.ENV_WAIT_S}
        try:
            update_launch.launch_helper(state_dir, job)   # sets the job's mode: progress window, or hidden on Linux
            self._update_host_job = job
        except OSError as exc:
            updater.abandon_attempt(state_dir, previous, self._update_attempt_id)
            self._release_update_reservation()
            logger.warning("[UPDATE] the update window could not be started: %s", exc)
            self._show_copyable_update(kind, target, current, f"The update window could not be started: {exc}")
            return
        self._update_busy = True
        self._invalidate_update_check()
        logger.info("[UPDATE] helper starting for %s -> %s; log %s", current, target, log)
        self.statusBar().showMessage("Starting the update window…")
        self._await_update_handshake(state_dir, previous, kind, target, current,
                                     time.monotonic() + _UPDATE_HANDSHAKE_S)

    def _await_update_handshake(self, state_dir, previous, kind, target, current, deadline):
        from xdart.modules import updater
        if not self._update_busy:
            return
        if self._close_accepted or self._run_active(require_known=True) or updater.install_kind() != kind:
            updater.abandon_attempt(state_dir, previous, self._update_attempt_id)
            self._update_busy = False
            self._release_update_reservation()
            self.statusBar().showMessage("The update was cancelled because xdart's activity changed.", 10000)
            return
        helper = updater.read_json(state_dir / updater.HELPER_FILE) or {}
        if (helper.get("attempt_id") == self._update_attempt_id and helper.get("state") == "running"
                and updater.helper_lock_held(state_dir) is True
                and updater.progress_host_ready(getattr(self, "_update_host_job", {}))):
            try:
                updater.authorize_attempt(state_dir, updater.install_identity(), self._update_attempt_id)
            except (OSError, updater.UpdateInProgress):
                self._cancel_update_admission()
                self._show_copyable_update(kind, target, current, "The update could not be authorized.")
                return
            self._update_authorized = True
            self._release_update_reservation()
            logger.info("[UPDATE] helper %s runs; closing xdart for the update", helper["pid"])
            self.exit()
            return
        if time.monotonic() >= deadline:
            self._update_busy = False
            updater.abandon_attempt(state_dir, previous, self._update_attempt_id)
            self._release_update_reservation()
            host_log = (getattr(self, "_update_host_job", None) or {}).get("host_log")
            logger.warning("[UPDATE] the update window did not report within %.0f s (its log: %s)",
                           _UPDATE_HANDSHAKE_S, host_log)
            self.statusBar().clearMessage()
            self._show_copyable_update(kind, target, current, "The update window did not start."
                                       + (f" Its log: {host_log}" if host_log else ""))
            return
        QtCore.QTimer.singleShot(200, self, lambda: self._await_update_handshake(
            state_dir, previous, kind, target, current, deadline))

    def _release_update_reservation(self):
        reservation, self._update_reservation = self._update_reservation, None
        if reservation is not None:
            reservation.close()

    def _cancel_update_admission(self):
        from xdart.modules import updater
        context, self._update_context = self._update_context, None
        try:
            if context is not None:
                updater.abandon_attempt(*context, attempt_id=self._update_attempt_id)
        except OSError:
            pass   # unarmed helpers still cannot update; closing must remain available
        finally:
            self._update_busy = False
            self._release_update_reservation()

    def start_startup_updates(self, note=None):
        """After the window shows (the real app only): the previous attempt's note, then the startup check."""
        from xdart.modules import updater
        if isinstance(note, tuple):
            outcome, attempt, kind = note
            if outcome == "updated":
                current, previous = updater.current_version(), attempt.get("from")
                message = (f"xdart was updated from {previous} to {current}." if previous
                           else f"Updated to xdart {current}.")
                logger.info("[UPDATE] %s", message)
                box = QtWidgets.QMessageBox(self)
                box.setWindowTitle("xdart updated")
                box.setIcon(QtWidgets.QMessageBox.Icon.Information)
                box.setText(message)
                box.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
                box.open()
            else:
                text = f"The update to xdart {attempt.get('to')} did not complete; see {attempt.get('log')}."
                logger.warning("[UPDATE] %s", text)
                if attempt.get("to"):
                    self._update_skipped.add(str(attempt["to"]))   # Help can retry now; the next start offers it
                if kind == "pixi-global" and sys.platform == "darwin":
                    text += ("\n\nIf the xdart app does not open, run this in Terminal:\n\n    "
                             + updater.pixi_global_command("sync"))
                box = QtWidgets.QMessageBox(self)
                box.setWindowTitle("Update did not complete")
                box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
                box.setText(text)
                box.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
                box.setToolTip("xdart is still the version it was before. Help ▸ Check for Updates can try again now; "
                               "the next start offers the update again.")
                box.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
                box.open()
        if not _app_settings().value(_UPDATES_AT_STARTUP_KEY, True, type=bool):
            return
        kind = updater.install_kind()
        if kind not in ("pixi", "pixi-global"):
            return
        QtCore.QTimer.singleShot(_STARTUP_CHECK_DELAY_MS, self, lambda: self._startup_update_check(kind))

    def _startup_update_check(self, kind):
        if (self._close_accepted or self._update_busy or self._run_active()
                or not _app_settings().value(_UPDATES_AT_STARTUP_KEY, True, type=bool)):
            return
        self._begin_update_check(kind, "startup")

    @staticmethod
    def _qsize_text(size):
        try:
            return f"{size.width()}x{size.height()}"
        except Exception:
            return repr(size)

    @staticmethod
    def _qt_value_text(value):
        name = getattr(value, "name", None)
        raw = getattr(value, "value", None)
        if name is not None and raw is not None:
            return f"{name}({raw})"
        return str(value)

    @classmethod
    def _top_level_widget_summary(cls, widget):
        name = widget.objectName() or "-"
        title = widget.windowTitle() or "-"
        return (
            f"{type(widget).__name__}(name={name!r}, title={title!r}, "
            f"size={cls._qsize_text(widget.size())})"
        )

    def _log_window_state(self):
        """Log resize/cursor state for diagnosing sporadic window lockups."""
        logger.warning(
            "Window State main: %s minHint=%s min=%s max=%s flags=%s "
            "isMaximized=%s isFullScreen=%s",
            f"size={self._qsize_text(self.size())}",
            self._qsize_text(self.minimumSizeHint()),
            self._qsize_text(self.minimumSize()),
            self._qsize_text(self.maximumSize()),
            self._qt_value_text(self.windowFlags()),
            self.isMaximized(),
            self.isFullScreen(),
        )
        if PageCapability.LAYOUT_DIAGNOSTICS in self.page_descriptor.capabilities:
            try:
                logger.warning(
                    "Window State page: %s",
                    self.page_handle.diagnostics.describe_layout(),
                )
            except Exception:
                logger.exception("Selected page layout diagnostics failed")
        cursor = QtWidgets.QApplication.overrideCursor()
        cursor_text = "None"
        if cursor is not None:
            cursor_text = f"shape={self._qt_value_text(cursor.shape())}"
        grabber = QtWidgets.QWidget.mouseGrabber()
        grabber_text = "None"
        if grabber is not None:
            grabber_text = self._top_level_widget_summary(grabber)
        logger.warning(
            "Window State input: overrideCursor=%s mouseGrabber=%s",
            cursor_text,
            grabber_text,
        )
        app = QtWidgets.QApplication.instance()
        top_levels = app.topLevelWidgets() if app is not None else []
        visible_parentless = [
            widget for widget in top_levels
            if widget.parent() is None and widget.isVisible()
        ]
        summary = ", ".join(
            self._top_level_widget_summary(widget)
            for widget in visible_parentless
        ) or "none"
        logger.warning(
            "Window State top-level widgets: total=%d visible_parentless=%d %s",
            len(top_levels),
            len(visible_parentless),
            summary,
        )

    def _init_shortcut_actions(self):
        """Add discoverable menu actions for the main processing shortcuts."""

        def _menu_action(menu, object_name, text, shortcut, slot, before=None):
            action = QtGui.QAction(text, self)
            action.setObjectName(object_name)
            action.setShortcut(shortcut)
            action.setShortcutContext(QtCore.Qt.WindowShortcut)
            action.triggered.connect(slot)
            if before is None:
                menu.addAction(action)
            else:
                menu.insertAction(before, action)
            self.addAction(action)
            return action

        file_menu = self.ui.menuFile
        file_menu.insertSeparator(self.ui.actionExit)
        self.actionLoadSettings = _menu_action(
            file_menu,
            "actionLoadSettings",
            "Load Settings",
            QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Open),
            self._shortcut_load_settings,
            before=self.ui.actionExit,
        )
        self.actionSaveSettings = _menu_action(
            file_menu,
            "actionSaveSettings",
            "Save Settings",
            QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Save),
            self._shortcut_save_settings,
            before=self.ui.actionExit,
        )

        self.ui.menuRun = QtWidgets.QMenu(self.ui.menubar)
        self.ui.menuRun.setObjectName("menuRun")
        self.ui.menuRun.setTitle("Run")
        self.ui.menubar.addAction(self.ui.menuRun.menuAction())
        self.actionRunPause = _menu_action(
            self.ui.menuRun,
            "actionRunPause",
            "Run / Pause",
            QtGui.QKeySequence("Ctrl+R"),
            self._shortcut_run_pause,
        )
        self.actionStopRun = _menu_action(
            self.ui.menuRun,
            "actionStopRun",
            "Stop",
            QtGui.QKeySequence("Ctrl+Shift+C"),
            self._shortcut_stop,
        )
        self.actionToggleWriteMode = _menu_action(
            self.ui.menuRun,
            "actionToggleWriteMode",
            "Toggle Append / Replace",
            QtGui.QKeySequence("Ctrl+Shift+A"),
            self._shortcut_toggle_write_mode,
        )
        self.actionPinSliceCut = _menu_action(
            self.ui.menuRun,
            "actionPinSliceCut",
            "Pin Slice Cut",
            QtGui.QKeySequence("Ctrl+P"),
            self._shortcut_pin_slice_cut,
        )

        analysis_tools = tuple(
            descriptor
            for descriptor in self.page_registry
            if (
                isinstance(descriptor, ToolDescriptor)
                and descriptor.tool_kind == "analysis"
            )
        )
        self.ui.menuAnalysis = None
        if analysis_tools:
            self.ui.menuAnalysis = QtWidgets.QMenu(self.ui.menubar)
            self.ui.menuAnalysis.setObjectName("menuAnalysis")
            self.ui.menuAnalysis.setTitle("Analysis")
            self.ui.menubar.addAction(self.ui.menuAnalysis.menuAction())
            for descriptor in analysis_tools:
                action = QtGui.QAction(descriptor.label, self)
                action.setObjectName(
                    "actionAnalysisTool_" + str(descriptor.key).replace("-", "_")
                )
                action.triggered.connect(
                    lambda _checked=False, key=descriptor.key:
                    self.open_tool(key)
                )
                self.ui.menuAnalysis.addAction(action)
                self._tool_actions[descriptor.key] = action

    @staticmethod
    def _set_capability_actions(actions, enabled, reason):
        for action in actions:
            action.setEnabled(enabled)
            action.setToolTip("" if enabled else reason)
            action.setStatusTip("" if enabled else reason)

    def _sync_capability_actions(self):
        capabilities = self.page_descriptor.capabilities
        rows = (
            (PageCapability.OPEN_FOLDER, (self.ui.actionOpen,),
             "Open Folder is unavailable on this page."),
            (PageCapability.SETTINGS_PERSISTENCE,
             (self.actionLoadSettings, self.actionSaveSettings),
             "Settings persistence is unavailable on this page."),
            (PageCapability.RUN_CONTROL,
             (self.actionRunPause, self.actionStopRun),
             "Run control is unavailable on this page."),
            (PageCapability.WRITE_MODE_TOGGLE,
             (self.actionToggleWriteMode,),
             "Write-mode toggle is unavailable on this page."),
            (PageCapability.SLICE_PIN, (self.actionPinSliceCut,),
             "Slice pinning is unavailable on this page."),
        )
        for capability, actions, reason in rows:
            self._set_capability_actions(
                actions, capability in capabilities, reason)

    def _present_action_outcome(self, outcome):
        if isinstance(outcome, ActionRefused):
            self._host_services.status.show(outcome.reason, 5000)
        return outcome

    def _capability_absent(self):
        return self._present_action_outcome(
            ActionRefused(CAPABILITY_UNAVAILABLE))

    def _shortcut_run_pause(self):
        if PageCapability.RUN_CONTROL not in self.page_descriptor.capabilities:
            return self._capability_absent()
        return self._present_action_outcome(
            self.page_handle.run_control.run_pause())

    def _shortcut_stop(self):
        if PageCapability.RUN_CONTROL not in self.page_descriptor.capabilities:
            return self._capability_absent()
        return self._present_action_outcome(self.page_handle.run_control.stop())

    def _shortcut_toggle_write_mode(self):
        if PageCapability.WRITE_MODE_TOGGLE not in self.page_descriptor.capabilities:
            return self._capability_absent()
        return self._present_action_outcome(self.page_handle.write_mode.toggle())

    def _shortcut_pin_slice_cut(self):
        if PageCapability.SLICE_PIN not in self.page_descriptor.capabilities:
            return self._capability_absent()
        return self._present_action_outcome(self.page_handle.slice_pin.pin())

    def _shortcut_load_settings(self):
        if PageCapability.SETTINGS_PERSISTENCE not in self.page_descriptor.capabilities:
            return self._capability_absent()
        return self._present_action_outcome(self.page_handle.settings_io.load())

    def _shortcut_save_settings(self):
        if PageCapability.SETTINGS_PERSISTENCE not in self.page_descriptor.capabilities:
            return self._capability_absent()
        return self._present_action_outcome(self.page_handle.settings_io.save())

    def _apply_appearance(
        self,
        *,
        theme=None,
        font_scale=None,
        accent_color=None,
        spacing=None,
        controls_card_corners=None,
    ):
        """Persist one appearance change and apply the whole look ONCE.

        Whichever value changed, the other three are read back from settings
        and all four go into one ``apply_theme`` call.  A theme or font change
        therefore cannot reset the chosen toggle colour or spacing tier.
        """
        settings = _app_settings()
        if theme is not None:
            theme = theme if theme in ("dark", "light") else "dark"
            settings.setValue("theme", theme)
        else:
            theme = _resolve_theme(settings)
        if font_scale is not None:
            # Only ever persist an exact known tier: a malformed write would
            # otherwise be read back forever as a broken preference.
            font_scale = normalize_font_scale(font_scale)
            settings.setValue(FONT_SCALE_SETTINGS_KEY, font_scale)
        else:
            font_scale = resolve_font_scale(settings)
        if accent_color is not None:
            accent_color = normalize_accent_color(accent_color)
            settings.setValue(ACCENT_COLOR_SETTINGS_KEY, accent_color)
        else:
            accent_color = resolve_accent_color(settings)
        if spacing is not None:
            spacing = normalize_spacing(spacing)
            settings.setValue(SPACING_SETTINGS_KEY, spacing)
        else:
            spacing = resolve_spacing(settings)
        if controls_card_corners is not None:
            controls_card_corners = normalize_controls_card_corners(
                controls_card_corners
            )
            settings.setValue(
                CONTROLS_CARD_CORNERS_SETTINGS_KEY,
                controls_card_corners,
            )
        else:
            controls_card_corners = resolve_controls_card_corners(settings)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            from xdart.gui.themes import apply_theme
            apply_theme(
                app,
                theme,
                font_scale=font_scale,
                accent_color=accent_color,
                spacing=spacing,
                controls_card_corners=controls_card_corners,
            )
        return (
            theme,
            font_scale,
            accent_color,
            spacing,
            controls_card_corners,
        )

    def _set_theme(self, name):
        """Apply theme ``name`` live and persist the choice."""
        self._apply_appearance(theme=name)

    def _set_rounded_corners(self, rounded):
        """Apply panel/container corner treatment live and persist it."""
        self._apply_appearance(controls_card_corners=rounded)

    def _set_application_font_size(self, scale):
        """Apply the application-wide font tier live and persist the choice."""
        self._apply_appearance(font_scale=scale)

    def _set_accent_color(self, choice):
        """Apply the selected-control accent live and persist the choice."""
        self._apply_appearance(accent_color=choice)

    def _set_spacing(self, choice):
        """Apply application spacing live and persist the choice."""
        self._apply_appearance(spacing=choice)

    def select_page(self, key):
        target = self.page_registry.get(PageKey(str(key)))
        if not isinstance(target, PageDescriptor):
            return ActionRefused(UNKNOWN_PAGE)
        if target.key == self.selected_page_key:
            return ActionCompleted(str(target.key))
        if self.page_descriptor.lifecycle is PageLifecycle.EXIT_ONLY:
            return ActionRefused(EXIT_ONLY_PAGE)
        if (PageCapability.RUN_ACTIVITY in self.page_descriptor.capabilities
                and self._page_run_active()):
            return ActionRefused(PAGE_ACTIVE)
        browser = self.page_handle.browser_directory
        directory = browser.directory if browser is not None else None
        project = self.page_handle.project_location
        location = project.location() if project is not None else None
        if self.page_descriptor.lifecycle is not PageLifecycle.RETAINED:
            receipt = self._close_page()
            if receipt.status is PageCleanup.PENDING:
                return ActionRefused(CLEANUP_PENDING)
            previous = self._page_handles.pop(self.selected_page_key)
            self._page_stack.removeWidget(previous.widget)
            previous.widget.deleteLater()
        self._mount_page(target)
        if location is not None and self.page_handle.project_location is not None:
            self.page_handle.project_location.inherit(location)
        if directory and self.page_handle.browser_directory is not None:
            self.page_handle.browser_directory.set_directory(directory)
        _app_settings().setValue("page.selected", str(target.key))
        return ActionCompleted(str(target.key))

    def _close_page(self):
        try:
            return self.page_handle.close()
        except Exception as exc:
            logger.exception("Selected page close failed")
            from xdart.gui.pages.values import CloseReceipt
            return CloseReceipt(PageCleanup.PENDING, f"close failed: {exc}")

    def open_page_mode(self, key, mode):
        """Open page ``key`` in processing ``mode`` (a mode chosen on another page's mode box, Codex
        audit G-F3): the page is selected as ``open_tool`` would, then asked for the mode through its
        own mode port; a refused selection or mode is reported and leaves the page as it was."""
        outcome = self.select_page(key)
        if (isinstance(outcome, ActionCompleted)
                and PageCapability.PROCESSING_MODE in self.page_descriptor.capabilities):
            outcome = self.page_handle.processing_mode.select(str(mode))
        return self._present_action_outcome(outcome)

    def open_tool(self, key):
        descriptor = self.page_registry.get(PageKey(str(key)))
        if isinstance(descriptor, PageDescriptor):
            return self._present_action_outcome(self.select_page(descriptor.key))
        if not isinstance(descriptor, ToolDescriptor):
            return ActionRefused(UNKNOWN_PAGE)
        handle = self._tool_handles.get(descriptor.key)
        if handle is None:
            try:
                services = self._host_services.for_page(descriptor.key)
                handle = descriptor.build(services, self)
                validate_tool_handle(descriptor, handle)
                if (
                    not isinstance(handle.widget, QtWidgets.QDialog)
                    or not handle.widget.isWindow()
                    or handle.widget.parent() is not self
                ):
                    raise TypeError(
                        "tool factory must return one parented top-level QDialog"
                    )
                handle.widget.setAttribute(
                    QtCore.Qt.WidgetAttribute.WA_DeleteOnClose,
                    False,
                )
                if not handle.widget.windowTitle():
                    handle.widget.setWindowTitle(descriptor.label)
                self._tool_handles[descriptor.key] = handle
            except Exception as exc:
                logger.exception("Tool %s construction failed", descriptor.key)
                self._host_services.status.show(
                    f"Could not open {descriptor.label}: {exc}", 8000
                )
                return ActionRefused(
                    f"tool construction failed: {descriptor.key}"
                )
        handle.widget.show()
        handle.widget.raise_()
        handle.widget.activateWindow()
        return ActionCompleted(str(descriptor.key))

    @staticmethod
    def _close_tool(key, handle):
        try:
            return handle.close()
        except Exception as exc:
            logger.exception("Tool %s close failed", key)
            from xdart.gui.pages.values import CloseReceipt
            return CloseReceipt(PageCleanup.PENDING, f"close failed: {exc}")

    def _close_page_and_tools(self):
        receipts = [
            self._close_tool(key, handle)
            for key, handle in tuple(self._page_handles.items())
        ]
        receipts.extend(
            self._close_tool(key, handle)
            for key, handle in tuple(self._tool_handles.items())
        )
        return receipts

    def closeEvent(self, event):
        self._update_generation += 1   # a pending update check or offer does nothing once closing starts
        if self._close_pending_since is None:
            self._close_pending_since = time.monotonic()
        if self._ends_process and self._close_deadline_thread is None:
            # Arm before any page/tool callback or logging: the GUI loop itself can be blocked by one.
            end_process, limit = self._end_process, _CLOSE_PENDING_LIMIT_S
            def expire():
                Event().wait(limit)
                end_process()
            self._close_deadline_thread = Thread(target=expire, name="xdart-close-deadline", daemon=True)
            self._close_deadline_thread.start()
        if not self._update_authorized:
            self._cancel_update_admission()
        receipts = self._close_page_and_tools()
        pending = [receipt for receipt in receipts if receipt.status is PageCleanup.PENDING]
        if pending:
            now = time.monotonic()
            if self._close_pending_since is None:
                self._close_pending_since = now
            if now - self._close_pending_since < _CLOSE_PENDING_LIMIT_S:
                event.ignore()
                self._close_accepted = False
                if not self._close_retry_scheduled:
                    self._close_retry_scheduled = True
                    QtCore.QTimer.singleShot(50, self._retry_close)
                return
            logger.warning("Closing although cleanup is still pending after %.0f s: %s", _CLOSE_PENDING_LIMIT_S,
                           "; ".join(str(receipt.detail) for receipt in pending))
        self._close_retry_scheduled = False
        self._close_pending_since = None
        self._close_accepted = True
        self._help_owner.shutdown()
        event.accept()
        if self._process_exit_requested and not (pending and self._ends_process):
            QtCore.QTimer.singleShot(0, self._terminate_process)

    @staticmethod
    def _end_process():
        """Quitting outlasted a pending cleanup: what it still holds could keep a normal exit waiting (a file on a
        share, a thread). Logging locks and stream flushes may be the blocked owner, so this path cannot wait on them."""
        os._exit(0)

    def _retry_close(self):
        self._close_retry_scheduled = False
        if not self._close_accepted:
            self.close()

    def _terminate_process(self):
        gc.collect()
        # os.killpg is POSIX-only; on Windows it raises AttributeError.
        if hasattr(os, "killpg"):
            try:
                os.killpg(os.getpid(), signal.SIGTERM)
            except ProcessLookupError:
                pass
        sys.exit(0)

    def exit(self):
        self._process_exit_requested = True
        self.close()

    def openFile(self):
        if PageCapability.OPEN_FOLDER not in self.page_descriptor.capabilities:
            return self._capability_absent()
        return self._present_action_outcome(
            self.page_handle.open_folder.request())


def _apply_cli_session_args(argv):
    """Parse ``-f``/``-n`` and point the session system at the right file via
    env vars BEFORE any widget loads its session.  Returns the argv (minus the
    consumed flags) to hand to Qt.

    ``xdart -f``      → fresh session (load nothing, persist nothing).
    ``xdart -n NAME`` → named saved session (NAME under ~/.xdart; the ``.json``
                        extension is forced if the user omits it).
    """
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(
        prog='xdart', description='xdart — SSRL XRD reduction GUI')
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '-f', '--fresh', action='store_true',
        help='start a fresh session (does not load or modify your saved session)')
    group.add_argument(
        '-n', '--session', metavar='NAME',
        help='start from a named saved session (NAME under ~/.xdart; '
             '.json is appended if omitted)')
    args, rest = parser.parse_known_args(argv[1:])
    if args.fresh:
        os.environ['XDART_SESSION_FRESH'] = '1'
    elif args.session:
        name = args.session
        if not name.lower().endswith('.json'):
            name += '.json'                  # force the .json extension
        p = Path(name)
        if not p.is_absolute() and p.parent == Path('.'):
            p = Path.home() / '.xdart' / name   # bare name -> ~/.xdart/
        os.environ['XDART_SESSION_FILE'] = str(p)
    return [argv[0], *rest]


def _start_gui(app, window_factory=None):
    """Apply the saved appearance, THEN build and show the main window.

    The order is the whole point of this function existing, so it is worth one
    place that owns it: pyqtgraph snapshots its config (plot backgrounds) at
    widget creation, and a widget built before ``QApplication.setFont`` keeps
    the platform default until something else forces a re-polish.  Both mean
    the saved theme AND the saved font tier must land before the first widget.

    Appearance failure must never stop the GUI from starting -- a user with a
    corrupt preferences file gets Qt's default look, not a dead launcher.
    """
    try:
        # Snapshot the platform baseline while the font is still pristine:
        # every tier is derived from it, and after the first apply it is gone.
        capture_application_baseline(app)
        from xdart.gui.themes import apply_theme
        settings = _app_settings()
        apply_theme(
            app,
            _resolve_theme(settings),
            resolve_font_scale(settings),
            accent_color=resolve_accent_color(settings),
            spacing=resolve_spacing(settings),
            controls_card_corners=resolve_controls_card_corners(settings),
        )
    except Exception:
        logger.exception("Failed to apply the saved appearance; using Qt default")
    mw = (window_factory or Main)()
    mw.show()
    return mw


def run():
    # Process-global state claimed HERE, at real GUI launch — never on import.
    # File logging FIRST: a windowless launch (the pythonw Start-menu
    # shortcut, pixi global) has no terminal, so everything below — the
    # faulthandler side-file fallback and any startup traceback — must land
    # in the rotating file, which exists for exactly this case.
    log_path = _install_file_log_handler()
    install_log_feed()  # the log panel's copy of what the file gets (Show log)
    if log_path is not None:
        logger.info("xdart logging to %s", log_path)
    # Python traceback on bus error / segfault (+ the SIGUSR1 stack dump).
    # Never raises: under pythonw sys.stderr is None and a bare
    # faulthandler.enable() would RuntimeError before the QApplication exists
    # (the v1.0.0/v1.0.1 Start-menu flash-and-close crash).
    _enable_faulthandler()
    # Hard-pin the Qt binding for pyqtgraph and export MPLBACKEND so child
    # processes (e.g. pyFAI-calib2) inherit the Qt6 backend.
    os.environ['PYQTGRAPH_QT_LIB'] = 'PySide6'
    os.environ['MPLBACKEND'] = 'QtAgg'
    # QtAgg to match pyqtgraph's binding; set before any pyplot figure exists.
    import matplotlib
    matplotlib.use('QtAgg')
    argv = _apply_cli_session_args(sys.argv)
    # Every window's OpenGL views in one shared group, set before the application exists as Qt requires: pyqtgraph
    # compiles each 3-D item's shader once, in the first window that draws it, so with a context of its own the next
    # window drew none of those items (a region window's Surface and its 3D Viewer: the second opened had no surface,
    # or no box and axes)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication(argv)
    # Performance monitoring from launch: XDART_PERF, or Config ▸ Debug ▸ Performance Monitoring remembered on (its
    # garbage-collection timing is registered only in the real app, and only while monitoring is on).
    if os.environ.get("XDART_PERF") or _app_settings().value("debug.performance", False, type=bool):
        set_performance_monitoring(True)
    # Install the keep-alive excepthook only when the GUI is actually launched —
    # never as an import-time side effect (importing this module must not hijack
    # the process-global sys.excepthook for tests / headless / embedding hosts).
    sys.excepthook = _xdart_excepthook
    update_note = _settle_update_at_startup()
    if update_note == "active":
        return  # this install's update helper still runs; a second xdart must not use the environment
    window = _start_gui(app)
    window._ends_process = True  # only the real app ends its process at the close time limit
    QtCore.QTimer.singleShot(0, window, lambda: window.start_startup_updates(update_note))
    app.exec()


main = run   # back-compat alias


if __name__ == '__main__':
    sys.exit(run())
