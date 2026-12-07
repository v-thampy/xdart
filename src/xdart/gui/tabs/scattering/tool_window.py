"""A tool window's body, beside ``FitView``: its options in a column on the left, its displays on the right.

NEXT-128-WINDOW-POLISH lifted this from the Phase Analysis window (PHASE-ANALYSIS-128) so that the Peak Fitter mounts
the same split (the maintainer, 2026-11-02: "make it like the phase analysis window (ss2) - controls on the left, plots
on the right"). The options column is Int's controls column (``_HugWidthScrollArea``): it scrolls vertically and is
never narrower than its widest row, so the splitter shrinks the plots, never the options, and every "?" stays in view
("when it opens the left panel with the controls is not fully expanded - the question marks are hidden"). The
displays stack in a vertical splitter, and each pane scrolls on its own when the window is small.

The options column keeps one label column (NEXT-128-WINDOW-POLISH item 14: the maintainer's "the spacing between the
labels and the input boxes is inconsistent ... same in the Peak Fitting window", his "Whole panel (Recommended)"): every
box starts at one x, set by the column's longest label, measured again as rows are added and as fonts and styles
change. ``set_options_locked`` locks every card's rows while a window's Fit all runs (his "Lock during a run
(Recommended)"), each card's header, and its "?", staying usable.

The window opens with its first option focused (NEXT-129-SMALL-FIXES item 5: it opened with the options column itself
focused, and a "?" as its default button). Only the first show gives it, and only when the window has focused
nothing itself, so a raised window keeps the focus its user left. Return and Escape keep their one owner,
``RetainedDialogKeyPolicy``.
"""

from __future__ import annotations

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from xdart.gui.widgets.controls_panel import align_row_labels

from .workspace_shell import _HugWidthScrollArea

#: the opening size (the maintainer, after the Phase Analysis mockup: "the window can be wider. 1400x1200 is also
#: fine"), within the screen, and the options column's share of the width (at least its widest row)
OPENING_SIZE = (1400, 1200)
OPTIONS_WIDTH = 440

_WIDTH_TIP = "Drag to share the width between the options and the plots."
#: the options column's events that may change a label's width or add a row: its label column is measured again
_REALIGN = (QtCore.QEvent.Type.Show, QtCore.QEvent.Type.LayoutRequest, QtCore.QEvent.Type.FontChange,
            QtCore.QEvent.Type.StyleChange)
_HEIGHT_TIP = "Drag to share the height between the fit, the trend and the table."


def fit_to_screen(window: QtWidgets.QWidget, size: tuple[int, int]) -> tuple[int, int]:
    """Resize ``window`` to ``size`` within 95 % of its screen's available area, as a tool window opens; the width and
    height asked for."""
    screen = window.screen() or QtGui.QGuiApplication.primaryScreen()
    available = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, *size)
    width = min(size[0], int(.95 * available.width()))
    height = min(size[1], int(.95 * available.height()))
    window.resize(width, height)
    return width, height


class ToolWindowSplit(QtWidgets.QSplitter):
    """The options (``add_card``) left of the displays (``add_display``); ``open`` sizes its window. ``name`` prefixes
    the panes' object names (``{name}Controls``, ``{name}Displays``)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None, *, name: str) -> None:
        super().__init__(QtCore.Qt.Orientation.Horizontal, parent)
        self.setObjectName(f"{name}Split")
        self.setChildrenCollapsible(False)
        self.controls = _HugWidthScrollArea(self)
        self.controls.setObjectName(f"{name}Controls")
        self.controls.setWidgetResizable(True)
        column = QtWidgets.QWidget(self.controls)
        # the cards keep their natural height and the pane scrolls: a short window never squeezes a list
        column.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Minimum)
        self._cards = QtWidgets.QVBoxLayout(column)
        self._cards.setContentsMargins(0, 0, 6, 0)
        self._cards.addStretch(1)
        self.controls.setWidget(column)
        self._column, self._card_widgets = column, []
        self._first_focus_given = False
        column.installEventFilter(self)
        area = QtWidgets.QScrollArea(self)
        area.setObjectName(f"{name}Displays")
        area.setWidgetResizable(True)
        self.displays = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical, area)
        self.displays.setChildrenCollapsible(False)
        area.setWidget(self.displays)
        self.addWidget(self.controls)
        self.addWidget(area)
        self.setStretchFactor(0, 2)
        self.setStretchFactor(1, 5)
        self.handle(1).setToolTip(_WIDTH_TIP)

    def add_card(self, widget: QtWidgets.QWidget, *, locks: bool = True, at: int | None = None) -> None:
        """A card (or row) at the end of the options column, above its closing stretch, or at position ``at`` among
        the cards (0: the top; RSM-FIT-WINDOWS-UI-1229 A1, a window's own card above the tool's). ``locks=False``: a
        results display (a region fit window's table and trend), which ``set_options_locked`` leaves usable mid-run."""
        end = self._cards.count() - 1
        self._cards.insertWidget(end if at is None else max(0, min(int(at), end)), widget)
        if locks:
            self._card_widgets.append(widget)
        self.align_labels()

    def align_labels(self) -> int:
        """Line up every box of the options column after one label column (``align_row_labels``); its width."""
        return align_row_labels(self._column)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._column and event.type() in _REALIGN:
            self.align_labels()
            if event.type() == QtCore.QEvent.Type.Show and not self._first_focus_given:
                self._first_focus_given = True  # the first show only: a raised window keeps its user's focus
                focus, first = self.window().focusWidget(), self.first_option()
                if first is not None and (focus is None or focus is self.controls):
                    first.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        return super().eventFilter(watched, event)

    def first_option(self) -> QtWidgets.QWidget | None:
        """The options column's first option: in its window's Tab order, the first widget inside the column that takes
        keyboard focus, is shown (within its window) and enabled, and is not a section's "?"."""
        from xdart.gui.widgets.context_help import _help_action
        window = widget = self.window()
        while (widget := widget.nextInFocusChain()) is not window:
            if (self._column.isAncestorOf(widget) and widget.focusPolicy() & QtCore.Qt.FocusPolicy.TabFocus
                    and widget.isVisibleTo(window) and widget.isEnabled() and not _help_action(widget)):
                return widget
        return None

    def set_options_locked(self, locked: bool) -> None:
        """Lock (or unlock) every card's rows: a card's body, or a bare row, is disabled, so its header and "?" stay
        usable, and unlocking gives each row back the state its window gave it (Qt keeps a row disabled on its own)."""
        for card in self._card_widgets:
            body = getattr(card, "body", None)
            (card if body is None else body).setEnabled(not locked)

    def add_display(self, widget: QtWidgets.QWidget, stretch: int) -> None:
        """A display below the others, taking ``stretch`` shares of the height as the window grows."""
        self.displays.addWidget(widget)
        index = self.displays.indexOf(widget)
        self.displays.setStretchFactor(index, stretch)
        if index:
            self.displays.handle(index).setToolTip(_HEIGHT_TIP)

    def open(self, window: QtWidgets.QWidget, heights: tuple[int, ...] = ()) -> None:
        """Size ``window`` to the opening size within its screen and share it: the options their width (never below
        their widest row: the column's own minimum), the displays the rest, each display its ``heights``."""
        width, _height = fit_to_screen(window, OPENING_SIZE)
        options = max(min(OPTIONS_WIDTH, width // 2), self.controls.minimumSizeHint().width())
        self.setSizes([options, max(1, window.width() - options)])
        if heights:
            self.displays.setSizes(list(heights))
