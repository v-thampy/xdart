"""Workflow-specific analysis launchers for the E3 browser column."""

from __future__ import annotations

from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.themes.spacing import current_spacing_tokens

from .external_tools import (
    ExternalToolAvailability,
    ExternalToolsProjection,
    unavailable_external_tools,
)
from .shell_values import ShellCommand, ShellCommandKind

#: The Tools button that opens the Phase Analysis window (PHASE-ANALYSIS-128): it replaced Phase Fitting and
#: Reference Phases, one list for the plots' reference phases and the fit.
PHASE_ANALYSIS_TOOLTIP = ("Phase Analysis: draw reference lines and detector rings for calibrants, CIF phases and "
                          "lattices, and fit the checked CIF and lattice phases to the displayed pattern, with every "
                          "option of the phase-fitting notebook.")


#: The Tools button that opens ROI Statistics (NEXT-1217-EIGER-SOURCES): it opens on the browsed scan.
ROI_STATISTICS_TOOLTIP = ("ROI Statistics: plot a scan's metadata and rectangular-ROI statistics over its raw frames. "
                          "It opens on the scan or file selected in the Data Browser (in the 2D Viewer too: an Eiger "
                          "master, a NeXus stack or a TIFF); choose another file or folder in the window. A stack "
                          "without metadata opens straight in the ROI picker.")


class ToolsView(QtWidgets.QFrame):
    commandRequested = QtCore.Signal(object)

    #: Int's analysis launchers: (label, command value[, tooltip])
    _TOOLS = (
        ("∧ Peak Fitting", "peak_fitting"),
        ("≈ Phase Analysis", "phase_analysis", PHASE_ANALYSIS_TOOLTIP),
        ("▣ ROI Statistics", "roi_statistics", ROI_STATISTICS_TOOLTIP),
    )
    #: The silx HDF5 viewer stays here; NeXpy opens on a double-click in the Data Browser instead
    #: (NEXT-1212-NEXPY-DOUBLE-CLICK, maintainer 2026-11-17: "remove the open in Nexpy shortcut in tools").
    _EXTERNAL_VIEWERS = (
        ("▦ silx HDF5 Viewer…", "silx_h5viewer"),
    )

    def __init__(self, parent: QtWidgets.QWidget | None = None, *,
                 page_tools: tuple[tuple[str, str, str], ...] | None = None,
                 external_viewers: bool = True) -> None:
        super().__init__(parent)
        self.setObjectName("e3ToolsView")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tool_scroll = QtWidgets.QScrollArea()
        self.tool_scroll.setObjectName("e3ToolsScroll")
        self.tool_scroll.setWidgetResizable(True)
        self.tool_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.tool_scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.tool_scroll.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.tool_scroll.setMinimumHeight(0)
        self.tool_content = QtWidgets.QWidget()
        self.tool_content.setObjectName("e3ToolsContent")
        tools_layout = QtWidgets.QVBoxLayout(self.tool_content)
        self._tools_layout = tools_layout
        self._tool_buttons: dict[str, QtWidgets.QPushButton] = {}
        for label, value, *tooltip in self._TOOLS if page_tools is None else ():
            button = QtWidgets.QPushButton(label)
            button.setObjectName(f"e3Tool_{value}")
            if tooltip:
                button.setToolTip(tooltip[0])
            button.clicked.connect(
                lambda _checked=False, target=value: self.commandRequested.emit(
                    ShellCommand(ShellCommandKind.LAUNCH_TOOL, target)
                )
            )
            tools_layout.addWidget(button)
            self._tool_buttons[value] = button
        for name, label, tooltip in page_tools or ():
            button = QtWidgets.QPushButton(label)
            button.setObjectName(f"e3Tool_{name}")
            button.setToolTip(tooltip)
            button.clicked.connect(
                lambda _checked=False, target=name: self.commandRequested.emit(
                    ShellCommand(ShellCommandKind.PAGE_TOOL, target)
                )
            )
            tools_layout.addWidget(button)
            self._tool_buttons[name] = button
        for label, value in self._EXTERNAL_VIEWERS if external_viewers else ():
            button = QtWidgets.QPushButton(label)
            button.setObjectName(f"e3Tool_{value}")
            button.clicked.connect(
                lambda _checked=False, target=value: self.commandRequested.emit(
                    ShellCommand(
                        ShellCommandKind.LAUNCH_EXTERNAL_VIEWER, target
                    )
                )
            )
            tools_layout.addWidget(button)
            self._tool_buttons[value] = button
        self.tool_scroll.setWidget(self.tool_content)
        layout.addWidget(self.tool_scroll)
        self._natural_height: int | None = None
        self._refit_timer = QtCore.QTimer(self.tool_content)
        self._refit_timer.setSingleShot(True)
        self._refit_timer.timeout.connect(self._refit_height)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Maximum,
        )
        self._apply_spacing()
        if external_viewers:
            self.reconcile_external(unavailable_external_tools())

    def page_tool(self, name: str) -> QtWidgets.QPushButton:
        """A mounted page tool, for the page's capability/readiness projection."""
        return self._tool_buttons[name]

    def reconcile_external(self, projection: ExternalToolsProjection) -> None:
        if type(projection) is not ExternalToolsProjection:
            raise TypeError("external viewer projection must be exact")
        for status in projection.tools:
            self.reconcile_external_tool(status)

    def reconcile_external_tool(
        self, status: ExternalToolAvailability,
    ) -> None:
        if type(status) is not ExternalToolAvailability:
            raise TypeError("external viewer availability must be exact")
        button = self._tool_buttons.get(status.tool.value)
        if button is None and all(value != status.tool.value for _label, value in self._EXTERNAL_VIEWERS):
            return  # a viewer with no button here (NeXpy opens on a Data Browser double-click)
        if button is None:
            raise RuntimeError("external viewer button inventory changed")
        button.setEnabled(status.enabled)
        button.setToolTip(status.reason)

    def sizeHint(self) -> QtCore.QSize:
        hint = super().sizeHint()
        if self._natural_height is not None:
            hint.setHeight(self._natural_height)
        return hint

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if (
            event.type()
            in {QtCore.QEvent.Type.StyleChange, QtCore.QEvent.Type.FontChange}
            and hasattr(self, "_tools_layout")
        ):
            self._apply_spacing()

    def _apply_spacing(self) -> None:
        tokens = current_spacing_tokens()
        self._tools_layout.setContentsMargins(
            tokens.panel_margin,
            tokens.tools_vertical_margin,
            tokens.panel_margin,
            tokens.tools_vertical_margin,
        )
        self._tools_layout.setSpacing(tokens.tools_gap)
        self._tools_layout.invalidate()
        self._refit_timer.start(0)

    def _refit_height(self) -> None:
        content_height = self.tool_content.sizeHint().height()
        self.tool_content.setMinimumHeight(content_height)
        # Account for both the scroll viewport chrome and this outer QFrame.
        # The old maximum used only ``content_height`` and therefore allocated
        # four pixels less than the content actually needed under the app QSS;
        # Qt correctly introduced an otherwise needless inner scrollbar.
        viewport_chrome = max(
            0,
            self.tool_scroll.height()
            - self.tool_scroll.viewport().height(),
        )
        outer_chrome = max(
            0,
            self.height() - self.contentsRect().height(),
        )
        self._natural_height = (
            content_height + viewport_chrome + outer_chrome
        )
        self.setMaximumHeight(self._natural_height)
        self.updateGeometry()


class BrowserToolsColumn(QtWidgets.QFrame):
    """Int's browser above its scrollable analysis tools, shared by native pages."""

    def __init__(self, browser: QtWidgets.QWidget, tools: ToolsView) -> None:
        super().__init__()
        self.setObjectName("e3BrowserColumn")
        self.setMinimumWidth(255)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(browser, 1)
        layout.addWidget(tools, 0)


__all__ = ["BrowserToolsColumn", "ToolsView"]
