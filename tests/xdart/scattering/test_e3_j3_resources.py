"""OS-level resource evidence for the mounted E3 public route."""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from threading import current_thread
import time
import weakref

import numpy as np
import psutil
from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.gui.tabs.scattering.adapters import (
    run_executor as executor_module,
)
from xdart.gui.tabs.scattering.adapters.source import (
    FilesystemSourceAdapter,
)
from xdart.gui.tabs.scattering.coordinator import ScatteringCoordinator
from xdart.gui.tabs.scattering.events import CleanupStatus
from xdart.gui.tabs.scattering.page import ScatteringWorkspace
from xdart.gui.tabs.scattering.state_machine import RunPhase
from xrd_tools.sources.image import TiffSeriesSource
from xrd_tools.integrate.calibration import load_detector_calibration
from tests.xdart.scattering._output_slots import written
import fabio.tifimage
from xrd_tools.core.staging import (
    browse_publication_max_items,
    live_record_store_max_items,
)
from xrd_tools.session import headless_scan as headless_scan_module
from xrd_tools.session.intent_store import RunIntentStore
from xrd_tools.session.run_configuration import (
    FrozenRunConfiguration,
    RunIntent,
)
from xrd_tools.sources.selection import image_series_spec

from tests.xdart.scattering import test_e2lv_live_display as lv_support
from tests.xdart.scattering.test_e2p_rapid_navigation import (
    _DISPLAY_LIMIT,
    _HEARTBEAT_MAX_LIMIT_S,
    _HEARTBEAT_P95_LIMIT_S,
    _TinyIntegrator,
    _TrackingExecutor,
    _TrackingRecordStore,
    _TrackingScanSession,
    _heartbeat,
    _wait,
)


# The current-owner gate includes the exact Nexus transaction/writer graph;
# the retired 160 MiB bound covered only the mounted display with a dropping
# sink.  Retain a fixed full-route ceiling with platform headroom.
_RSS_LIMIT_BYTES = 256 * 1024**2
_SHUTDOWN_LIMIT_S = 5.0
_J3_FRAME_COUNT = 651
_SHARED_SHAPE = (384, 384)


def test_j3_651_frame_os_rss_remains_bounded_at_public_mount(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDART_HEAVY_WINDOW", "16")
    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    selected = tmp_path / "rss_0001.tif"
    image = np.arange(int(np.prod(_SHARED_SHAPE)), dtype=np.uint32).reshape(_SHARED_SHAPE)
    fabio.tifimage.TifImage(data=image).write(str(selected))
    members = tuple(tmp_path / f"rss_{label:04d}.tif" for label in range(1, _J3_FRAME_COUNT + 1))
    for member in members[1:]:
        os.link(selected, member)
    del image
    poni = tmp_path / "rss.poni"
    poni.write_text(
        'poni_version: 2.1\nDetector: Detector\n'
        'Detector_config: {"pixel1":0.0001,"pixel2":0.0001,"max_shape":[384,384],"orientation":3}\n'
        'Distance: 0.1\nPoni1: 0.01\nPoni2: 0.01\n'
        'Rot1: 0\nRot2: 0\nRot3: 0\nWavelength: 1e-10\n'
    )
    output = tmp_path / "rss.nexus"
    source_lifecycle: list[tuple[str, str]] = []
    source_references: list[
        weakref.ReferenceType[TiffSeriesSource]
    ] = []
    plan_configurations: list[FrozenRunConfiguration] = []
    _TrackingRecordStore.instances.clear()
    _TrackingScanSession.references.clear()

    real_open_source = executor_module.open_source
    real_to_scan = TiffSeriesSource.to_scan
    def open_source(spec):
        source = real_open_source(spec)
        assert type(source) is TiffSeriesSource
        source_lifecycle.append(("construct", current_thread().name))
        source_references.append(weakref.ref(source))
        return source
    def to_scan(source, **kwargs):
        source_lifecycle.append(("to_scan", current_thread().name))
        return real_to_scan(source, **kwargs)
    monkeypatch.setattr(executor_module, "open_source", open_source)
    monkeypatch.setattr(TiffSeriesSource, "to_scan", to_scan)
    monkeypatch.setattr(TiffSeriesSource, "close", lambda source: source_lifecycle.append(
        ("close", current_thread().name)), raising=False)
    real_integrator = executor_module.poni_to_integrator
    # This oracle bounds frame/owner retention, not first-import font and
    # scientific-library caches. Initialize the real calibration dependency
    # before the RSS baseline; Run still constructs its own integrator below.
    real_integrator(load_detector_calibration(poni))
    # Since 15250a49 the Int source-energy binder builds the run's integrator.
    from xrd_tools.integrate import calibration as calibration_module
    monkeypatch.setattr(calibration_module, "detector_calibration_to_integrator",
                        lambda calibration: _TinyIntegrator(real_integrator(calibration)))
    native_plan = executor_module.native_int_reduction_plan

    def observed_plan(configuration, **options):
        assert type(configuration) is FrozenRunConfiguration
        plan_configurations.append(configuration)
        # An ordinary Run asks the translation to declare its companion maps, and (since 15250a49)
        # passes the run's energy selection and (since 2b5749fe) the target's GI binding: None for a new
        # output, which binds afresh.
        assert options["companion_modes_2d"] is True
        assert options["gi_binding"] is None
        assert set(options) == {"companion_modes_2d", "energy_selection", "gi_binding"}
        plan = native_plan(configuration, **options)
        assert plan.integration_1d is not None
        assert plan.integration_1d.npt == 2
        assert plan.integration_2d is None
        return plan

    monkeypatch.setattr(
        executor_module, "native_int_reduction_plan", observed_plan,
    )
    monkeypatch.setattr(
        executor_module, "FrameRecordStore", _TrackingRecordStore
    )
    monkeypatch.setattr(
        headless_scan_module, "ScanSession", _TrackingScanSession
    )

    intent = RunIntent(
        source_spec=image_series_spec(selected),
        poni_file=str(poni),
        project_root=str(tmp_path),
        save_path=str(output),
        processing_mode="Int 1D",
        output_mode="Overwrite",
        max_cores=1,
        bai_1d_args={"npt": 2},
        bai_2d_args={},
    )
    output = written(output, "Int 1D")
    lifecycle = ScatteringCoordinator()
    executor = _TrackingExecutor()
    page = ScatteringWorkspace(
        intents=RunIntentStore(intent),
        lifecycle=lifecycle,
        sources=FilesystemSourceAdapter(),
        executor=executor,
    )
    shell, controller = lv_support._mounted(page)
    process = psutil.Process(os.getpid())
    heartbeat_timer = QtCore.QTimer(page)
    rss_timer = QtCore.QTimer(page)
    rss_timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
    rss_timer.setInterval(5)
    rss_samples: list[int] = []

    def sample_rss() -> None:
        rss_samples.append(process.memory_info().rss)

    rss_timer.timeout.connect(sample_rss)
    page.show()
    qapp.processEvents()
    _wait(qapp, lambda: shell.run_controls.startButton.isEnabled())
    gc.collect()
    qapp.processEvents()
    baseline_rss = process.memory_info().rss
    rss_samples.append(baseline_rss)
    lateness, heartbeat_slot = _heartbeat(heartbeat_timer)
    del heartbeat_slot
    run = None
    terminal = None
    try:
        heartbeat_timer.start()
        rss_timer.start()
        started = time.perf_counter()
        shell.run_controls.startButton.click()
        _wait(
            qapp,
            lambda: (
                lifecycle.phase is RunPhase.IDLE
                and len(executor.delivered_labels) == _J3_FRAME_COUNT
            ),
            timeout=60.0,
            diagnostic=lambda: (
                f"phase={lifecycle.phase.value}; "
                f"delivered={len(executor.delivered_labels)}; "
                f"{lv_support._shell_diagnostic(shell, lifecycle)}"
            ),
        )
        qapp.processEvents()
        elapsed = time.perf_counter() - started

        identity = controller.run_identity
        assert identity is not None
        run = executor._exact_run(identity)
        assert run is not None
        assert run.worker is not None and not run.worker.is_alive()
        # The preview worker clears itself after its last queued read, which can finish just after the Run is idle
        # on a slow runner (nightly #184: still alive at this line); a worker that never retires still fails here.
        retire_by = time.monotonic() + 10.0
        while run.display.hydration_thread is not None and time.monotonic() < retire_by:
            qapp.processEvents()
            time.sleep(0.01)
        assert run.display.hydration_thread is None
        qapp.processEvents()
        heartbeat_timer.stop()
        rss_timer.stop()
        sample_rss()
        gc.collect()
        qapp.processEvents()
        run_terminal_rss = process.memory_info().rss
        rss_samples.append(run_terminal_rss)
        run_terminal_delta = run_terminal_rss - baseline_rss
        peak_rss = max(rss_samples)
        peak_delta = peak_rss - baseline_rss
        assert executor.delivered_labels == list(
            range(1, _J3_FRAME_COUNT + 1)
        )
        assert executor.publication_peak <= _DISPLAY_LIMIT
        residency = run.display.residency_snapshot()
        assert len(run.resource_facts) == 1
        fact = run.resource_facts[0]
        assert residency.limits.heavy == fact.effective_display_count
        assert (
            residency.limits.live
            == live_record_store_max_items(2)
        )
        assert (
            residency.limits.browse
            == browse_publication_max_items(2)
        )

        records = _TrackingRecordStore.instances
        assert len(records) == 1
        scientific_records = records[0]
        assert len(run.display.artifacts) == 1
        artifact_owner = next(iter(run.display.artifacts.values()))
        assert artifact_owner.records is scientific_records
        assert artifact_owner.publications.labels() == tuple(
            range(1, _J3_FRAME_COUNT + 1)
        )
        allocation = artifact_owner.publications.allocation
        assert allocation is not None
        assert fact.granted_staging_count == allocation.staging_items
        assert fact.granted_record_heavy_count == allocation.record_heavy_items
        assert (
            fact.granted_publication_heavy_count
            == allocation.publication_heavy_items
        )
        assert scientific_records.item_peak <= allocation.record_items
        # J3 exercises the full large-frame/checkpoint transient route: its
        # array-bearing record population must stay within the exact staging
        # grant, while the RSS ceiling below covers every resource category.
        transient_heavy_bound = allocation.record_items
        assert scientific_records.heavy_peak <= transient_heavy_bound
        assert scientific_records._heavy_labels == []
        publication_heavy = artifact_owner.publications.heavy_labels()
        assert len(publication_heavy) == min(
            _J3_FRAME_COUNT,
            fact.granted_publication_heavy_count,
        )
        assert residency.heavy == len(publication_heavy)
        record_peak = scientific_records.item_peak
        transient_record_array_peak = scientific_records.heavy_peak
        light_publication_count = len(
            artifact_owner.publications.labels()
        )
        assert len(plan_configurations) == 1
        assert len(source_references) == 1
        assert len(_TrackingScanSession.references) == 1
        session_references = tuple(_TrackingScanSession.references)
        assert executor.terminal_owners(identity) == (
            True,
            CleanupStatus.CLEANED,
            None,
            None,
            None,
            _DISPLAY_LIMIT,
        )
        assert source_lifecycle == [
            ("construct", "scattering-standard"),
            ("to_scan", "scattering-standard"),
            ("close", "scattering-standard"),
        ]
        assert output.is_file()
        assert output.stat().st_size > 0

        ordered = sorted(lateness)
        assert len(ordered) >= 8
        assert all(
            math.isfinite(value) and value >= 0.0
            for value in ordered
        )
        p95 = ordered[
            min(len(ordered) - 1, int(0.95 * len(ordered)))
        ]
        maximum = ordered[-1]
        assert p95 < _HEARTBEAT_P95_LIMIT_S
        assert maximum < _HEARTBEAT_MAX_LIMIT_S
        assert peak_delta < _RSS_LIMIT_BYTES
        assert run_terminal_delta < _RSS_LIMIT_BYTES

        shutdown_started = time.perf_counter()
        terminal = page.close_workspace()
        shutdown_deadline = shutdown_started + _SHUTDOWN_LIMIT_S
        while (
            terminal.cleanup_status is not CleanupStatus.CLEANED
            and time.perf_counter() < shutdown_deadline
        ):
            qapp.processEvents()
            time.sleep(0.005)
            terminal = page.close_workspace()
        duplicate = page.close_workspace()
        shutdown_elapsed = time.perf_counter() - shutdown_started
        assert terminal is duplicate
        assert terminal.cleanup_status is CleanupStatus.CLEANED
        assert terminal.cleanup_identity is identity
        assert lifecycle.closed is True
        _TrackingRecordStore.instances.clear()
        del scientific_records
        del artifact_owner
        del publication_heavy
        del records
        # The real scan's frame loaders bind its source. Drop the test's
        # retained run reference before checking that the owner released it.
        run = None
        gc.collect()
        qapp.processEvents()
        post_close_rss = process.memory_info().rss
        post_close_delta = post_close_rss - baseline_rss
        assert shutdown_elapsed < _SHUTDOWN_LIMIT_S
        assert post_close_delta < _RSS_LIMIT_BYTES
        assert all(
            reference() is None for reference in source_references
        )
        assert all(
            reference() is None
            for reference in session_references
        )

        (tmp_path / "j3-resource-evidence.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "session_file": os.environ["XDART_SESSION_FILE"],
                    "frames": _J3_FRAME_COUNT,
                    "shared_source_bytes": int(
                        np.prod(_SHARED_SHAPE)
                        * np.dtype(np.uint32).itemsize
                    ),
                    "rss_baseline_bytes": baseline_rss,
                    "rss_peak_bytes": peak_rss,
                    "rss_run_terminal_bytes": run_terminal_rss,
                    "rss_post_close_bytes": post_close_rss,
                    "rss_peak_delta_bytes": peak_delta,
                    "rss_run_terminal_delta_bytes": run_terminal_delta,
                    "rss_post_close_delta_bytes": post_close_delta,
                    "rss_limit_bytes": _RSS_LIMIT_BYTES,
                    "rss_samples": len(rss_samples),
                    "heartbeat_count": len(ordered),
                    "heartbeat_p95_lateness_s": p95,
                    "heartbeat_max_lateness_s": maximum,
                    "publication_peak": executor.publication_peak,
                    "record_peak": record_peak,
                    "transient_record_array_peak": (
                        transient_record_array_peak
                    ),
                    "transient_record_array_bound": transient_heavy_bound,
                    "light_publication_count": light_publication_count,
                    "delivery_wall_s": elapsed,
                    "shutdown_wall_s": shutdown_elapsed,
                    "shutdown_limit_s": _SHUTDOWN_LIMIT_S,
                    "cleanup_status": terminal.cleanup_status.value,
                },
                indent=2,
                sort_keys=True,
            )
        )
    finally:
        heartbeat_timer.stop()
        rss_timer.stop()
        page.close_workspace()
        page.close()
        page.deleteLater()
        qapp.processEvents()
        _TrackingRecordStore.instances.clear()
        _TrackingScanSession.references.clear()
