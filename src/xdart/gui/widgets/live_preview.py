"""Shared Live preview lifecycle, foreground arbitration and view ownership."""

from dataclasses import dataclass, replace
from weakref import WeakSet

from pyqtgraph.Qt import QtCore

from xdart.gui.pages.operation_owner import OperationTerminalStatus
from xdart.gui.pages.values import PageCleanup
from xdart.gui.widgets.latest_request import LatestRequestOwner
from xrd_tools.analysis.live_preview import PreviewGroupObserver, PreviewProgress, RSMPreviewWork


_mounts = WeakSet()
_DISPLAY_RESERVE_BYTES = 64 * 1024 * 1024
_STAGING_RESERVE_BYTES = 512 * 1024 * 1024
_STATUS_TIP = ("Provisional preview from complete per-point detector files. The finished scan is processed and "
               "saved separately. A growing grid or changing hot-pixel mask can replay earlier points.")


@dataclass(frozen=True, slots=True)
class _Slice:
    epoch: object
    work: object
    target: object


@dataclass(frozen=True, slots=True)
class _Verify:
    request: _Slice
    snapshot: object
    verify_assets: object


@dataclass(frozen=True, slots=True)
class _RetiredGroup:
    identity: tuple
    members: tuple[str, ...]


class LivePreviewOwner(QtCore.QObject):
    """Drive one bounded science worker and accept snapshots through a fresh custody check."""

    def __init__(self, page, watcher, *, foreground, present, fallback):
        super().__init__(page)
        self._watcher = watcher
        self._foreground = foreground
        self._present = present
        self._fallback = fallback
        self._bar = page.run_bar
        self.preference = page.advanced.add_live_preview_setting()
        def open_advanced():
            if page.advanced_button.isEnabled():
                page.advanced_button.click()
                page.advanced.raise_()
                page.advanced.activateWindow()
                self.preference.setFocus()

        self._bar.mount_live_preview_option(open_advanced, self.preference.isChecked())
        self.preference.toggled.connect(self._bar.set_live_preview_enabled)
        self._requests = LatestRequestOwner(
            self._compute, self._computed, same=lambda left, right: left is right,
            parent=self, progress=self._slice_progress,
        )
        self._verification = LatestRequestOwner(
            self._verify, self._verified, same=lambda left, right: left is right, parent=self,
        )
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.poll_due)
        self._epoch = self._work = self._candidate = self._observation = None
        self._snapshot = self._saved = self._done_target = self._staged = None
        self._display_witness = None
        self._recheck_display = False
        self._staging_bytes = 0
        self._published_at = float("-inf")
        self._retired = {}
        self._ranks = {}
        self._activity = PreviewProgress()
        self._ownership_cancelled = False
        self._worker = self._requests.worker
        _mounts.add(self)

    @property
    def clock(self):
        return self._watcher.clock

    def settings(self):
        return {"enabled": self.preference.isChecked()}

    @staticmethod
    def settings_enabled(document):
        value = document.get("live_preview", {})
        if type(value) is not dict:
            raise ValueError("Live preview settings are malformed")
        enabled = value.get("enabled", True)
        if type(enabled) is not bool:
            raise ValueError("Live preview enabled must be a boolean")
        return enabled

    def apply_settings(self, enabled):
        self.preference.setChecked(enabled)

    @property
    def watching(self):
        return self._epoch is not None

    @property
    def working(self):
        return self._requests.running is not None or self._verification.running is not None

    @property
    def draining(self):
        return self._ownership_cancelled and self._work is not None

    @property
    def snapshot(self):
        return self._snapshot

    @property
    def retired_groups(self):
        return tuple(self._retired.values())

    @property
    def progress(self):
        progress = self._work.progress if self._work is not None else self._activity
        if self._observation is not None:
            observation = self._observation
            progress = replace(progress, captures=observation.captures, parser_opens=observation.parser_opens,
                               observation_sweeps=observation.observation_sweeps)
        if progress.replay_target is not None and self._candidate is not None:
            target = progress.replay_target
            watermark = len(self._candidate.points)
            if watermark > target:
                progress = replace(progress, pending_watermark=watermark)
        return progress

    def start(self, observer, science, *, rsm=False, image_axis="q_chi"):
        self._activity = PreviewProgress()
        self._observation = None
        self._retired.clear()
        self._ranks.clear()
        if not self.preference.isChecked():
            return
        if rsm:
            self._work = RSMPreviewWork(science)
        else:
            from xrd_tools.analysis.live_preview_stitch import StitchPreviewWork
            self._work = StitchPreviewWork(science, image_axis=image_axis)
        self._epoch = object()
        self._candidate = self._done_target = self._snapshot = self._staged = self._saved = None
        self._display_witness = None
        self._recheck_display = False
        self._published_at = float("-inf")
        self._ownership_cancelled = False
        observer.preview_observe = PreviewGroupObserver(observer.selection, observer.read_options,
                                                         observer.select_labels)
        self._timer.start()

    def observe(self, observation):
        if not self.watching or observation is None:
            return
        self._observation = observation
        # Session ranks: a consumed group leaves later listings, and readback latency must not redate it.
        self._ranks.update(observation.ranks)
        old = self._candidate
        candidate = observation.candidate
        if candidate is not None and candidate.identity not in self._retired:
            self._candidate = candidate
        else:
            self._candidate = None
        if self._snapshot is not None and self._candidate is not None:
            shown = self._snapshot
            if self._candidate.identity == shown.group_identity:
                if not shown.covered_by(self._candidate):
                    self._clear_snapshot(shown.group_identity)
                elif self._caught_up(self._candidate):
                    # Asset drift can occur while the detector has paused.
                    self._recheck_display = True
        if old is not None and (self._candidate is None or not self._candidate.points) and self._snapshot is not None:
            if self._snapshot.group_identity not in self._retired:
                self._clear_snapshot()
        self.poll_due()

    def _yield(self):
        return self._ownership_cancelled or any(mount._foreground() for mount in tuple(_mounts))

    def _display_room(self, snapshot):
        # The old and replacement projections can coexist while the view swaps.
        visible = sum(mount._snapshot.display_bytes for mount in tuple(_mounts)
                      if mount._snapshot is not None and mount._snapshot is not snapshot)
        return visible + snapshot.display_bytes <= _DISPLAY_RESERVE_BYTES

    def _retire_staging(self):
        self._staged = self._done_target = None
        if self.working:
            self._recheck_display |= self._display_witness is not None
            self._verification.release()
        else:
            self._recheck_display |= bool(self._staging_bytes and self._display_witness is not None)
            self._requests.forget()
            self._verification.forget()
            self._work.retire_staging()
            self._staging_bytes = 0

    def _admit_staging(self, target):
        charge = self._work.staging_bytes(target)
        other = sum(mount._staging_bytes for mount in tuple(_mounts) if mount is not self)
        if charge + other > _STAGING_RESERVE_BYTES:
            return False
        self._staging_bytes = charge
        return True

    def _caught_up(self, target):
        if self._done_target is None:
            return False
        prior, count, ended, waiting = self._done_target
        return (prior.identity == target.identity and ended == target.ended and count == len(target.points)
                and (waiting is None or waiting is self._observation) and target.contains_prefix(prior))

    def poll_due(self):
        if not self.watching:
            if not self.working:
                self._timer.stop()
                was_active = self._work is not None
                self._work = None
                self._staging_bytes = 0
                self._bar.set_live_preview_working(False)
                if was_active:
                    self._watcher._state_changed()
            return
        if self._yield():
            # A running slice owns its state until it yields. The detached
            # displayed projection keeps its separate reservation.
            self._retire_staging()
            return
        current = self._candidate
        if (self._staged is not None and self.clock() >= self._published_at + 2 and not self.working
                and self._display_room(self._staged.snapshot)):
            staged, self._staged = self._staged, None
            if staged.request.target.identity not in self._retired:
                self._verification.ask(staged)
                return
        if self._recheck_display and not self.working:
            self._recheck_display = False
            if self._display_witness is not None:
                self._verification.forget()
                self._verification.ask(self._display_witness)
                return
        if self.working or current is None or not current.points:
            if self.progress.replay_target is not None:
                self._status("Rebuilding preview")
            elif current is not None and not current.points:
                self._work.progress = replace(self._work.progress, waiting=True)
            return
        if self._caught_up(current):
            return
        if self._admit_staging(current):
            self._requests.ask(_Slice(self._epoch, self._work, current))
        else:
            self._status("Preview waiting for science memory")

    def _compute(self, request, cancel, progress):
        return request.work.run(request.target, cancel.is_set, self._yield, progress)

    def _slice_progress(self, request, update):
        if request.epoch is self._epoch:
            self._status(update.stage)

    def _refuse_preview(self, request, message):
        target = request.target
        request.work.invalidate(target.identity)
        # A failed input check needs a fresh observation before another attempt.
        self._done_target = target, len(target.points), target.ended, self._observation
        self._clear_snapshot(target.identity)
        self._status(message)
        return False

    def _computed(self, request, terminal):
        if request.epoch is not self._epoch or request.target.identity in self._retired:
            return False
        if terminal.status is not OperationTerminalStatus.RETURNED:
            return self._refuse_preview(request, "Preview waiting for verified data")
        snapshot = terminal.payload
        progress = request.work.progress
        if self._yield():
            self._retire_staging()
            return False
        if progress.waiting:
            self._done_target = (request.target, len(request.target.points), request.target.ended, self._observation)
        elif progress.replay_target is None and progress.included + progress.held + progress.excluded >= len(
                request.target.points):
            self._done_target = request.target, len(request.target.points), request.target.ended, None
        if snapshot is None:
            group = request.target.identity
            if progress.invalidated:
                self._clear_snapshot(group)
            elif progress.replay_target is None and not progress.included:
                # A replay can screen out everything, including a projection still waiting for display memory.
                covered = progress.held + progress.excluded
                staged = None if self._staged is None else self._staged.snapshot
                visible = self._snapshot
                if staged is not None and staged.group_identity == group and covered >= len(staged.input_prefix.points):
                    self._staged = None
                if visible is not None and visible.group_identity == group and covered >= len(visible.input_prefix.points):
                    self._clear_snapshot(group)
            self._status("Preview waiting for complete points" if progress.waiting else "Preview screening points")
            return False
        if snapshot is not self._snapshot:
            verification = _Verify(request, snapshot, request.work.kernel.asset_witness())
            if self.clock() >= self._published_at + 2 and self._display_room(snapshot):
                self._staged = None
                self._verification.ask(verification)
            else:
                self._staged = verification
                if not self._display_room(snapshot):
                    self._status("Preview waiting for display memory")
        return True

    @staticmethod
    def _verify(verification, cancel, _progress):
        try:
            verification.verify_assets()
            snapshot = verification.snapshot
            return snapshot.input_prefix.verifies(metadata=snapshot.metadata_prefix, cancelled=cancel.is_set)
        except (OSError, ValueError):
            return False

    def _verified(self, verification, terminal):
        request = verification.request
        rechecking_display = verification is self._display_witness
        if (request.epoch is not self._epoch
                or request.target.identity in self._retired and not rechecking_display):
            return False
        if terminal.status is not OperationTerminalStatus.RETURNED or terminal.payload is not True:
            return self._refuse_preview(request, "Preview waiting after an input change")
        snapshot = verification.snapshot
        if rechecking_display:
            return False
        current = self._candidate
        if current is None or (current.identity == snapshot.group_identity and not snapshot.covered_by(current)):
            # The watcher has already seen a newer revision than this verification.
            return False
        if snapshot is self._snapshot:
            return True
        if self._yield():
            self._retire_staging()
            return False
        if not self._display_room(snapshot):
            self._staged = verification
            self._status("Preview waiting for display memory")
            return False
        visible = self._snapshot
        if (visible is not None and visible.group_identity == snapshot.group_identity
                and len(snapshot.input_prefix.points) < len(visible.input_prefix.points)):
            # Reconstructing retired staging must catch up to the input the reserved view covers. A view of as much
            # input or more is newer science, even with fewer points shown (HOT-PIXEL-MASK-1229: a found mask).
            return False
        self._publish(verification)
        return True

    def _publish(self, verification):
        snapshot = verification.snapshot
        if snapshot.group_identity in self._retired:
            return
        visible = self._snapshot
        if visible is not None:
            # Rank arbitrates between groups. Within a group, a verified replay may remove the newest member's points.
            if snapshot.group_identity != visible.group_identity and snapshot.rank <= visible.rank:
                return
        elif self._saved is not None and snapshot.rank <= self._saved[0]:
            return
        try:
            self._present(snapshot)
        except (ValueError, TypeError) as error:
            self._status(f"Preview display refused: {error}")
            return
        self._snapshot = snapshot
        self._display_witness = verification
        self._recheck_display = False
        self._published_at = self.clock()
        point_count = len(snapshot.points)
        text = f"Provisional · scan {snapshot.points[-1][0]} · {point_count} points shown"
        if self.progress.held:
            text += f" · {self.progress.held} held"
        if snapshot.mask_pending:  # HOT-PIXEL-MASK-1229: a scan's mask is found once, from its first frames
            text += " · Hot/dead-pixel mask pending"
        elif any(mask.any() for mask in snapshot.member_masks.values()):
            text += " · Hot/dead pixels masked"
        self._status(text)

    def _status(self, text):
        self._bar.set_readiness_summary(text, ready=True, tooltip=f"{text}\n{_STATUS_TIP}", live=True)

    def consume(self, group, *, skipped=False):
        if not self.watching:
            return
        info = _RetiredGroup(group.identity, tuple(member.key for member in group.members))
        self._retired.setdefault(group.identity, info)
        if skipped:
            self._clear_snapshot(group.identity)
        if self._candidate is not None and self._candidate.identity == group.identity:
            self._candidate = None

    def settle(self, group):
        """Retire any overlay that survived until the accepted operation settled."""
        self._clear_snapshot(group.identity)

    def native_saved(self, group, path):
        """Register the saved fallback and answer whether native may select and paint it."""
        if not self.watching:
            return True
        rank = self._ranks.get(group.identity)
        if rank is None:
            rank = self._snapshot.rank if (self._snapshot is not None
                                           and self._snapshot.group_identity == group.identity) else (0, 0, 0)
        visible = self._snapshot
        replaces_preview = visible is not None and (
            visible.group_identity == group.identity or rank > visible.rank
        )
        newer_saved = self._saved is None or rank > self._saved[0]
        if newer_saved or (replaces_preview and rank == self._saved[0]):
            self._saved = rank, path
        if visible is None:
            return newer_saved
        if replaces_preview:
            self._snapshot = None
            self._display_witness = None
            self._staged = None
            self._verification.forget()
            return True
        return False

    def _clear_snapshot(self, group=None):
        if self._staged is not None and (group is None or self._staged.snapshot.group_identity == group):
            self._staged = None
        if self._snapshot is not None and (group is None or self._snapshot.group_identity == group):
            self._snapshot = None
            self._display_witness = None
            self._verification.forget()
            self._fallback(None if self._saved is None else self._saved[1])

    def stop(self, *, closing=False):
        self._epoch = self._candidate = self._observation = self._done_target = None
        self._ownership_cancelled = True
        self._requests.release()
        self._verification.release()
        if closing:
            self._snapshot = self._staged = None
            self._display_witness = None
        else:
            self._clear_snapshot()
        if self.working:
            self._bar.set_live_preview_working(True)
            self._timer.start()

    def shutdown(self):
        self.stop(closing=True)
        self._timer.stop()
        results = self._requests.shutdown(), self._verification.shutdown()
        receipt = next((result for result in results if result.status is not PageCleanup.CLEAN), results[0])
        if receipt.status is PageCleanup.CLEAN:
            self._work = None
            self._staging_bytes = 0
        return receipt
