"""Prepare rank-local GDN state after the final sender notice."""
from concurrent.futures import ThreadPoolExecutor, CancelledError
import logging
import threading
import time

logger = logging.getLogger(__name__)


class EarlyGDNRestore:
    def __init__(self, codec):
        self.codec = codec
        self.fused = getattr(codec, "early_fused", False)
        self.lock = threading.Lock()
        self.jobs = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-gdn-restore")

    def reserve(self, room, slot):
        with self.lock:
            if room in self.jobs:
                raise RuntimeError(f"Duplicate early GDN reservation {room}")
            self.jobs[room] = (slot, None)

    def publish(self, room):
        with self.lock:
            job = self.jobs.get(room)
            if job is not None and job[1] is None:
                slot = job[0]
                self.jobs[room] = (slot, self.executor.submit(self._restore, slot, room, time.monotonic_ns()))

    def _restore(self, slot, room, submitted):
        start = time.monotonic_ns()
        try:
            self.codec.restore(slot, room)
        except BaseException:
            # A failed launch must not leave writes queued against a released slot.
            self.codec.stream.synchronize()
            raise
        end = time.monotonic_ns()
        if self.fused:
            logger.info("KVS_GDN_NOTICE room=%d queue_ns=%d restore_host_ns=%d", room, start-submitted, end-start)
        logger.info("QWEN_GDN_EARLY_DONE room=%d start_ns=%d done_ns=%d", room, start, end)
        return end

    def ready(self, room):
        with self.lock:
            job = self.jobs.get(room)
        if job is None:
            return None
        future = job[1]
        if future is None:
            if self.fused:
                raise RuntimeError("GDN success observed before final notice")
            return False
        if not self.fused and not future.done():
            return False
        # Called only on Success, after the full-page coverage check. Wait
        # outside the jobs mutex, saving a scheduler turn for a short residual.
        observed = time.monotonic_ns()
        end = future.result()
        if self.fused:
            logger.info("KVS_GDN_JOIN room=%d wait_ns=%d slack_ns=%d", room,
                        time.monotonic_ns()-observed, max(0, observed-end))
        logger.info("QWEN_GDN_EARLY_USED room=%d done_ns=%d observed_ns=%d", room, end, time.monotonic_ns())
        return True

    def cancel(self, room):
        with self.lock:
            job = self.jobs.pop(room, None)
        if job is None or job[1] is None:
            return
        future = job[1]
        future.cancel()
        try:
            future.result()
        except CancelledError:
            pass
        except Exception:
            logger.debug("Discarding failed GDN state for room %d", room, exc_info=True)
