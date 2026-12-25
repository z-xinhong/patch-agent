"""Process-wide resource admission and single-use, session-bound Docker slots."""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock, Thread, Timer
from typing import TYPE_CHECKING

from minisweagent.run.utilities.workbench_lifecycle import check_cancelled
from minisweagent.run.utilities.workbench_workspace import RuntimeConfig

if TYPE_CHECKING:
    from minisweagent.run.utilities.workbench_session import Session
    from minisweagent.run.utilities.workbench_task import TaskRun


@dataclass
class WarmSlot:
    session: Session
    ready: Future
    expiry: Timer


class TaskScheduler:
    def __init__(self, max_workers: int, runtime: RuntimeConfig | None = None):
        if max_workers < 1:
            raise ValueError("max_workers must be positive.")
        self.max_workers = max_workers
        self.limits = runtime or RuntimeConfig()
        self._lock = Lock()
        self._waiting: dict[str, TaskRun] = {}
        self._active: dict[str, TaskRun] = {}
        self._warm: dict[str, WarmSlot] = {}
        self._loader = ThreadPoolExecutor(max_workers=max(1, self.limits.pool_size))
        self._counts: Counter = Counter()
        self._next_request = 0.0
        self._closed = False

    def _fits(self, sessions: list[Session]) -> bool:
        cpu, memory = self.limits.cpu_budget, self.limits.memory_budget_mb
        return (not cpu or sum(s.config.resources.cpus for s in sessions) <= cpu + 1e-9) and (
            not memory or sum(s.config.resources.memory_mb for s in sessions) <= memory
        )

    def can_admit(self, session: Session) -> bool:
        return not self._closed and self._fits([session])

    def check(self, session: Session) -> None:
        if self._closed:
            raise ValueError("调度器已关闭。")
        if not self.can_admit(session):
            raise ValueError("单任务资源申请超过调度器总预算。")

    def prewarm(self, session: Session) -> bool:
        with self._lock:
            if (self._closed or not session.sandbox or not session.workspace or session.running
                    or session.id in self._warm or len(self._warm) >= self.limits.pool_size):
                return False
            if not self._fits([session, *self._reserved()]):
                return False
            env = session.workspace.env
            env.reset_metrics()
            expiry = Timer(self.limits.pool_ttl_seconds, self.drop, args=(session.id,))
            expiry.daemon = True
            self._warm[session.id] = WarmSlot(session, self._loader.submit(env.ensure_ready), expiry)
            expiry.start()
            self._counts["prewarms"] += 1
            return True

    def wait_for_pool(self) -> None:
        with self._lock:
            futures = [slot.ready for slot in self._warm.values()]
        for future in futures:
            future.result()

    def _reserved(self) -> list[Session]:
        return [t.session for t in self._active.values()] + [s.session for s in self._warm.values()]

    def _take(self, session_id: str) -> bool:
        slot = self._warm.pop(session_id, None)
        if not slot:
            return False
        slot.expiry.cancel()
        if slot.ready.exception() is not None:
            self._counts["warm_failures"] += 1
            return False
        return True

    def _evict(self, session_id: str) -> None:
        slot = self._warm[session_id]
        if self._take(session_id):
            slot.session.workspace.env.release()
        self._counts["evictions"] += 1

    def drop(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._warm:
                self._evict(session_id)

    def submit(self, task: TaskRun) -> None:
        with self._lock:
            self.check(task.session)
            self._waiting[task.id] = task
            self._dispatch()
            if task.id in self._waiting and self.limits.queue_timeout_seconds:
                task.expiry = Timer(self.limits.queue_timeout_seconds, task.expire)
                task.expiry.daemon = True
                task.expiry.start()

    def _order(self) -> list[TaskRun]:
        return sorted(self._waiting.values(), key=lambda task: -task.priority)

    def _dispatch(self) -> None:
        while not self._closed and self._waiting and len(self._active) < self.max_workers:
            active = [item.session for item in self._active.values()]
            task = next((t for t in self._order() if self._fits([*active, t.session])), None)
            if task is None:
                break
            session = task.session
            slot = self._warm.pop(session.id, None)
            if slot:
                slot.expiry.cancel()
                task.preparation = slot.ready
            while self._warm and not self._fits([session, *self._reserved()]):
                self._evict(next(iter(self._warm)))
            if session.sandbox and not slot:
                session.workspace.env.reset_metrics()
            del self._waiting[task.id]
            if task.expiry:
                task.expiry.cancel()
            self._active[task.id] = task
            task.worker = Thread(target=self._run, args=(task,), name=f"task-{task.id[:8]}", daemon=True)
            task.worker.start()

    def _run(self, task: TaskRun) -> None:
        try:
            if task.session.sandbox:
                task.warm = task.preparation is not None and task.preparation.exception() is None
                with self._lock:
                    if task.preparation and not task.warm:
                        self._counts["warm_failures"] += 1
                    self._counts["hits" if task.warm else "misses"] += 1
            task.run()
        finally:
            with self._lock:
                del self._active[task.id]
                self._counts[task.status] += 1
                self._dispatch()

    def remove(self, task_id: str) -> bool:
        with self._lock:
            task = self._waiting.pop(task_id, None)
            if task:
                if task.expiry:
                    task.expiry.cancel()
                self._counts["removed"] += 1
                return True
            return False

    def throttle(self, task: TaskRun) -> None:
        if not self.limits.model_rpm:
            return
        while True:
            check_cancelled(task.cancel_event)
            limit = task.loop.config.wall_time_limit_seconds
            if limit and task.elapsed >= limit:
                task.check_budget()
            with self._lock:
                now = time.monotonic()
                delay = self._next_request - now
                if delay <= 0:
                    self._next_request = now + 60 / self.limits.model_rpm
                    return
            task.cancel_event.wait(min(0.2, delay))
            check_cancelled(task.cancel_event)

    def stats(self, task_id: str | None = None) -> dict:
        with self._lock:
            return {
                "max_workers": self.max_workers, "running": len(self._active), "queued": len(self._waiting),
                "position": self._order().index(self._waiting[task_id]) + 1 if task_id in self._waiting else None,
            }

    def metrics(self) -> dict:
        with self._lock:
            sessions = self._reserved()
            return {
                "reserved_cpu": sum(s.config.resources.cpus for s in sessions),
                "reserved_memory_mb": sum(s.config.resources.memory_mb for s in sessions),
                "warm": len(self._warm), "counts": dict(self._counts),
                "limits": self.limits.model_dump(),
                "waiting": [t.id for t in self._order()], "active": list(self._active),
            }

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            tasks = [*self._waiting.values(), *self._active.values()]
            idle = list(self._warm)
        for task in tasks:
            with task.session.condition:
                if task.session.current_task is task and task.session.running:
                    task.stop()
        for session_id in idle:
            self.drop(session_id)
        self._loader.shutdown()
        for task in tasks:
            if task.worker:
                task.worker.join(timeout=20)
