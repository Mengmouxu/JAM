"""Interruptible ownership of subprocess groups used by evaluation managers."""
from contextlib import contextmanager
import os
import signal
import subprocess
import sys
import threading
import time

_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


@contextmanager
def _signal_handlers(handler):
    previous = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for signum in _SIGNALS:
                previous[signum] = signal.signal(signum, handler)
        yield
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)


def _interrupt(signum, _frame):
    raise KeyboardInterrupt(f"Evaluation interrupted by {signal.Signals(signum).name}")


def interrupt_signals():
    return _signal_handlers(_interrupt)


@contextmanager
def _defer_interrupts():
    pending = []
    with _signal_handlers(lambda signum, _frame: pending.append(signum)):
        yield
    if pending:
        _interrupt(pending[0], None)


class ProcessGroups:
    """Own only the sessions started here, with one deadline per shutdown."""

    def __init__(self, *, grace=5, kill_grace=2):
        self.grace = grace
        self.kill_grace = kill_grace
        self._processes = set()
        self._lock = threading.Lock()
        self._closed = False

    def start(self, *args, **kwargs):
        with _defer_interrupts(), self._lock:
            if self._closed:
                raise RuntimeError("Evaluation process group shutdown has started")
            process = subprocess.Popen(*args, start_new_session=True, **kwargs)
            self._processes.add(process)
        return process

    @staticmethod
    def _signal(process, signum):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            return False
        return True

    def stop(self, processes=None):
        """Notify every selected group, drain together, and reap direct children.

        With no selection, close registration before shutting down all groups,
        including concurrent policy replicas that are still loading.
        """
        with _defer_interrupts():
            with self._lock:
                if processes is None:
                    self._closed = True
                    selected = self._processes.copy()
                else:
                    selected = self._processes.intersection(processes)
            for process in selected:
                self._signal(process, signal.SIGTERM)
            deadline = time.monotonic() + self.grace
            alive = selected
            while alive:
                for process in alive:
                    process.poll()
                alive = {process for process in alive if self._signal(process, 0)}
                delay = deadline - time.monotonic()
                if not alive or delay <= 0:
                    break
                time.sleep(min(.05, delay))
            for process in alive:
                self._signal(process, signal.SIGKILL)
            deadline = time.monotonic() + self.kill_grace
            for process in selected:
                try:
                    process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    print(f"Evaluation child {process.pid} did not exit after SIGKILL", file=sys.stderr, flush=True)
            with self._lock:
                self._processes.difference_update(process for process in selected if process.returncode is not None)
