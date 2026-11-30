"""Owned worker and policy subprocesses for the Kit evaluation runtime."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import sys
import time

from roboscope_kit.runtime.benchmark.nsys import profiled_process
from roboscope_kit.runtime.benchmark.orchestrator import ParallelBenchmarkRuntime
from roboscope_kit.runtime.benchmark.processes import InferencePool, ManagedProcess, wait_port, wait_socket

from eval.processes import ProcessGroups, interrupt_signals


class _GroupProcess(ManagedProcess):
    """Give the SDK's one-process recovery hooks the same owned group cleanup."""

    def __init__(self, groups, process, log_file, log_path, spec):
        super().__init__(process, log_file, log_path, spec)
        self.groups = groups

    def stop(self):
        try:
            self.groups.stop([self.process])
        finally:
            self.log_file.close()


def _start_process(groups, spec, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a", encoding="utf-8")
    try:
        process = groups.start(spec.command, cwd=spec.cwd, env={**os.environ, **spec.env},
                               stdout=log, stderr=subprocess.STDOUT, text=True)
    except BaseException:
        log.close()
        raise
    return _GroupProcess(groups, process, log, log_path, spec)


class _RoboScopeRuntime(ParallelBenchmarkRuntime):
    def __init__(self, *, groups, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups

    def _start_worker(self, worker_id):
        # Work queue and recovery still use Kit's contexts and attempt counters.
        (self.state_dir / f"worker-{worker_id:03d}.json").unlink(missing_ok=True)
        attempt = self.worker_attempts[worker_id]
        log = self.config.output_dir / "workers" / f"worker-{worker_id:03d}-attempt-{attempt:03d}.log"
        spec = self.benchmark.worker_process(self.worker_contexts[worker_id])
        if self.config.profile:
            report = self.config.output_dir / 'profile' / f'worker-{worker_id:03d}-attempt-{attempt:03d}'
            spec = profiled_process(spec, report)
        self.workers[worker_id] = _start_process(self.groups, spec, log)
        self.worker_attempts[worker_id] += 1
        self.worker_start_order[worker_id] = self.next_worker_start_order
        self.next_worker_start_order += 1

    def _wait_workers_exit(self):
        deadline = time.monotonic() + self.groups.grace
        for managed in self.workers.values():
            try:
                managed.process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                return  # the finally block shuts down remaining groups together

    def _stop_workers(self):
        workers = list(self.workers.values())
        try:
            self.groups.stop(None if sys.exc_info()[0] else [worker.process for worker in workers])
        finally:
            for worker in workers:
                worker.log_file.close()
            self.workers.clear()


class _ParallelGpuPool(InferencePool):
    """Load one replica at a time per GPU, with shared process ownership."""

    def __init__(self, *, groups, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups

    def _launch_replica(self, context, ready_timeout_s):
        spec = self.adapter.replica_process(context)
        log_path = self.output_dir / f"replica-{context.replica_id:03d}.log"
        managed = _start_process(self.groups, spec, log_path)
        self.processes[context.replica_id] = managed
        if spec.ready_port is not None:
            wait_port(spec.ready_port, managed.process, ready_timeout_s)
        if spec.ready_socket is not None:
            wait_socket(spec.ready_socket, managed.process, ready_timeout_s)
        self.adapter.initialize_replica(context)

    def _remove_replicas(self, replica_ids):
        replica_ids = tuple(replica_ids)
        managed = [self.processes[i] for i in replica_ids if i in self.processes]
        try:
            self.groups.stop([item.process for item in managed])
        finally:
            for item in managed:
                item.log_file.close()
            for i in replica_ids:
                if i in self.contexts:
                    # The server process owns the model. Remove the path first
                    # so Kit's release hook can clear its accounting immediately.
                    self.contexts[i].socket_path.unlink(missing_ok=True)
            super()._remove_replicas(replica_ids)

    def _launch_replicas(self, contexts, ready_timeout_s, *, shared_deadline):
        groups = {}
        for context in contexts:
            groups.setdefault(context.gpu_device, []).append(context)
        deadline = time.monotonic()+ready_timeout_s

        def launch_group(group):
            for context in group:
                remaining = deadline-time.monotonic() if shared_deadline else ready_timeout_s
                if remaining <= 0:
                    raise TimeoutError("Parallel GPU model loading timed out")
                self._launch_replica(context, remaining)

        pool = ThreadPoolExecutor(max_workers=len(groups))
        try:
            futures = [pool.submit(launch_group, group) for group in groups.values()]
            for future in as_completed(futures):
                future.result()
        except BaseException:
            self.groups.stop()
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


def run_owned_runtime(*, config, inference, benchmark, progress_callback=None, ready_timeout_s=None):
    """Run a Kit benchmark with one owner for every worker and policy group."""
    with interrupt_signals():
        groups = ProcessGroups()
        pool = _ParallelGpuPool(groups=groups, adapter=inference, gpu_devices=config.gpu_devices,
                                base_port=config.base_port, output_dir=config.output_dir/"servers",
                                ready_timeout_s=config.ready_timeout_s if ready_timeout_s is None else ready_timeout_s)
        try:
            return _RoboScopeRuntime(groups=groups, config=config, inference=inference,
                                     benchmark=benchmark, server_pool=pool).run(
                                         progress_callback=progress_callback)
        finally:
            try:
                groups.stop()
            finally:
                pool.stop()
