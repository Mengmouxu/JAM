"""Small process-local caches and atomic, shared metadata caches."""
import json
import errno
import os
import threading
import time
import socket
from pathlib import Path


class WorkerLRU:
    """Bound memory/resources per worker; never reuse resources across forks."""

    def __init__(self, capacity, *, close=None):
        self.capacity = max(1, int(capacity))
        self.close = close
        self._local = threading.local()

    def clear(self):
        entries = getattr(self._local, 'entries', {})
        if self.close is not None:
            for value in entries.values():
                self.close(value)
        entries.clear()

    def get(self, key, build):
        pid = os.getpid()
        if getattr(self._local, 'pid', None) != pid:
            # A child must neither reuse nor close the parent's subprocesses.
            # Retain at most one inherited, bounded pool to avoid invoking
            # imageio destructors against a decoder owned by another process.
            if self.close is not None:
                self._local.inherited = getattr(self._local, 'entries', {})
            self._local.pid = pid
            self._local.entries = {}
        entries = self._local.entries
        if key in entries:
            value = entries.pop(key)
        else:
            # Close before opening another decoder, avoiding a transient extra
            # ffmpeg process above the worker's resource budget.
            if len(entries) >= self.capacity:
                victim = entries.pop(next(iter(entries)))
                if self.close is not None:
                    self.close(victim)
            value = build()
        entries[key] = value
        return value


def file_identity(path):
    """Invalidate derived metadata when a source file changes in place."""
    path = Path(path)
    stat = path.stat()
    # Avoid resolving every ancestor/symlink for every episode: on shared
    # storage that costs many more metadata requests than this single stat.
    return [os.path.abspath(path), stat.st_size, stat.st_mtime_ns]


def cached_json(path, build, *, timeout_seconds=86400):
    """One writer across DDP ranks, atomic publication, no partial reads."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        return build()

    def read():
        with path.open(encoding='utf-8') as stream:
            return json.load(stream)

    if path.exists():
        return read()
    lock = path.with_suffix(path.suffix + '.lock')
    start = time.monotonic()
    descriptor = None
    while descriptor is None:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if path.exists():
                return read()
            if _remove_dead_local_lock(lock):
                continue
            if time.monotonic() - start > timeout_seconds:
                raise TimeoutError(f'Timed out waiting for data metadata: {path}')
            time.sleep(.2)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                raise
            return build()
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    try:
        try:
            os.write(descriptor, json.dumps(dict(pid=os.getpid(), host=socket.gethostname())).encode())
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                raise
            return build()
        if path.exists():
            return read()
        value = build()
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, separators=(',', ':'))
        os.replace(temporary, path)
        return value
    finally:
        os.close(descriptor)
        temporary.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def _remove_dead_local_lock(path):
    """Recover a killed local writer without touching live/remote writers.

    Serialize recovery on the old inode so two readers cannot both decide to
    remove it and accidentally unlink a replacement writer's new lock.
    """
    import fcntl
    try:
        with path.open() as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            try:
                owner = json.load(stream)
            except (ValueError, OSError):
                return False  # The writer may still be publishing its owner.
            if owner.get('host') != socket.gethostname():
                return False
            pid = owner.get('pid')
            if not isinstance(pid, int) or pid <= 0:
                return False
            try:
                os.kill(pid, 0)
                return False
            except PermissionError:
                return False
            except ProcessLookupError:
                pass
            opened, current = os.fstat(stream.fileno()), path.stat()
            if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
                return False
            path.unlink()
            return True
    except FileNotFoundError:
        return True
