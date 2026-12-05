"""Full-only buffered append journals; one writer per process/path."""
import os
from threading import RLock

_LOCK = RLock()
_FILES = {}


def append(path, payload):
    key = (os.getpid(), os.fspath(path))
    with _LOCK:
        stream = _FILES.get(key)
        if stream is None:
            stream = open(path, 'ab', buffering=128 * 1024)
            _FILES[key] = stream
        if stream.write(payload) != len(payload):
            raise OSError('incomplete Full buffered trace append')


def flush(path, *, durable=False, close=False):
    key = (os.getpid(), os.fspath(path))
    with _LOCK:
        stream = _FILES.get(key)
        if stream is None:
            return
        stream.flush()
        if durable:
            os.fsync(stream.fileno())
        if close:
            stream.close()
            del _FILES[key]


def flush_all(*, durable=False, close=False):
    with _LOCK:
        for pid, path in tuple(_FILES):
            if pid == os.getpid():
                flush(path, durable=durable, close=close)
