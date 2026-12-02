"""Bounded weighted CPU codec worker queues with per-worker codec instances.

The caller keeps ownership of any buffer until submit succeeds. After success,
its Future callback must release or quarantine all associated resources; a
cancelled, failed, or poisoned Future has the same ownership obligation.
Weighted round-robin applies to job admissions, not bytes or service time.
"""
from collections import deque
from contextlib import contextmanager
from concurrent.futures import Future
from dataclasses import dataclass
import os
import threading
import time


class QueueFull(RuntimeError):
    pass


class WorkersPoisoned(RuntimeError):
    pass


@dataclass
class _Job:
    ident: int
    kind: str
    byte_cost: int
    fn: object
    args: tuple
    kwargs: dict
    future: Future
    submitted_ns: int


class CodecBundle:
    """Per-worker codec; pool is accepted for future pool-specific formats."""
    def __init__(self, threads):
        from rev3_int4_cpu import BatchCodec4
        self.codec = BatchCodec4(threads=threads)

    def encode_many(self, pool, items):
        return self.codec.encode_many(items)

    def seal_many(self, pool, items):
        return self.codec.seal_many(items)

    def check_many(self, pool, items):
        return self.codec.check_many(items)

    def decode_many(self, pool, items):
        return self.codec.decode_many(items)


class CodecWorkers:
    def __init__(self, codec_factory=CodecBundle, *, workers=4, total_codec_threads=8,
                 max_jobs=64, max_bytes=8 * 1024**3, weights=None,
                 cpu_affinity=None, startup_timeout=30, max_urgent_streak=2,
                 restore_reserved_jobs=1, restore_reserved_bytes=None,
                 backup_reserved_jobs=1, backup_reserved_bytes=None):
        if not callable(codec_factory):
            raise ValueError('codec_factory must be callable')
        if (type(workers) is not int or workers < 2 or type(total_codec_threads) is not int
                or total_codec_threads < workers or total_codec_threads % workers):
            raise ValueError('at least two workers and divisible positive codec thread budget required')
        if type(max_jobs) is not int or max_jobs < 1 or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('invalid outstanding limits')
        if restore_reserved_bytes is None:restore_reserved_bytes=max_bytes//8
        if backup_reserved_bytes is None:backup_reserved_bytes=max_bytes//8
        if (type(restore_reserved_jobs) is not int or type(backup_reserved_jobs) is not int or
            not 0 <= restore_reserved_jobs < max_jobs or not 0 <= backup_reserved_jobs < max_jobs or
            type(restore_reserved_bytes) is not int or type(backup_reserved_bytes) is not int or
            not 0 <= restore_reserved_bytes < max_bytes or not 0 <= backup_reserved_bytes < max_bytes or
            restore_reserved_jobs+backup_reserved_jobs>max_jobs or restore_reserved_bytes+backup_reserved_bytes>max_bytes):
            raise ValueError('invalid class capacity reservations')
        weights = {'kv': 1, 'recurrent': 1} if weights is None else dict(weights)
        if set(weights) != {'kv', 'recurrent'} or any(type(v) is not int or v < 1 or v > 32 for v in weights.values()):
            raise ValueError('weights must specify positive bounded kv and recurrent job shares')
        if not isinstance(startup_timeout, (int,float)) or isinstance(startup_timeout,bool) or not 0 < startup_timeout <= 300:
            raise ValueError('invalid startup timeout')
        if type(max_urgent_streak) is not int or not 1 <= max_urgent_streak <= 32:
            raise ValueError('invalid urgent quota')
        if cpu_affinity is not None:
            cpu_affinity = frozenset(cpu_affinity)
            if not cpu_affinity or any(type(c) is not int or c < 0 for c in cpu_affinity):
                raise ValueError('invalid CPU affinity')
            if not hasattr(os, 'sched_setaffinity') or not hasattr(os, 'sched_getaffinity'):
                raise RuntimeError('per-thread CPU affinity is unavailable on this platform')
        self.worker_count = workers
        self.threads_per_worker = total_codec_threads // workers
        self.max_jobs = max_jobs
        self.max_bytes = max_bytes
        self.restore_reserved_jobs=restore_reserved_jobs
        self.restore_reserved_bytes=restore_reserved_bytes
        self.backup_reserved_jobs=backup_reserved_jobs
        self.backup_reserved_bytes=backup_reserved_bytes
        self._codec_factory = codec_factory
        self._affinity = cpu_affinity
        self._cv = threading.Condition()
        self._queues = {k: deque() for k in (*weights, 'restore')}
        self._max_urgent_streak = max_urgent_streak
        self._urgent_streak = 0
        self._wheel = tuple(k for k,v in weights.items() for _ in range(v))
        self._wheel_pos = 0
        self._next_id = 1
        self._jobs = 0
        self._bytes = 0
        self._class_jobs={'backup':0,'restore':0}
        self._class_bytes={'backup':0,'restore':0}
        self._active = {}
        self._accepting = True
        self._error = None
        self._ready = 0
        self._init_errors = []
        self._worker_info = {}
        self._submitted = self._completed = self._failed = self._cancelled = 0
        self._rejected = self._peak_jobs = self._peak_bytes = 0
        self._threads = [threading.Thread(target=self._worker, args=(i,), name=f'rev15-codec-{i}', daemon=True) for i in range(workers)]
        for thread in self._threads:
            thread.start()
        deadline=time.monotonic()+startup_timeout
        with self._cv:
            while self._ready < workers and not self._init_errors:
                remaining=deadline-time.monotonic()
                if remaining <= 0:
                    self._init_errors.append(TimeoutError('codec worker startup timed out'))
                    break
                self._cv.wait(remaining)
            error = self._init_errors[0] if self._init_errors else None
            if error is not None:
                self._error=error;self._accepting=False;self._cv.notify_all()
        if error is not None:
            # Factories must return; daemon threads prevent failed startup from
            # trapping interpreter exit if an external library hangs.
            raise RuntimeError('codec worker initialization failed') from error

    def _take_locked(self):
        backup_waiting = bool(self._queues['kv'] or self._queues['recurrent'])
        if self._queues['restore'] and (not backup_waiting or self._urgent_streak < self._max_urgent_streak):
            self._urgent_streak += 1
            return self._queues['restore'].popleft()
        for _ in range(len(self._wheel)):
            kind=self._wheel[self._wheel_pos]
            self._wheel_pos=(self._wheel_pos+1)%len(self._wheel)
            if self._queues[kind]:
                self._urgent_streak = 0
                return self._queues[kind].popleft()
        return None

    def submit(self, kind, byte_cost, fn, *args, **kwargs):
        if kind not in self._queues or type(byte_cost) is not int or byte_cost <= 0 or not callable(fn):
            raise ValueError('invalid codec job')
        with self._cv:
            if self._error is not None:
                raise WorkersPoisoned('codec worker group poisoned') from self._error
            if not self._accepting:
                raise RuntimeError('codec worker group closed')
            category='restore' if kind=='restore' else 'backup'
            job_limit=self.max_jobs-(self.backup_reserved_jobs if category=='restore' else self.restore_reserved_jobs)
            byte_limit=self.max_bytes-(self.backup_reserved_bytes if category=='restore' else self.restore_reserved_bytes)
            if (self._jobs >= self.max_jobs or self._bytes+byte_cost > self.max_bytes or
                self._class_jobs[category] >= job_limit or self._class_bytes[category]+byte_cost > byte_limit):
                self._rejected += 1
                raise QueueFull('codec outstanding job/byte limit reached')
            ident=self._next_id;self._next_id+=1
            future=Future();future.rev15_job_id=ident
            job=_Job(ident,kind,byte_cost,fn,args,kwargs,future,time.monotonic_ns())
            self._queues[kind].append(job)
            self._jobs+=1;self._bytes+=byte_cost;self._submitted+=1
            self._class_jobs[category]+=1;self._class_bytes[category]+=byte_cost
            self._peak_jobs=max(self._peak_jobs,self._jobs);self._peak_bytes=max(self._peak_bytes,self._bytes)
            self._cv.notify()
            return future


    def submit_many(self, kind, specs):
        """Atomically admit a group under the existing job and byte limits.

        Each spec is (byte_cost, callable, args, kwargs). No job is visible to
        workers until every spec and the complete reservation have passed.
        The caller owns all buffers on rejection, and all returned Futures
        must become terminal before it may release the group's buffers.
        """
        if kind not in self._queues:
            raise ValueError('invalid codec job kind')
        specs = tuple(specs)
        if not specs:
            raise ValueError('empty codec job group')
        validated = []
        for spec in specs:
            if not isinstance(spec, (tuple, list)) or len(spec) != 4:
                raise ValueError('invalid codec job group spec')
            byte_cost, fn, args, kwargs = spec
            if (type(byte_cost) is not int or byte_cost <= 0 or not callable(fn)
                    or not isinstance(args, tuple) or not isinstance(kwargs, dict)):
                raise ValueError('invalid codec job group spec')
            validated.append((byte_cost, fn, args, dict(kwargs)))
        count = len(validated)
        byte_cost = sum(spec[0] for spec in validated)
        with self._cv:
            if self._error is not None:
                raise WorkersPoisoned('codec worker group poisoned') from self._error
            if not self._accepting:
                raise RuntimeError('codec worker group closed')
            category = 'restore' if kind == 'restore' else 'backup'
            job_limit = self.max_jobs - (self.backup_reserved_jobs if category == 'restore' else self.restore_reserved_jobs)
            byte_limit = self.max_bytes - (self.backup_reserved_bytes if category == 'restore' else self.restore_reserved_bytes)
            if (self._jobs + count > self.max_jobs or self._bytes + byte_cost > self.max_bytes
                    or self._class_jobs[category] + count > job_limit
                    or self._class_bytes[category] + byte_cost > byte_limit):
                self._rejected += 1
                raise QueueFull('codec outstanding job/byte limit reached')
            now = time.monotonic_ns()
            jobs = []
            for offset, (cost, fn, args, kwargs) in enumerate(validated):
                ident = self._next_id + offset
                future = Future()
                future.rev15_job_id = ident
                jobs.append(_Job(ident, kind, cost, fn, args, kwargs, future, now))
            futures = tuple(job.future for job in jobs)
            self._queues[kind].extend(jobs)
            self._next_id += count
            self._jobs += count
            self._bytes += byte_cost
            self._submitted += count
            self._class_jobs[category] += count
            self._class_bytes[category] += byte_cost
            self._peak_jobs = max(self._peak_jobs, self._jobs)
            self._peak_bytes = max(self._peak_bytes, self._bytes)
            self._cv.notify_all()
            return futures

    def _retire_locked(self, job, status):
        self._jobs-=1;self._bytes-=job.byte_cost
        category='restore' if job.kind=='restore' else 'backup'
        self._class_jobs[category]-=1;self._class_bytes[category]-=job.byte_cost
        if self._jobs < 0 or self._bytes < 0 or self._class_jobs[category]<0 or self._class_bytes[category]<0:
            raise RuntimeError('codec queue accounting underflow')
        if status=='done':self._completed+=1
        elif status=='failed':self._failed+=1
        else:self._cancelled+=1
        self._cv.notify_all()

    def _fail_pending_locked(self, error):
        if self._error is None:self._error=error
        self._accepting=False
        pending=[]
        for q in self._queues.values():
            while q:
                job=q.popleft();pending.append(job)
                self._retire_locked(job,'cancelled' if job.future.cancelled() else 'failed')
        self._cv.notify_all()
        return pending

    @staticmethod
    def _fail_futures(pending, error):
        # Future callbacks may re-enter submit/snapshot; do not hold _cv here.
        for job in pending:
            if job.future.set_running_or_notify_cancel():
                job.future.set_exception(WorkersPoisoned('codec queue aborted after worker failure'))

    def fence_failure(self, error):
        """Record failure under the source-release lock without callbacks.

        The caller must invoke finish_fence outside all pipeline/native locks.
        Returns an opaque token owned by that caller.
        """
        if not isinstance(error,BaseException):error=RuntimeError(str(error))
        with self._cv:
            pending=self._fail_pending_locked(error)
            return pending,self._error

    def finish_fence(self, token):
        pending,error=token
        self._fail_futures(pending,error)

    def poison(self, error):
        self.finish_fence(self.fence_failure(error))

    def _worker(self, index):
        try:
            affinity=None
            if self._affinity is not None:
                os.sched_setaffinity(0,self._affinity)
                affinity=sorted(os.sched_getaffinity(0))
                if set(affinity) != set(self._affinity):raise RuntimeError('effective worker affinity does not match requested CPUs')
            codec=self._codec_factory(self.threads_per_worker)
            with self._cv:
                self._worker_info[index]={'native_id':threading.get_native_id(), 'effective_affinity':affinity}
                self._ready+=1;self._cv.notify_all()
        except BaseException as exc:
            with self._cv:
                self._init_errors.append(exc);self._accepting=False;self._cv.notify_all()
            return
        while True:
            with self._cv:
                while not any(self._queues.values()) and self._accepting:
                    self._cv.wait()
                if not any(self._queues.values()) and not self._accepting:return
                job=self._take_locked()
                if job is None:continue
                self._active[job.ident]={'worker':index,'kind':job.kind,'byte_cost':job.byte_cost,
                                         'queued_ns':job.submitted_ns,'start_ns':time.monotonic_ns()}
            if not job.future.set_running_or_notify_cancel():
                with self._cv:
                    self._active.pop(job.ident);self._retire_locked(job,'cancelled')
                continue
            try:
                result=job.fn(codec,*job.args,**job.kwargs)
            except BaseException as exc:
                with self._cv:
                    self._active.pop(job.ident);self._retire_locked(job,'failed')
                    pending=self._fail_pending_locked(exc)
                job.future.set_exception(exc)
                self._fail_futures(pending,exc)
            else:
                with self._cv:
                    self._active.pop(job.ident);self._retire_locked(job,'done')
                job.future.set_result(result)

    @contextmanager
    def healthy_guard(self):
        """Order a short scheduler transition against recorded worker failure.

        Do not complete Futures, wait for workers, or invoke arbitrary callbacks
        while holding this lock. A failure recorded after the guard remains a
        late fail-stop event, not a recoverable transaction.
        """
        with self._cv:
            if self._error is not None:
                raise WorkersPoisoned('codec worker group poisoned') from self._error
            yield

    def snapshot(self):
        with self._cv:
            return {'workers':self.worker_count,'threads_per_worker':self.threads_per_worker,
                    'restore_reserved_jobs':self.restore_reserved_jobs,'restore_reserved_bytes':self.restore_reserved_bytes,
                    'backup_reserved_jobs':self.backup_reserved_jobs,'backup_reserved_bytes':self.backup_reserved_bytes,
                    'class_jobs':dict(self._class_jobs),'class_bytes':dict(self._class_bytes),
                    'requested_affinity':None if self._affinity is None else sorted(self._affinity),
                    'worker_info':dict(self._worker_info), 'max_urgent_streak':self._max_urgent_streak, 'queued':{k:len(q) for k,q in self._queues.items()},
                    'active':{k:dict(v) for k,v in self._active.items()},
                    'outstanding_jobs':self._jobs,'outstanding_bytes':self._bytes,
                    'peak_jobs':self._peak_jobs,'peak_bytes':self._peak_bytes,
                    'submitted':self._submitted,'completed':self._completed,'failed':self._failed,
                    'cancelled':self._cancelled,'rejected':self._rejected,
                    'poisoned':self._error is not None,'accepting':self._accepting}

    def shutdown(self, wait=True):
        if wait and threading.current_thread() in self._threads:
            raise RuntimeError('a worker cannot join itself')
        with self._cv:
            self._accepting=False;self._cv.notify_all()
        if wait:
            for thread in self._threads:thread.join()
