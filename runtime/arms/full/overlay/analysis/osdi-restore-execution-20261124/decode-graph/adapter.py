"""Install the opt-in mixed missing-suffix decode graph in a fresh read-only arm."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKAGE = '/work/env/sglang/lib/python3.12/site-packages/sglang/srt'
STAGED = {'decode_cuda_graph_runner': '/model_executor/runner/decode_cuda_graph_runner.py',
          'radix_attention': '/layers/radix_attention.py',
          'forward_batch_info': '/model_executor/forward_batch_info.py'}


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('frozen source marker changed: ' + old)
    return source.replace(old, new)


def model_runner(source):
    old = '            can_run_graph = bool(\n                not private_execution and mode_check()'
    new = '''            missing_selection = None
            if private_execution and mode_check() and self.decode_cuda_graph_runner:
                from missing_decode_graph import select as select_missing_graph
                missing_selection = select_missing_graph(self.decode_cuda_graph_runner, forward_batch)
            can_run_graph = bool(
                (not private_execution or missing_selection is not None) and mode_check()'''
    source = once(source, old, new)
    old = '''                ret = self.decode_cuda_graph_runner.execute(
                    forward_batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
                return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)'''
    new = '''                if missing_selection is None:
                    ret = self.decode_cuda_graph_runner.execute(
                        forward_batch, pp_proxy_tensors=pp_proxy_tensors,
                    )
                else:
                    ret = self.decode_cuda_graph_runner.execute(
                        forward_batch, pp_proxy_tensors=pp_proxy_tensors,
                        missing_selection=missing_selection,
                    )
                return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)'''
    return once(source, old, new)


def decode_cuda_graph_runner(source):
    old = '        self.backend = resolve_decode_backend(self)\n'
    source = once(source, old, old + '''        from missing_decode_graph import create_backend
        self._missing_decode_graph = create_backend(self, BreakableCudaGraphBackend)
''')
    old = '''                self.backend.capture_one(
                    shape_key,
                    run_once,
                    capture_inputs=None,
                    post_warmup_hook=post_warmup_hook,
                )'''
    source = once(source, old, old + '''
                from missing_decode_graph import capture_shape
                capture_shape(self, shape_key, run_once, post_warmup_hook)''')
    old = '''    def execute(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    )'''
    new = '''    def execute(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        *,
        missing_selection=None,
    )'''
    source = once(source, old, new)
    old = '''        shared_read_ends = self._resolve_shared_read_ends(
            self._replay_attn_backend(), forward_batch.forward_mode
        )
        with timer_ctx, self.backend.replay_session():'''
    new = '''        backend = self.backend
        if missing_selection is None:
            shared_read_ends = self._resolve_shared_read_ends(
                self._replay_attn_backend(), forward_batch.forward_mode
            )
        else:
            backend = self._missing_decode_graph
            # Eager attention reads real cache locations between graph segments.
            shared_read_ends = SharedReadEnds.POST_REPLAY
        with timer_ctx, backend.replay_session():'''
    source = once(source, old, new)
    old = '            output = self.backend.replay(self._replay_graph_key, forward_batch)\n'
    new = '''            if missing_selection is None:
                output = backend.replay(self._replay_graph_key, forward_batch)
            else:
                from missing_decode_graph import replay as replay_missing
                with replay_missing(self, forward_batch, missing_selection):
                    output = backend.replay(self._replay_graph_key, forward_batch)
'''
    return once(source, old, new)


def radix_attention(source):
    old = '_is_hip = is_hip()\n'
    source = once(source, old, '''from missing_decode_graph import CAPTURE_MISSING, break_attention as _missing_decode_attention

_is_hip = is_hip()
_missing_decode_attention = eager_on_graph(True)(_missing_decode_attention)
''')
    old = '        context = get_tc_piecewise_forward_context()\n        if (\n'
    new = '''        if forward_batch.forward_mode.is_decode() and CAPTURE_MISSING.get():
            output = q.new_empty((q.shape[0], self.tp_q_head_num * self.v_head_dim))
            _missing_decode_attention(q, k, v, output, self, save_kv_cache, kwargs)
            return output

'''
    return once(source, old, new + old)


def forward_batch_info(source):
    old = '''            req_pool_indices_cpu=(
                getattr(batch, "req_pool_indices_cpu", None)
                if batch.forward_mode.is_extend_without_speculative()
                else None
            ),'''
    source = once(source, old, '            req_pool_indices_cpu=req_pool_indices_cpu,')
    old = '        ret = cls(\n            # Required core inputs\n'
    new = '''        req_pool_indices_cpu = None
        if batch.forward_mode.is_extend_without_speculative():
            req_pool_indices_cpu = getattr(batch, "req_pool_indices_cpu", None)
        elif batch.forward_mode.is_decode():
            from missing_decode_graph import decode_cpu_slots
            req_pool_indices_cpu = decode_cpu_slots(batch)

'''
    return once(source, old, new + old)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stock_source(target, root):
    return root / target.removeprefix('/work/')


def attach(arm, out, *, max_added_bytes, enable_route=True, include_batch4=False,
           root=ROOT, load_stock=stock_source):
    """Run after the optional prefill adapter and before mount arguments are generated."""
    if max_added_bytes < 0 or (out / 'container-id').exists():
        raise ValueError('fresh arm and explicit decode graph allowance required')
    server = out / 'server.sh'
    profile_path = out / 'resident-profile.json'
    profile = json.loads(profile_path.read_bytes())
    if not profile.get('missing_suffix') or profile['charged_full_pages'] != 0:
        raise ValueError('require the existing zero-carve partial-suffix path')
    shell = server.read_text()
    if 'export GPU_TIMING=1\n' not in shell or 'export RESIDENT_HOST=1\n' not in shell:
        raise ValueError('qualification timing and resident path are required')
    run_sources = out / 'launch-sources'
    new_dir = run_sources / 'decode-graph'
    new_dir.mkdir()

    runner = Path(arm.mappings['model_runner'][1].rsplit(':', 2)[0])
    if not runner.resolve().is_relative_to(run_sources.resolve()):
        raise ValueError('refusing to change an unowned model runner source')
    runner_old = sha(runner)
    text = model_runner(runner.read_text())
    compile(text, str(runner), 'exec')
    runner.write_text(text)
    runner_new = sha(runner)
    shell = shell.replace(runner_old, runner_new)
    profile['source_sha256']['model_runner']['overlay_sha256'] = runner_new

    for name, target_suffix in STAGED.items():
        target = PACKAGE + target_suffix
        if any(mount.endswith(target + ':ro') for _, mount in arm.mappings.values()):
            raise ValueError('decode graph overlay conflicts with ' + target)
        upstream = load_stock(target, root)
        filename = new_dir / upstream.name
        text = globals()[name](upstream.read_text())
        compile(text, str(filename), 'exec')
        filename.write_text(text)
        arm.mappings[name] = (None, f'{filename}:{target}:ro')
        profile['source_sha256'][name] = dict(prior_sha256=sha(upstream),
                                               overlay_sha256=sha(filename), target=target)

    runtime = HERE / 'missing_decode_graph.py'
    filename = new_dir / runtime.name
    raw = runtime.read_bytes()
    compile(raw, str(filename), 'exec')
    filename.write_bytes(raw)
    target = '/work/' + str(runtime.relative_to(ROOT))
    arm.mappings['missing_decode_graph'] = (None, f'{filename}:{target}:ro')
    profile['source_sha256']['missing_decode_graph'] = dict(overlay_sha256=sha(filename), target=target)
    shell = once(shell, 'export PYTHONPATH=', 'export PYTHONPATH=' + target.rsplit('/', 1)[0] + ':')
    shell = once(shell, 'export RESIDENT_HOST=1\n',
                 'export RESIDENT_HOST=1\n'
                 f'export OSDI_MISSING_DECODE_GRAPH_EXTRA_BYTES={max_added_bytes}\n'
                 f'export OSDI_MISSING_DECODE_GRAPH_B4={int(include_batch4)}\n'
                 f'export OSDI_MISSING_DECODE_GRAPH_ROUTE={int(enable_route)}\n')
    profile['missing_suffix_decode_graph'] = dict(native_backend='unchanged full',
        private_backend='upstream breakable with live FA and captured GDN',
        capture_batch_sizes=[1, 2, 4] if include_batch4 else [1, 2],
        routed=enable_route, max_added_capture_bytes=max_added_bytes, cache_pool='unchanged')
    profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + '\n')
    server.write_text(shell)



def create_arm(native, host, base):
    """Full-budget window entry point with optional route-off, identical capture."""
    spec = importlib.util.spec_from_file_location('missing_suffix_prefill_adapter',
                                                  HERE.parent / 'prefill-graph/adapter.py')
    prefill_adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prefill_adapter)
    arm = prefill_adapter.create_arm(native, host, base)
    prepare = arm.prepare
    route = os.environ.get('OSDI_FULL_WINDOW_DECODE_GRAPH_ROUTE', '1')
    if route not in ('0', '1'):
        raise ValueError('OSDI_FULL_WINDOW_DECODE_GRAPH_ROUTE requires 0 or 1')
    cap = int(os.environ.get('OSDI_FULL_WINDOW_DECODE_GRAPH_EXTRA_BYTES', 128 * 2**20))

    def prepare_full_window(out, manifest, direct, port):
        name = prepare(out, manifest, direct, port)
        attach(arm, out, max_added_bytes=cap, enable_route=route == '1', include_batch4=True)
        return name

    arm.prepare = prepare_full_window
    return arm
