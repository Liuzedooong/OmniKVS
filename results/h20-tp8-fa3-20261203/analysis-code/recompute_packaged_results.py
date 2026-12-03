"""Run with Python 3 from any checkout; no original local paths are needed.

Checks packaged journal/input identities, request contracts and published metrics.
Prints the independently reconstructed four-arm performance table.
"""
from pathlib import Path
import gzip
import hashlib
import json
import lzma
import math

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def percentile(values, p):
    values = sorted(values)
    return values[math.ceil(len(values) * p / 100) - 1]


def main():
    index = load(ROOT / 'local_data_index.json')
    frozen = index['frozen_wire']
    compressed = (ROOT / frozen['path']).read_bytes()
    assert digest(compressed) == frozen['compressed_sha256']
    wire_bytes = lzma.decompress(compressed)
    assert digest(wire_bytes) == frozen['uncompressed_sha256']
    wire = {r['id']: r for r in json.loads(wire_bytes)}
    assert len(wire) == 156
    published = load(ROOT / 'four-arm.json')
    assert published['status'] == 'complete_original_logs_verified'
    rows = {}
    for arm, records in index['result_journals'].items():
        journal = {}
        for name, meta in records.items():
            payload = (ROOT / meta['path']).read_bytes()
            assert digest(payload) == meta['packaged_sha256'], (arm, name, 'package hash')
            source = gzip.decompress(payload) if meta['path'].endswith('.gz') else payload
            assert digest(source) == meta['original_sha256'], (arm, name, 'source hash')
            journal[name] = json.loads(source)
        outputs, requests = journal['outputs.json'], journal['requests.json']
        assert set(outputs) == set(requests) == set(wire)
        for rid, spec in wire.items():
            expected_sha = digest(json.dumps(spec['input_ids'], separators=(',', ':')).encode())
            assert requests[rid]['input_sha256'] == expected_sha
            assert requests[rid]['prompt_tokens'] == len(spec['input_ids'])
            assert len(outputs[rid]['tokens']) == spec['max_new_tokens']
            assert outputs[rid]['meta']['completion_tokens'] == spec['max_new_tokens']
        tokens = sum(len(v['tokens']) for v in outputs.values())
        assert tokens == 225750
        window = (max(v['ended_mono_ns'] for v in outputs.values()) -
                  min(v['start_mono_ns'] for v in outputs.values())) / 1e9
        ttft = [(v['first_mono_ns'] - v['start_mono_ns']) / 1e9 for v in outputs.values()]
        jct = [(v['ended_mono_ns'] - v['start_mono_ns']) / 1e9 for v in outputs.values()]
        result = dict(requests=len(outputs), output_tokens=tokens, http_window_s=window,
                      output_tokens_per_s=tokens/window, ttft_p50_s=percentile(ttft,50),
                      ttft_p95_s=percentile(ttft,95), jct_p95_s=percentile(jct,95))
        observed = published['arms'][arm]
        expected = dict(requests=observed['requests'], output_tokens=observed['output_tokens'],
                        http_window_s=observed['http_window_s'],
                        output_tokens_per_s=observed['output_tokens_per_s'],
                        ttft_p50_s=observed['ttft_s']['p50'], ttft_p95_s=observed['ttft_s']['p95'],
                        jct_p95_s=observed['jct_s']['p95'])
        for name, value in result.items():
            assert math.isclose(value, expected[name], rel_tol=1e-9, abs_tol=1e-7), (arm, name)
        rows[arm] = result
    print(json.dumps({'packaged_journal_hashes_verified':True,
                      'frozen_input_and_all_request_contracts_verified':True,
                      'all_published_metrics_reproduced':True,
                      'arms':rows}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
