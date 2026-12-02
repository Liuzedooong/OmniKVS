#!/usr/bin/env python3
"""Build frozen exact-token input once in the model's installed tokenizer environment."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from workload import canonical, make_dataset, validate_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise ValueError("dataset output already exists")
    source_path = a.root / "bench/workloads/short-inputs.json"
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
    names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
    evidence = {"class": type(tokenizer).__name__, "transformers": importlib.metadata.version("transformers"),
                "tokenizers": importlib.metadata.version("tokenizers"), "add_generation_prompt": True,
                "template_kwargs": {"return_dict": False}, "files": {name: hashlib.sha256((a.model / name).read_bytes()).hexdigest()
                                                for name in names if (a.model / name).is_file()}}
    data = validate_dataset(make_dataset(json.loads(source_path.read_text()), tokenizer, evidence))
    data["captured_source_file_sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical(data)
    with a.output.open("xb") as f: f.write(raw + b"\n")
    summary = {k: v for k, v in data.items() if k != "requests"}
    summary["requests"] = [{k: v for k, v in r.items() if k != "payload"} for r in data["requests"]]
    summary["dataset_sha256"] = hashlib.sha256(a.output.read_bytes()).hexdigest()
    summary["dataset_bytes"] = a.output.stat().st_size
    for label, start, end in (("low", 0, 64), ("high", 64, 232)):
        selected = [r for r in data["requests"] if r["role"] == "producer" and start <= r["offset_s"] < end]
        summary[label + "_offered_fresh_tokens_per_second"] = sum(r["input_tokens"] for r in selected) / (end - start)
    (a.output.parent / "dataset-manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"dataset": str(a.output), "sha256": summary["dataset_sha256"], "bytes": summary["dataset_bytes"],
                      "producer_tokens": data["unique_producer_input_tokens"], "cross_root_lcp": data["maximum_cross_root_lcp_tokens"],
                      "low_offered_tokens_s": summary["low_offered_fresh_tokens_per_second"],
                      "high_offered_tokens_s": summary["high_offered_fresh_tokens_per_second"]}))


if __name__ == "__main__": main()
