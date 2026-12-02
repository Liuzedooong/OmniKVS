"""Validate identical short serving work and compare timed packed forward spans."""
from argparse import ArgumentParser
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"freeinference"))
from audit_service import verify_sse


def read(run, expected_variant):
    assert (run/"arm-drained").is_file()
    profile = json.loads((run/"resident-profile.json").read_bytes())
    assert profile["packed_metadata_variant"] == expected_variant
    assert profile["packed_metadata_timing"] and profile["forced_evict"] and not profile["performance_evidence"]
    proof = json.loads((run/"metadata-proof.json").read_bytes())
    assert proof["status"]=="MECHANISM_AND_TIMING_PASS"
    fixture = json.loads((run/"metadata-fixture.json").read_bytes())
    hashes = {}
    for key,row in fixture["rows"].items():
        receipt = json.loads((run/(key+".json")).read_bytes())
        step = dict(row,key=key,output=row["output_tokens"])
        text = verify_sse(run/(key+".sse"),step,receipt)
        hashes[key] = [receipt["output_sha256"],text]
    return profile,proof,fixture,hashes


def describe(a,b):
    def stats(rows):
        rows = sorted(rows)
        return dict(median=median(rows),p95=rows[ceil(.95*len(rows))-1])
    x,y = stats(a),stats(b)
    return {"original_ms":x,"plan_ms":y,"median_change_percent":100*(y["median"]/x["median"]-1)}


def compare(original, planned):
    a,b = read(original,"frozen-original"),read(planned,"forward-plan")
    assert a[2]==b[2] and a[3]==b[3] and a[1]["mode"]==b[1]["mode"]
    for field in ("mode","native_cap_tokens","total_cap_equivalent_tokens","charged_full_pages",
                  "workspace_and_frame_reserve_bytes","worker_execution"):
        assert a[0][field]==b[0][field],field
    events = [proof["timing"]["rows"] for _,proof,_,_ in (a,b)]
    groups = {}
    for x,y in zip(*events,strict=True):
        assert x["index"]==y["index"]
        if x["index"]<4 or (x["batch"],x["borrowed_pages"])!=(y["batch"],y["borrowed_pages"]):
            continue
        groups.setdefault((x["batch"],x["borrowed_pages"]),[]).append((x,y))
    primary = (1,16) if a[1]["mode"]=="partial" else (1,0)
    assert primary in groups and len(groups[primary])>=24
    result = []
    for (batch,pages),rows in sorted(groups.items()):
        metrics = {k:describe([x[k] for x,_ in rows],[y[k] for _,y in rows]) for k in (
            "cpu_packed_calls_ms","gpu_span_first_to_last_layer_ms")}
        result.append(dict(batch=batch,borrowed_pages=pages,matched_forwards=len(rows),metrics=metrics))
    return dict(status="QUALIFIED_SHORT_FORWARDS",scope="Forced source eviction fixture; no 631 service latency claim.",
        mode=a[1]["mode"],runs=[str(original),str(planned)],all_4_output_ids_and_text_exact=True,
        fixture_sha256=a[2]["wire_sha256"],metrics=result)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("planned",type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.original,args.planned),indent=2))
