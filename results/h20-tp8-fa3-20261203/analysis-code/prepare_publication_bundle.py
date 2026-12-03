"""Package the completed experiment without changing original data."""
from pathlib import Path
from hashlib import sha256
import csv
import gzip
import json
import lzma
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / "outputs/omnikvs-h20-fa3-four-arm-20261203"


def read(path):
    return json.loads(Path(path).read_text())


def copy(source, relative):
    target = OUT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    assert sha256(Path(source).read_bytes()).digest() == sha256(target.read_bytes()).digest()
    return target


def main():
    index = read(ROOT / "four-arm-valid-fa3-v05-index/INDEX.json")
    assert index["all_four_original_logs_local_verified"]
    assert read(ROOT / "four-arm-valid-fa3-v05-index/SYSTEM_EVIDENCE.json")["all_original_traces_locally_verified"]
    manifest = read(ROOT / "upload-staging/UPLOAD_ARCHIVE_MANIFEST.json")
    archived = []
    for r in manifest["archives"]:
        archived.append({k: r[k] for k in ("source_absolute", "target_relative", "bytes", "sha256",
                                          "classification", "valid_use", "excluded_use", "original_verification_receipt")})
    local_index = {"run_date": "2026-12-03", "all_four_complete_original_logs_locally_verified": True,
                   "archive_count": len(archived), "archive_bytes": sum(x["bytes"] for x in archived),
                   "all_original_telemetry_retained": True,
                   "logs_repository": "https://github.com/Liuzedooong/OmniKVS/tree/h20-tp8-logs-20261203",
                   "code_and_report_branch": "H20", "archives": archived, "result_journals": {}}
    for arm in index["arms"]:
        label = arm["arm"]
        local_index["result_journals"][label] = {}
        for name, row in arm["metadata"].items():
            source = Path(row["path"])
            assert sha256(source.read_bytes()).hexdigest() == row["sha256"]
            if name == "outputs.json":
                target = OUT / "journals" / label / "outputs.json.gz"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(gzip.compress(source.read_bytes(), compresslevel=6, mtime=0))
                assert sha256(gzip.decompress(target.read_bytes())).hexdigest() == row["sha256"]
            else:
                target = copy(source, Path("journals") / label / name)
            local_index["result_journals"][label][name] = {"path": str(target.relative_to(OUT)),
                                                          "original_bytes": row["bytes"], "original_sha256": row["sha256"],
                                                          "packaged_bytes": target.stat().st_size,
                                                          "packaged_sha256": sha256(target.read_bytes()).hexdigest()}
        receipt = arm["complete_original_log_local_verification"]
        copy(receipt["path"], Path("verification") / (label + "-original-logs.json"))
    data = Path(index["frozen156_wire"]["path"]).read_bytes()
    assert sha256(data).hexdigest() == index["frozen156_wire"]["sha256"]
    frozen = OUT / "inputs/wire.json.xz"; frozen.parent.mkdir(parents=True, exist_ok=True)
    frozen.write_bytes(lzma.compress(data, preset=6))
    assert sha256(lzma.decompress(frozen.read_bytes())).hexdigest() == index["frozen156_wire"]["sha256"]
    local_index["frozen_wire"] = {"path": "inputs/wire.json.xz", "uncompressed_sha256": sha256(data).hexdigest(),
                                  "uncompressed_bytes": len(data), "compressed_bytes": frozen.stat().st_size,
                                  "compressed_sha256": sha256(frozen.read_bytes()).hexdigest()}
    for f in (ROOT / "input/formal-fa3-proposal-v01").iterdir():
        if f.is_file() and f.name != "wire.json" and f.stat().st_size < 4 * 2**20:
            copy(f, Path("inputs") / f.name)
    for f in (ROOT / "four-arm-valid-fa3-v05-index").iterdir():
        if f.is_file() and f.suffix in {".json", ".csv", ".txt"}:
            copy(f, Path("evidence") / f.name)
    for f in (ROOT / "machine-state-20261203").iterdir():
        if f.is_file() and f.suffix in {".json", ".csv", ".txt", ".py"}:
            copy(f, Path("machine-state") / f.name)
    for f in (ROOT / "prefix8-node-comparison").iterdir():
        if f.is_file() and f.suffix in {".json", ".csv", ".txt"}:
            copy(f, Path("node-quickchecks") / f.name)
    for folder in ("strong224-prefix-quickcheck-v01", "naive230-prefix8-quickcheck-v01"):
        for name in ("QUICK_LOCAL_VERIFICATION.json", "SINGLE_COHORT_COMPARISON.json", "INPUT_DEFINITION.json"):
            f = ROOT / folder / name
            if f.exists(): copy(f, Path("node-quickchecks") / folder / name)
    for name in ("RECOVERY_CONFIRMED.json", "LOCAL_PRICE_VERIFIED.json", "HANDOFF_SOL_MAX_AFTER_PRICE_REPAIR.txt"):
        copy(ROOT / "price224-fa3-v01-r5" / name, Path("price-calibration") / name)
    for revision in ("r4", "r5"):
        base = ROOT / ("price224-fa3-v01-" + revision)
        for f in base.glob("*.diff"):
            copy(f, Path("patches/calibration") / revision / f.name)
    source_base = ROOT / "price224-fa3-v01-r5/price-tools"
    for f in source_base.rglob("*"):
        if f.is_file() and f.suffix in {".py", ".diff", ".json"}:
            copy(f, Path("calibration-source") / f.relative_to(source_base))
    copy(ROOT / "agent230/fa3-v05-20261203/harness-r1/PATCH.diff", "patches/client-read-timeout.diff")
    for name in ("REVISION.json", "RECOVERY_CONFIRMED.json", "RECOVERY_RECORD.txt"):
        f = ROOT / "agent230/fa3-v05-20261203/harness-r1" / name
        if f.exists(): copy(f, Path("patches/client-read-timeout") / name)
    patch = subprocess.run(["git", "diff", "7faca01", "1e3c382", "--"], cwd=ROOT / "github-fa3-fi-onsite",
                           capture_output=True, check=True).stdout
    p = OUT / "patches/fa3-flashinfer-v05-from-H20.patch"; p.parent.mkdir(exist_ok=True); p.write_bytes(patch)
    for name in ("analyze_four_arms.py", "build_four_arm_report.py", "prepare_publication_bundle.py"):
        copy(ROOT / name, Path("analysis-code") / name)
    copy(ROOT / "upload-staging/UPLOAD_ARCHIVE_MANIFEST.json", "evidence/UPLOAD_ARCHIVE_MANIFEST_AT_PACKAGING.json")
    (OUT / "local_data_index.json").write_text(json.dumps(local_index, ensure_ascii=False, indent=2) + "\n")
    perf = read(OUT / "four-arm.json")["arms"]
    table = "\n".join(f"| {a} | {v['output_tokens_per_s']:.1f} | {v['ttft_s']['p50']:.1f} | {v['ttft_s']['p95']:.1f} | {v['jct_s']['p95']:.1f} |"
                      for a, v in perf.items())
    text = f'''# H20 TP8 四组正式对照：结果、原始数据与机器现场

四组有效正式运行均已完整完成：每组156请求、225750输出token。全部原始日志在本机通过原整包SHA、逐文件SHA以及原始SSE/DONE/token内容核验；没有把小结果包冒充完整日志。

| 方法 | 输出token/s | TTFT P50秒 | TTFT P95秒 | JCT P95秒 |
|---|---:|---:|---:|---:|
{table}

本轮Naive整体吞吐最高。Full相对Strong-GG吞吐高11.3%、典型首字更快、分支平均跨度短29.6%，但TTFT/JCT高分位尾部回退；相对Naive，Full吞吐低30.3%。因此本轮没有建立完整系统全面优于压缩基线的结论。两次用户指定节点短对照都已8/8完成，不能用截断后不同并发的尾部跨度冒充节点加速。

## 直接阅读

- `OmniKVS_H20_TP8_四组正式对照报告.pdf`：10页中文报告、图、参数、收益与退步、价格方法与边界、当前机器实测。
- `four-arm.json` / `per_request_metrics.csv` / `branch_join_metrics.csv`：完整性能表和逐请求数据。
- `actual_configurations_full.json`：实际profile、完整启动参数/环境、方法特有预算和后端身份。
- `machine-state/机器当前状态说明.txt`、两份`node*-current-safe.json`：22:21的一次只读机器快照。224已恢复原显存占位，230当时无GPU计算进程。当前shell版本与实验隔离服务版本分列；未把旧租约期限冒充现状。
- `evidence/SYSTEM_EVIDENCE.json`及CSV：真实缓存采纳、实际提交prefill、8rank身份、HBM、SSD、Triton文件变化、Full机制。
- `price-calibration/`、`calibration-source/`、`patches/`：真实价格、补测、失败排除、源代码和补丁。

## 完整原始日志

所有28份原始gzip归档（共4,458,556,797字节）通过Git LFS存于同仓库独立数据分支 [h20-tp8-logs-20261203](https://github.com/Liuzedooong/OmniKVS/tree/h20-tp8-logs-20261203)。包括四有效正式组、首轮Strong超时失败、Strong15、两次prefix8、各次控制器/价格修复和后端验证。完整rev17 telemetry保留，没有为了缩小体积省略。H20代码分支不带这些大归档指针，只保留报告与索引。

`local_data_index.json`逐项给出数据分支文件名、源路径、原核验收据、用途/排除、字节数与SHA；独立数据分支另有`ARCHIVE_MANIFEST.json`。源原档仍完整保留在本机和远端。Git发布提交和LFS完成状态以交付收据为准。

## 口径与边界

模型为Qwen3.5-122B-A10B BF16，TP8/EP1/DP1/PP1；四组统一FA3+FlashInfer、冻结输入与物理预算。Raw/Naive/Full在224，Strong在230。客户端实际到达遵循同一固定名义时间与依赖/工具等待规则，实际提交时间随前序完成变化。计时包括窗内JIT；不从文件新增数推算JIT时长、不自行扣除。服务端缓存归因不是唯一token数，也不直接等于免去全部计算。

压缩采用实际HICHQ4：H256 Hadamard旋转后分组INT4，组长256和FP32 scale。卷积状态按实际原生布局保留。没有做自然语言质量基准，也没有把固定输出token数当相同内容。未运行十六卡正式实验。

价格为首用之后的条件近似：24K mapped留出误差4.96/5.85%、restore8.88%，但mapped训练点最大误差51.6%；恢复计时是get到首次观察ready的上界，冷首次0.5157秒独立保留，正式Full冷首用成本仍计入。不能用价格拟合替代真实端到端结论。

`inputs/wire.json.xz`无损保存冻结输入，解压后SHA为`f79837311947187c6b5f42bfa801af5c6da28b79a89cb9611ae1765d92ca8b3a`。`journals/`保存四组完整156结果表、请求合同、到达、配置及排空收据；outputs只作可逆gzip压缩。`analysis-code/`为本机生成分析和PDF的实际代码，原本机源路径保留在索引中。
'''
    (OUT / "README.md").write_text(text)
    print(json.dumps({"directory": str(OUT), "archives": len(archived), "original_bytes": local_index["archive_bytes"],
                      "frozen_input_xz_bytes": frozen.stat().st_size, "files": sum(p.is_file() for p in OUT.rglob('*'))}))


if __name__ == "__main__":
    main()
