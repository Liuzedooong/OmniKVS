"""Calibrated per-rank costs and checkpoint tier ranking for Rev9.

Times are milliseconds. Tier scores express expected saved critical-path
milliseconds. Resource prices convert occupied resource time or GiB·s into
that same unit; they must be supplied by the caller for an online deployment.
"""
from dataclasses import dataclass
import statistics

STAGES = ("encode_ms", "d2h_ms", "seal_ms", "crc_ms", "h2d_ms", "decode_ms",
          "ssd_write_ms", "ssd_read_ms", "write_wall_ms", "restore_wall_ms")
KINDS = ("attention_k", "attention_v", "recurrent", "conv")


def quantile(values, p):
    values = sorted(values)
    i = min(len(values) - 1, max(0, round(p * (len(values) - 1))))
    return values[i]


def nonnegative_affine(points):
    """Use batch medians to fit startup + per-object service cost."""
    xs, ys = zip(*points)
    xbar, ybar = statistics.mean(xs), statistics.mean(ys)
    span = sum((x - xbar)**2 for x in xs)
    slope = max(0, sum((x-xbar)*(y-ybar) for x, y in points) / span) if span else 0
    intercept = ybar - slope * xbar
    if intercept < 0:
        intercept = 0
        slope = sum(x*y for x, y in points) / sum(x*x for x in xs)
    return intercept, slope


def fit(rows):
    grouped = {}
    for row in rows:
        if row["split"] != "train":
            continue
        key = (row["mode"], row["kind"])
        grouped.setdefault(key, {}).setdefault(row["batch"], []).append(row)
    models = {}
    for (mode, kind), batches in grouped.items():
        training = [row for bucket in batches.values() for row in bucket]
        min_batch = min(batches)
        max_batch = max(batches)
        stages = {}
        for stage in STAGES:
            fit_points = [(n, statistics.median([r.get(stage, 0) for r in bucket]))
                          for n, bucket in sorted(batches.items())]
            offset, per_object = nonnegative_affine(fit_points)
            errors = [r.get(stage, 0) - offset - per_object*r["batch"] for r in training]
            stages[stage] = {"startup_ms": offset, "per_object_ms": per_object,
                             "residual_p05_ms": quantile(errors, 0.05),
                             "residual_p95_ms": quantile(errors, 0.95)}
        models[f"{mode}/{kind}"] = {
            "min_batch": min_batch, "max_batch": max_batch,
            "raw_bytes_per_object": training[0]["raw_bytes"] // training[0]["batch"],
            "frame_bytes_per_object": training[0]["frame_bytes"] // training[0]["batch"],
            "stages": stages,
        }
    return models


def predict(models, mode, kind, count, stage):
    if count == 0:
        return 0.0
    model = models[f"{mode}/{kind}"]
    fit = model["stages"][stage]
    # For larger transfers the callers split frames into bounded chunks.
    n = model["max_batch"]
    chunks = (count + n - 1) // n
    return chunks * fit["startup_ms"] + count * fit["per_object_ms"]


@dataclass(frozen=True)
class Checkpoint:
    kv_pages: int
    recurrent_slots: int
    conv_slots: int
    recompute_ms: float
    expected_reuses: float
    host_hit_probability: float
    ssd_accept_probability: float
    residence_seconds: float
    complete: bool
    restore_failure_probability: float = 0.0

    def counts(self):
        return zip(KINDS, (self.kv_pages, self.kv_pages,
                           self.recurrent_slots, self.conv_slots))


@dataclass(frozen=True)
class Prices:
    host_gib_second: float
    ssd_gib_second: float
    cpu_ms: float
    gpu_ms: float
    pcie_ms: float
    ssd_ms: float
    staging_gib_second: float
    write_queue_ms: float = 0.0
    restore_queue_ms: float = 0.0
    ssd_queue_ms: float = 0.0


def rank(models, state, mode, prices):
    """Return Host/SSD/recompute candidate scores with measured stage breakdown."""
    if not (state.complete and state.kv_pages and state.recurrent_slots and state.conv_slots):
        return {"recompute": {"value_ms": 0.0}}
    costs = {stage: sum(predict(models, mode, kind, count, stage)
                        for kind, count in state.counts()) for stage in STAGES}
    gib = 2**30
    resident = sum(models[f"{mode}/{kind}"]["frame_bytes_per_object"] * count
                   for kind, count in state.counts()) / gib
    raw = sum(models[f"{mode}/{kind}"]["raw_bytes_per_object"] * count
              for kind, count in state.counts()) / gib
    staging = resident if mode == "GG" else raw
    write = costs["write_wall_ms"] + prices.write_queue_ms
    restore = costs["restore_wall_ms"] + prices.restore_queue_ms
    write_pressure = (
        costs["encode_ms"] * (prices.gpu_ms if mode == "GG" else prices.cpu_ms)
        + costs["seal_ms"] * prices.cpu_ms + costs["d2h_ms"] * prices.pcie_ms
        + staging * (write / 1000) * prices.staging_gib_second
    )
    restore_pressure = (
        costs["decode_ms"] * (prices.cpu_ms if mode == "CC" else prices.gpu_ms)
        + costs["crc_ms"] * prices.cpu_ms + costs["h2d_ms"] * prices.pcie_ms
        + (raw * restore / 1000 * prices.staging_gib_second if mode == "CC" else 0)
    )
    result = {"recompute": {"value_ms": 0.0}}
    for tier, probability, capacity_price, io_write, io_read in (
        ("host", state.host_hit_probability, prices.host_gib_second, 0, 0),
        ("ssd", state.ssd_accept_probability, prices.ssd_gib_second,
         costs["ssd_write_ms"], costs["ssd_read_ms"]),
    ):
        accepted = state.expected_reuses * probability
        io_queue = prices.ssd_queue_ms if tier == "ssd" else 0
        # SSD reads can spend resources without a later admission. Use the
        # attempted revisit rate for read cost and accepted visits for savings.
        read_attempts = state.expected_reuses if tier == "ssd" else 0
        breakdown = {
            "saved_ms": accepted * state.recompute_ms,
            "write_ms": write + io_write + io_queue,
            "restore_ms": accepted * restore + read_attempts * (io_read + io_queue),
            "occupancy_ms": resident * state.residence_seconds * capacity_price,
            "contention_ms": write_pressure + accepted * restore_pressure
                            + prices.ssd_ms * (io_write + read_attempts * io_read),
            "risk_ms": accepted * state.restore_failure_probability * state.recompute_ms,
        }
        value = breakdown["saved_ms"] - sum(v for k, v in breakdown.items() if k != "saved_ms")
        result[tier] = {"value_ms": value, "physical_gib": resident, **breakdown}
    return result


def validate(models, rows):
    groups = {}
    for row in rows:
        if row["split"] != "holdout":
            continue
        for stage in STAGES:
            actual = row.get(stage, 0.0)
            if actual <= 0:
                continue
            key = f'{row["mode"]}/{row["kind"]}/{stage}'
            predicted = predict(models, row["mode"], row["kind"], row["batch"], stage)
            groups.setdefault(key, []).append((predicted, actual))
    result = {}
    for key, pairs in groups.items():
        mode, kind, stage = key.split("/")
        params = models[f"{mode}/{kind}"]["stages"][stage]
        abs_pct = [abs(p-a) / a * 100 for p, a in pairs]
        result[key] = {
            "n": len(pairs),
            "median_predicted_ms": statistics.median(p for p, _ in pairs),
            "median_observed_ms": statistics.median(a for _, a in pairs),
            "median_absolute_pct_error": statistics.median(abs_pct),
            "p95_absolute_pct_error": quantile(abs_pct, 0.95),
            "fraction_inside_empirical_training_residual_interval": sum(
                params["residual_p05_ms"] <= a-p <= params["residual_p95_ms"]
                for p, a in pairs
            ) / len(pairs),
        }
    return result
