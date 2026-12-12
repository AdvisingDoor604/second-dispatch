"""Screen a fixed-cap workload rate using bounded clock error and interval power.

Power interval times define the reference clock. Raw progress timestamps are
corrected by subtracting the recorded offset. The remaining uncertainty bounds
each corrected timestamp in reference-clock seconds.
"""

import argparse
import json
import math
from pathlib import Path


def example_trace(*, cap_rate=0.24, clock_uncertainty_s=1, cadence_s=30):
    transition = 240
    offset = 45
    return {
        "mode": "simulated",
        "synthetic_truth": {"throughput_fraction": cap_rate, "progress_offset_s": offset},
        "screen": {"remaining_full_power_s": 300, "available_s": 1200},
        "progress_clock": {"offset_s": offset, "uncertainty_s": clock_uncertainty_s},
        "full_window": {"start_s": 0, "end_s": transition, "band_w": [740, 744]},
        "cap_window": {"start_s": transition, "end_s": 480, "band_w": [198, 202]},
        "power_intervals": [
            {"start_s": t, "end_s": t + 30,
             "min_w": 742 if t < transition else 200,
             "max_w": 742 if t < transition else 200}
            for t in range(0, 480, 30)
        ],
        "progress_samples": [
            {"time_s": t + offset,
             "counter_epoch": "simulated-job-1",
             "completed_work": min(t, transition) + cap_rate * max(0, t - transition)}
            for t in range(0, 481, cadence_s)
        ],
    }


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _confirmed_power(intervals, window):
    start, end = window["start_s"], window["end_s"]
    low, high = window["band_w"]
    covered_until = start
    for row in intervals:
        if row["end_s"] <= start or row["start_s"] >= end:
            continue
        if row["start_s"] > covered_until or not low <= row["min_w"] <= row["max_w"] <= high:
            return False
        covered_until = row["end_s"]
    return covered_until >= end


def _progress_interval(samples, window, offset, uncertainty):
    usable = [
        (timestamp - offset, work)
        for timestamp, work in samples
        if window["start_s"] <= timestamp - offset - uncertainty
        and timestamp - offset + uncertainty <= window["end_s"]
    ]
    if len(usable) < 2:
        return None
    (start, before), (end, after) = usable[0], usable[-1]
    elapsed = end - start
    if elapsed <= 2 * uncertainty:
        return None
    work = after - before
    return {"time_s": [start, end], "work_delta": work,
            "rate_interval": [work / (elapsed + 2 * uncertainty),
                              work / (elapsed - 2 * uncertainty)]}


def analyze(packet):
    full_window, cap_window = packet["full_window"], packet["cap_window"]
    for window in (full_window, cap_window):
        low, high = window["band_w"]
        start, end = window["start_s"], window["end_s"]
        if not all(map(_finite, (start, end, low, high))) or start >= end or not 0 <= low <= high:
            raise ValueError("Each window needs finite ordered times and a valid power band.")
    if full_window["end_s"] > cap_window["start_s"]:
        raise ValueError("The full-power window must end before or at the start of the cap window.")
    if cap_window["band_w"][1] >= full_window["band_w"][0]:
        raise ValueError("The captured cap band must lie entirely below the full-power band.")
    offset = packet["progress_clock"]["offset_s"]
    uncertainty = packet["progress_clock"]["uncertainty_s"]
    if not _finite(offset) or (uncertainty is not None and (not _finite(uncertainty) or uncertainty < 0)):
        raise ValueError("Clock offset must be finite and clock uncertainty nonnegative or null.")
    remaining = packet["screen"]["remaining_full_power_s"]
    available = packet["screen"]["available_s"]
    if not _finite(remaining) or not _finite(available) or remaining <= 0 or available <= 0:
        raise ValueError("Remaining full-power work and available time must be positive and finite.")
    required_rate = remaining / available
    if not math.isfinite(required_rate):
        raise ValueError("Required rate must be finite.")
    result = {"required_rate": required_rate, "unchecked_rate": None, "rate_interval": None,
              "full_progress": None, "cap_progress": None, "verdict": "insufficient_evidence"}

    intervals = packet["power_intervals"]
    previous_end = -math.inf
    for row in intervals:
        start, end, low, high = (row[key] for key in ("start_s", "end_s", "min_w", "max_w"))
        if not all(map(_finite, (start, end, low, high))) or not previous_end <= start < end or not 0 <= low <= high:
            raise ValueError("Power intervals must be ordered, positive-length and non-overlapping, with valid extrema.")
        previous_end = end
    for label, window in (("Full-power", full_window), ("Capped", cap_window)):
        if not _confirmed_power(intervals, window):
            return {**result, "reason": f"{label} window has a power coverage gap or out-of-band extrema."}

    progress_rows = packet["progress_samples"]
    epochs = [row.get("counter_epoch") for row in progress_rows]
    if not all(isinstance(epoch, str) and epoch for epoch in epochs) or len(set(epochs)) != 1:
        return {**result, "reason": "Progress counter identity is missing or changes during the trace."}
    samples = [(row["time_s"], row["completed_work"]) for row in progress_rows]
    if any(not _finite(time) or not _finite(work) or work < 0 for time, work in samples):
        raise ValueError("Progress times and cumulative work must be finite, and work must be nonnegative.")
    if any(t1 >= t2 or w1 > w2 for (t1, w1), (t2, w2) in zip(samples, samples[1:])):
        return {**result, "reason": "Progress times are out of order or the cumulative counter decreased."}

    raw_full = _progress_interval(samples, full_window, 0, 0)
    raw_cap = _progress_interval(samples, cap_window, 0, 0)
    if raw_full and raw_cap and raw_full["work_delta"] > 0:
        result["unchecked_rate"] = raw_cap["rate_interval"][0] / raw_full["rate_interval"][0]
    if uncertainty is None:
        return {**result, "reason": "No valid bound on progress timestamp error."}

    full = _progress_interval(samples, full_window, offset, uncertainty)
    cap = _progress_interval(samples, cap_window, offset, uncertainty)
    result.update(full_progress=full, cap_progress=cap)
    if not full or not cap or full["work_delta"] <= 0:
        return {**result, "reason": "Need two separated in-window progress readings per phase and positive full-power progress."}

    full_low, full_high = full["rate_interval"]
    cap_low, cap_high = cap["rate_interval"]
    lower, upper = cap_low / full_high, cap_high / full_low
    result["rate_interval"] = [lower, upper]
    if lower >= required_rate:
        result.update(verdict="meets_required_rate", reason="The entire rate interval meets the required throughput.")
    elif upper < required_rate:
        result.update(verdict="below_required_rate", reason="The entire rate interval falls below the required throughput.")
    else:
        result.update(verdict="inconclusive", reason="The rate interval crosses the required throughput.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", action="store_true", help="generate a deterministic synthetic trace")
    source.add_argument("--input", type=Path, help="read a trace with the example packet's trace structure")
    parser.add_argument("--output", type=Path, help="save the input trace and result as JSON")
    args = parser.parse_args()
    if args.example:
        trace = example_trace()
    else:
        payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
        trace = payload.get("trace", payload)
    result = {"trace": trace, "result": analyze(trace)}
    payload = json.dumps(result, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(json.dumps(result["result"], allow_nan=False, indent=2))
    else:
        print(payload)


if __name__ == "__main__":
    main()
