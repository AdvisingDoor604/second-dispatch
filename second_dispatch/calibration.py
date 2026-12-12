"""Convert paired, fixed-cap node traces into explicit replay inputs."""

from importlib.util import module_from_spec, spec_from_file_location
from math import isfinite
from pathlib import Path

from model import CapCalibration


pilot_source = Path(__file__).resolve().parents[1] / "telemetry_pilot" / "pilot.py"
pilot_spec = spec_from_file_location("dispatch_telemetry_pilot", pilot_source)
pilot = module_from_spec(pilot_spec)
pilot_spec.loader.exec_module(pilot)

PAIR_FORMAT = "paired-node-cap-v1"
POWER_TOLERANCE_W = 2.0


def example_pair(*, cap_w=360, rates=((0.74, 0.50), (0.75, 0.72))):
    """Two synthetic runs from a common checkpoint. J03 slows late after the prior cap."""
    packet = {
        "format": PAIR_FORMAT, "mode": "simulated", "power_scope": "node_input",
        "job_id": "J03", "full_w": 742, "cap_w": cap_w, "work_unit": "work units",
        "prior_cap": {"power_w": 433.02564102564105, "duration_min": 15, "gap_min": 15},
        "runs": {},
    }
    full_end, prior_end, second_start, middle, end = 240, 1140, 2040, 2640, 3240
    for history, early_rate, late_rate, clock_offset, first_rate, first_watts in (
        ("with_prior_cap", *rates[0], 45, 0.85, packet["prior_cap"]["power_w"]),
        ("without_prior_cap", *rates[1], -20, 1.0, 742),
    ):
        packet["runs"][history] = {
            "checkpoint_id": "simulated-j03-checkpoint", "trace": {
                "screen": {"remaining_full_power_s": 720, "available_s": 1200},
                "progress_clock": {"offset_s": clock_offset, "uncertainty_s": 1},
                "full_window": {"start_s": 0, "end_s": full_end, "band_w": [740, 744]},
                "cap_window": {"start_s": second_start, "end_s": end, "band_w": [cap_w - 2, cap_w + 2]},
                "power_intervals": [
                    {"start_s": t, "end_s": t + 30, "min_w": watts, "max_w": watts}
                    for t in range(0, end, 30)
                    for watts in (first_watts if full_end <= t < prior_end else (742 if t < second_start else cap_w),)
                ],
                "progress_samples": [
                    {"time_s": t + clock_offset, "counter_epoch": history,
                     "completed_work": (min(t, second_start) - (1 - first_rate) * max(0, min(t, prior_end) - full_end)
                                        + early_rate * max(0, min(t, middle) - second_start)
                                        + late_rate * max(0, t - middle))}
                    for t in range(0, end + 1, 30)
                ],
            },
        }
    return packet


def analyze_pair(packet):
    """Use the existing clock and power checks separately on each half of each cap run."""
    if packet["format"] != PAIR_FORMAT or packet["mode"] not in ("simulated", "observed"):
        raise ValueError("Expected paired-node-cap-v1 with simulated or observed provenance.")
    if packet["power_scope"] != "node_input":
        raise ValueError("Power bands must represent node input watts.")
    if any(not isinstance(packet[key], str) or not packet[key].strip() for key in ("job_id", "work_unit")):
        raise ValueError("A workload ID and common work unit are required.")
    full_w, cap_w = packet["full_w"], packet["cap_w"]
    prior = packet["prior_cap"]
    values = (full_w, cap_w, prior["power_w"], prior["duration_min"], prior["gap_min"])
    if any(type(v) not in (int, float) or not isfinite(v) for v in values) or not (
            0 < cap_w < full_w and 0 < prior["power_w"] < full_w
            and prior["duration_min"] > 0 and prior["gap_min"] >= 0):
        raise ValueError("Cap powers, duration and gap must be finite and consistent with full power.")
    runs = packet["runs"]
    histories = ("with_prior_cap", "without_prior_cap")
    checkpoints = [runs[label]["checkpoint_id"] for label in histories]
    if not isinstance(checkpoints[0], str) or not checkpoints[0].strip() or checkpoints[0] != checkpoints[1]:
        raise ValueError("Both runs must identify the same checkpoint.")

    readings, ranges, lengths = {}, {}, []
    for label in histories:
        trace = runs[label]["trace"]
        full, cap = trace["full_window"], trace["cap_window"]
        for window, nominal in ((full, full_w), (cap, cap_w)):
            low, high = window["band_w"]
            if not nominal - POWER_TOLERANCE_W <= low <= nominal <= high <= nominal + POWER_TOLERANCE_W:
                raise ValueError(f"{label}: observed power band must bracket the declared power within 2 W.")
        # Check uninterrupted power coverage across the split as well as inside each half.
        whole = pilot.analyze(trace)
        if whole["rate_interval"] is None:
            raise ValueError(f"{label}: {whole['reason']}")
        start, end = cap["start_s"], cap["end_s"]
        prior_end = start - prior["gap_min"] * 60
        prior_start = prior_end - prior["duration_min"] * 60
        prior_w = prior["power_w"] if label == "with_prior_cap" else full_w
        if prior_start < full["end_s"] or not pilot._confirmed_power(trace["power_intervals"], {
                "start_s": prior_start, "end_s": prior_end,
                "band_w": [prior_w - POWER_TOLERANCE_W, prior_w + POWER_TOLERANCE_W]}):
            raise ValueError(f"{label}: prior-cap power is missing or outside the declared band.")
        if prior_end < start and not pilot._confirmed_power(trace["power_intervals"], {
                "start_s": prior_end, "end_s": start,
                "band_w": [full_w - POWER_TOLERANCE_W, full_w + POWER_TOLERANCE_W]}):
            raise ValueError(f"{label}: the recovery gap lacks full-power coverage.")
        lengths.append(end - start)
        middle = (start + end) / 2
        phases = {}
        for phase, left, right in (("early", start, middle), ("late", middle, end)):
            result = pilot.analyze({**trace, "cap_window": {**cap, "start_s": left, "end_s": right}})
            if result["rate_interval"] is None:
                raise ValueError(f"{label}, {phase}: {result['reason']}")
            phases[phase] = result
        ranges[label] = (min(result["rate_interval"][0] for result in phases.values()),
                         max(result["rate_interval"][1] for result in phases.values()))
        readings[label] = phases
    if abs(lengths[0] - lengths[1]) > 1e-6:
        raise ValueError("Both runs must cover the same length of time at the second cap.")
    return CapCalibration(packet["job_id"], full_w, cap_w, lengths[0] / 60,
                          prior["power_w"], prior["duration_min"], prior["gap_min"], **ranges), readings
