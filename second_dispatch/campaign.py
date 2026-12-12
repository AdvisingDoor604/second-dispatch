"""Screen repeated paired captures separately at each supported node cap."""

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from statistics import fmean

from calibration import analyze_pair, example_pair
from model import CapCalibration, _finish_at_rate, screen_recovery_offers

CAMPAIGN_FORMAT = "paired-node-campaign-v1"
HISTORIES = ("with_prior_cap", "without_prior_cap")


@dataclass(frozen=True)
class CapCampaign:
    calibration: CapCalibration
    order_counts: tuple[int, int]
    contrast: str
    pairs: tuple[dict, ...]
    probes: dict[str, tuple[float, ...]]
    mean_late_lower: dict[str, float]


def example_campaign():
    """Simulate a slow repeat without a prior cap at 360 W and a steadier 420 W alternative."""
    start = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    rate_settings = {
        360: (((0.74, 0.49), (0.75, 0.72)), ((0.75, 0.52), (0.76, 0.73)),
              ((0.73, 0.54), (0.75, 0.71)), ((0.74, 0.50), (0.54, 0.40))),
        420: (((0.81, 0.68), (0.84, 0.79)), ((0.82, 0.67), (0.85, 0.80)),
              ((0.80, 0.70), (0.83, 0.78)), ((0.80, 0.69), (0.84, 0.81))),
    }
    rows = []
    for watts, caps in rate_settings.items():
        for index, (label, rates) in enumerate(zip("ABCD", caps)):
            pair_id = f"{watts}-{label}"
            evidence = example_pair(cap_w=watts, rates=rates)
            order = HISTORIES if index % 2 == 0 else HISTORIES[::-1]
            for history in order:
                evidence["runs"][history].update(capture_id=f"{pair_id}-{history}", acquired_at=start.isoformat())
                start += timedelta(minutes=60)
            rows.append({"pair_id": pair_id, "evidence": evidence})
    return {"format": CAMPAIGN_FORMAT, "mode": "simulated", "node_id": "simulated-node-01", "pairs": rows}


def _claim_identifier(value, seen, label):
    if not isinstance(value, str) or not value.strip() or value in seen:
        raise ValueError(f"Each record needs a unique {label}.")
    seen.add(value)


def _capture_digest(trace):
    power = [[float(row[k]) for k in ("start_s", "end_s", "min_w", "max_w")] for row in trace["power_intervals"]]
    progress = [[float(row[k]) for k in ("time_s", "completed_work")] for row in trace["progress_samples"]]
    return sha256(json.dumps([power, progress], allow_nan=False).encode("ascii")).digest()


def analyze_campaign(packet):
    """Build per-cap envelopes and retain the paired comparison behind each envelope."""
    if packet["format"] != CAMPAIGN_FORMAT or packet["mode"] not in ("simulated", "observed"):
        raise ValueError("Expected paired-node-campaign-v1 with simulated or observed provenance.")
    if not isinstance(packet["node_id"], str) or not packet["node_id"].strip() or not packet["pairs"]:
        raise ValueError("Provide the common node ID and at least one pair.")
    by_cap, capture_times = defaultdict(list), []
    pair_ids, capture_ids, digests = set(), set(), set()
    scope = None
    for item in packet["pairs"]:
        pair_id, evidence = item["pair_id"], item["evidence"]
        _claim_identifier(pair_id, pair_ids, "pair ID")
        if evidence["mode"] != packet["mode"]:
            raise ValueError(f"{pair_id}: provenance disagrees with the campaign.")
        try:
            bound, phases = analyze_pair(evidence)
        except ValueError as exc:
            raise ValueError(f"{pair_id}: {exc}") from exc
        runs = evidence["runs"]
        pair_scope = (bound.job_id, bound.full_w, bound.duration_min, bound.prior_cap_w, bound.prior_duration_min,
                      bound.gap_min, evidence["work_unit"], runs[HISTORIES[0]]["checkpoint_id"])
        if scope is not None and scope != pair_scope:
            raise ValueError(f"{pair_id}: job, checkpoint, duration, work units or prior cap differ across pairs.")
        scope = pair_scope
        acquired_at = {}
        for history in HISTORIES:
            run = runs[history]
            _claim_identifier(run["capture_id"], capture_ids, "capture ID")
            digest = _capture_digest(run["trace"])
            if digest in digests:
                raise ValueError(f"{pair_id}: duplicate raw trace cannot count as another capture.")
            digests.add(digest)
            start = datetime.fromisoformat(run["acquired_at"])
            if start.utcoffset() is None:
                raise ValueError(f"{pair_id}: acquisition timestamps must include a timezone.")
            start = start.astimezone(timezone.utc)
            intervals = run["trace"]["power_intervals"]
            duration = intervals[-1]["end_s"] - intervals[0]["start_s"]
            capture_times.append((start, start + timedelta(seconds=duration), run["capture_id"]))
            acquired_at[history] = start
        order = tuple(sorted(HISTORIES, key=acquired_at.get))
        late_prior, late_alone = (phases[h]["late"]["rate_interval"] for h in HISTORIES)
        by_cap[bound.cap_w].append((bound, {
            "pair_id": pair_id, "order": order, "phases": phases,
            "late_contrast_interval": (late_prior[0] - late_alone[1], late_prior[1] - late_alone[0]),
        }))
    capture_times.sort()
    for (_, end, capture_id), (start, _, next_id) in zip(capture_times, capture_times[1:]):
        if start < end:
            raise ValueError(f"Captures {capture_id} and {next_id} overlap on the same node.")

    settings = []
    for watts, collected in sorted(by_cap.items()):
        bounds, pairs = zip(*collected)
        prior_first = sum(pair["order"][0] == HISTORIES[0] for pair in pairs)
        counts = (prior_first, len(pairs) - prior_first)
        if not all(counts):
            raise ValueError(f"{watts:g} W: both acquisition orders are required.")
        ranges = {h: (min(getattr(b, h)[0] for b in bounds), max(getattr(b, h)[1] for b in bounds)) for h in HISTORIES}
        contrasts = [pair["late_contrast_interval"] for pair in pairs]
        if all(hi < 0 for _, hi in contrasts):
            contrast = "Lower after prior cap in every pair"
        elif all(lo > 0 for lo, _ in contrasts):
            contrast = "Higher after prior cap in every pair"
        elif any(hi < 0 for _, hi in contrasts) and any(lo > 0 for lo, _ in contrasts):
            contrast = "Direction varies"
        else:
            contrast = "Unclear within timing bounds"
        # Replay the envelope edges and the late-window midpoint from every repeat.
        late_rates = {h: [pair["phases"][h]["late"]["rate_interval"] for pair in pairs] for h in HISTORIES}
        probes = {h: tuple(sorted({fmean(interval) for interval in late_rates[h]})) for h in HISTORIES}
        pooled = {h: fmean(interval[0] for interval in late_rates[h]) for h in HISTORIES}
        settings.append(CapCampaign(replace(bounds[0], **ranges), counts, contrast, pairs, probes, pooled))
    return tuple(settings)


def _phase_matched_finish(start, work, duration, early_duration, early_rate, late_rate):
    early_work = early_duration * early_rate
    if early_work >= work:
        return start + work / early_rate
    return _finish_at_rate(start + early_duration, work - early_work, duration - early_duration, late_rate)


def screen_campaign(jobs, events, fac, tested_curve, reference, baseline, *, campaign, **limits):
    """Keep each cap's trials and pick the largest passing offer across those exact settings."""
    if not campaign:
        raise ValueError("Provide at least one analyzed cap setting.")
    reports = [screen_recovery_offers(
        jobs, events, fac, tested_curve, reference, baseline, calibration=setting.calibration,
        calibration_probes=setting.probes, **limits,
    ) for setting in campaign]
    passing = [report for report in reports if report["selected"] is not None]
    if passing:
        leading = max(passing, key=lambda r: (r["selected"]["commitment_kw"],
                                              r["selected"]["minimum_deadline_margin_min"],
                                              -r["selected"]["peak_through_horizon_kw"]))
    else:
        leading = next((report for report in reports if not report["unavailable_reason"]), reports[0])
    ev = max(events, key=lambda e: e.start_min)
    snapshot = reference.snapshots[ev.name]
    candidates = []
    for setting, report in zip(campaign, reports):
        applied = report.get("calibration")
        candidate = {"cap_w": setting.calibration.cap_w, "report": report}
        if applied is not None:
            job = next(job for job in jobs if job.job_id == setting.calibration.job_id)
            deadline = job.deadline_min - limits.get("minimum_deadline_margin_min", 0)
            history = applied["history"]
            work = snapshot["remaining"][job.job_id]
            pooled_rate = setting.mean_late_lower[history]
            pooled_finish = _finish_at_rate(snapshot["t"], work, ev.duration_min, pooled_rate)
            slow_finish = applied["lower_bound_finish_min_at_cap"]
            early_duration = min(ev.duration_min, setting.calibration.duration_min / 2)
            forecasts = []
            for pair in setting.pairs:
                phases = pair["phases"][history]
                early, late = (phases[phase]["rate_interval"] for phase in ("early", "late"))
                finish_range = tuple(_phase_matched_finish(snapshot["t"], work, ev.duration_min, early_duration,
                                                           early[index], late[index]) for index in (1, 0))
                forecasts.append({"pair_id": pair["pair_id"], "finish_range_min": finish_range})
            worst_repeat = max(forecasts, key=lambda row: row["finish_range_min"][0])
            candidate["pooling_diagnostic"] = {
                "deadline_min": job.deadline_min, "deadline_with_reserve_min": deadline,
                "mean_late_lower_finish_min": pooled_finish, "slowest_observed_lower_finish_min": slow_finish,
                "mean_hides_reserve_failure": pooled_finish <= deadline + 1e-6 < slow_finish,
                "mean_hides_deadline_miss": pooled_finish <= job.deadline_min + 1e-6 < slow_finish,
                "phase_matched_forecasts": forecasts,
                "worst_phase_matched_pair": worst_repeat["pair_id"],
                "mean_hides_phase_matched_deadline_miss": (
                    pooled_finish <= job.deadline_min + 1e-6 < worst_repeat["finish_range_min"][0]
                ),
            }
        candidates.append(candidate)
    return {**leading, "campaign_candidates": candidates}
