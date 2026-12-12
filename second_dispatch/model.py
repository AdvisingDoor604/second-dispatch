"""Second Dispatch Verification: low-fidelity simulation model.

Everything here is SIMULATED. No measured facility telemetry is used.

By default, job progress is proportional to node power (P_cap / P_full).
With a floor throughput override, progress varies linearly from that fraction at
the node's power floor to 100% at full power.
Benchmark profiles interpolate measured GPU throughput ratios across the modeled
node's floor-to-full power range.
    Rate is measured in minutes of full-power work completed per minute.
    Brief check: with 742 W nodes capped at 200 W, 20 % of a job takes 16.4 min
    and 40 % takes 32.8 min. That implies a full-power job length of about
    22.1 min (derived here, not stated in the brief). See brief_example().

Units: time in minutes, node power in W, aggregate power in kW, energy in kWh.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from datetime import datetime, timedelta
from math import ceil

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass
class Job:
    job_id: str
    nodes: int
    work_min: float  # total work, expressed as minutes at full node power
    start_min: float
    deadline_min: float
    p_full_w: float = 742.0
    p_floor_w: float = 200.0
    flexible: bool = True


@dataclass
class Event:
    name: str
    start_min: float
    duration_min: float
    request_kw: float

    @property
    def end_min(self) -> float:
        return self.start_min + self.duration_min


@dataclass
class Facility:
    base_kw: float = 300.0  # non-flexible load (other IT, lighting, ...)
    idle_w: float = 0.0  # draw of a node that has no running job
    policy: str = "deadline-aware"  # or "uniform-cap" (naive comparison)
    # Optional simplified thermal: cooling follows IT load with a first-order lag
    thermal: bool = False
    cooling_ratio: float = 0.35  # steady-state cooling kW per IT kW
    cooling_tau_min: float = 8.0
    # Optional simplified battery
    battery: bool = False
    batt_kwh: float = 20.0
    batt_kw: float = 40.0
    batt_charge_kw: float = 20.0  # recharge rate after an event (adds rebound)
    floor_throughput: float | None = None  # fraction of full throughput at each job's power floor
    throughput_curve: str | None = None  # overrides floor_throughput when selected


POLICIES = ("deadline-aware", "uniform-cap")
BENCHMARK_SOURCE = "https://arxiv.org/html/2603.16164v1"
BENCHMARK_POWER_W = (200, 300, 400, 500, 600, 700)
# Tables 3 and 4. Units within each series cancel when normalized to 700 W.
BENCHMARK_THROUGHPUT = {
    "H100 ResNet-50": (842.78, 1312.8, 1426.0, 1463.2, 1475.0, 1479.3),
    "H200 LLM inference": (571.8, 1255.0, 1804.2, 2063.7, 2289.7, 2417.5),
}
BENCHMARK_POWER_FRACTIONS = tuple((p - 200) / 500 for p in BENCHMARK_POWER_W)
BENCHMARK_RATES = {
    name: tuple(value / values[-1] for value in values)
    for name, values in BENCHMARK_THROUGHPUT.items()
}


def default_jobs() -> list[Job]:
    rows = [
        # id, nodes, work_min, start, deadline
        ("J01", 32, 60, 0, 75),
        ("J02", 16, 40, 0, 70),
        ("J03", 64, 95, 0, 105),
        ("J04", 24, 30, 5, 60),
        ("J05", 48, 80, 0, 120),
        ("J06", 8, 25, 10, 50),
        ("J07", 32, 70, 0, 90),
        ("J08", 40, 50, 15, 90),
        ("J09", 16, 100, 0, 115),
        ("J10", 24, 45, 0, 65),
        ("J11", 32, 35, 30, 85),
        ("J12", 8, 40, 0, 48),
    ]
    return [Job(*r) for r in rows]


def jobs_to_df(jobs: list[Job]) -> pd.DataFrame:
    return pd.DataFrame([asdict(j) for j in jobs])


def df_to_jobs(df: pd.DataFrame) -> list[Job]:
    jobs = []
    for r in df.dropna(subset=["job_id"]).to_dict("records"):
        jobs.append(
            Job(
                job_id=str(r["job_id"]),
                nodes=int(r["nodes"]),
                work_min=float(r["work_min"]),
                start_min=float(r["start_min"]),
                deadline_min=float(r["deadline_min"]),
                p_full_w=float(r.get("p_full_w", 742.0)),
                p_floor_w=float(r.get("p_floor_w", 200.0)),
                flexible=bool(r.get("flexible", True)),
            )
        )
    return jobs


def validate_jobs(jobs: list[Job]) -> list[str]:
    errs = []
    ids = [j.job_id for j in jobs]
    if len(ids) != len(set(ids)):
        errs.append("Job IDs must be unique.")
    for j in jobs:
        if not np.isfinite([j.work_min, j.start_min, j.deadline_min, j.p_full_w, j.p_floor_w]).all():
            errs.append(f"{j.job_id}: work, times and power must be finite numbers.")
            continue
        if j.nodes <= 0 or j.work_min <= 0:
            errs.append(f"{j.job_id}: nodes and work must be positive.")
        if not (0 < j.p_floor_w <= j.p_full_w):
            errs.append(f"{j.job_id}: need 0 < floor W <= full W.")
        if j.deadline_min <= j.start_min:
            errs.append(f"{j.job_id}: deadline must be after start.")
    return errs


# --------------------------------------------------------------------------
# Brief example (unit check of the progress assumption)
# --------------------------------------------------------------------------


def time_at_cap(work_fraction: float, full_len_min: float, p_cap_w: float, p_full_w: float) -> float:
    """Minutes to finish `work_fraction` of a job at a fixed cap."""
    return work_fraction * full_len_min * p_full_w / p_cap_w


def brief_example(p_full_w=742.0, p_cap_w=200.0, deadline_min=20.0) -> pd.DataFrame:
    # Derive the implied full-power job length from the brief's 20 % -> 16.4 min figure.
    full_len = 16.4 * p_cap_w / (0.2 * p_full_w)
    rows = []
    for frac, stated in [(0.2, 16.4), (0.4, 32.8)]:
        t = time_at_cap(frac, full_len, p_cap_w, p_full_w)
        rows.append(
            {
                "work fraction": f"{frac:.0%}",
                "brief (min)": stated,
                "model (min)": round(t, 2),
                "meets 20 min deadline": t <= deadline_min,
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["implied_full_len_min"] = full_len
    return df


# --------------------------------------------------------------------------
# Feasibility and dispatch planning
# --------------------------------------------------------------------------


def _running(job: Job, remaining: float, t: float) -> bool:
    return job.start_min <= t + 1e-9 and remaining > 1e-9


def _progress_rate(job: Job, power_w: float, floor_throughput: float | None,
                   throughput_curve: str | None = None) -> float:
    if power_w == job.p_full_w:
        return 1.0
    if throughput_curve is not None:
        power_fraction = (power_w - job.p_floor_w) / (job.p_full_w - job.p_floor_w)
        return float(np.interp(power_fraction, BENCHMARK_POWER_FRACTIONS,
                               BENCHMARK_RATES[throughput_curve]))
    if floor_throughput is None:
        return power_w / job.p_full_w
    fraction_of_power_cut = (job.p_full_w - power_w) / (job.p_full_w - job.p_floor_w)
    return 1 - fraction_of_power_cut * (1 - floor_throughput)


def job_capability(job: Job, remaining: float, t: float, d: float,
                   floor_throughput: float | None = None,
                   throughput_curve: str | None = None) -> dict:
    """Max reduction one job can give for a window [t, t+d] and still meet its deadline.

    Plan: hold the job at a fixed power for the window, then full power.
    With slack S and w minutes of overlap with the deadline, the job can lose at
    most S / w of its throughput. Invert the selected throughput curve to find
    the deepest cap that preserves that much progress.
    Reduction is measured against the job running at full power (pre-event level).
    """
    full_kw = job.nodes * job.p_full_w / 1000
    D = job.deadline_min - t
    W = remaining
    S = D - W
    floor_frac = 1 - job.p_floor_w / job.p_full_w
    out = {
        "job_id": job.job_id,
        "nodes": job.nodes,
        "running": _running(job, remaining, t),
        "remaining_work_min": round(W, 2),
        "time_to_deadline_min": round(D, 2),
        "slack_min": round(S, 2),
        "full_kw": round(full_kw, 2),
    }
    out["adds_kw"] = 0.0
    if not out["running"]:
        if t < job.start_min < t + d and remaining > 1e-9:
            # Starts inside the window: it ADDS load against the pre-event meter.
            # Cap it as far as its own slack allows from its start time.
            sub = job_capability(job, remaining, job.start_min, t + d - job.start_min,
                                 floor_throughput, throughput_curve)
            out.update(red_frac=sub["red_frac"], reduction_kw=0.0, cap_w=sub["cap_w"],
                       adds_kw=full_kw * (1 - sub["red_frac"]),
                       limit=f"starts in window (t={job.start_min:g})")
            return out
        out.update(red_frac=0.0, reduction_kw=0.0, cap_w=None,
                   limit="not started" if job.start_min > t else "finished")
        return out
    if not job.flexible:
        out.update(red_frac=0.0, reduction_kw=0.0, cap_w=job.p_full_w, limit="not flexible")
        return out
    floor_loss = 1 - _progress_rate(job, job.p_floor_w, floor_throughput, throughput_curve)
    if S < -1e-9 or (S <= 0 and floor_loss > 0):
        out.update(red_frac=0.0, reduction_kw=0.0, cap_w=job.p_full_w,
                   limit="at risk: no slack (must run full)")
        return out
    w = max(min(d, D), 1e-9)
    if floor_loss > 0 and S < w * floor_loss:
        if throughput_curve is None:
            red = floor_frac * S / (w * floor_loss)
        else:
            power_fraction = np.interp(1 - S / w, BENCHMARK_RATES[throughput_curve],
                                       BENCHMARK_POWER_FRACTIONS)
            red = floor_frac * (1 - float(power_fraction))
        limit = "deadline slack"
    else:
        red, limit = floor_frac, "hardware floor"
    out.update(red_frac=red, reduction_kw=full_kw * red,
               cap_w=job.p_full_w * (1 - red), limit=limit)
    return out


def feasibility_table(jobs, remaining: dict, t: float, d: float,
                      floor_throughput: float | None = None,
                      throughput_curve: str | None = None) -> pd.DataFrame:
    return pd.DataFrame([
        job_capability(j, remaining[j.job_id], t, d, floor_throughput, throughput_curve)
        for j in jobs
    ])


def battery_capability(fac: Facility, soc_kwh: float, d: float) -> float:
    if not fac.battery or d <= 0:
        return 0.0
    return max(0.0, min(fac.batt_kw, soc_kwh * 60.0 / d))


def max_reduction_kw(jobs, remaining, t, d, fac: Facility, soc_kwh: float) -> tuple[float, float]:
    """(IT kW, battery kW) deadline-safe reduction sustainable for duration d.

    Net of load added by jobs scheduled to start inside the window, so the figure
    holds against the pre-event meter for the whole window (conservative: it takes
    no credit for jobs that finish during the window). Battery power first covers
    any added load that IT caps cannot offset.
    """
    tbl = feasibility_table(jobs, remaining, t, d, fac.floor_throughput, fac.throughput_curve)
    net_it = float(tbl["reduction_kw"].sum() - tbl["adds_kw"].sum())
    battery = battery_capability(fac, soc_kwh, d)
    return max(0.0, net_it), max(0.0, battery + min(0.0, net_it))


def feasibility_curve(jobs, remaining, t, fac, soc_kwh, d_max=90.0, n=90) -> pd.DataFrame:
    rows = []
    for d in np.linspace(1.0, d_max, n):
        it, b = max_reduction_kw(jobs, remaining, t, d, fac, soc_kwh)
        rows.append({"duration_min": d, "it_kw": it, "battery_kw": b, "total_kw": it + b})
    return pd.DataFrame(rows)


def max_duration_for(request_kw, jobs, remaining, t, fac, soc_kwh, d_max=240.0) -> float:
    """Longest duration (min) for which request_kw is deadline-safe. 0 if none."""
    def ok(d):
        it, b = max_reduction_kw(jobs, remaining, t, d, fac, soc_kwh)
        return it + b >= request_kw - 1e-6

    if not ok(0.1):
        return 0.0
    if ok(d_max):
        return d_max
    lo, hi = 0.1, d_max
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def _allocate_dispatch(jobs, table, request_kw: float, battery_limit: float, *, fixed_cap=None) -> dict:
    gross = float(table["reduction_kw"].sum())
    adds = float(table["adds_kw"].sum())
    fixed_cut_kw = 0.0 if fixed_cap is None else fixed_cap[0].nodes * (fixed_cap[0].p_full_w - fixed_cap[1]) / 1000
    net_it = fixed_cut_kw + gross - adds
    it_max = max(0.0, net_it)
    caps = {}
    if request_kw <= 0 or net_it + battery_limit <= 0:
        return {"caps": caps, "it_kw": 0.0, "it_max_kw": it_max,
                "battery_kw": 0.0, "shortfall_kw": max(0.0, request_kw)}
    # A negative net IT contribution reserves part of the battery for new load.
    it_target = min(request_kw, net_it)
    scale = min(1.0, max(0.0, (it_target + adds - fixed_cut_kw) / gross)) if gross > 0 else 0.0
    by_id = {job.job_id: job for job in jobs}
    for row in table.itertuples():
        if row.running and row.reduction_kw > 0:
            job = by_id[row.job_id]
            caps[job.job_id] = job.p_full_w - scale * row.reduction_kw * 1000 / job.nodes
        elif row.adds_kw > 0:
            caps[row.job_id] = row.cap_w
    if fixed_cap is not None:
        caps[fixed_cap[0].job_id] = fixed_cap[1]
    batt = min(max(0.0, request_kw - it_target), battery_limit)
    return {"caps": caps, "it_kw": it_target, "it_max_kw": it_max, "battery_kw": batt,
            "shortfall_kw": max(0.0, request_kw - it_target - batt)}


def plan_event(jobs, remaining, t, ev: Event, fac: Facility, soc_kwh: float) -> dict:
    d = ev.duration_min
    R = ev.request_kw
    battery_limit = battery_capability(fac, soc_kwh, d)
    caps: dict[str, float] = {}
    if R <= 0:
        it_target = 0.0
        it_max = max_reduction_kw(jobs, remaining, t, d, fac, 0.0)[0]
    elif fac.policy == "uniform-cap":
        # Naive comparison: one common cap for every running flexible job, ignoring deadlines.
        run = [j for j in jobs if _running(j, remaining[j.job_id], t) and j.flexible]
        nodes = sum(j.nodes for j in run)
        it_target = 0.0
        if nodes:
            cut_w = R * 1000 / nodes
            for j in run:
                c = max(j.p_floor_w, j.p_full_w - cut_w)
                caps[j.job_id] = c
                it_target += j.nodes * (j.p_full_w - c) / 1000
        # Report the true deadline-safe max for comparison; uniform-cap may exceed it.
        it_max = max_reduction_kw(jobs, remaining, t, d, fac, 0.0)[0]
    else:
        tbl = feasibility_table(jobs, remaining, t, d, fac.floor_throughput, fac.throughput_curve)
        return _allocate_dispatch(jobs, tbl, R, battery_limit)
    batt = min(max(0.0, R - it_target), battery_limit)
    return {
        "caps": caps,
        "it_kw": it_target,
        "it_max_kw": it_max,
        "battery_kw": batt,
        "shortfall_kw": max(0.0, R - it_target - batt),
    }


# --------------------------------------------------------------------------
# Time-stepped simulation
# --------------------------------------------------------------------------


@dataclass
class SimResult:
    ts: pd.DataFrame  # facility time series
    job_power: pd.DataFrame  # kW per job over time
    job_remaining: pd.DataFrame  # remaining full-power work (min) per job over time
    finish: dict  # job_id -> finish time (min) or None
    snapshots: dict  # event name -> {"t", "remaining", "soc"}
    plans: dict  # event name -> plan dict
    log: list  # evidence entries


RECOVERY_WINDOW_MIN = 30.0


@dataclass(frozen=True)
class StagedRelease:
    duration_min: float
    retained_fraction: float

    def __post_init__(self):
        if not 0 < self.duration_min < RECOVERY_WINDOW_MIN:
            raise ValueError(f"Stage duration must be between 0 and {RECOVERY_WINDOW_MIN:g} minutes.")
        if not 0 < self.retained_fraction < 1:
            raise ValueError("Retained fraction must be between 0 and 1.")


@dataclass(frozen=True)
class CapCalibration:
    job_id: str
    full_w: float
    cap_w: float
    duration_min: float
    prior_cap_w: float
    prior_duration_min: float
    gap_min: float
    with_prior_cap: tuple[float, float]
    without_prior_cap: tuple[float, float]


@dataclass(frozen=True)
class EventReplay:
    event_name: str
    plan: dict
    throughput_curve: str | None
    staged_release: StagedRelease | None = None
    capped_rate_discount: float = 0.0
    calibrated_rates: dict[str, float] | None = None


def simulate(jobs, events, fac: Facility, horizon=130.0, dt=0.05,
             t0: datetime | None = None, *, replay: EventReplay | None = None) -> SimResult:
    t0 = t0 or datetime(2026, 12, 7, 14, 0, 0)
    events = sorted(events, key=lambda e: e.start_min)
    n = int(round(horizon / dt)) + 1
    times = np.arange(n) * dt
    rem = {j.job_id: float(j.work_min) for j in jobs}
    finish = {j.job_id: None for j in jobs}
    soc = fac.batt_kwh if fac.battery else 0.0
    log: list[dict] = []
    snapshots, plans = {}, {}
    active_plan, active_ev = None, None
    stage_until = None
    caps, rates = {}, {}

    def clock(t):
        return (t0 + timedelta(minutes=float(t))).strftime("%Y-%m-%d %H:%M:%S")

    def add(t, kind, msg, **data):
        log.append({"t_min": round(float(t), 2), "clock": clock(t), "kind": kind,
                    "message": msg, "data": data})

    def rates_for_caps(caps_w, curve, discount=0.0, calibrated_rates=None):
        result = {}
        for job in jobs:
            if job.job_id not in caps_w:
                continue
            if calibrated_rates is not None and job.job_id in calibrated_rates:
                result[job.job_id] = calibrated_rates[job.job_id]
                continue
            power = caps_w[job.job_id]
            rate = _progress_rate(job, power, fac.floor_throughput, curve)
            if discount and power < job.p_full_w:
                # Full stress below 80% of the floor-to-full range, tapering to zero at full power.
                stress_weight = min(1.0, 5 * (job.p_full_w - power) / (job.p_full_w - job.p_floor_w))
                rate *= 1 - discount * stress_weight
            result[job.job_id] = rate
        return result

    add(0, "start", f"Simulation start. Policy: {fac.policy}. {len(jobs)} jobs, "
        f"{sum(j.nodes for j in jobs)} nodes. SIMULATED DATA ONLY.")

    rec_it, rec_cool, rec_batt, rec_meter, rec_soc, rec_ev = ([] for _ in range(6))
    jp = np.zeros((n, len(jobs)))
    jr = np.zeros((n, len(jobs)))
    cool = None
    started_logged = set()

    for k, t in enumerate(times):
        # event transitions
        ev_now = next((e for e in events if e.start_min <= t + 1e-9 < e.end_min - 1e-9), None)
        if ev_now is not active_ev:
            stage_until = None
            caps, rates = {}, {}
            if active_ev is not None:
                stage = (replay.staged_release if replay is not None and replay.event_name == active_ev.name
                         and ev_now is None else None)
                if stage is not None and active_plan["caps"]:
                    stage_until = t + stage.duration_min
                    caps = {
                        j.job_id: j.p_full_w - stage.retained_fraction * (j.p_full_w - active_plan["caps"][j.job_id])
                        for j in jobs if j.job_id in active_plan["caps"]
                        and (not replay.calibrated_rates or j.job_id not in replay.calibrated_rates)
                    }
                    rates = rates_for_caps(caps, replay.throughput_curve, replay.capped_rate_discount)
                    add(t, "event_end", f"{active_ev.name} ended. Retaining {stage.retained_fraction:.0%} of each "
                        f"IT power cut for {stage.duration_min:g} min.", caps_w=caps)
                else:
                    add(t, "event_end", f"{active_ev.name} ended; caps released, jobs back to full power.")
            if ev_now is not None:
                snapshots[ev_now.name] = {"t": float(t), "remaining": dict(rem), "soc": soc}
                if replay is not None and ev_now.name == replay.event_name:
                    active_plan = replay.plan
                    caps = active_plan["caps"]
                    rates = rates_for_caps(caps, replay.throughput_curve, replay.capped_rate_discount,
                                           replay.calibrated_rates)
                else:
                    active_plan = plan_event(jobs, rem, t, ev_now, fac, soc)
                    caps = active_plan["caps"]
                    rates = rates_for_caps(caps, fac.throughput_curve)
                plans[ev_now.name] = active_plan
                add(t, "event_start",
                    f"{ev_now.name}: request {ev_now.request_kw:.1f} kW for {ev_now.duration_min:.1f} min. "
                    f"Dispatched IT {active_plan['it_kw']:.1f} kW (deadline-safe max "
                    f"{active_plan['it_max_kw']:.1f} kW), battery {active_plan['battery_kw']:.1f} kW, "
                    f"shortfall {active_plan['shortfall_kw']:.1f} kW.",
                    caps_w={k2: round(v, 1) for k2, v in active_plan["caps"].items()})
            else:
                active_plan = None
            active_ev = ev_now

        if stage_until is not None and t >= stage_until - 1e-9:
            add(t, "stage_end", "Staged release ended. Remaining jobs can return to full power.")
            stage_until = None
            caps, rates = {}, {}
        it_kw = 0.0
        for i, j in enumerate(jobs):
            r = rem[j.job_id]
            if j.start_min <= t + 1e-9 and r > 1e-9:
                if j.job_id not in started_logged and t > 0:
                    add(t, "job_start", f"{j.job_id} started ({j.nodes} nodes).")
                started_logged.add(j.job_id)
                p = caps.get(j.job_id, j.p_full_w)
                kw = j.nodes * p / 1000
                rate = rates.get(j.job_id, 1.0)
                if r <= rate * dt + 1e-9:
                    finish[j.job_id] = float(t + r / rate)
                    rem[j.job_id] = 0.0
                    late = finish[j.job_id] - j.deadline_min
                    add(finish[j.job_id], "job_done",
                        f"{j.job_id} finished at t={finish[j.job_id]:.2f} "
                        + ("(on time)" if late <= 1e-6 else f"(LATE by {late:.2f} min)"),
                        deadline_min=j.deadline_min)
                else:
                    rem[j.job_id] = r - rate * dt
            else:
                kw = j.nodes * fac.idle_w / 1000
            jp[k, i] = kw
            jr[k, i] = rem[j.job_id]
            it_kw += kw

        # battery
        batt = 0.0  # + discharge (reduces meter), - charge (adds to meter)
        if fac.battery:
            if active_plan is not None and active_plan["battery_kw"] > 0 and soc > 0:
                batt = min(active_plan["battery_kw"], soc * 60 / dt)
                soc -= batt * dt / 60
            elif soc < fac.batt_kwh and (active_plan is None or (
                not active_plan["caps"] and active_plan["battery_kw"] == 0
            )):
                batt = -min(fac.batt_charge_kw, (fac.batt_kwh - soc) * 60 / dt)
                soc -= batt * dt / 60

        # thermal
        if fac.thermal:
            target = fac.cooling_ratio * it_kw
            cool = target if cool is None else cool + (target - cool) * dt / fac.cooling_tau_min
        else:
            cool = 0.0

        rec_it.append(it_kw)
        rec_cool.append(cool)
        rec_batt.append(batt)
        rec_meter.append(fac.base_kw + it_kw + cool - batt)
        rec_soc.append(soc)
        rec_ev.append(active_ev.name if active_ev else "")

    ids = [j.job_id for j in jobs]
    ts = pd.DataFrame({"t_min": times, "it_kw": rec_it, "cooling_kw": rec_cool,
                       "battery_kw": rec_batt, "meter_kw": rec_meter, "soc_kwh": rec_soc,
                       "event": rec_ev})
    ts["clock"] = [t0 + timedelta(minutes=float(x)) for x in times]
    log.sort(key=lambda e: e["t_min"])
    return SimResult(ts, pd.DataFrame(jp, columns=ids).assign(t_min=times),
                     pd.DataFrame(jr, columns=ids).assign(t_min=times),
                     finish, snapshots, plans, log)


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


METER_TOLERANCE_KW = 1e-6  # Allow numerical roundoff in the simulated meter.


def verify_events(res: SimResult, events, base: SimResult, pre_window_min=2.0,
                  *, tolerance_kw=METER_TOLERANCE_KW, precision=1,
                  prior_dispatch_only: SimResult | None = None) -> pd.DataFrame:
    """Check commitments against pre-event power and report counterfactual reductions."""
    # The last sample marks the horizon and has no observed interval after it.
    ts = res.ts.iloc[:-1]
    events = sorted(events, key=lambda e: e.start_min)
    active_dispatches = {name for name, plan in res.plans.items() if plan["caps"] or plan["battery_kw"] > 0}

    def reduction_against(baseline, window):
        meter = baseline.ts.iloc[:-1].set_index("t_min").meter_kw.reindex(window.t_min)
        if window.empty or meter.isna().any():
            return None
        return round(float((meter.to_numpy() - window.meter_kw.to_numpy()).mean()), precision)

    rows = []
    for index, e in enumerate(events):
        pre = ts[(ts.t_min >= e.start_min - pre_window_min - 1e-9) & (ts.t_min < e.start_min - 1e-9)]
        win = ts[(ts.t_min >= e.start_min - 1e-9) & (ts.t_min < e.end_min - 1e-9)]
        window_complete = (res.ts.t_min.iat[-1] >= e.end_min - 1e-9 and not win.empty
                           and win.event.eq(e.name).all())
        baseline_clean = not pre.empty and not pre.event.isin(active_dispatches).any()
        pre_kw = float(pre.meter_kw.mean())
        last_pre_kw = float(pre.meter_kw.iat[-1]) if not pre.empty else float("nan")
        avg_pre_kw = pre_kw - win.meter_kw.mean()
        min_pre_kw = pre_kw - win.meter_kw.max()
        min_last_pre_kw = last_pre_kw - win.meter_kw.max()
        sustained_kw = min(min_pre_kw, min_last_pre_kw)
        plan = res.plans.get(e.name)
        planned_kw = max(0.0, e.request_kw - plan["shortfall_kw"]) if plan is not None else 0.0
        rows.append({
            "event": e.name,
            "start_min": e.start_min,
            "duration_min": e.duration_min,
            "request_kw": e.request_kw,
            "planned_kw": planned_kw,
            "window_complete": bool(window_complete),
            "pre_event_baseline_clean": bool(baseline_clean),
            "pre_event_meter_kw": round(pre_kw, precision),
            "last_pre_event_meter_kw": round(last_pre_kw, precision),
            "avg_vs_pre_kw": round(float(avg_pre_kw), precision),
            "min_vs_pre_kw": round(float(min_pre_kw), precision),
            "min_vs_last_pre_kw": round(float(min_last_pre_kw), precision),
            "avg_vs_counterfactual_kw": reduction_against(base, win),
            "avg_vs_prior_dispatch_only_kw": reduction_against(prior_dispatch_only, win)
            if prior_dispatch_only is not None and index == len(events) - 1 else None,
            "met_avg": bool(window_complete and baseline_clean and avg_pre_kw >= e.request_kw - tolerance_kw),
            "met_every_step": bool(window_complete and baseline_clean and sustained_kw >= e.request_kw - tolerance_kw),
            "met_plan_every_step": bool(window_complete and baseline_clean and planned_kw > 0
                                        and sustained_kw >= planned_kw - tolerance_kw),
        })
    return pd.DataFrame(rows)


def deadline_report(jobs, res: SimResult, base: SimResult) -> pd.DataFrame:
    rows = []
    for j in jobs:
        f, bf = res.finish[j.job_id], base.finish[j.job_id]
        rows.append({
            "job_id": j.job_id,
            "nodes": j.nodes,
            "deadline_min": j.deadline_min,
            "finish_no_events": None if bf is None else round(bf, 2),
            "finish_with_events": None if f is None else round(f, 2),
            "delay_min": None if (f is None or bf is None) else round(f - bf, 2),
            "status": "unfinished" if f is None else ("on time" if f <= j.deadline_min + 1e-6 else "LATE"),
        })
    return pd.DataFrame(rows)


def _prepare_shared_replay(jobs, events, fac, tested_curve, reference, baseline,
                           recovery_limit_kw, prior_dispatch_only, calibrated_cap=None):
    events = sorted(events, key=lambda e: e.start_min)
    ev = events[-1]
    snap = reference.snapshots[ev.name]
    t, remaining, soc = snap["t"], snap["remaining"], snap["soc"]
    duration = ev.duration_min
    table = feasibility_table(jobs, remaining, t, duration, fac.floor_throughput, fac.throughput_curve)
    tested = feasibility_table(jobs, remaining, t, duration, throughput_curve=tested_curve)
    # Require both deadlines per job. For a job joining the window, count its
    # larger safe cap as load that the running jobs and battery must offset.
    table["reduction_kw"] = np.minimum(table.reduction_kw, tested.reduction_kw)
    higher_new_load = tested.adds_kw > table.adds_kw
    table.loc[higher_new_load, ["adds_kw", "cap_w"]] = tested.loc[higher_new_load, ["adds_kw", "cap_w"]]
    fixed_cut_kw = 0.0
    if calibrated_cap is not None:
        job, power = calibrated_cap
        fixed_cut_kw = job.nodes * (job.p_full_w - power) / 1000
        table.loc[table.job_id == job.job_id, "reduction_kw"] = 0.0
    battery_limit = battery_capability(fac, soc, duration)
    net_it = float(table.reduction_kw.sum() - table.adds_kw.sum())

    horizon = float(reference.ts.t_min.iat[-1])
    dt = float(reference.ts.t_min.iat[1])
    t0 = reference.ts.clock.iat[0]
    if prior_dispatch_only is None:
        prior_dispatch_only = simulate(jobs, events[:-1], fac, horizon, dt, t0) if len(events) > 1 else baseline
    release = ceil((ev.end_min - 1e-9) / dt) * dt
    recovery_end = release + RECOVERY_WINDOW_MIN
    recovery_complete = horizon >= recovery_end - 1e-9
    times = reference.ts.t_min.to_numpy()
    recovery = (times[:-1] >= release - 1e-9) & (times[:-1] < recovery_end - 1e-9)
    later = times[:-1] >= recovery_end - 1e-9
    recovery_times = times[:-1][recovery]
    recovery_steps = np.minimum(times[1:][recovery], recovery_end) - recovery_times
    tolerance_kw = METER_TOLERANCE_KW
    baseline_meter = baseline.ts.iloc[:-1].set_index("t_min").meter_kw
    no_event_meter = baseline_meter.reindex(recovery_times).to_numpy()
    later_baseline = baseline_meter.reindex(times[:-1][later]).to_numpy()
    prior_only_meter = prior_dispatch_only.ts.iloc[:-1].set_index("t_min").meter_kw.reindex(recovery_times).to_numpy()
    if not np.isfinite(no_event_meter).all() or not np.isfinite(prior_only_meter).all():
        raise ValueError("Recovery baseline must have finite meter samples on the replay time grid.")
    baseline_complete = all(f is not None and f <= horizon + 1e-9 for f in baseline.finish.values())
    baseline_complete = baseline_complete and np.isfinite(later_baseline).all()

    def run_case(assessment, curve, request, plan, stage, discount, record_series, calibrated_rates):
        trial = replace(ev, request_kw=request)
        res = simulate(jobs, [*events[:-1], trial], fac, horizon, dt, t0,
                       replay=EventReplay(ev.name, plan, curve, stage, discount, calibrated_rates))
        verification = verify_events(res, [trial], baseline, precision=6,
                                     prior_dispatch_only=prior_dispatch_only).iloc[0]
        deadlines = deadline_report(jobs, res, baseline)
        meter = res.ts.meter_kw.to_numpy()[:-1]
        recovery_meter = meter[recovery]
        rebound = recovery_meter - no_event_meter
        incremental_rebound = recovery_meter - prior_only_meter
        excess = np.maximum(0.0, rebound)
        peak = float(excess.max()) if excess.size else None
        later_rebound = meter[later] - later_baseline
        later_peak = (max(0.0, float(later_rebound.max()))
                      if later_rebound.size and np.isfinite(later_rebound).all() else None)
        margins = {j.job_id: j.deadline_min - res.finish[j.job_id] for j in jobs
                   if remaining[j.job_id] > 0 and res.finish[j.job_id] is not None}
        tightest_job = min(margins, key=margins.get, default=None)
        recovery_limit_met = None
        if recovery_limit_kw is not None and peak is not None:
            if peak > recovery_limit_kw + tolerance_kw:
                recovery_limit_met = False
            elif recovery_complete:
                recovery_limit_met = True
        case = {
            "assessment": assessment,
            "throughput_curve": curve,
            "meter_held": bool(verification.met_plan_every_step),
            "pre_event_baseline_clean": bool(verification.pre_event_baseline_clean),
            "pre_event_meter_kw": None if pd.isna(verification.pre_event_meter_kw)
                                  else float(verification.pre_event_meter_kw),
            "min_reduction_kw": None if pd.isna(verification.min_vs_pre_kw)
                                else float(verification.min_vs_pre_kw),
            "min_reduction_vs_last_pre_kw": None if pd.isna(verification.min_vs_last_pre_kw)
                                             else float(verification.min_vs_last_pre_kw),
            "avg_reduction_vs_prior_dispatch_only_kw": verification.avg_vs_prior_dispatch_only_kw,
            "late_jobs": deadlines.loc[deadlines.status.eq("LATE"), "job_id"].tolist(),
            "unfinished_jobs": deadlines.loc[deadlines.status.eq("unfinished"), "job_id"].tolist(),
            "finish_min": res.finish,
            "minimum_deadline_margin_min": margins.get(tightest_job),
            "minimum_deadline_margin_job": tightest_job,
            "peak_recovery_above_baseline_kw": peak,
            "post_window_peak_above_baseline_kw": later_peak,
            "recovery_excess_kwh": float(excess @ recovery_steps / 60) if excess.size else None,
            "recovery_limit_met": recovery_limit_met,
            "recovery_excess_vs_prior_dispatch_only_kwh":
                float(np.maximum(0.0, incremental_rebound) @ recovery_steps / 60) if excess.size else None,
        }
        if record_series:
            case.update(recovery_vs_baseline_kw=rebound.tolist(),
                        recovery_vs_prior_dispatch_only_kw=incremental_rebound.tolist())
        else:
            finished_in_window = all(f is not None and f <= horizon + 1e-9 for f in res.finish.values())
            battery_ready = not fac.battery or res.ts.soc_kwh.iat[-2] >= fac.batt_kwh - 1e-9
            case["recovery_observed"] = bool(baseline_complete and finished_in_window and battery_ready)
        if calibrated_rates:
            case["calibrated_rates"] = calibrated_rates
        return case

    def plan_for(request, use_calibrated_cap=False):
        return _allocate_dispatch(jobs, table, request, battery_limit,
                                  fixed_cap=calibrated_cap if use_calibrated_cap else None)

    def evaluate_release(request, plan, stage, discount=0.0, record_series=True, rate_interval=None, rate_probes=()):
        curves = [("Planning", fac.throughput_curve, 0.0), ("Tested", tested_curve, 0.0)]
        if discount:
            curves += [("Planning, stressed", fac.throughput_curve, discount), ("Tested, stressed", tested_curve, discount)]
        profiles = [(label, curve, stress, None) for label, curve, stress in curves]
        if rate_interval is not None:
            edges = list(zip(("lower", "upper"), rate_interval))
            edges.extend((f"repeat {index}", rate) for index, rate in enumerate(rate_probes, 1)
                         if rate not in rate_interval)
            profiles = [(f"{label}, trace {edge}", curve, stress, {calibrated_cap[0].job_id: rate})
                        for label, curve, stress in curves for edge, rate in edges]
        cases = [run_case(label, curve, request, plan, stage, stress, record_series, rates)
                 for label, curve, stress, rates in profiles]
        return {
            "verified": all(c["meter_held"] and not c["late_jobs"] and not c["unfinished_jobs"]
                            and (recovery_limit_kw is None or c["recovery_limit_met"] is True) for c in cases),
            "cases": cases,
        }

    metadata = {
        "event": ev.name,
        "capacity_kw": max(0.0, net_it + battery_limit + fixed_cut_kw),
        "shared_plan_policy": "deadline-aware",
        "meter_tolerance_kw": tolerance_kw,
        "recovery_window_min": RECOVERY_WINDOW_MIN,
        "recovery_release_min": release,
        "recovery_observed_min": float(recovery_steps.sum()),
        "recovery_window_complete": recovery_complete,
        "recovery_limit_kw": recovery_limit_kw,
        "post_window_observed_min": max(0.0, horizon - recovery_end),
        "recovery_minutes_after_release": (recovery_times - release).round(8).tolist(),
    }
    if calibrated_cap is not None:
        metadata["capacity_with_job_at_full_kw"] = max(0.0, net_it + battery_limit)
    return metadata, plan_for, evaluate_release


def evaluate_shared_dispatch(jobs, events, fac: Facility, tested_curve: str,
                             reference: SimResult, baseline: SimResult, *,
                             recovery_limit_kw: float | None = None,
                             prior_dispatch_only: SimResult | None = None,
                             staged_release: StagedRelease | None = None) -> dict:
    """Replay the last event under both curves and compare release strategies if requested."""
    ev = max(events, key=lambda e: e.start_min)
    metadata, plan_for, evaluate_release = _prepare_shared_replay(
        jobs, events, fac, tested_curve, reference, baseline, recovery_limit_kw, prior_dispatch_only,
    )
    plan = plan_for(ev.request_kw)
    staged = None
    if staged_release is not None and plan["caps"]:
        dt = float(reference.ts.t_min.iat[1])
        staged = evaluate_release(ev.request_kw, plan, staged_release)
        staged.update(asdict(staged_release), full_release_min=metadata["recovery_release_min"] + ceil(
            (staged_release.duration_min - 1e-9) / dt) * dt)
    return {**metadata, "planned_kw": max(0.0, ev.request_kw - plan["shortfall_kw"]), "plan": plan,
            **evaluate_release(ev.request_kw, plan, None), "staged_release": staged}


RECOVERY_OFFER_STEP_KW = 5.0
RECOVERY_OFFER_LEVELS = 5
RECOVERY_RELEASE_OPTIONS = (
    None,
    StagedRelease(5, 0.25), StagedRelease(5, 0.50),
    StagedRelease(10, 0.25), StagedRelease(10, 0.50),
    StagedRelease(15, 0.25), StagedRelease(15, 0.50),
    StagedRelease(20, 0.25), StagedRelease(20, 0.75),
)


def _calibration_history(calibration, jobs, events, reference):
    job = next((j for j in jobs if j.job_id == calibration.job_id), None)
    ev = events[-1]
    state = reference.snapshots[ev.name]
    if (job is None or not job.flexible or abs(job.p_full_w - calibration.full_w) > 1e-6
            or not job.p_floor_w <= calibration.cap_w < job.p_full_w
            or not _running(job, state["remaining"][job.job_id], state["t"])):
        raise ValueError("The trace needs a matching, running flexible job and a cap allowed by its hardware floor.")
    if ev.duration_min > calibration.duration_min + 1e-9:
        raise ValueError("The request lasts longer than the captured second cap.")
    prior_caps = [(earlier, reference.plans.get(earlier.name, {}).get("caps", {}).get(job.job_id, job.p_full_w))
                  for earlier in events[:-1]]
    prior_caps = [(earlier, watts) for earlier, watts in prior_caps if watts < job.p_full_w - 1e-6]
    if not prior_caps:
        return job, "without_prior_cap", calibration.without_prior_cap
    earlier, watts = prior_caps[0]
    dt = float(reference.ts.t_min.iat[1])
    if (len(prior_caps) != 1 or abs(watts - calibration.prior_cap_w) > 2
            or abs(earlier.duration_min - calibration.prior_duration_min) > 1e-6
            or abs(ev.start_min - earlier.end_min - calibration.gap_min) > 1e-6
            or any(abs(t - round(t / dt) * dt) > 1e-9 for t in (earlier.start_min, earlier.end_min))
            or job.start_min > earlier.start_min):
        raise ValueError("The earlier cap on the calibrated job does not match the trace's power, duration and gap.")
    return job, "with_prior_cap", calibration.with_prior_cap


def screen_recovery_offers(jobs, events, fac: Facility, tested_curve: str,
                           reference: SimResult, baseline: SimResult, *, recovery_limit_kw: float,
                           minimum_deadline_margin_min: float = 0.0, capped_rate_discount: float = 0.0,
                           prior_dispatch_only: SimResult | None = None,
                           calibration: CapCalibration | None = None,
                           calibration_probes: dict[str, tuple[float, ...]] | None = None) -> dict:
    """Find the largest tested offer with a viable release under the given scenarios."""
    if not (np.isfinite(recovery_limit_kw) and recovery_limit_kw >= 0
            and np.isfinite(minimum_deadline_margin_min) and minimum_deadline_margin_min >= 0
            and 0 <= capped_rate_discount < 1):
        raise ValueError("Recovery limit and deadline margin must be finite and nonnegative. Discount must be in [0, 1).")
    events = sorted(events, key=lambda e: e.start_min)
    ev = events[-1]
    horizon = float(reference.ts.t_min.iat[-1])
    dt = float(reference.ts.t_min.iat[1])
    trial_rows = []
    report = {
        "request_kw": ev.request_kw,
        "duration_min": ev.duration_min,
        "horizon_min": horizon,
        "recovery_limit_kw": recovery_limit_kw,
        "minimum_deadline_margin_min": minimum_deadline_margin_min,
        "capped_rate_discount": capped_rate_discount,
        "offer_step_kw": RECOVERY_OFFER_STEP_KW,
        "maximum_offer_levels": RECOVERY_OFFER_LEVELS,
        "release_options": [asdict(s) if s else None for s in RECOVERY_RELEASE_OPTIONS],
        "unavailable_reason": None,
        "trials": trial_rows,
        "selected": None,
    }
    if any(abs(t - round(t / dt) * dt) > 1e-9 for t in (ev.start_min, ev.end_min)):
        report["unavailable_reason"] = "Align the second dispatch start and end to the simulation time grid."
        return report
    if horizon < ev.end_min + RECOVERY_WINDOW_MIN - 1e-9:
        report["unavailable_reason"] = "Extend the simulation to cover at least 30 minutes after the second dispatch."
        return report

    calibrated_cap, rate_interval, rate_probes = None, None, ()
    if calibration is not None:
        try:
            job, history, rate_interval = _calibration_history(calibration, jobs, events, reference)
        except ValueError as exc:
            report["unavailable_reason"] = str(exc)
            return report
        calibrated_cap = (job, calibration.cap_w)
        fixed_cut_kw = job.nodes * (job.p_full_w - calibration.cap_w) / 1000
        snapshot = reference.snapshots[ev.name]
        low_finish = _finish_at_rate(snapshot["t"], snapshot["remaining"][job.job_id], ev.duration_min, rate_interval[0])
        cap_margin = job.deadline_min - low_finish
        report["calibration"] = {**asdict(calibration), "history": history, "rate_interval": rate_interval,
                                 "lower_bound_finish_min_at_cap": low_finish,
                                 "lower_bound_deadline_margin_at_cap_min": cap_margin}
        if calibration_probes is not None:
            rate_probes = calibration_probes[history]
            if any(not rate_interval[0] <= rate <= rate_interval[1] for rate in rate_probes):
                raise ValueError("Every replay probe must lie inside the calibrated throughput range.")
            report["calibration"]["rate_probes"] = rate_probes
    metadata, plan_for, evaluate_release = _prepare_shared_replay(
        jobs, events, fac, tested_curve, reference, baseline, recovery_limit_kw, prior_dispatch_only, calibrated_cap,
    )
    start_kw = min(ev.request_kw, metadata["capacity_kw"])
    report["starting_offer_kw"] = start_kw

    def run_trials(offer, plan, observed_rate):
        commitment = max(0.0, offer - plan["shortfall_kw"])
        if commitment <= METER_TOLERANCE_KW or (
                calibrated_cap is not None and commitment < offer - METER_TOLERANCE_KW):
            return []
        passing = []
        options = RECOVERY_RELEASE_OPTIONS if plan["caps"] else (None,)
        for stage in options:
            cases = evaluate_release(offer, plan, stage, capped_rate_discount, record_series=False,
                                     rate_interval=observed_rate, rate_probes=rate_probes)["cases"]
            peak = max(c["peak_recovery_above_baseline_kw"] for c in cases)
            later_peak = max((c["post_window_peak_above_baseline_kw"] for c in cases
                              if c["post_window_peak_above_baseline_kw"] is not None), default=0.0)
            tightest = min((c for c in cases if c["minimum_deadline_margin_min"] is not None),
                           key=lambda c: c["minimum_deadline_margin_min"], default=None)
            margin = tightest["minimum_deadline_margin_min"] if tightest else None
            rejections = []
            if not all(c["meter_held"] for c in cases):
                rejections.append("Commitment did not hold for every meter check")
            if any(c["late_jobs"] or c["unfinished_jobs"] for c in cases) or (
                    margin is not None and margin < minimum_deadline_margin_min - 1e-6):
                rejections.append("Deadline margin below requirement or job unfinished")
            if max(peak, later_peak) > recovery_limit_kw + METER_TOLERANCE_KW:
                rejections.append("Recovery peak above limit")
            if not all(c["recovery_observed"] for c in cases):
                rejections.append("Workload, battery recharge, or baseline observations incomplete")
            row = {
                "offer_request_kw": offer,
                "commitment_kw": commitment,
                "stage": asdict(stage) if stage else None,
                "peak_first_30_min_kw": peak,
                "peak_through_horizon_kw": max(peak, later_peak),
                "minimum_deadline_margin_min": margin,
                "limiting_job": tightest["minimum_deadline_margin_job"] if tightest else None,
                "limiting_case": tightest["assessment"] if tightest else None,
                "rejections": rejections,
            }
            if calibrated_cap is not None:
                row["calibrated_job_cap_w"] = calibration.cap_w if observed_rate is not None else calibration.full_w
            trial_rows.append(row)
            if not rejections:
                passing.append({**row, "plan": plan, "cases": cases})
        return passing

    def offer_levels(start):
        return {offer for level in range(RECOVERY_OFFER_LEVELS)
                if (offer := start - level * RECOVERY_OFFER_STEP_KW) > METER_TOLERANCE_KW}

    full_levels, capped_levels = offer_levels(start_kw), set()
    if calibrated_cap is not None:
        capped_levels = {offer for offer in full_levels if offer >= fixed_cut_kw - METER_TOLERANCE_KW}
        full_capacity = metadata["capacity_with_job_at_full_kw"]
        steps_to_full = ceil(max(0, start_kw - full_capacity - METER_TOLERANCE_KW) / RECOVERY_OFFER_STEP_KW)
        full_levels = offer_levels(start_kw - steps_to_full * RECOVERY_OFFER_STEP_KW)
        if not full_levels and 0 < full_capacity < RECOVERY_OFFER_STEP_KW:
            full_levels = offer_levels(min(start_kw, full_capacity))
        report["starting_offer_with_job_at_full_kw"] = max(full_levels, default=0.0)
    for offer in sorted(full_levels | capped_levels, reverse=True):
        passing = run_trials(offer, plan_for(offer), None) if offer in full_levels else []
        if offer in capped_levels:
            if cap_margin < minimum_deadline_margin_min - 1e-6:
                trial_rows.append({
                    "offer_request_kw": offer, "commitment_kw": offer, "stage": None,
                    "calibrated_job_cap_w": calibration.cap_w, "release_precheck": True,
                    "peak_first_30_min_kw": None, "peak_through_horizon_kw": None,
                    "minimum_deadline_margin_min": cap_margin, "limiting_job": calibration.job_id,
                    "limiting_case": "Trace lower bound", "rejections": ["Calibrated job misses the deadline margin"],
                })
            else:
                passing.extend(run_trials(offer, plan_for(offer, use_calibrated_cap=True), rate_interval))
        if passing:
            report["selected"] = min(passing, key=lambda x: (
                -x["minimum_deadline_margin_min"] if x["minimum_deadline_margin_min"] is not None else 0,
                x["peak_through_horizon_kw"], x["stage"]["duration_min"] if x["stage"] else 0,
            ))
            break
    return report


def backlog_series(jobs, res: SimResult, base: SimResult) -> pd.DataFrame:
    """Deferred work vs the no-event run, in node-hours of full-power work."""
    nodes = {j.job_id: j.nodes for j in jobs}
    ids = list(nodes)
    diff = (res.job_remaining[ids] - base.job_remaining[ids]).clip(lower=0)
    nh = sum(diff[c] * nodes[c] for c in ids) / 60.0
    return pd.DataFrame({"t_min": res.job_remaining.t_min, "backlog_node_h": nh})


def _finish_at_rate(start: float, work: float, capped_duration: float, rate: float) -> float:
    capped_work = capped_duration * rate
    if work <= capped_work:
        return start + work / rate
    return start + capped_duration + work - capped_work


def deadline_stress_test(jobs, res: SimResult, ev: Event, fac: Facility,
                         tested_curve: str) -> pd.DataFrame:
    """Forecast remaining job finishes with the saved event-start state and caps."""
    snap = res.snapshots[ev.name]
    caps = res.plans[ev.name]["caps"]
    dt = float(res.ts.t_min.iat[1])
    # Match the simulation's first sample at or after each transition.
    cap_end = ceil((ev.end_min - 1e-9) / dt) * dt
    rows = []
    for job in jobs:
        work = snap["remaining"][job.job_id]
        if work <= 1e-9:
            continue
        start = max(snap["t"], ceil((job.start_min - 1e-9) / dt) * dt)
        capped_duration = max(0.0, cap_end - start)
        cap = caps.get(job.job_id, job.p_full_w)
        planned_rate = _progress_rate(job, cap, fac.floor_throughput, fac.throughput_curve)
        tested_rate = _progress_rate(job, cap, None, tested_curve)
        planned_finish = _finish_at_rate(start, work, capped_duration, planned_rate)
        tested_finish = _finish_at_rate(start, work, capped_duration, tested_rate)
        rows.append((job.job_id, cap, job.deadline_min, planned_finish, tested_finish,
                     job.deadline_min - planned_finish, job.deadline_min - tested_finish))
    return pd.DataFrame(rows, columns=["job_id", "cap_w", "deadline_min", "planned_finish_min",
                                       "tested_finish_min", "planned_slack_min", "tested_slack_min"])


def rationale(jobs, res: SimResult, ev: Event, fac: Facility) -> dict:
    """Decision summary for one event from the state snapshot taken at its start."""
    snap = res.snapshots[ev.name]
    t, remn, soc = snap["t"], snap["remaining"], snap["soc"]
    tbl = feasibility_table(jobs, remn, t, ev.duration_min, fac.floor_throughput, fac.throughput_curve)
    it_max, b = max_reduction_kw(jobs, remn, t, ev.duration_min, fac, soc)
    dmax = max_duration_for(ev.request_kw, jobs, remn, t, fac, soc)
    run = tbl[tbl.running]
    limiting = run[run.limit != "hardware floor"].copy()
    limiting["lost_vs_floor_kw"] = [
        round(r.full_kw * (1 - next(j for j in jobs if j.job_id == r.job_id).p_floor_w
                           / next(j for j in jobs if j.job_id == r.job_id).p_full_w) - r.reduction_kw, 2)
        for r in limiting.itertuples()
    ]
    limiting = limiting.sort_values("lost_vs_floor_kw", ascending=False)
    return {
        "t": t,
        "table": tbl,
        "it_max_kw": it_max,
        "battery_kw": b,
        "total_kw": it_max + b,
        "feasible": it_max + b >= ev.request_kw - 1e-6,
        "max_duration_min": dmax,
        "limiting": limiting,
        "soc_kwh": soc,
    }
