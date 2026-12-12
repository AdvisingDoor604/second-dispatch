"""Streamlit front end for the Second Dispatch Verification prototype.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model as m
from calibration import analyze_pair, example_pair
from campaign import CAMPAIGN_FORMAT, analyze_campaign, example_campaign, screen_campaign
from story import render_decision, render_history_comparison, render_timeline, story_styles

st.set_page_config(page_title="Second Dispatch Verification", layout="wide")
screen_recovery_offers = st.cache_data(show_spinner="Testing offers and release schedules…", max_entries=8)(
    m.screen_recovery_offers)
screen_repeat_offers = st.cache_data(show_spinner="Testing observed caps across repeats…", max_entries=8)(
    screen_campaign)

story_styles()
st.html("""
<header class="ds-title">
  <p>Facility simulation</p>
  <h1>Second Dispatch Verification</h1>
</header>
""")


def load_requests(first_kw, second_kw):
    st.session_state.first_request = first_kw
    st.session_state.second_request = second_kw


st.session_state.setdefault("first_request", 30.0)
st.session_state.setdefault("second_request", 125.0)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Scenario", anchor=False)
    e1_req = st.number_input("First reduction request (kW)", min_value=0.0, max_value=2000.0, step=5.0,
                             key="first_request")
    e2_req = st.number_input("Second reduction request (kW)", min_value=0.0, max_value=2000.0, step=5.0,
                             key="second_request")
    with st.expander("Examples"):
        st.button("Load matched-meter example", on_click=load_requests, args=(30.0, 125.0),
                  help="Sets the requests to 30 and 125 kW. Matching meter readings use the default jobs and facility.")
        st.button("Load baseline requests", on_click=load_requests, args=(90.0, 100.0))
    with st.expander("Timing and dispatch"):
        e1_start = st.number_input("First reduction start (min)", 0.0, 200.0, 20.0, 1.0)
        e1_dur = st.number_input("First reduction duration (min)", 1.0, 120.0, 15.0, 1.0)
        gap = st.number_input("Second request, minutes after first ends", 0.0, 120.0, 15.0, 1.0)
        e2_dur = st.number_input("Second reduction duration (min)", 1.0, 120.0, 20.0, 1.0)
        e2_auto = st.checkbox("Dispatch the max feasible amount instead of the request", False)
        horizon = st.number_input("Horizon (min)", 30.0, 600.0, 130.0, 10.0)
    with st.expander("Facility and throughput"):
        policy = st.radio("Dispatch policy", m.POLICIES,
                          help="deadline-aware: cap each job only as far as its slack allows. "
                               "uniform-cap: one cap for all jobs, ignoring deadlines (naive comparison).")
        base_kw = st.number_input("Non-flexible base load (kW)", 0.0, 5000.0, 300.0, 10.0)
        idle_w = st.number_input("Idle node draw (W)", 0.0, 742.0, 0.0, 10.0,
                                 help="Draw of nodes whose job has not started or has finished.")
        throughput_curve = st.selectbox(
            "Throughput curve", (None, *m.BENCHMARK_THROUGHPUT),
            format_func=lambda curve: curve if curve is not None else "Power-proportional / custom floor",
            help="A benchmark curve applies its measured shape to every simulated job's node power range.",
        )
        floor_percent = st.number_input(
            "Throughput at node power floor (%)", min_value=1.0, max_value=100.0,
            value=None, step=1.0, placeholder="Proportional to power", disabled=throughput_curve is not None,
            help="Leave blank to use the brief's power-proportional rule. Enter a percent of full "
                 "throughput at each job's power floor (200 W by default). In between, the model "
                 "interpolates linearly up to 100% throughput at full power.",
        )
    with st.expander("Cooling and battery"):
        thermal = st.checkbox("Simplified thermal (cooling lag)", False)
        cool_ratio = st.slider("Cooling kW per IT kW", 0.0, 1.0, 0.35, 0.05, disabled=not thermal)
        cool_tau = st.slider("Cooling time constant (min)", 1.0, 30.0, 8.0, 1.0, disabled=not thermal)
        battery = st.checkbox("Battery", False)
        batt_kwh = st.number_input("Battery energy (kWh)", 0.0, 2000.0, 20.0, 5.0, disabled=not battery)
        batt_kw = st.number_input("Battery max discharge (kW)", 0.0, 2000.0, 40.0, 5.0, disabled=not battery)
        batt_ch = st.number_input("Battery recharge rate (kW, adds rebound)", 0.0, 2000.0, 20.0, 5.0,
                                  disabled=not battery)

fac = m.Facility(base_kw=base_kw, idle_w=idle_w, policy=policy, thermal=thermal,
                 cooling_ratio=cool_ratio, cooling_tau_min=cool_tau, battery=battery,
                 batt_kwh=batt_kwh, batt_kw=batt_kw, batt_charge_kw=batt_ch,
                 floor_throughput=None if floor_percent is None else floor_percent / 100,
                 throughput_curve=throughput_curve)

# The decision is filled after offer analysis so the selected screen owns the headline.
hero = st.container()
tabs = st.tabs(["Dispatch story", "Offer analysis", "Jobs & deadlines", "Verification", "Evidence log", "Brief check"])

# ---------------------------------------------------------------- jobs
with tabs[2].expander("Edit workload or upload CSV"):
    up = st.file_uploader("Jobs CSV", type="csv")
    base_df = pd.read_csv(up) if up is not None else m.jobs_to_df(m.default_jobs())
    jobs_df = st.data_editor(base_df, num_rows="dynamic", width="stretch", key="jobs")
    st.caption("work_min = minutes of work at full node power. Times are minutes from simulation start.")

try:
    jobs = m.df_to_jobs(jobs_df)
except (KeyError, ValueError, TypeError, OverflowError) as exc:
    st.error(f"Could not read the job table: {exc}")
    st.stop()
errs = m.validate_jobs(jobs)
if not jobs:
    errs.append("Add at least one job to run the simulation.")
if errs:
    st.error("\n".join(errs))
    st.stop()

e1 = m.Event("Reduction 1", e1_start, e1_dur, e1_req)
e2_start = e1.end_min + gap
if e2_start + e2_dur > horizon:
    st.error(f"Extend the horizon to at least {e2_start + e2_dur:g} min to simulate the full second request.")
    st.stop()

# A zero-kW second request takes a decision snapshot while leaving power and
# workload on the first-dispatch-only path, including battery recharge.
pre = m.simulate(jobs, [e1, m.Event("Reduction 2", e2_start, e2_dur, 0.0)], fac, horizon)
snap = pre.snapshots.get("Reduction 2")
if snap is None:
    st.error("The second request falls outside the horizon. Increase the horizon.")
    st.stop()
it2, b2 = m.max_reduction_kw(jobs, snap["remaining"], snap["t"], e2_dur, fac, snap["soc"])
e2_kw = it2 + b2 if e2_auto else e2_req
e2 = m.Event("Reduction 2", e2_start, e2_dur, e2_kw)
events = [e1, e2]

res = m.simulate(jobs, events, fac, horizon)
base = m.simulate(jobs, [], fac, horizon)
ver = m.verify_events(res, events, base, prior_dispatch_only=pre)
dl = m.deadline_report(jobs, res, base)
bl = m.backlog_series(jobs, res, base)
rat = m.rationale(jobs, res, e2, fac)
second_step = base.ts.t_min.searchsorted(rat["t"])
no_first_remaining = {j.job_id: base.job_remaining[j.job_id].iat[second_step - 1] for j in jobs}
no_first_it, no_first_battery = m.max_reduction_kw(
    jobs, no_first_remaining, rat["t"], e2.duration_min, fac, base.ts.soc_kwh.iat[second_step],
)
no_first_kw = no_first_it + no_first_battery
proposed_kw = min(e2.request_kw, rat["total_kw"])

# ---------------------------------------------------------------- decision-time readings
v2 = ver.set_index("event").loc["Reduction 2"]
late = dl[dl.status == "LATE"]
unfinished = dl[dl.status == "unfinished"]
with_first_meter = m.verify_events(res, events, base, precision=6).iloc[-1]
without_first_meter = m.verify_events(base, [e2], base, precision=6).iloc[0]
t2 = rat["t"]
duration_label = f"{e2.duration_min:g} min"
lim = rat["limiting"]

EV_COLORS = {"Reduction 1": "rgba(201,130,59,0.14)", "Reduction 2": "rgba(53,133,118,0.14)"}


def shade(fig):
    for e in events:
        if e.request_kw:
            fig.add_vrect(x0=e.start_min, x1=e.end_min, fillcolor=EV_COLORS[e.name], line_width=0,
                          annotation_text=e.name, annotation_position="top left")


# ---------------------------------------------------------------- second request
with tabs[1]:
    st.subheader("Offer analysis", anchor=False)
    tested_curve = st.selectbox("Test against", tuple(reversed(m.BENCHMARK_THROUGHPUT)))
    forecast = m.deadline_stress_test(jobs, res, e2, fac, tested_curve)
    tested_fac = replace(fac, throughput_curve=tested_curve)
    tested_capacity_kw = sum(m.max_reduction_kw(jobs, snap["remaining"], t2, e2_dur,
                                                 tested_fac, snap["soc"]))
    st.caption(f"From the saved second-request state, {tested_curve} runs with the same caps as the dispatch plan.")
    planned_late = forecast.planned_slack_min < -1e-6
    tested_late = forecast.tested_slack_min < -1e-6
    newly_late = forecast.loc[tested_late & ~planned_late, "job_id"]
    if not newly_late.empty:
        st.warning(f"The same caps would put {', '.join(newly_late)} past deadline under {tested_curve}.")
    with st.expander("Throughput assumptions and job forecasts"):
        st.markdown(f"**Forecast late jobs** · {int(planned_late.sum())} under the selected curve · "
                    f"{int(tested_late.sum())} under {tested_curve}")
        st.caption(f"Recalculating caps under {tested_curve} gives {tested_capacity_kw:.1f} kW "
                   f"of modeled capacity for {duration_label} at the same starting state.")
        st.dataframe(forecast.sort_values("tested_slack_min").rename(columns={
            "job_id": "Job", "cap_w": "Cap (W)", "deadline_min": "Deadline (min)",
            "planned_finish_min": "Planned finish (min)", "tested_finish_min": "Tested finish (min)",
            "planned_slack_min": "Planned slack (min)", "tested_slack_min": "Tested slack (min)",
        }).round(2), width="stretch", hide_index=True)
        st.caption("The reference GPU's 200–700 W range is mapped to each simulated node's floor and full power. "
                   f"[GPU benchmarks, tables 3 and 4]({m.BENCHMARK_SOURCE})")

    shared, offer_screen, offer_comparison, trace_evidence = None, None, None, None
    screen_requested = False
    if st.checkbox("Replay one cap plan under both curves"):
        recovery_limit = st.number_input("Recovery peak limit above baseline (kW)", min_value=0.0,
                                         value=None, step=5.0, placeholder="Optional",
                                         help="Maximum increase above the no-event simulation during the "
                                              "first 30 minutes after the second dispatch ends.")
        stage = None
        if st.checkbox("Compare staged release"):
            duration_control, cut_control = st.columns(2)
            stage_min = duration_control.number_input("Stage length (min)", 1, 29, 5)
            retained_cut = cut_control.number_input("IT power cut retained (%)", 1, 99, 25)
            stage = m.StagedRelease(stage_min, retained_cut / 100)
            st.caption("When the request ends, each capped job keeps this share of its original power cut. "
                       "The other jobs and battery return to their usual recovery behavior.")
        shared = m.evaluate_shared_dispatch(jobs, events, fac, tested_curve, res, base,
                                            recovery_limit_kw=recovery_limit, prior_dispatch_only=pre,
                                            staged_release=stage)
        staged = shared["staged_release"]
        st.caption("This replay uses the deadline-aware policy for the second request and chooses caps "
                   "from the tighter deadline constraint for each job. "
                   "The same caps and battery settings are used in both runs from the same starting state.")
        if shared["verified"]:
            st.success(f"Immediate release: {shared['planned_kw']:.1f} kW for {duration_label} "
                       "verified under both curves in simulation.")
        elif shared["planned_kw"] > 0:
            st.warning(f"Immediate release: the {shared['planned_kw']:.1f} kW plan did not pass both simulated replays.")
        else:
            st.info("No positive dispatch commitment to verify.")
        exceeded = [c["assessment"] for c in shared["cases"] if c["recovery_limit_met"] is False]
        if exceeded:
            st.warning(f"{' and '.join(exceeded)} exceeded the recovery limit of {recovery_limit:g} kW.")
        if not all(c["pre_event_baseline_clean"] for c in shared["cases"]):
            st.warning("The pre-event meter window was missing or overlapped an active dispatch.")
        if not shared["recovery_window_complete"]:
            st.caption(f"{shared['recovery_observed_min']:g} minutes of recovery observed. Extend the simulation to "
                       f"minute {shared['recovery_release_min'] + m.RECOVERY_WINDOW_MIN:g} for the full window.")
        st.caption(f"Deadline-based plan capacity for {duration_label}: {shared['capacity_kw']:.1f} kW. "
                   f"Both strategies use the first {m.RECOVERY_WINDOW_MIN:g} minutes after the dispatch ends. "
                   "The peak limit uses the no-event run. The first-dispatch-only comparison isolates the second event.")
        if staged is not None:
            st.markdown("**Immediate vs staged release**")
            if staged["verified"]:
                st.success(f"Staged release: {shared['planned_kw']:.1f} kW for {duration_label} "
                           "verified under both curves in simulation.")
            else:
                st.warning(f"Staged release: the {shared['planned_kw']:.1f} kW plan did not pass both simulated replays.")
            st.caption(f"Remaining caps lift at minute {staged['full_release_min']:g}. "
                       "The margin covers jobs still owed work at the second request. A negative value means a late finish. "
                       "The last column reports the peak later in the simulated run.")
            comparisons = [("Immediate", shared), ("Staged", staged)]
            st.dataframe(pd.DataFrame([
                {"Release": label, "Curve": case["assessment"], "Meter held": case["meter_held"],
                 "30-min peak (kW)": case["peak_recovery_above_baseline_kw"],
                 "30-min excess (kWh)": case["recovery_excess_kwh"],
                 "Tightest job": case["minimum_deadline_margin_job"],
                 "Deadline margin (min)": case["minimum_deadline_margin_min"],
                 "Jobs late / unfinished": f"{len(case['late_jobs'])} / {len(case['unfinished_jobs'])}",
                 "Later peak (kW)": case["post_window_peak_above_baseline_kw"]}
                for label, strategy in comparisons for case in strategy["cases"]
            ]).round(3), width="stretch", hide_index=True)
            if recovery_limit is not None:
                for label, strategy in comparisons:
                    for case in strategy["cases"]:
                        later_peak = case["post_window_peak_above_baseline_kw"]
                        if later_peak is not None and later_peak > recovery_limit + m.METER_TOLERANCE_KW:
                            st.warning(f"{label}, {case['assessment'].lower()} curve: {later_peak:.1f} kW above "
                                       "the no-event run after the 30-minute check.")
        else:
            comparisons = [("Immediate", shared)]
            if stage is not None:
                st.info("The shared plan has no job caps to stage.")
            st.dataframe(pd.DataFrame([
                {"Replay": c["assessment"], "Meter held": c["meter_held"],
                 "Min. vs pre-event average (kW)": c["min_reduction_kw"],
                 "Min. vs last pre-event sample (kW)": c["min_reduction_vs_last_pre_kw"],
                 "Late jobs": ", ".join(c["late_jobs"]) or "None",
                 "Unfinished jobs": ", ".join(c["unfinished_jobs"]) or "None",
                 "Peak above no events (kW)": c["peak_recovery_above_baseline_kw"],
                 "Energy above no events (kWh)": c["recovery_excess_kwh"],
                 "Energy above first only (kWh)": c["recovery_excess_vs_prior_dispatch_only_kwh"],
                 "Recovery limit": {True: "Met", False: "Exceeded", None: "Pending"}[c["recovery_limit_met"]]
                 if recovery_limit is not None else "Off"}
                for c in shared["cases"]
            ]).round(3), width="stretch", hide_index=True)
        if shared["recovery_minutes_after_release"]:
            reference_label = st.radio("Recovery chart reference", ("No events", "First dispatch only"),
                                       horizontal=True)
            recovery_key = ("recovery_vs_baseline_kw" if reference_label == "No events"
                            else "recovery_vs_prior_dispatch_only_kw")
            recovery_chart = go.Figure()
            for label, strategy in comparisons:
                for case in strategy["cases"]:
                    assessment = case["assessment"]
                    recovery_chart.add_trace(go.Scatter(
                        x=[*shared["recovery_minutes_after_release"], shared["recovery_observed_min"]],
                        y=[*case[recovery_key], case[recovery_key][-1]],
                        name=f"{assessment}, {label.lower()}" if staged is not None else assessment,
                        line_shape="hv",
                        line=dict(color="#2563a8" if assessment == "Planning" else "#b54813",
                                  dash="dot" if staged is not None and label == "Immediate" else "solid"),
                    ))
            if staged is not None:
                stage_end = staged["full_release_min"] - shared["recovery_release_min"]
                if stage_end <= shared["recovery_observed_min"]:
                    recovery_chart.add_vline(x=stage_end, line_dash="dash", line_color="#848484",
                                             annotation_text="Stage ends")
            if recovery_limit is not None and reference_label == "No events":
                recovery_chart.add_hline(y=recovery_limit, line_dash="dash", line_color="#848484",
                                         annotation_text=f"{recovery_limit:g} kW limit")
            recovery_chart.update_layout(title="Site power during recovery", height=350,
                                         xaxis_title="Minutes after the second dispatch ends",
                                         yaxis_title=f"kW relative to {reference_label.lower()}")
            st.plotly_chart(recovery_chart, width="stretch")
        with st.expander("Compare job caps"):
            original_caps = res.plans[e2.name]["caps"]
            shared_caps = shared["plan"]["caps"]
            st.dataframe(pd.DataFrame([
                {"Job": job.job_id, "Original cap (W)": original_caps.get(job.job_id, job.p_full_w),
                 "Shared cap (W)": shared_caps.get(job.job_id, job.p_full_w)}
                for job in jobs if job.job_id in original_caps or job.job_id in shared_caps
            ]).round(2), width="stretch", hide_index=True)

        screen_requested = st.checkbox("Screen offers against recovery and deadline limits")
        if screen_requested:
            if recovery_limit is None:
                st.info("Enter a recovery peak limit to test offers.")
            else:
                st.subheader("Offer under recovery constraints")
                deadline_control, stress_control = st.columns(2)
                margin = deadline_control.number_input("Minimum deadline margin (min)", 0.0, 120.0, 1.0, 0.5)
                stress = stress_control.number_input(
                    "Capped throughput stress (%)", 0, 50, 8,
                    help="Repeat both curves with this throughput reduction at lower caps. The reduction "
                         "tapers to zero near full power. This is a simulation setting.",
                )
                compare_history = st.checkbox("Compare with no first dispatch")
                source = st.selectbox("Workload rate evidence", (
                    "Benchmark curves", "Simulated J03 trace pair", "Simulated J03 repeat campaign",
                    "Upload paired node trace",
                ))
                calibration, campaign, trace_error = None, None, None
                if source != "Benchmark curves":
                    try:
                        if source == "Simulated J03 trace pair":
                            packet = example_pair()
                        elif source == "Simulated J03 repeat campaign":
                            packet = example_campaign()
                        else:
                            trace_file = st.file_uploader("Paired node trace or repeat campaign (JSON)", type="json")
                            if trace_file is None:
                                raise ValueError("Upload a paired trace to screen offers on this evidence.")
                            packet = json.loads(trace_file.getvalue())
                            json.dumps(packet, allow_nan=False)
                            if not isinstance(packet, dict):
                                raise ValueError("A trace file must contain a JSON object.")
                        if packet.get("format") == CAMPAIGN_FORMAT:
                            campaign = analyze_campaign(packet)
                        else:
                            calibration, phase_results = analyze_pair(packet)
                    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
                        trace_error = f"Trace evidence unavailable. {exc}"
                    if calibration is not None:
                        trace_evidence = {"packet": packet, "calibration": vars(calibration), "phases": phase_results}
                        st.caption(f"{calibration.job_id} · {packet['mode'].capitalize()} trace pair. The screen tests "
                                   f"{calibration.cap_w:g} W and full power for this job. It returns the job directly "
                                   "to full power at release. Any percentage stress still applies to the other jobs.")
                        st.table(pd.DataFrame([
                            {"History": "With prior cap" if history == "with_prior_cap" else "Without prior cap",
                             "Early cap rate": f"{phases['early']['rate_interval'][0]:.1%} – {phases['early']['rate_interval'][1]:.1%}",
                             "Late cap rate": f"{phases['late']['rate_interval'][0]:.1%} – {phases['late']['rate_interval'][1]:.1%}"}
                            for history, phases in phase_results.items()
                        ]))
                    if campaign is not None:
                        trace_evidence = {"packet": packet, "campaign": [asdict(setting) for setting in campaign]}
                        st.caption(f"{packet['mode'].capitalize()} runs on {packet['node_id']}. Each cap retains the "
                                   "slowest bound and replays the late midpoint from every repeat.")
                        st.table(pd.DataFrame([
                            {"Node cap (W)": s.calibration.cap_w, "Prior cap run first": s.order_counts[0],
                             "Prior cap run second": s.order_counts[1], "Late throughput by pair": s.contrast}
                            for s in campaign
                        ]))
                        with st.expander("Inspect individual repeats"):
                            st.dataframe(pd.DataFrame([
                                {"Pair": pair["pair_id"], "Cap (W)": s.calibration.cap_w,
                                 "First run": "Prior cap" if pair["order"][0] == "with_prior_cap" else "No prior cap",
                                 "Late with prior cap": f"{pair['phases']['with_prior_cap']['late']['rate_interval'][0]:.1%}–"
                                                        f"{pair['phases']['with_prior_cap']['late']['rate_interval'][1]:.1%}",
                                 "Late without prior cap": f"{pair['phases']['without_prior_cap']['late']['rate_interval'][0]:.1%}–"
                                                           f"{pair['phases']['without_prior_cap']['late']['rate_interval'][1]:.1%}"}
                                for s in campaign for pair in s.pairs
                            ]), width="stretch", hide_index=True)
                trace_job_id = campaign[0].calibration.job_id if campaign else (calibration.job_id if calibration else None)
                screen_options = dict(recovery_limit_kw=recovery_limit, minimum_deadline_margin_min=margin,
                                      capped_rate_discount=stress / 100)
                if campaign is not None:
                    screen_options["campaign"] = campaign
                    screen_driver = screen_repeat_offers
                else:
                    screen_options["calibration"] = calibration
                    screen_driver = screen_recovery_offers
                offer_screen = ({"unavailable_reason": trace_error, "selected": None, "trials": [], "horizon_min": horizon}
                                if trace_error else screen_driver(
                                    jobs, events, fac, tested_curve, res, base, prior_dispatch_only=pre, **screen_options,
                                ))
                selection = offer_screen["selected"]
                applied_trace = offer_screen.get("calibration")
                if calibration is not None and applied_trace is not None and (
                        applied_trace["lower_bound_deadline_margin_at_cap_min"] < margin - 1e-6):
                    st.warning(f"At {calibration.cap_w:g} W, the lower trace bound puts {calibration.job_id} at "
                               f"minute {applied_trace['lower_bound_finish_min_at_cap']:.2f}, below the required deadline margin. "
                               "The screen tests offers with this job at full power.")
                if offer_screen["unavailable_reason"]:
                    st.warning(offer_screen["unavailable_reason"])
                elif selection is None:
                    st.warning("No tested offer satisfied all limits in simulation.")
                else:
                    release = selection["stage"]
                    strategy = (f"retain {release['retained_fraction']:.0%} of the IT cut for "
                                f"{release['duration_min']:g} minutes" if release else "release caps immediately")
                    st.success(f"Largest passing offer tested: {selection['commitment_kw']:.1f} kW for "
                               f"{duration_label}, then {strategy}.")
                    peak_col, margin_col = st.columns(2)
                    peak_col.metric("Worst recovery peak above no events", f"{selection['peak_through_horizon_kw']:.1f} kW")
                    min_margin = selection["minimum_deadline_margin_min"]
                    margin_col.metric("Tightest remaining deadline margin",
                                      f"{min_margin:.2f} min" if min_margin is not None else "No remaining jobs",
                                      selection["limiting_job"], delta_color="off")
                    if trace_job_id is not None:
                        st.markdown(f"**{trace_job_id} during the second dispatch** · "
                                    f"{selection['calibrated_job_cap_w']:g} W per node")
                if campaign is not None:
                    st.markdown("**Offers by captured cap**")
                    cap_rows = []
                    for candidate in offer_screen["campaign_candidates"]:
                        picked = candidate["report"]["selected"]
                        diagnostic = candidate.get("pooling_diagnostic", {})
                        cap_rows.append({
                            "Captured cap (W)": candidate["cap_w"],
                            "Passing offer (kW)": picked["commitment_kw"] if picked else None,
                            "Job power in that offer (W)": picked["calibrated_job_cap_w"] if picked else None,
                            "Finish from mean late bound (min)": diagnostic.get("mean_late_lower_finish_min"),
                            "Finish from slowest bound (min)": diagnostic.get("slowest_observed_lower_finish_min"),
                        })
                    st.dataframe(pd.DataFrame(cap_rows).round(2), width="stretch", hide_index=True)
                st.caption(f"Tests up to {m.RECOVERY_OFFER_LEVELS} offers in {m.RECOVERY_OFFER_STEP_KW:g} kW steps "
                           f"per job power setting and {len(m.RECOVERY_RELEASE_OPTIONS)} release settings per offer. "
                           "It uses the meter "
                           f"checks, all job deadlines and the recovery peak through minute {offer_screen['horizon_min']:g}. "
                           "Battery recharge must finish if enabled. A tie favors the greater deadline margin. "
                           "If stress is enabled, each curve is tested at its nominal and stressed rates.")
                if compare_history and not trace_error:
                    second_only = m.simulate(jobs, [e2], fac, horizon)
                    comparison = screen_driver(jobs, [e2], fac, tested_curve, second_only, base,
                                               prior_dispatch_only=base, **screen_options)
                    summaries = []
                    for tag, simulation, report in (("With first dispatch", res, offer_screen),
                                                     ("Without first dispatch", second_only, comparison)):
                        readings = m.verify_events(simulation, [e2], base, precision=6).iloc[0]
                        state = simulation.snapshots[e2.name]
                        work_h = sum(state["remaining"][job.job_id] * job.nodes / 60 for job in jobs)
                        picked = report["selected"]
                        summaries.append({
                            "scenario": tag,
                            "pre_event_mean_kw": None if pd.isna(readings.pre_event_meter_kw)
                                                 else float(readings.pre_event_meter_kw),
                            "last_pre_event_sample_kw": None if pd.isna(readings.last_pre_event_meter_kw)
                                                        else float(readings.last_pre_event_meter_kw),
                            "clean_pre_event_meter": bool(readings.pre_event_baseline_clean),
                            "remaining_work_node_hours": work_h,
                            "passing_offer_kw": picked["commitment_kw"] if picked else None,
                        })
                        if trace_job_id is not None:
                            summaries[-1]["calibrated_job_cap_w"] = picked["calibrated_job_cap_w"] if picked else None
                        if campaign is not None:
                            summaries[-1]["peak_above_baseline_kw"] = picked["peak_through_horizon_kw"] if picked else None
                    with_first, without_first = summaries
                    matched = (all(c["clean_pre_event_meter"] for c in summaries)
                               and all(with_first[key] == without_first[key]
                                       for key in ("pre_event_mean_kw", "last_pre_event_sample_kw")))
                    if matched and all(c["passing_offer_kw"] is not None for c in summaries):
                        if campaign and with_first["passing_offer_kw"] == without_first["passing_offer_kw"]:
                            st.caption(f"At the same {with_first['pre_event_mean_kw']:.3f} kW pre-request meter "
                                       f"average, both histories pass a {with_first['passing_offer_kw']:.1f} kW offer.")
                        else:
                            st.caption(f"At the same {with_first['pre_event_mean_kw']:.3f} kW pre-request meter "
                                       f"average, the screen offers {with_first['passing_offer_kw']:.1f} kW "
                                       f"with the first dispatch and {without_first['passing_offer_kw']:.1f} kW without it.")
                    st.markdown("**Effect of the first dispatch**")
                    st.dataframe(pd.DataFrame(summaries).drop(columns="clean_pre_event_meter").rename(columns={
                        "scenario": "Scenario", "pre_event_mean_kw": "Pre-event mean (kW)",
                        "last_pre_event_sample_kw": "Last pre-event sample (kW)",
                        "remaining_work_node_hours": "Work remaining (node-h)", "passing_offer_kw": "Tested offer (kW)",
                        "calibrated_job_cap_w": "Calibrated job power (W)",
                        "peak_above_baseline_kw": "Recovery peak (kW)",
                    }).round(3), width="stretch", hide_index=True)
                    if campaign is not None:
                        for summary, report in zip(summaries, (offer_screen, comparison)):
                            for candidate in report["campaign_candidates"]:
                                diagnostic = candidate.get("pooling_diagnostic", {})
                                if diagnostic.get("mean_hides_phase_matched_deadline_miss"):
                                    repeat = next(row for row in diagnostic["phase_matched_forecasts"]
                                                  if row["pair_id"] == diagnostic["worst_phase_matched_pair"])
                                    earliest, latest = repeat["finish_range_min"]
                                    st.warning(f"{summary['scenario']} at {candidate['cap_w']:g} W, the mean late bound "
                                               f"puts {trace_job_id} at minute {diagnostic['mean_late_lower_finish_min']:.2f}. "
                                               f"Using both phases of repeat {repeat['pair_id']} puts it at "
                                               f"minute {earliest:.2f}–{latest:.2f}, past the "
                                               f"minute-{diagnostic['deadline_min']:g} deadline.")
                    offer_comparison = {
                        "pre_event_meter_matched": matched,
                        "scenario_summaries": summaries,
                        "second_only_snapshot": second_only.snapshots[e2.name],
                        "second_only_screen": comparison,
                    }
                if offer_screen["trials"]:
                    rows = pd.DataFrame([
                        {"Offer (kW)": row["commitment_kw"],
                         "Release": (f"{row['stage']['retained_fraction']:.0%} for {row['stage']['duration_min']:g} min"
                                     if row["stage"] else "All schedules" if row.get("release_precheck") else "Immediate"),
                         "Recovery peak (kW)": row["peak_through_horizon_kw"],
                         "Deadline margin (min)": row["minimum_deadline_margin_min"],
                         "Outcome": ", ".join(row["rejections"]) or "Passed"} for row in offer_screen["trials"]
                    ])
                    if trace_job_id is not None:
                        rows.insert(1, f"{trace_job_id} (W)",
                                    [row["calibrated_job_cap_w"] for row in offer_screen["trials"]])
                    with st.expander(f"Review {len(rows)} tested combinations"):
                        st.dataframe(rows.round(3), width="stretch", hide_index=True)

    with st.expander("Planning capacity and job constraints"):
        duration_max = rat["max_duration_min"]
        capacity_col, duration_col = st.columns(2)
        capacity_col.metric("Deadline-safe max (planned)", f"{rat['total_kw']:.1f} kW")
        duration_col.metric("Max duration at requested kW", "None" if duration_max == 0 else
                            "At least 240 min" if duration_max >= 240 else f"{duration_max:.1f} min")
        st.caption(f"Deadline-safe capacity for {duration_label}: {rat['total_kw']:.1f} kW with the first dispatch; "
                   f"{no_first_kw:.1f} kW without it. Both use the same planning throughput curve.")
        curve = m.feasibility_curve(jobs, snap["remaining"], t2, fac, snap["soc"], d_max=max(60.0, 3 * e2_dur))
        fc = go.Figure()
        fc.add_trace(go.Scatter(x=curve.duration_min, y=curve.it_kw, name="IT (deadline-safe)", stackgroup="a"))
        if fac.battery:
            fc.add_trace(go.Scatter(x=curve.duration_min, y=curve.battery_kw, name="Battery", stackgroup="a"))
        fc.add_hline(y=e2.request_kw, line_dash="dash", line_color="#ad5d3a", annotation_text=f"Request {e2.request_kw:g} kW")
        fc.add_vline(x=e2.duration_min, line_dash="dot", annotation_text=f"Request {e2.duration_min:g} min")
        fc.update_layout(title="Planning capacity by duration", xaxis_title="Duration (min)",
                         yaxis_title="Reduction (kW)", height=365)
        st.plotly_chart(fc, width="stretch")
        if fac.policy == "uniform-cap":
            st.caption("The uniform-cap run can miss deadlines. See Verification for the simulation outcome.")
        if fac.thermal:
            st.caption("Cooling lag affects the meter response. See Verification for the simulated site-meter result.")
        st.markdown("**Jobs at the second request**")
        job_options = rat["table"].merge(lim[["job_id", "lost_vs_floor_kw"]], on="job_id", how="left")
        columns = {"job_id": "Job", "running": "Running", "remaining_work_min": "Work left (min)",
                   "time_to_deadline_min": "Time to deadline (min)", "slack_min": "Slack (min)",
                   "cap_w": "Lowest feasible cap (W)", "reduction_kw": "Reduction (kW)",
                   "adds_kw": "New load (kW)", "lost_vs_floor_kw": "Reduction lost (kW)", "limit": "Constraint"}
        st.dataframe(job_options.sort_values("lost_vs_floor_kw", ascending=False)[list(columns)]
                     .rename(columns=columns).round(2), width="stretch", hide_index=True)

with hero:
    render_decision(e2, proposed_kw, rat, screen_requested=screen_requested, screen=offer_screen)

with tabs[0]:
    work_before = [sum(remaining[j.job_id] * j.nodes / 60 for j in jobs)
                   for remaining in (snap["remaining"], no_first_remaining)]
    render_history_comparison((with_first_meter, without_first_meter), work_before,
                              (proposed_kw, min(e2.request_kw, no_first_kw)),
                              screen_requested=screen_requested, screen_comparison=offer_comparison)
    first_planned_kw = float(ver.loc[ver.event == e1.name, "planned_kw"].iat[0])
    render_timeline(e1, e2, first_planned_kw, res, pre, base, bl, screen_requested=screen_requested)
    recovery_delta = (res.ts.meter_kw - base.ts.meter_kw).where(res.ts.t_min >= e2.end_min).dropna()
    if not recovery_delta.empty:
        peak_index = recovery_delta.idxmax()
        st.caption(f"Planning run after second release: peak of **{recovery_delta.loc[peak_index]:+.1f} kW** "
                   f"relative to the no-dispatch run, at minute {res.ts.t_min.loc[peak_index]:g}.")

# ---------------------------------------------------------------- jobs
with tabs[2]:
    st.subheader("Computing nodes")
    phases = {
        "Simulation start": 0.0,
        "First dispatch": res.snapshots["Reduction 1"]["t"],
        "Start of recovery": e1.end_min,
        "Second dispatch": rat["t"],
    }
    phase_control, job_control, page_control = st.columns(3)
    phase = phase_control.selectbox("Node snapshot", phases)
    selected_job = job_control.selectbox("Assigned job", jobs, format_func=lambda job: job.job_id)
    first_node = 1
    if selected_job.nodes > 3:
        first_node = page_control.number_input(
            "First node to show", min_value=1, max_value=selected_job.nodes, step=1,
        )
    sample = res.ts.t_min.searchsorted(phases[phase] - 1e-9)
    job_id = selected_job.job_id
    power_w = res.job_power[job_id].iat[sample] * 1000 / selected_job.nodes
    # Power is sampled at the start of each step and remaining work at its end.
    remaining = res.job_remaining[job_id].iat[sample - 1] if sample else selected_job.work_min
    progress = max(0.0, min(1.0, 1 - remaining / selected_job.work_min))
    st.caption(f"Minute {res.ts.t_min.iat[sample]:g} · {selected_job.nodes} nodes assigned to {job_id}. "
               "Nodes assigned to the same job share power and progress in this simulation.")
    for node, col in zip(range(first_node, min(first_node + 3, selected_job.nodes + 1)), st.columns(3)):
        with col.container(border=True):
            st.markdown(f"**Node {node:03d}**")
            st.markdown(f"**Power** {power_w:.0f} W")
            st.progress(progress)
            st.caption(f"{progress:.0%} complete · {remaining:.1f} min of work left")
            st.caption(f"Deadline at minute {selected_job.deadline_min:g}")

    st.subheader("Job deadlines")

    def color_status(v):
        return "color: #d62728; font-weight: bold" if v == "LATE" else ""
    st.dataframe(dl.style.map(color_status, subset=["status"]), width="stretch", hide_index=True)

    gj = go.Figure()
    for j in jobs:
        gj.add_trace(go.Scatter(x=res.job_remaining.t_min, y=res.job_remaining[j.job_id], name=j.job_id,
                                mode="lines"))
    shade(gj)
    gj.update_layout(title="Remaining work per job (full-power minutes)", xaxis_title="minutes",
                     yaxis_title="remaining work (min)", height=450)
    st.plotly_chart(gj, width="stretch")

    gp = go.Figure()
    for j in jobs:
        gp.add_trace(go.Scatter(x=res.job_power.t_min, y=res.job_power[j.job_id], name=j.job_id,
                                stackgroup="p"))
    shade(gp)
    gp.update_layout(title="IT power by job (kW, stacked)", xaxis_title="minutes", yaxis_title="kW", height=450)
    st.plotly_chart(gp, width="stretch")

# ---------------------------------------------------------------- verification
with tabs[3]:
    if shared is not None:
        st.caption("This tab follows the planning run. Screened offers and their recovery replays appear in Offer analysis.")
    st.markdown("Commitments must hold against both the average of up to two pre-event minutes and the last "
                "pre-event sample. A prior dispatch within that window makes it ineligible for verification. "
                "The two simulated comparisons show what changes without either dispatch or when skipping only the second.")
    st.dataframe(ver, width="stretch", hide_index=True)
    plan_rows = [{"event": k, "it_dispatched_kw": round(p["it_kw"], 1), "it_deadline_safe_max_kw":
                  round(p["it_max_kw"], 1), "battery_kw": round(p["battery_kw"], 1),
                  "shortfall_kw": round(p["shortfall_kw"], 1)} for k, p in res.plans.items()]
    st.markdown("**Dispatch plans**")
    st.dataframe(pd.DataFrame(plan_rows), width="stretch", hide_index=True)
    verification_issues = []
    if v2.planned_kw > 0 and not v2.met_plan_every_step:
        if not v2.window_complete:
            verification_issues.append("The full dispatch window was unavailable.")
        elif not v2.pre_event_baseline_clean:
            verification_issues.append("The pre-event meter window was missing or overlapped an active dispatch.")
        else:
            verification_issues.append("The reduction fell below the dispatch plan during the window.")
    if not late.empty:
        verification_issues.append(f"{len(late)} job(s) late ({', '.join(late.job_id)}).")
    if not unfinished.empty:
        verification_issues.append(f"{len(unfinished)} job(s) unfinished when the simulation ended.")
    if v2.planned_kw > 0 and v2.planned_kw < v2.request_kw - 1e-6:
        st.caption(f"The original {v2.request_kw:.1f} kW request was above the dispatched amount.")
    if v2.planned_kw == 0:
        st.info("Main scenario: no second-dispatch commitment to verify.")
    elif verification_issues:
        st.warning("Main scenario: second dispatch unverified. " + " ".join(verification_issues))
    else:
        st.success(f"Main scenario: second dispatch verified in simulation. The {v2.planned_kw:.1f} kW commitment held "
                   "against the pre-event meter throughout the window and every job met its deadline.")

# ---------------------------------------------------------------- evidence
def evidence_records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


with tabs[4]:
    log_df = pd.DataFrame(res.log)
    kinds = st.multiselect("Show entry types", sorted(log_df.kind.unique()), default=sorted(log_df.kind.unique()))
    st.dataframe(log_df[log_df.kind.isin(kinds)][["clock", "t_min", "kind", "message"]],
                 width="stretch", hide_index=True)
    packet = {
        "note": "SIMULATED evidence packet from the Second Dispatch Verification prototype. Not measured data.",
        "facility": vars(fac),
        "events": [vars(e) for e in events],
        "jobs": evidence_records(m.jobs_to_df(jobs)),
        "simulation": {
            "horizon_min": horizon,
            "step_min": float(res.ts.t_min.iat[1]),
            "start_clock": str(res.ts.clock.iat[0]),
        },
        "decision_snapshots": res.snapshots,
        "dispatch_plans": res.plans,
        "verification": evidence_records(ver),
        "meter_verification": {
            "pre_event_window_min": 2.0,
            "tolerance_kw": m.METER_TOLERANCE_KW,
            "sustained_references": ["pre_event_mean", "last_pre_event_sample"],
            "require_dispatch_free_pre_event_window": True,
            "counterfactuals": {"no_events": [], "prior_dispatch_only": [e1.name]},
        },
        "deadlines": evidence_records(dl),
        "second_request": {k: (evidence_records(v) if isinstance(v, pd.DataFrame) else v)
                           for k, v in rat.items()},
        "deadline_safe_offer_kw": proposed_kw,
        "deadline_safe_capacity_without_first_kw": no_first_kw,
        "throughput_stress_test": {
            "source": m.BENCHMARK_SOURCE,
            "reference_gpu_power_w": m.BENCHMARK_POWER_W,
            "reference_throughput": m.BENCHMARK_THROUGHPUT,
            "tested_curve": tested_curve,
            "capacity_if_caps_are_recalculated_kw": tested_capacity_kw,
            "fixed_cap_forecast": evidence_records(forecast),
        },
        "shared_dispatch_replay": shared,
        "recovery_offer_screen": offer_screen,
        "recovery_offer_comparison": offer_comparison,
        "paired_trace_evidence": trace_evidence,
        "log": res.log,
    }
    st.download_button("Download evidence packet (JSON)", json.dumps(packet, indent=2, allow_nan=False),
                       "evidence_packet.json", "application/json")
    exported_series = res.ts.assign(no_event_meter_kw=base.ts.meter_kw,
                                    prior_dispatch_only_meter_kw=pre.ts.meter_kw)
    st.download_button("Download time series (CSV)", exported_series.to_csv(index=False), "timeseries.csv", "text/csv")

# ---------------------------------------------------------------- brief check
with tabs[5]:
    bx = m.brief_example()
    st.markdown("The brief's original power-proportional example "
                "(742 W nodes capped at 200 W, 20 min deadline).")
    st.caption("The scenario throughput setting applies to the facility simulation.")
    st.dataframe(bx, width="stretch", hide_index=True)
    st.caption(f"Implied full-power job length: {bx.attrs['implied_full_len_min']:.2f} min. This is derived "
               "from the brief's numbers, not stated in it.")
