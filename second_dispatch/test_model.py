import pytest

import model as m


def test_job_with_missing_work_is_invalid():
    job = m.Job("A", nodes=1, work_min=float("nan"), start_min=0, deadline_min=50)
    assert m.validate_jobs([job])


def test_brief_example_reproduced():
    bx = m.brief_example()
    assert list(bx["model (min)"]) == pytest.approx([16.4, 32.8], abs=0.01)
    assert list(bx["meets 20 min deadline"]) == [True, False]


def test_single_job_capability_matches_slack_formula():
    j = m.Job("A", nodes=10, work_min=50, start_min=0, deadline_min=60)
    # t=0, slack 10 min, window 20 min -> reduction fraction 0.5 (< floor limit 0.73)
    c = m.job_capability(j, remaining=50, t=0, d=20)
    assert c["limit"] == "deadline slack"
    assert c["red_frac"] == pytest.approx(0.5)
    assert c["reduction_kw"] == pytest.approx(10 * 742 * 0.5 / 1000)


@pytest.mark.parametrize(("floor_rate", "slack", "reduction_fraction"), [
    (0.24, 10, (1 - 200 / 742) * 0.5 / 0.76),
    (0.57, 10, 1 - 200 / 742),
    (1.0, 0, 1 - 200 / 742),
])
def test_floor_throughput_controls_both_planning_and_work(floor_rate, slack, reduction_fraction):
    job = m.Job("A", nodes=10, work_min=50, start_min=0, deadline_min=50 + slack)
    fac = m.Facility(floor_throughput=floor_rate)
    remaining = {"A": job.work_min}
    duration = 20
    it_kw, _ = m.max_reduction_kw([job], remaining, 0, duration, fac, 0)
    assert it_kw == pytest.approx(10 * 742 * reduction_fraction / 1000)

    event = m.Event("Reduction 1", 0, duration, it_kw)
    result = m.simulate([job], [event], fac, horizon=70)
    cap_w = result.plans[event.name]["caps"]["A"]
    expected_rate = 1 - (1 - floor_rate) * (742 - cap_w) / (742 - 200)
    assert result.finish["A"] == pytest.approx(50 + duration * (1 - expected_rate))
    assert result.finish["A"] <= job.deadline_min + 1e-6


def test_benchmark_curve_controls_both_planning_and_work():
    rate_at_300_w = 1312.8 / 1479.3
    job = m.Job("A", nodes=1, work_min=20 - 10 * (1 - rate_at_300_w),
                start_min=0, deadline_min=20, p_full_w=742, p_floor_w=200)
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    event = m.Event("Reduction 1", 0, 10, 1)
    result = m.simulate([job], [event], fac, horizon=30)
    # Use the 300 W point at 20% of the model node's floor-to-full span.
    assert result.plans[event.name]["caps"]["A"] == pytest.approx(200 + 0.2 * 542)
    assert result.finish["A"] == pytest.approx(job.deadline_min)


def test_stress_test_holds_caps_fixed_and_reports_the_deadline_risk():
    job = m.Job("A", nodes=1, work_min=27, start_min=0, deadline_min=30, p_full_w=700)
    completed = m.Job("Completed", nodes=1, work_min=1, start_min=0, deadline_min=2)
    later = m.Job("Later", nodes=1, work_min=5, start_min=18, deadline_min=30)
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    event = m.Event("Reduction 2", 5, 10, 0.4)
    result = m.simulate([job, completed, later], [event], fac, horizon=40)
    forecast = m.deadline_stress_test([job, completed, later], result, event, fac,
                                      "H200 LLM inference").set_index("job_id")
    assert set(forecast.index) == {"A", "Later"}
    assert forecast.loc["A", "cap_w"] == pytest.approx(300)
    assert forecast.loc["A", "planned_finish_min"] == pytest.approx(result.finish["A"])
    assert forecast.loc["A", "tested_finish_min"] == pytest.approx(27 + 10 * (1 - 1255.0 / 2417.5))
    assert forecast.loc["A", "planned_slack_min"] > 0 > forecast.loc["A", "tested_slack_min"]
    assert forecast.loc["Later", "tested_finish_min"] == pytest.approx(23)
    assert result.plans[event.name]["caps"]["A"] == pytest.approx(300)


def test_shared_dispatch_respects_both_curves_job_by_job():
    jobs = [m.Job("A", 1, 20, 0, 27.2, p_full_w=700),
            m.Job("B", 1, 20, 0, 24, p_full_w=700)]
    fac = m.Facility()
    tested = m.Facility(throughput_curve="H200 LLM inference")
    event = m.Event("Reduction 2", 5, 10, 1.0)
    result = m.simulate(jobs, [event], fac, horizon=35)
    base = m.simulate(jobs, [], fac, horizon=35)
    snap = result.snapshots[event.name]
    single_plans = [m.plan_event(jobs, snap["remaining"], snap["t"], event, scenario, snap["soc"])
                    for scenario in (fac, tested)]

    shared = m.evaluate_shared_dispatch(jobs, [event], fac, tested.throughput_curve, result, base)
    for job in jobs:
        assert shared["plan"]["caps"][job.job_id] == pytest.approx(
            max(plan["caps"][job.job_id] for plan in single_plans)
        )
    assert shared["planned_kw"] < min(plan["it_kw"] for plan in single_plans)
    assert shared["verified"]
    assert len(shared["cases"]) == 2
    assert all(case["meter_held"] and not case["late_jobs"] for case in shared["cases"])


def test_shared_dispatch_does_not_verify_a_meter_shortfall():
    job = m.Job("A", 1, 6, 0, 25, p_full_w=700)
    fac = m.Facility(idle_w=650)
    event = m.Event("Reduction 2", 5, 10, 0.4)
    result = m.simulate([job], [event], fac, horizon=35)
    base = m.simulate([job], [], fac, horizon=35)

    shared = m.evaluate_shared_dispatch([job], [event], fac, "H200 LLM inference", result, base)

    assert shared["planned_kw"] == pytest.approx(0.4)
    assert not shared["verified"]
    assert all(not case["meter_held"] and not case["late_jobs"] for case in shared["cases"])


def test_shared_dispatch_checks_recovery_even_when_meter_and_deadlines_pass():
    jobs = [m.Job("A", 1, 12, 0, 45, p_full_w=700)]
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    event = m.Event("Reduction 2", 5, 5, 0.4)

    def replay(horizon, limit):
        result = m.simulate(jobs, [event], fac, horizon=horizon)
        base = m.simulate(jobs, [], fac, horizon=horizon)
        return m.evaluate_shared_dispatch(jobs, [event], fac, "H200 LLM inference", result, base,
                                          recovery_limit_kw=limit)

    shared = replay(40, 0.5)
    assert shared["recovery_window_complete"]
    assert shared["recovery_window_min"] == 30
    assert shared["recovery_limit_kw"] == 0.5
    assert all(case["meter_held"] and not case["late_jobs"] for case in shared["cases"])
    assert all(case["peak_recovery_above_baseline_kw"] == pytest.approx(0.7)
               for case in shared["cases"])
    assert all(case["recovery_excess_kwh"] > 0 for case in shared["cases"])
    assert all(case["recovery_limit_met"] is False for case in shared["cases"])
    assert not shared["verified"]
    assert replay(40, 0.7)["verified"]

    incomplete = replay(30, 1.0)
    assert all(case["meter_held"] and not case["unfinished_jobs"] for case in incomplete["cases"])
    assert not incomplete["recovery_window_complete"]
    assert all(case["recovery_limit_met"] is None for case in incomplete["cases"])
    assert not incomplete["verified"]


def test_recovery_can_isolate_the_second_event_from_the_first():
    jobs = [m.Job("A", 1, 12, 0, 45, p_full_w=700)]
    fac = m.Facility()
    events = [m.Event("First", 2, 5, 0.4), m.Event("Second", 8, 2, 0.2)]
    full = m.simulate(jobs, events, fac, horizon=40)
    base = m.simulate(jobs, [], fac, horizon=40)
    first_only = m.simulate(jobs, events[:1], fac, horizon=40)
    observed = m.verify_events(full, events, base, prior_dispatch_only=first_only).iloc[1]
    assert observed.avg_vs_prior_dispatch_only_kw == pytest.approx(0.2)
    shared = m.evaluate_shared_dispatch(jobs, events, fac, "H200 LLM inference", full, base,
                                       prior_dispatch_only=first_only)
    planning = shared["cases"][0]
    assert planning["recovery_excess_vs_prior_dispatch_only_kwh"] > 0
    assert planning["recovery_excess_vs_prior_dispatch_only_kwh"] < planning["recovery_excess_kwh"]


def test_staged_recovery_preserves_dispatch_and_measures_from_same_release():
    job = m.Job("A", 1, 10.5, 0, 20, p_full_w=700)
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    event = m.Event("Second", 5, 5, 0.4)
    result = m.simulate([job], [event], fac, horizon=45)
    base = m.simulate([job], [], fac, horizon=45)
    shared = m.evaluate_shared_dispatch(
        [job], [event], fac, fac.throughput_curve, result, base, recovery_limit_kw=0.6,
        staged_release=m.StagedRelease(5, 0.5),
    )
    staged = shared["staged_release"]
    assert not shared["verified"] and staged["verified"]
    assert staged["full_release_min"] == pytest.approx(15)
    assert staged["cases"][0]["min_reduction_kw"] == shared["cases"][0]["min_reduction_kw"]
    assert staged["cases"][0]["peak_recovery_above_baseline_kw"] == pytest.approx(0.5)
    assert staged["cases"][0]["recovery_excess_kwh"] < shared["cases"][0]["recovery_excess_kwh"]
    assert 0 < staged["cases"][0]["minimum_deadline_margin_min"] < shared["cases"][0]["minimum_deadline_margin_min"]


def test_staged_recovery_rechecks_deadlines_under_the_replayed_curve():
    job = m.Job("A", 1, 12, 0, 14.5, p_full_w=700)
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    event = m.Event("Second", 5, 5, 0.4)
    result = m.simulate([job], [event], fac, horizon=45)
    base = m.simulate([job], [], fac, horizon=45)
    shared = m.evaluate_shared_dispatch(
        [job], [event], fac, "H200 LLM inference", result, base,
        staged_release=m.StagedRelease(5, 0.5),
    )
    assert shared["verified"]
    staged = shared["staged_release"]
    assert not staged["verified"]
    assert staged["cases"][0]["late_jobs"] == []
    assert staged["cases"][1]["late_jobs"] == ["A"]
    assert staged["cases"][1]["meter_held"]
    remaining_at_full_release = 12 - 5 - 5 * 1255.0 / 2417.5 - 5 * 2063.7 / 2417.5
    expected_finish = 15 + remaining_at_full_release
    assert staged["cases"][1]["finish_min"]["A"] == pytest.approx(expected_finish)


def test_staged_recovery_exposes_rebound_beyond_the_common_window():
    jobs = m.default_jobs()
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    events = [m.Event("First", 20, 15, 90), m.Event("Second", 50, 20, 125)]
    result = m.simulate(jobs, events, fac)
    base = m.simulate(jobs, [], fac)
    shared = m.evaluate_shared_dispatch(
        jobs, events, fac, "H200 LLM inference", result, base, recovery_limit_kw=90,
        staged_release=m.StagedRelease(20, 0.75),
    )
    assert shared["post_window_observed_min"] == pytest.approx(30)
    staged = shared["staged_release"]
    tested = staged["cases"][1]
    assert tested["recovery_limit_met"] and tested["meter_held"]
    assert tested["post_window_peak_above_baseline_kw"] == pytest.approx(94.976)
    assert set(tested["late_jobs"]) == {"J03", "J07", "J09", "J11"}
    assert not staged["verified"]


def test_release_screen_rejects_a_peak_outside_the_first_30_minutes():
    job = m.Job("A", 1, 41, 0, 60, p_full_w=700)
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    event = m.Event("Second", 5, 5, 0.4)
    result = m.simulate([job], [event], fac, horizon=65)
    base = m.simulate([job], [], fac, horizon=65)
    report = m.screen_recovery_offers(
        [job], [event], fac, fac.throughput_curve, result, base, recovery_limit_kw=0.6,
    )
    assert report["selected"] is None
    immediate = report["trials"][0]
    assert immediate["peak_first_30_min_kw"] == 0
    assert immediate["peak_through_horizon_kw"] == pytest.approx(0.7)
    assert immediate["rejections"] == ["Recovery peak above limit"]


def test_release_screen_requires_a_complete_sampled_window():
    job = m.Job("A", 1, 12, 0, 80, p_full_w=700)
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    for start, horizon, expected_reason in ((5, 35, "30 minutes"), (5.02, 60, "time grid")):
        event = m.Event("Second", start, 5, 0.4)
        result = m.simulate([job], [event], fac, horizon=horizon)
        base = m.simulate([job], [], fac, horizon=horizon)
        report = m.screen_recovery_offers(
            [job], [event], fac, fac.throughput_curve, result, base, recovery_limit_kw=1,
        )
        assert report["selected"] is None and report["trials"] == []
        assert expected_reason in report["unavailable_reason"]


def test_release_screen_can_choose_a_partial_offer_under_throughput_stress():
    jobs = m.default_jobs()
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    events = [m.Event("First", 20, 15, 90), m.Event("Second", 50, 20, 125)]
    result = m.simulate(jobs, events, fac)
    base = m.simulate(jobs, [], fac)
    report = m.screen_recovery_offers(
        jobs, events, fac, "H200 LLM inference", result, base, recovery_limit_kw=90,
        minimum_deadline_margin_min=1, capped_rate_discount=0.08,
    )
    choice = report["selected"]
    assert choice is not None and 0 < choice["commitment_kw"] < 125
    assert choice["peak_through_horizon_kw"] <= 90
    assert choice["minimum_deadline_margin_min"] >= 1
    assert len(choice["cases"]) == 4
    assert all(not trial["rejections"] or trial["commitment_kw"] >= choice["commitment_kw"]
               for trial in report["trials"])
    assert max(t["commitment_kw"] for t in report["trials"] if not t["rejections"]) == choice["commitment_kw"]


@pytest.mark.parametrize("horizon", [7, 5, 4])
def test_meter_verification_requires_the_entire_event(horizon):
    jobs = [m.Job("A", 1, 20, 0, 35, p_full_w=700)]
    fac = m.Facility()
    event = m.Event("Second", 5, 5, 0.4)
    base = m.simulate(jobs, [], fac, horizon=15)
    result = m.simulate(jobs, [event], fac, horizon=horizon)
    checked = m.verify_events(result, [event], base).iloc[0]
    assert not checked.window_complete
    assert not checked.met_plan_every_step
    assert not checked.met_every_step
    complete = m.verify_events(m.simulate(jobs, [event], fac, horizon=10), [event], base).iloc[0]
    assert complete.window_complete and complete.met_plan_every_step


def test_meter_tolerance_cannot_certify_a_sub_kilowatt_shortfall():
    jobs = [m.Job("A", 1, 6, 0, 25, p_full_w=700)]
    fac = m.Facility(idle_w=650)
    event = m.Event("Second", 5, 10, 0.4)
    result = m.simulate(jobs, [event], fac, horizon=20)
    base = m.simulate(jobs, [], fac, horizon=20)
    checked = m.verify_events(result, [event], base, precision=3).iloc[0]
    assert checked.min_vs_pre_kw == pytest.approx(0.05)
    assert not checked.met_plan_every_step


def test_meter_check_rejects_shortfall_hidden_by_a_stale_pre_event_average():
    jobs = [m.Job("F", 20, 49, 0, 100), m.Job("R", 10, 60, 0, 100)]
    fac = m.Facility(idle_w=650)
    event = m.Event("Second", 50, 20, 1.8)
    base = m.simulate(jobs, [], fac)
    result = m.simulate(jobs, [event], fac)
    checked = m.verify_events(result, [event], base, precision=3).iloc[0]

    assert checked.min_vs_pre_kw == pytest.approx(1.84)
    assert not checked.met_plan_every_step
    assert checked.min_vs_last_pre_kw == pytest.approx(0.92)


def test_back_to_back_dispatch_has_no_clean_pre_event_baseline():
    jobs = [m.Job("A", 1, 20, 0, 45, p_full_w=700)]
    fac = m.Facility()
    first = m.Event("First", 4, 4, 0.1)
    second = m.Event("Second", 8, 2, 0.3)
    events = [second, first]
    base = m.simulate(jobs, [], fac, horizon=40)
    result = m.simulate(jobs, events, fac, horizon=40)
    first_only = m.simulate(jobs, [first], fac, horizon=40)
    shared = m.evaluate_shared_dispatch(jobs, events, fac, "H200 LLM inference", result, base)
    assert shared["event"] == "Second"
    assert not shared["verified"]
    checked = m.verify_events(result, events, base, prior_dispatch_only=first_only).set_index("event")
    assert bool(checked.loc["First", "pre_event_baseline_clean"])
    assert not bool(checked.loc["Second", "pre_event_baseline_clean"])
    assert checked.loc["Second", "avg_vs_prior_dispatch_only_kw"] == pytest.approx(0.3)


def test_shared_dispatch_anchors_recovery_to_the_sampled_release():
    jobs = [m.Job("A", 1, 12, 0, 45, p_full_w=700)]
    fac = m.Facility()
    event = m.Event("Second", 5.02, 5.0, 0.4)
    result = m.simulate(jobs, [event], fac, horizon=40.05)
    short_base = m.simulate(jobs, [], fac, horizon=20.0)
    with pytest.raises(ValueError, match="Recovery baseline"):
        m.evaluate_shared_dispatch(jobs, [event], fac, "H200 LLM inference", result, short_base,
                                   recovery_limit_kw=1.0)

    base = m.simulate(jobs, [], fac, horizon=40.05)
    shared = m.evaluate_shared_dispatch(jobs, [event], fac, "H200 LLM inference", result, base,
                                       recovery_limit_kw=1.0)
    assert shared["recovery_release_min"] == pytest.approx(10.05)
    assert shared["recovery_minutes_after_release"][0] == pytest.approx(0.0)
    assert shared["recovery_observed_min"] == pytest.approx(30)
    assert shared["recovery_window_complete"]
    assert shared["shared_plan_policy"] == "deadline-aware"
    for case in shared["cases"]:
        finish = case["finish_min"]["A"]
        active_intervals = sum(12 <= t < finish - 1e-9 for t in result.ts.t_min)
        assert case["recovery_excess_kwh"] == pytest.approx(0.7 * active_intervals * 0.05 / 60)


def test_hardware_floor_binds_with_large_slack():
    j = m.Job("A", nodes=1, work_min=10, start_min=0, deadline_min=100)
    c = m.job_capability(j, remaining=10, t=0, d=20)
    assert c["limit"] == "hardware floor"
    assert c["cap_w"] == pytest.approx(200)


def test_no_slack_means_no_reduction():
    j = m.Job("A", nodes=4, work_min=30, start_min=0, deadline_min=30)
    c = m.job_capability(j, remaining=30, t=0, d=10)
    assert c["reduction_kw"] == 0 and c["limit"].startswith("at risk")


def test_deadline_aware_dispatch_keeps_deadlines():
    jobs = m.default_jobs()
    fac = m.Facility()
    events = [m.Event("Reduction 1", 20, 15, 90), m.Event("Reduction 2", 50, 20, 10_000)]  # ask for too much
    res = m.simulate(jobs, events, fac, 130)
    base = m.simulate(jobs, [], fac, 130)
    dl = m.deadline_report(jobs, res, base)
    # Jobs not already late without events must stay on time.
    assert (dl[dl.finish_no_events <= dl.deadline_min].status == "on time").all()
    # Shortfall reported when request exceeds the deadline-safe max.
    assert res.plans["Reduction 2"]["shortfall_kw"] > 0


def test_dispatched_max_is_delivered_at_meter():
    jobs = m.default_jobs()
    fac = m.Facility()
    e1 = m.Event("Reduction 1", 20, 15, 90)
    pre = m.simulate(jobs, [e1, m.Event("Reduction 2", 50, 20, 0)], fac, 130)
    s = pre.snapshots["Reduction 2"]
    it, _ = m.max_reduction_kw(jobs, s["remaining"], s["t"], 20, fac, s["soc"])
    events = [e1, m.Event("Reduction 2", 50, 20, it)]
    res = m.simulate(jobs, events, fac, 130)
    ver = m.verify_events(res, events, m.simulate(jobs, [], fac, 130)).set_index("event")
    assert ver.loc["Reduction 2", "met_avg"]


def test_baseline_run_records_every_finish():
    jobs = m.default_jobs()
    base = m.simulate(jobs, [], m.Facility(), 130)
    assert all(base.finish[j.job_id] is not None for j in jobs)
    assert base.finish["J01"] == pytest.approx(60, abs=0.06)


def test_job_starting_mid_event_is_netted_out():
    # J11 starts at t=30, inside a 20-35 window: request must hold vs the pre-event meter.
    jobs = m.default_jobs()
    fac = m.Facility()
    rem = {j.job_id: j.work_min for j in jobs}
    tbl = m.feasibility_table(jobs, rem, 20, 15).set_index("job_id")
    assert tbl.loc["J11", "adds_kw"] > 0
    it, _ = m.max_reduction_kw(jobs, rem, 20, 15, fac, 0)
    ev = [m.Event("Reduction 1", 20, 15, it)]
    res = m.simulate(jobs, ev, fac, 130)
    ver = m.verify_events(res, ev, m.simulate(jobs, [], fac, 130)).iloc[0]
    assert ver.met_every_step


def test_zero_request_does_not_cap_jobs_starting_during_the_event():
    jobs = m.default_jobs()
    fac = m.Facility()
    zero = m.Event("Reduction 1", 20, 15, 0)
    result = m.simulate(jobs, [zero], fac)
    baseline = m.simulate(jobs, [], fac)
    assert not result.plans[zero.name]["caps"]
    assert result.job_remaining.equals(baseline.job_remaining)
    assert result.ts.meter_kw.equals(baseline.ts.meter_kw)


def test_uniform_cap_can_break_deadlines():
    jobs = m.default_jobs()
    fac = m.Facility(policy="uniform-cap")
    events = [m.Event("Reduction 1", 20, 15, 150), m.Event("Reduction 2", 50, 20, 150)]
    res = m.simulate(jobs, events, fac, 130)
    dl = m.deadline_report(jobs, res, m.simulate(jobs, [], fac, 130))
    assert (dl.status == "LATE").any()


def test_max_duration_monotone():
    jobs = m.default_jobs()
    rem = {j.job_id: j.work_min for j in jobs}
    fac = m.Facility()
    d_small = m.max_duration_for(150, jobs, rem, 20, fac, 0)
    d_big = m.max_duration_for(50, jobs, rem, 20, fac, 0)
    assert d_big >= d_small


def test_battery_adds_capacity_and_recharges():
    jobs = m.default_jobs()
    fac = m.Facility(battery=True, batt_kwh=20, batt_kw=40, batt_charge_kw=20)
    events = [m.Event("Reduction 1", 20, 15, 10_000)]
    res = m.simulate(jobs, events, fac, 130)
    assert res.plans["Reduction 1"]["battery_kw"] == pytest.approx(40)
    assert (res.ts.battery_kw < 0).any()  # recharge after the event


@pytest.mark.parametrize(("battery_kw", "offer"), [(6, 1), (4, 0)])
def test_battery_covers_new_it_load_before_offering_reduction(battery_kw, offer):
    job = m.Job("A", nodes=5, work_min=20, start_min=10, deadline_min=30,
                p_full_w=1000, p_floor_w=200)
    fac = m.Facility(battery=True, batt_kwh=20, batt_kw=battery_kw)
    event = m.Event("Reduction 2", 5, 15, 2)
    base = m.simulate([job], [], fac, horizon=45)
    res = m.simulate([job], [event], fac, horizon=45)

    assert m.rationale([job], res, event, fac)["total_kw"] == pytest.approx(offer)
    plan = res.plans[event.name]
    assert plan["shortfall_kw"] == pytest.approx(event.request_kw - offer)
    verification = m.verify_events(res, [event], base).iloc[0]
    assert verification.planned_kw == pytest.approx(offer)
    assert not verification.met_every_step
    if offer:
        assert plan["battery_kw"] == pytest.approx(battery_kw)
        assert verification.min_vs_pre_kw == pytest.approx(offer)
        assert verification.met_plan_every_step
    else:
        assert not plan["caps"]
        assert not plan["battery_kw"]
        assert not verification.met_plan_every_step
