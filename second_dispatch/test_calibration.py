from copy import deepcopy

import pytest

from calibration import analyze_pair, example_pair
import model as m


def test_pair_preserves_the_later_throughput_drop_and_ignores_a_saved_verdict():
    packet = example_pair()
    packet["result"] = {"rate_interval": [1, 1]}
    bound, readings = analyze_pair(packet)
    assert bound.job_id == "J03"
    assert bound.cap_w == 360
    assert bound.with_prior_cap[0] < bound.without_prior_cap[0]
    prior = readings["with_prior_cap"]
    assert prior["early"]["rate_interval"][0] > prior["late"]["rate_interval"][1]
    assert bound.with_prior_cap[0] == prior["late"]["rate_interval"][0]


@pytest.mark.parametrize(("problem", "message"), [
    ("clock", "timestamp error"), ("coverage", "coverage gap"), ("identity", "checkpoint"),
])
def test_pair_withholds_bounds_when_either_run_lacks_comparable_evidence(problem, message):
    packet = deepcopy(example_pair())
    bad = packet["runs"]["with_prior_cap"]
    if problem == "clock":
        bad["trace"]["progress_clock"]["uncertainty_s"] = None
    elif problem == "coverage":
        bad["trace"]["power_intervals"].pop()
    else:
        bad["checkpoint_id"] = "other-checkpoint"
    with pytest.raises(ValueError, match=message):
        analyze_pair(packet)


def test_pair_requires_power_evidence_of_the_claimed_prior_history():
    packet = example_pair()
    packet["prior_cap"]["power_w"] -= 30
    with pytest.raises(ValueError, match="prior-cap power"):
        analyze_pair(packet)


def test_calibrated_job_releases_to_full_power_during_the_other_jobs_stage():
    job = m.Job("A", 1, 20, 0, 30, p_full_w=700)
    event = m.Event("Second", 5, 5, 0.34)
    plan = {"caps": {"A": 360}, "it_kw": 0.34, "it_max_kw": 0.34, "battery_kw": 0.0, "shortfall_kw": 0.0}
    replay = m.EventReplay(event.name, plan, None, m.StagedRelease(5, 0.25), calibrated_rates={"A": 0.5})
    result = m.simulate([job], [event], m.Facility(), horizon=40, replay=replay)
    assert result.job_power.A.iat[200] == pytest.approx(0.7)
    assert result.finish["A"] == pytest.approx(22.5)


def test_screen_refuses_a_prior_cap_history_that_differs_from_the_trace():
    bound, _ = analyze_pair(example_pair())
    jobs, fac = m.default_jobs(), m.Facility(throughput_curve="H100 ResNet-50")
    events = [m.Event("First", 20, 15, 90), m.Event("Second", 40, 20, 125)]
    report = m.screen_recovery_offers(jobs, events, fac, "H200 LLM inference", m.simulate(jobs, events, fac),
                                     m.simulate(jobs, [], fac), recovery_limit_kw=90, calibration=bound)
    assert report["selected"] is None and not report["trials"]
    assert "duration and gap" in report["unavailable_reason"]


def test_screen_uses_only_the_observed_cap_or_full_power_for_the_calibrated_job():
    jobs = m.default_jobs()
    fac = m.Facility(throughput_curve="H100 ResNet-50")
    first = m.Event("First", 20, 15, 90)
    second = m.Event("Second", 50, 20, 125)
    baseline = m.simulate(jobs, [], fac)
    bound, _ = analyze_pair(example_pair())
    screened = [m.screen_recovery_offers(
        jobs, events, fac, "H200 LLM inference", m.simulate(jobs, events, fac), baseline,
        recovery_limit_kw=90, minimum_deadline_margin_min=1, calibration=bound,
    ) for events in ([first, second], [second])]
    after, alone = screened
    assert after["calibration"]["history"] == "with_prior_cap"
    assert alone["calibration"]["history"] == "without_prior_cap"
    assert after["selected"]["commitment_kw"] < alone["selected"]["commitment_kw"]
    assert after["selected"]["calibrated_job_cap_w"] == 742
    assert alone["selected"]["calibrated_job_cap_w"] == 360
    assert {trial["calibrated_job_cap_w"] for trial in after["trials"]} == {360, 742}
