from datetime import datetime, timedelta

import pytest

from campaign import analyze_campaign, example_campaign, screen_campaign
import model as m


def test_campaign_keeps_adverse_run_and_separates_history_at_each_cap():
    settings = analyze_campaign(example_campaign())
    assert [setting.calibration.cap_w for setting in settings] == [360, 420]
    original, alternative = settings
    assert original.order_counts == (2, 2)
    assert original.contrast == "Direction varies"
    assert original.calibration.without_prior_cap[0] < 0.50
    assert alternative.contrast == "Lower after prior cap in every pair"
    assert alternative.calibration.with_prior_cap[0] > 0.60
    for setting in settings:
        for history in ("with_prior_cap", "without_prior_cap"):
            assert len(setting.probes[history]) >= len(setting.pairs)


def test_campaign_requires_both_orders_at_each_cap():
    packet = example_campaign()
    packet["pairs"] = [pair for pair in packet["pairs"] if pair["pair_id"] not in {"360-B", "360-D"}]
    with pytest.raises(ValueError, match="both acquisition orders"):
        analyze_campaign(packet)


def test_campaign_rejects_duplicate_capture_and_overlapping_times():
    packet = example_campaign()
    first, second = packet["pairs"][0]["evidence"]["runs"].values()
    original_id = second["capture_id"]
    second["capture_id"] = first["capture_id"]
    with pytest.raises(ValueError, match="unique capture ID"):
        analyze_campaign(packet)
    second["capture_id"] = original_id
    second["acquired_at"] = (datetime.fromisoformat(first["acquired_at"]) + timedelta(minutes=2)).isoformat()
    with pytest.raises(ValueError, match="overlap"):
        analyze_campaign(packet)


def test_campaign_does_not_count_relabelled_raw_records_as_new_captures():
    packet = example_campaign()
    first, second = packet["pairs"][:2]
    history = "without_prior_cap"
    second["evidence"]["runs"][history]["trace"] = first["evidence"]["runs"][history]["trace"]
    with pytest.raises(ValueError, match="duplicate raw trace"):
        analyze_campaign(packet)


def test_campaign_rejects_pooled_false_pass_and_replays_each_late_repeat_at_alternative_cap():
    campaign = analyze_campaign(example_campaign())
    jobs, fac = m.default_jobs(), m.Facility(throughput_curve="H100 ResNet-50")
    event = m.Event("Second", 50, 20, 125)
    result = screen_campaign(jobs, [event], fac, "H200 LLM inference", m.simulate(jobs, [event], fac),
                             m.simulate(jobs, [], fac), campaign=campaign, recovery_limit_kw=90,
                             minimum_deadline_margin_min=1)
    rejected, alternative = result["campaign_candidates"]
    assert rejected["pooling_diagnostic"]["mean_hides_deadline_miss"]
    assert rejected["pooling_diagnostic"]["mean_hides_phase_matched_deadline_miss"]
    assert rejected["pooling_diagnostic"]["worst_phase_matched_pair"] == "360-D"
    assert rejected["report"]["selected"]["calibrated_job_cap_w"] == 742
    selected = alternative["report"]["selected"]
    assert selected["calibrated_job_cap_w"] == 420 and selected["commitment_kw"] == 120
    assert result["selected"] == selected
    tested_rates = {case["calibrated_rates"]["J03"] for case in selected["cases"]}
    assert set(campaign[1].probes["without_prior_cap"]) <= tested_rates
