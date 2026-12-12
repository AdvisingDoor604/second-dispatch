"""Smoke tests: the Streamlit page renders without exceptions across option combinations."""
import json

import pytest
from streamlit.testing.v1 import AppTest


def run(**toggles):
    at = AppTest.from_file("app.py", default_timeout=60)
    if not toggles.get("matched"):
        # Keep the original numerical fixtures on the baseline requests.
        at.session_state["first_request"] = 90.0
        at.session_state["second_request"] = 100.0
    at.run()
    if toggles.get("policy"):
        at.radio[0].set_value(toggles["policy"]).run()
    for label in toggles.get("checks", []):
        next(c for c in at.checkbox if c.label.startswith(label)).check().run()
    return at


def story_html(at):
    return "\n".join(element.proto.body for element in at.get("html"))


def planning_capacity(at):
    return float(next(w.value for w in at.metric if w.label == "Deadline-safe max (planned)").split()[0])


def test_story_opens_with_the_decision_and_the_two_dispatches():
    at = run(matched=True)
    assert not at.exception, at.exception
    assert at.tabs[0].label == "Dispatch story"
    story = story_html(at)
    assert "123.3 kW" in story and "for 20 min" in story
    for phase in ("Normal operation", "First dispatch", "Recovery", "Second request"):
        assert phase in story
    assert "Work remaining" in story and "Without first dispatch" in story


def test_matched_meter_example_makes_the_first_dispatch_change_the_decision():
    at = run()
    assert any(w.label == "Load matched-meter example" for w in at.button)
    next(w for w in at.button if w.label == "Load matched-meter example").click().run()
    assert not at.exception, at.exception
    story = story_html(at)
    assert "Partial offer" in story and "123.3 kW" in story and "125.0 kW" in story
    assert "Same pre-request meter" in story and "495.888 kW" in story
    assert "11.1 node-h" in story


@pytest.mark.parametrize("skip_first", [False, True])
def test_timeline_aligns_phase_windows_with_power_and_deferred_work(skip_first):
    at = run(matched=True)
    if skip_first:
        next(w for w in at.number_input if w.label == "First reduction request (kW)").set_value(0.0)
        next(w for w in at.number_input if w.label == "Second request, minutes after first ends").set_value(0.0).run()

    assert not at.exception, at.exception
    timeline = next(w for w in at.get("html") if 'aria-label="Dispatch phases"' in w.proto.body).proto.body
    if skip_first:
        assert "First dispatch skipped" in timeline and "No gap" in timeline and "35–55 min" in timeline
        expected_windows = [(35, 55)]
    else:
        assert "35–50 min" in timeline and "15 min after release" in timeline and "50–70 min" in timeline
        expected_windows = [(20, 35), (35, 50), (50, 70)]

    chart = json.loads(at.tabs[0].get("plotly_chart")[0].proto.spec)
    layout = chart["layout"]
    assert layout["hoversubplots"] == "axis"
    assert {trace["xaxis"] for trace in chart["data"]} == {"x2"}
    bands = [shape for shape in layout["shapes"] if shape["type"] == "rect"]
    assert [(band["x0"], band["x1"]) for band in bands] == expected_windows
    assert all(band["xref"] == "x2" and band["yref"] == "paper" for band in bands)
    markers = {trace["yaxis"]: trace for trace in chart["data"] if trace.get("mode") == "markers"}
    expected_work = 0.0 if skip_first else 11.1
    arrival_minute = expected_windows[-1][0]
    arrival = next((w.proto.body for w in at.get("html") if 'id="ds-arrival-title"' in w.proto.body), "")
    assert f"Minute {arrival_minute}" in arrival and f"{expected_work:.1f} node-h" in arrival
    assert markers["y"]["x"] == markers["y2"]["x"] == [arrival_minute]
    assert f'{markers["y"]["y"][0]:.1f} kW' in arrival
    assert round(markers["y2"]["y"][0], 1) == expected_work
    if not skip_first:
        assert "495.9 → 372.6 kW" in arrival
    else:
        next(w for w in at.number_input if w.label == "Second reduction request (kW)").set_value(0.0).run()
        assert not at.exception, at.exception
        assert 'id="ds-arrival-title"' not in story_html(at)
        assert "Second request skipped" in story_html(at)


@pytest.mark.parametrize("toggles", [
    {},
    {"policy": "uniform-cap"},
    {"checks": ["Simplified thermal", "Battery"]},
    {"checks": ["Dispatch the max feasible"]},
])
def test_app_renders(toggles):
    at = run(**toggles)
    assert not at.exception, at.exception
    assert any(w.label == "Deadline-safe max (planned)" for w in at.metric)


def test_throughput_setting_changes_the_second_dispatch_plan():
    at = run()
    before = planning_capacity(at)
    throughput = next(w for w in at.number_input if w.label == "Throughput at node power floor (%)")
    throughput.set_value(57.0).run()
    assert not at.exception, at.exception
    assert planning_capacity(at) > before


def test_benchmark_planning_and_stress_settings_are_independent():
    at = run()
    before = planning_capacity(at)
    curve = next(w for w in at.selectbox if w.label == "Throughput curve")
    curve.select("H100 ResNet-50").run()
    assert not at.exception, at.exception
    planned = planning_capacity(at)
    assert planned > before
    assert any("H200 LLM inference" in w.value and "same caps" in w.value for w in at.caption)
    next(w for w in at.selectbox if w.label == "Test against").select("H100 ResNet-50").run()
    assert not at.exception, at.exception
    assert planning_capacity(at) == planned


def test_when_requested_the_app_replays_one_cap_plan_under_both_curves():
    at = run()
    next(w for w in at.selectbox if w.label == "Throughput curve").select("H100 ResNet-50")
    next(w for w in at.number_input if w.label == "Second reduction request (kW)").set_value(125.0)
    next(w for w in at.checkbox if w.label == "Replay one cap plan under both curves").check().run()
    assert not at.exception, at.exception
    assert any("J03 past deadline" in w.value for w in at.warning)
    assert any("125.0 kW for 20 min verified under both curves" in w.value for w in at.success)
    next(w for w in at.number_input if w.label == "Recovery peak limit above baseline (kW)").set_value(90.0).run()
    assert not at.exception, at.exception
    assert not any("125.0 kW for 20 min verified under both curves" in w.value for w in at.success)
    assert any("Tested exceeded the recovery limit" in w.value for w in at.warning)


def test_staged_release_has_a_separate_verdict_for_the_same_commitment():
    at = run()
    next(w for w in at.selectbox if w.label == "Throughput curve").select("H100 ResNet-50")
    next(w for w in at.number_input if w.label == "Second reduction request (kW)").set_value(125.0)
    next(w for w in at.checkbox if w.label == "Replay one cap plan under both curves").check().run()
    next(w for w in at.number_input if w.label == "Recovery peak limit above baseline (kW)").set_value(90.0)
    compare = next((w for w in at.checkbox if w.label == "Compare staged release"), None)
    assert compare is not None
    compare.check().run()
    assert not at.exception, at.exception
    assert any("Tested exceeded the recovery limit" in w.value for w in at.warning)
    assert any("Staged release: 125.0 kW for 20 min verified" in w.value for w in at.success)
    assert any("Main scenario" in w.value and "125.0 kW commitment held" in w.value for w in at.success)


def test_recovery_screen_explains_why_a_search_cannot_run_without_a_limit():
    at = run(checks=["Replay one cap plan under both curves"])
    choice = next((w for w in at.checkbox if w.label == "Screen offers against recovery and deadline limits"), None)
    assert choice is not None
    choice.check().run()
    assert not at.exception, at.exception
    assert any("Enter a recovery peak limit to test offers" in w.value for w in at.info)
    assert "Screen unavailable" in story_html(at)


def test_offer_screen_exposes_the_paired_node_trace_option():
    at = run(checks=["Replay one cap plan under both curves"])
    next(w for w in at.number_input if w.label == "Recovery peak limit above baseline (kW)").set_value(90.0)
    next(w for w in at.checkbox if w.label == "Screen offers against recovery and deadline limits").check().run()
    evidence = next((w for w in at.selectbox if w.label == "Workload rate evidence"), None)
    assert evidence is not None and "Simulated J03 trace pair" in evidence.options


def test_offer_screen_exposes_repeat_campaigns():
    at = run(checks=["Replay one cap plan under both curves"])
    next(w for w in at.number_input if w.label == "Recovery peak limit above baseline (kW)").set_value(90.0)
    next(w for w in at.checkbox if w.label == "Screen offers against recovery and deadline limits").check().run()
    evidence = next(w for w in at.selectbox if w.label == "Workload rate evidence")
    assert "Simulated J03 repeat campaign" in evidence.options


def test_recovery_screen_puts_the_partial_offer_ahead_of_the_nominal_recommendation():
    at = run()
    next(w for w in at.selectbox if w.label == "Throughput curve").select("H100 ResNet-50")
    next(w for w in at.number_input if w.label == "Second reduction request (kW)").set_value(125.0)
    next(w for w in at.checkbox if w.label == "Replay one cap plan under both curves").check().run()
    next(w for w in at.number_input if w.label == "Recovery peak limit above baseline (kW)").set_value(90.0)
    next(w for w in at.checkbox if w.label == "Screen offers against recovery and deadline limits").check().run()
    assert not at.exception, at.exception
    assert "Recovery and deadline screen" in story_html(at)
    assert "115.0 kW" in story_html(at) and "Partial offer" in story_html(at)
    assert not any("Accept 125.0 kW" in w.value for w in at.markdown)
    next(w for w in at.number_input if w.label == "Capped throughput stress (%)").set_value(9)
    compare = next((w for w in at.checkbox if w.label == "Compare with no first dispatch"), None)
    assert compare is not None
    compare.check().run()
    assert not at.exception, at.exception
    assert any("495.888 kW" in w.value and "110.0 kW with the first dispatch" in w.value
               and "115.0 kW without it" in w.value for w in at.caption)


def test_node_cards_show_job_progress_at_the_selected_phase():
    at = run()
    assert any(w.value == "**Node 001**" for w in at.markdown)
    assert any(w.value == "**Power** 742 W" for w in at.markdown)
    assert any(w.value == "Deadline at minute 75" for w in at.caption)
    phase = next(w for w in at.selectbox if w.label == "Node snapshot")
    phase.select("First dispatch").run()
    assert not at.exception, at.exception
    assert any(w.value == "**Node 001**" for w in at.markdown)
    assert not any(w.value == "**Power** 742 W" for w in at.markdown)
    assert any(w.value == "33% complete · 40.0 min of work left" for w in at.caption)


def test_decision_shows_the_effect_of_first_dispatch_and_a_partial_offer():
    at = run()
    assert "Full offer" in story_html(at) and "100.0 kW" in story_html(at)
    assert any("119.4 kW with the first dispatch; 132.1 kW without it" in w.value for w in at.caption)
    request = next(w for w in at.number_input if w.label == "Second reduction request (kW)")
    request.set_value(200.0).run()
    assert not at.exception, at.exception
    assert "Partial offer" in story_html(at) and "119.4 kW" in story_html(at)
    assert "200.0 kW" in story_html(at)


def test_verification_checks_the_partial_commitment():
    at = run()
    request = next(w for w in at.number_input if w.label == "Second reduction request (kW)")
    request.set_value(125.0).run()
    assert not at.exception, at.exception
    assert any("119.4 kW commitment held" in w.value for w in at.success)
    assert any("125.0 kW request was above the dispatched amount" in w.value for w in at.caption)


def test_verification_requires_deadline_outcomes():
    at = run()
    horizon = next(w for w in at.number_input if w.label == "Horizon (min)")
    horizon.set_value(70.0).run()
    assert not at.exception, at.exception
    assert not at.success
    assert any("unfinished when the simulation ended" in w.value for w in at.warning)
