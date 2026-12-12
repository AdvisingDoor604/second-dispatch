# Second Dispatch

A simulator for one question in demand response: if a data center already cut power once today, how much can it safely offer the grid the second time?

The meter can't tell you. In the default scenario, two runs of the same facility both read 495.888 kW right before the second request. One of them already dispatched 15 minutes earlier and is carrying 11.1 extra node-hours of deferred work. That run can only offer 123.3 kW for 20 minutes without a job missing its deadline. The run that skipped the first dispatch can offer the full 125 kW.

All results are simulated. The 12 jobs and 344 nodes are synthetic.

![Second request decision](screenshots/01-second-offer.png)

## What it does

- **Plans power caps per job.** Each job has slack (time to deadline minus remaining full-power work). The planner spends that slack to cut power, respects each node's hardware floor, and searches for the longest window that still covers the request.
- **Simulates the facility minute by minute.** Job progress follows a throughput curve (linear, or scaled from published H100/H200 benchmarks). Optional cooling lag, battery and recharge rebound.
- **Verifies every commitment against the meter.** The reduction has to hold for the whole window against the pre-event baseline, and every job has to finish on time.
- **Stress tests the plan.** Replays the same caps under a different throughput curve. In one case the original plan held the meter target but finished job J03 2.18 minutes late under the H200 curve. Recalculating the caps fixed it.
- **Screens offers for recovery.** A finite grid search over offer size and staged cap release, rejecting any setting that breaks a recovery peak limit or a deadline margin.

![Facility timeline](screenshots/02-timeline.png)

## Selected results

| Release after second dispatch | Peak above no-event run (first 30 min) | Tightest deadline margin |
|---|---:|---:|
| Immediate | 100.9 kW | 1.38 min early |
| Keep 25% of cut for 5 min | 83.1 kW | 1.13 min early |
| Keep 75% of cut for 20 min | 83.1 kW | 4.67 min late |

A short staged release kept recovery under a 90 kW limit with every job on time. Holding the cut too long pushed four jobs late.

![Verification](screenshots/03-verification.png)

## Run it

```
cd second_dispatch
python -m venv .venv
.venv\Scripts\activate        # or source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q           # 70 tests
```

## Files

| File | Contents |
|---|---|
| `second_dispatch/model.py` | Simulation, planning and verification (no UI) |
| `second_dispatch/app.py`, `story.py` | Streamlit app |
| `second_dispatch/calibration.py`, `campaign.py` | Optional trace-based rate evidence for one job |
| `second_dispatch/test_*.py` | Tests |
| `telemetry_pilot/pilot.py` | Checks paired node traces used by the calibration |

## Limits

- Synthetic jobs and benchmark-derived throughput curves. Real nodes would need measured, workload-specific curves.
- Power caps are the only lever. Jobs can't be paused or moved.
- Feasibility is computed at IT level. With cooling turned on, the meter-level number is only checked in simulation.

## Sources

- [Power-aware application benchmarks](https://arxiv.org/html/2603.16164v1) (throughput curves)
- [Phoenix data center demand response field trial](https://arxiv.org/html/2507.00909v1)
- [Google: demand response at data centers](https://cloud.google.com/blog/products/infrastructure/using-demand-response-to-reduce-data-center-power-consumption)

Built by Carlos Rinaldi-Rivera, 2026.
