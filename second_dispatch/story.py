"""Decision and timeline views for the facility simulation."""

from html import escape

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


def story_styles():
    st.html("""
    <style>
      .stMainBlockContainer { padding-top: 3.9rem; }
      .ds-title p { margin: 0 0 .2rem; font-size: .82rem; font-weight: 600; opacity: .78; }
      .ds-title h1 { margin: 0; padding: 0; font-size: clamp(1.55rem, 3.5vw, 2.5rem); line-height: 1.1; }
      .ds-decision, .ds-comparison, .ds-phases, .ds-arrival { font-variant-numeric: tabular-nums; }
      .ds-decision {
        padding: clamp(1rem, 3vw, 1.7rem);
        border-radius: 12px;
        background: #162e2c;
        color: #f3faf5;
      }
      .ds-decision p, .ds-comparison p, .ds-phases p { margin: 0; }
      .ds-decision .ds-kicker { color: #b9ddc7; font-size: .83rem; font-weight: 650; }
      .ds-offer-row { display: flex; align-items: end; justify-content: space-between; flex-wrap: wrap; gap: .6rem 1.5rem; }
      .ds-decision h2 { margin: 0; padding: 0; color: inherit; font-size: clamp(1.45rem, 4vw, 2.8rem); line-height: 1.1; }
      .ds-decision h2 span { font-size: .54em; font-weight: 550; white-space: nowrap; }
      .ds-decision .ds-request { color: #d4e7dd; text-align: right; font-size: .92rem; }
      .ds-decision .ds-reason { margin-top: .75rem; max-width: 79ch; color: #e1eee6; }
      .ds-comparison { color-scheme: light dark; color: light-dark(#152d2b, #e1f0e7); background: light-dark(#eef5f1, #203632); border-radius: 10px; padding: .85rem 1.15rem; }
      .ds-comparison h3 { margin: 0; padding: 0; color: inherit; font-size: 1.04rem; }
      .ds-comparison .ds-context { color: light-dark(#425e56, #bfd4ca); font-size: .88rem; }
      .ds-compare-grid, .ds-phases { display: grid; gap: .6rem 1.05rem; }
      .ds-compare-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); margin-top: .65rem; }
      .ds-compare-grid section + section { border-inline-start: 1px solid light-dark(#b8cdc2, #507367); padding-inline-start: 1rem; }
      .ds-compare-grid h4 { margin: 0 0 .15rem; padding: 0; color: inherit; font-size: .93rem; }
      .ds-compare-grid dl, .ds-compare-grid dt { margin: 0; padding: 0; }
      .ds-compare-grid dl div { display: flex; flex-wrap: wrap; gap: 0 .55rem; align-items: baseline; }
      .ds-compare-grid dt { font-size: .82rem; }
      .ds-compare-grid dd { margin: 0; font-weight: 650; font-size: 1.03rem; }
      ol.ds-phases { grid-template-columns: repeat(4, minmax(0, 1fr)); padding: 0; margin: 0; list-style: none; }
      .ds-phases li {
        color-scheme: light dark;
        background: light-dark(#f2f4f4, #262b2b);
        border-block-start: 3px solid #849193;
        border-radius: 5px;
        padding: .45rem .6rem .5rem;
        margin: 0;
      }
      .ds-phases li.ds-first { border-block-start-color: #bc7d34; }
      .ds-phases li.ds-recovery { border-block-start: 3px dashed #849193; }
      .ds-phases li.ds-second { border-block-start-color: #258a76; }
      .ds-phases strong { display: block; font-size: .88rem; }
      .ds-phases span { display: block; font-size: .8rem; }
      .ds-phases .ds-time { font-size: .98rem; font-weight: 650; }
      .ds-arrival {
        color-scheme: light dark;
        color: light-dark(#152d2b, #e1f0e7);
        background: light-dark(#eef5f1, #203632);
        border-inline-start: 3px solid #258a76;
        border-radius: 5px;
        display: grid;
        grid-template-columns: minmax(8.5rem, .8fr) minmax(0, 2fr);
        align-items: center;
        gap: .4rem 1rem;
        padding: .65rem .85rem;
      }
      .ds-arrival h4 { color: inherit; margin: 0; padding: 0; font-size: 1.03rem; }
      .ds-arrival h4 span, .ds-arrival dt { color: light-dark(#425e56, #bfd4ca); font-size: .8rem; font-weight: 500; }
      .ds-arrival h4 span { display: block; }
      .ds-arrival dl { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5rem; margin: 0; padding: 0; }
      .ds-arrival dl div { display: flex; flex-direction: column; justify-content: space-between; }
      .ds-arrival dd { margin: 0; font-size: .98rem; font-weight: 650; }
      @media (max-width: 720px) {
        ol.ds-phases { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .ds-decision .ds-request { text-align: left; }
      }
      @media (max-width: 580px) {
        .ds-arrival { grid-template-columns: 1fr; }
        .ds-arrival h4 { display: flex; align-items: baseline; gap: .15rem .65rem; flex-wrap: wrap; }
      }
      @media (max-width: 370px) {
        .ds-compare-grid { grid-template-columns: 1fr; }
        .ds-compare-grid section + section { border-inline-start: 0; padding-inline-start: 0; }
      }
    </style>
    """)


def _screen_reason(screen, request_kw):
    reports = [candidate["report"] for candidate in screen.get("campaign_candidates", [])] or [screen]
    full_request = [trial for report in reports for trial in report["trials"]
                    if trial["offer_request_kw"] >= request_kw - 1e-6]
    if not full_request:
        return "The modeled capacity put the first tested offer below the full request."
    failures = [" ".join(trial["rejections"]).lower() for trial in full_request]
    if all("deadline margin" in reasons or "deadline" in reasons or "job unfinished" in reasons
           for reasons in failures):
        reason = f"Every tested full-request plan missed the {screen['minimum_deadline_margin_min']:g} min deadline reserve."
        if any("recovery peak above limit" in reasons for reasons in failures):
            reason += " Some also exceeded the recovery limit."
        return reason
    if all("recovery peak above limit" in reasons for reasons in failures):
        return f"Every tested full-request plan exceeded the {screen['recovery_limit_kw']:g} kW recovery limit."
    return "The full request failed at least one delivery, deadline or recovery check in every tested plan."


def render_decision(event, proposed_kw, rationale, *, screen_requested, screen):
    amount = proposed_kw
    source = "Deadline-aware planning estimate"
    selection = screen["selected"] if screen else None
    if event.request_kw <= 1e-6:
        status, amount, reason = "No second reduction requested", None, "Use the scenario controls to request a reduction."
    elif screen_requested:
        source = "Recovery and deadline screen"
        if screen is None or screen["unavailable_reason"]:
            status, amount = "Screen unavailable", None
            reason = screen["unavailable_reason"] if screen else "Enter a recovery peak limit in Offer analysis."
        elif selection is None:
            status, amount = "No passing offer", None
            reason = "No tested plan met every delivery, deadline and recovery check."
        else:
            amount = selection["commitment_kw"]
            status = "Full offer" if amount >= event.request_kw - 1e-6 else "Partial offer"
            reason = (_screen_reason(screen, event.request_kw) if status == "Partial offer"
                      else "The full request passed delivery, deadline and recovery checks in the tested replays.")
            if stage := selection["stage"]:
                reason += (f" Retain {stage['retained_fraction']:.0%} of the IT cut for "
                           f"{stage['duration_min']:g} min after release.")
    else:
        status = "Decline" if amount <= 1e-6 else "Full offer" if rationale["feasible"] else "Partial offer"
        if rationale["feasible"]:
            reason = f"Modeled deadline-safe capacity is {rationale['total_kw']:.1f} kW for this window."
        elif not rationale["limiting"].empty:
            limiting = rationale["limiting"].iloc[0]
            if limiting["limit"] == "not flexible":
                constraint = f"{limiting.job_id} is the largest inflexible load."
            else:
                constraint = f"{limiting.job_id} needs more power to meet its deadline."
            reason = f"{constraint} The modeled capacity falls {event.request_kw - rationale['total_kw']:.1f} kW short."
        else:
            reason = f"The modeled capacity falls {event.request_kw - rationale['total_kw']:.1f} kW short."

    heading = (f"{amount:.1f} kW <span>for {event.duration_min:g} min</span>" if amount is not None else escape(status))
    kicker = f"{status} · {source}" if amount is not None else source
    st.html(f"""
    <section class="ds-decision" aria-label="Second dispatch decision">
      <p class="ds-kicker">{escape(kicker)}</p>
      <div class="ds-offer-row">
        <h2>{heading}</h2>
        <p class="ds-request">Grid request <strong>{event.request_kw:.1f} kW</strong> · Minute {event.start_min:g}</p>
      </div>
      <p class="ds-reason">{escape(reason)}</p>
    </section>
    """)


def render_history_comparison(meter_before, work_before, modeled_offers, *, screen_requested, screen_comparison):
    histories = ("With first dispatch", "Without first dispatch")
    means = [reading.pre_event_meter_kw for reading in meter_before]
    matched = (all(reading.pre_event_baseline_clean for reading in meter_before)
               and means[0] == means[1]
               and meter_before[0].last_pre_event_meter_kw == meter_before[1].last_pre_event_meter_kw)
    context = (f"Same pre-request meter · {means[0]:.3f} kW in both runs" if matched
               else "Compare the two histories at the same second-request time")
    peak_values = [None, None]
    offer_label = "Planning offer"
    offers = modeled_offers
    if screen_requested:
        offer_label = "Screened offer"
        offers = None
        if screen_comparison:
            rows = screen_comparison["scenario_summaries"]
            offers = [row["passing_offer_kw"] for row in rows]
            peak_values = [row.get("peak_above_baseline_kw") for row in rows]

    columns = []
    for index, label in enumerate(histories):
        readings = [("Work remaining", f"{work_before[index]:.1f} node-h")]
        if not matched:
            meter_label = f"{means[index]:.3f} kW" if meter_before[index].pre_event_baseline_clean else "Unavailable"
            readings.insert(0, ("Pre-request meter", meter_label))
        if offers is not None:
            readings.append((offer_label, f"{offers[index]:.1f} kW" if offers[index] is not None else "No passing offer"))
        if peak_values[index] is not None:
            readings.append(("Recovery peak above no events", f"{peak_values[index]:.1f} kW"))
        metrics = "".join(f"<div><dt>{key}</dt><dd>{value}</dd></div>" for key, value in readings)
        columns.append(f"<section><h4>{label}</h4><dl>{metrics}</dl></section>")

    delta = work_before[0] - work_before[1]
    change = (f"The first dispatch leaves {abs(delta):.1f} node-h {'more' if delta > 0 else 'less'} work at the second request."
              if abs(delta) >= 0.05 else "Both runs have the same work remaining to the displayed precision.")
    st.html(f"""
    <section class="ds-comparison" aria-labelledby="ds-comparison-title">
      <h3 id="ds-comparison-title">What the first dispatch changed</h3>
      <p class="ds-context">{context}.</p>
      <div class="ds-compare-grid">{''.join(columns)}</div>
      <p class="ds-context">{change}</p>
    </section>
    """)


def render_timeline(first, second, first_planned_kw, res, pre, base, backlog, *, screen_requested):
    normal = f"0–{first.start_min:g} min" if first.start_min else "No pre-dispatch window"
    first_label = "First dispatch" if first.request_kw else "First dispatch skipped"
    first_detail = f"{first_planned_kw:.1f} kW planned" if first.request_kw else "0 kW requested"
    gap = second.start_min - first.end_min
    recovery = f"{first.end_min:g}–{second.start_min:g} min" if gap else "No gap"
    recovery_label = "Recovery" if first_planned_kw else "Scheduled gap"
    recovery_detail = f"{gap:g} min after release" if gap and first_planned_kw else ""
    second_label = "Second request" if second.request_kw else "Second request skipped"

    st.subheader("Dispatch timeline", anchor=False)
    st.html(f"""
    <ol class="ds-phases" aria-label="Dispatch phases">
      <li><strong>Normal operation</strong><span class="ds-time">{normal}</span></li>
      <li class="{'ds-first' if first.request_kw else ''}">
        <strong>{first_label}</strong><span class="ds-time">{first.start_min:g}–{first.end_min:g} min</span>
        <span>{first_detail}</span>
      </li>
      <li class="{'ds-recovery' if gap and first_planned_kw else ''}">
        <strong>{recovery_label}</strong><span class="ds-time">{recovery}</span><span>{recovery_detail}</span>
      </li>
      <li class="{'ds-second' if second.request_kw else ''}">
        <strong>{second_label}</strong><span class="ds-time">{second.start_min:g}–{second.end_min:g} min</span>
        <span>{second.request_kw:.1f} kW requested</span>
      </li>
    </ol>
    """)

    if screen_requested:
        st.caption("After the second request, these traces follow the planning run. Screened recovery results are in Offer analysis.")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.58, 0.42], vertical_spacing=0.14)
    fig.add_trace(go.Scatter(x=res.ts.t_min, y=res.ts.meter_kw, name="Planning run", legendgroup="planning",
                             line=dict(shape="hv", color="#258a76", width=3), hovertemplate="%{y:.1f} kW"), 1, 1)
    fig.add_trace(go.Scatter(x=base.ts.t_min, y=base.ts.meter_kw, name="No dispatches",
                             line=dict(shape="hv", dash="dot", color="#818990", width=2),
                             hovertemplate="%{y:.1f} kW"), 1, 1)
    fig.add_trace(go.Scatter(x=pre.ts.t_min, y=pre.ts.meter_kw.where(pre.ts.t_min >= second.start_min),
                             name="Skip second dispatch", line=dict(shape="hv", dash="dash", color="#8e74ad"),
                             hovertemplate="%{y:.1f} kW", visible="legendonly"), 1, 1)
    # Remaining work is stored after each step. At minute t, show work still owed before that step.
    deferred_at_start = backlog.backlog_node_h.shift(fill_value=0.0)
    fig.add_trace(go.Scatter(x=backlog.t_min, y=deferred_at_start, name="Deferred work",
                             fill="tozeroy", fillcolor="rgba(85,122,192,.17)", line=dict(color="#557ac0", width=2.5),
                             hovertemplate="%{y:.1f} node-h", showlegend=False), 2, 1)

    phase_windows = (
        (first.request_kw, first.start_min, first.end_min, "rgba(188,125,52,.19)"),
        (gap and first_planned_kw, first.end_min, second.start_min, "rgba(132,145,147,.10)"),
        (second.request_kw, second.start_min, second.end_min, "rgba(37,138,118,.17)"),
    )
    for shown, start, end, color in phase_windows:
        if shown:
            fig.add_shape(type="rect", xref="x2", yref="paper", x0=start, x1=end, y0=0, y1=1,
                          fillcolor=color, line_width=0, layer="below")
    if second.request_kw:
        second_step = backlog.t_min.searchsorted(second.start_min)
        arrival_minute = backlog.t_min.iat[second_step]
        meter_before = res.ts.meter_kw.iat[second_step - 1]
        meter_at_request = res.ts.meter_kw.iat[second_step]
        work_at_request = deferred_at_start.iat[second_step]
        st.html(f"""
        <section class="ds-arrival" aria-labelledby="ds-arrival-title">
          <h4 id="ds-arrival-title">Minute {arrival_minute:g}<span>Second request arrives</span></h4>
          <dl>
            <div><dt>Meter before → at request</dt><dd>{meter_before:.1f} → {meter_at_request:.1f} kW</dd></div>
            <div><dt>Extra work vs no dispatches</dt><dd>{work_at_request:.1f} node-h</dd></div>
          </dl>
        </section>
        """)
        fig.add_shape(type="line", xref="x2", yref="paper", x0=arrival_minute, x1=arrival_minute, y0=0, y1=1,
                      line=dict(color="#258a76", width=1.5, dash="dot"))
        for row, value, group in ((1, meter_at_request, "planning"), (2, work_at_request, None)):
            fig.add_trace(go.Scatter(x=[arrival_minute], y=[value], mode="markers", legendgroup=group,
                                     marker=dict(color="#258a76", size=9, line=dict(color="#e6f2ee", width=1)),
                                     hoverinfo="skip", showlegend=False), row, 1)

    for title, axis in (("Facility power (kW)", "y"), ("Deferred work vs no dispatches (node-h)", "y2")):
        fig.add_annotation(text=title, xref="paper", yref=f"{axis} domain", x=0, y=1, xanchor="left",
                           yanchor="bottom", yshift=7, showarrow=False, font=dict(size=13))

    # Unified hover needs the same axis ID on every trace, including across the two panels.
    fig.update_traces(xaxis="x2")
    fig.update_xaxes(showgrid=False)
    fig.update_xaxes(title_text="Simulation minute", nticks=8,
                     unifiedhovertitle=dict(text="Minute %{x:.6~g}"), row=2, col=1)
    fig.update_yaxes(nticks=5, automargin=True)
    fig.update_layout(height=438, margin=dict(t=32, l=45, r=12, b=76),
                      hovermode="x unified", hoversubplots="axis",
                      legend=dict(orientation="h", yanchor="top", y=-0.16, x=0))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
