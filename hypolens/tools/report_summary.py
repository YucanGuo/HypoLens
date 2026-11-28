"""Format hypothesis-test reports as context for LLM tools."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from math import floor, isfinite


def build_report_summary(report: dict) -> str:
    """Build a compact, human-readable text snapshot of a GHT execution report.

    Shared by result interpretation and follow-up recommendation so both LLM
    prompts receive the same computed statistical evidence.
    """
    v = report.get("verdict") or {}
    gt = report.get("ground_truth") or {}
    sr = (report.get("sampling_results") or [{}])[0] or {}
    gs = report.get("graph_stats") or {}
    is_mu = report.get("is_mu_test") is True
    test_scalar = report.get("test_scalar")
    comp = report.get("comparison") or "=="

    verdict_str = v.get("accept_h0")
    verdict_txt = ("accepted" if verdict_str is True
                   else "rejected" if verdict_str is False
                   else "inconclusive")
    rhs_label = ("the population mean (μ"
                 + (f" = {test_scalar}" if test_scalar is not None else "")
                 + ")") if is_mu else str(test_scalar)

    lines = [
        f"Dataset:          {report.get('dataset')}",
        f"Pattern type:     {report.get('pattern_type')}",
        f"Hypothesis (H0):  {report.get('H0') or '—'}",
        f"Attribute tested:  {report.get('attribute')}",
        f"Test description:  {report.get('test_description') or '—'}",
        f"Comparison:        sample_mean {comp} {rhs_label}",
        f"Test mode:         {report.get('mode')}",
        f"Graph size:        {gs.get('num_nodes')} nodes / {gs.get('num_edges')} edges",
        "",
        f"Result:            H0 {verdict_txt}",
    ]
    # A p-value belongs to one test, never to the majority vote of samples.
    full_graph_p = gt.get("p_value")
    if report.get("mode") == "full" and full_graph_p is None:
        full_graph_p = v.get("p_value")
    if report.get("mode") in ("full", "compare") and full_graph_p is not None:
        lines.append(f"Full-graph p-value: {full_graph_p}")
    if v.get("vote"):
        lines.append(f"Vote:              {v['vote']}")
    if gt:
        lines.append(f"Ground truth mean: {gt.get('value')}")
        lines.append(f"Ground truth matches: {gt.get('n_matches')}")
    full_graph_ref = v.get("full_graph")
    if full_graph_ref and full_graph_ref.get("accept_h0") is not None:
        fg_verdict = "accepted" if full_graph_ref["accept_h0"] else "rejected"
        lines.append(f"Full-graph result: H0 {fg_verdict}")
        # In "full" mode the primary verdict IS the full-graph verdict, so a
        # sampling-vs-full-graph comparison would be meaningless there.
        if verdict_str is not None and report.get("mode") != "full":
            agreement = ("consistent" if full_graph_ref["accept_h0"] == verdict_str
                         else "inconsistent")
            lines.append(f"Sampling vs full-graph: {agreement}")
    sr_reps = sr.get("repeats") or []
    if sr_reps:
        means = [r.get("sample_mean") for r in sr_reps if r.get("sample_mean") is not None]
        if means:
            lines.append(f"Sample means:      {len(means)} repeats, "
                         f"min={min(means):.4f}, max={max(means):.4f}, "
                         f"avg={sum(means)/len(means):.4f}")
        lines.append(f"Sampling ratio:    {sr.get('sampling_percent')}%")
        lines.append(f"Accuracy:          {sr.get('accuracy')}")

    # Match the visible Execution Time row. Its comparison uses one
    # sampling run, averaged across repeats, and one full-graph pass.
    mode = report.get("mode")
    exact_time = gt.get("compute_time_seconds")
    if mode in ("full", "compare") and exact_time is not None:
        timing = f"Execution Time: Full-graph exact {exact_time:g} s"
        if mode == "compare":
            per_run = sr.get("avg_sampling_time_seconds")
            if per_run is None and sr.get("elapsed_seconds") is not None and sr.get("num_samples"):
                # Match the UI fallback rounding for nonnegative durations.
                scaled = sr["elapsed_seconds"] / sr["num_samples"] * 100
                per_run = floor(scaled + 0.5) / 100
            if per_run is not None:
                timing += f" vs Sampling {per_run:g} s/run"
                if per_run > 0:
                    speedup = exact_time / per_run
                    if isfinite(speedup) and speedup > 1:
                        # Match JavaScript toFixed(1), including halfway cases.
                        display_speedup = Decimal.from_float(speedup).quantize(
                            Decimal("0.1"), rounding=ROUND_HALF_UP
                        )
                        timing += f" ({display_speedup}x faster per sampling run)"
        lines.append(timing)
    return "\n".join(str(x) for x in lines)
