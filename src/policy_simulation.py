#!/usr/bin/env python3
"""
CAOS-IWPDA-JI v1.0 — Phase 4 Justice-Innovation Policy Simulation Engine
Runs transparent, deterministic scenario simulations (seed=4248, 2000 draws)
comparing 8 zero-cost / low-cost policy interventions against the S0_SYNTHETIC
baseline. Strictly distinguishes modeled assumptions from real-world causal proof.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 4248
N_DRAWS = 2000
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "data" / "synthetic" / "csv"
REPORT_DIR = BASE_DIR / "reports"

DISCLAIMER = (
    "MODELED_SYNTHETIC_SCENARIO_ONLY: Simulation outputs reflect transparent "
    "deterministic assumptions on S0_SYNTHETIC data (seed=4248) and are NOT "
    "empirical causal estimates or real-world Indonesian policy forecasts."
)


def run_simulations() -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(SEED)

    ctrls = pd.read_csv(CSV_DIR / "control_measures.csv")
    ppe = pd.read_csv(CSV_DIR / "ppe_affordability_scenarios.csv")
    trn = pd.read_csv(CSV_DIR / "training_access_scenarios.csv")
    exp = pd.read_csv(CSV_DIR / "exposure_scenarios.csv")
    mse = pd.read_csv(CSV_DIR / "small_enterprise_safety_scenarios.csv")
    nm = pd.read_csv(CSV_DIR / "near_miss_scenarios.csv")
    shk = pd.read_csv(CSV_DIR / "income_shock_scenarios.csv")
    rtw = pd.read_csv(CSV_DIR / "return_to_work_scenarios.csv")
    accom = pd.read_csv(CSV_DIR / "reasonable_accommodation_scenarios.csv")
    hira = pd.read_csv(CSV_DIR / "hira_assessments.csv")
    vuln = pd.read_csv(CSV_DIR / "vulnerable_worker_segments.csv")

    # Baseline anchors from Phase 3 S0_SYNTHETIC dataset
    b_upstream = float(ctrls["upstream_shift_potential"].mean())
    b_ppe_ratio = float(ppe["affordability_ratio"].mean())
    b_trn_acc = float((trn["access_status"] == "ACCESSIBLE").mean())
    b_rtk = float(exp["right_to_know_provided_flag"].mean())
    b_nm_conf = float(nm["non_retaliation_confidence"].mean()) / 5.0
    b_shock = float(shk["income_drop_pct_synthetic"].mean())
    b_rtw = float(rtw["retention_safeguard_flag"].mean())
    b_accom = float(accom["barrier_reduction_score"].mean())
    b_hira_res = float(hira["residual_risk_score"].mean())
    b_jgap = float(vuln["justice_gap_index"].mean())

    scenarios = [
        {
            "scenario_id": "SIM-01",
            "policy_lever": "Upstream Preventive Investment",
            "primary_metric": "residual_risk_reduction_pct",
            "baseline_value": round(b_hira_res, 4),
            "effect_range": (0.18, 0.38),
            "cost_tier": "MODERATE",
            "unintended_risk": "Short-term downtime for micro-enterprises during engineering retrofit",
            "eval_indicator": "KPI-02 (Upstream Control Share)",
        },
        {
            "scenario_id": "SIM-02",
            "policy_lever": "Cooperative Compliant PPE Access",
            "primary_metric": "ppe_burden_reduction_pct",
            "baseline_value": round(b_ppe_ratio, 4),
            "effect_range": (0.20, 0.42),
            "cost_tier": "LOW",
            "unintended_risk": "Over-reliance on PPE instead of upstream hazard elimination if unmonitored",
            "eval_indicator": "KPI-03 (PPE Affordability Ratio)",
        },
        {
            "scenario_id": "SIM-03",
            "policy_lever": "Plain/Local-Language K3 Training",
            "primary_metric": "training_access_gain_pp",
            "baseline_value": round(b_trn_acc, 4),
            "effect_range": (0.16, 0.34),
            "cost_tier": "ZERO_COST_COMMUNITY",
            "unintended_risk": "Training fatigue without accompanying workplace hazard fixes",
            "eval_indicator": "KPI-04 (Training Accessibility Rate)",
        },
        {
            "scenario_id": "SIM-04",
            "policy_lever": "Exposure Transparency & Right-to-Know",
            "primary_metric": "rtk_coverage_gain_pp",
            "baseline_value": round(b_rtk, 4),
            "effect_range": (0.15, 0.32),
            "cost_tier": "LOW",
            "unintended_risk": "Fear of workplace stigma or informal employer pushback without protections",
            "eval_indicator": "KPI-07 (Right-to-Know Coverage)",
        },
        {
            "scenario_id": "SIM-05",
            "policy_lever": "MSE Shared K3 Compliance Support",
            "primary_metric": "justice_gap_reduction_pct",
            "baseline_value": round(b_jgap, 4),
            "effect_range": (0.12, 0.28),
            "cost_tier": "LOW",
            "unintended_risk": "Administrative checklist fatigue if guides are overly technical",
            "eval_indicator": "KPI-16 & KPI-17 (MSE Support & Justice Gap)",
        },
        {
            "scenario_id": "SIM-06",
            "policy_lever": "Non-Retaliatory Safe Reporting",
            "primary_metric": "reporting_confidence_gain_pct",
            "baseline_value": round(b_nm_conf, 4),
            "effect_range": (0.18, 0.36),
            "cost_tier": "ZERO_COST_COMMUNITY",
            "unintended_risk": "Initial surge in reported near-misses misread as rising danger",
            "eval_indicator": "KPI-05 & KPI-06 (Evidentiary & Non-Retaliation)",
        },
        {
            "scenario_id": "SIM-07",
            "policy_lever": "Phased Rehab & Return-to-Work Access",
            "primary_metric": "income_shock_mitigation_pct",
            "baseline_value": round(b_shock, 4),
            "effect_range": (0.14, 0.31),
            "cost_tier": "MODERATE",
            "unintended_risk": "Premature return-to-work pressure if safeguards are weak",
            "eval_indicator": "KPI-12, KPI-13 & KPI-15",
        },
        {
            "scenario_id": "SIM-08",
            "policy_lever": "Reasonable Accommodation Incentives",
            "primary_metric": "barrier_reduction_gain_pp",
            "baseline_value": round(b_accom, 4),
            "effect_range": (0.15, 0.33),
            "cost_tier": "LOW",
            "unintended_risk": "Inconsistent implementation across informal vs. formal workplaces",
            "eval_indicator": "KPI-14 (Accommodation Barrier Reduction)",
        },
    ]

    rows = []
    for sc in scenarios:
        lo, hi = sc["effect_range"]
        # Triangular distribution anchored cleanly at midpoint
        mode = (lo + hi) / 2.0
        draws = rng.triangular(lo, mode, hi, size=N_DRAWS)
        p10, p50, p90 = np.percentile(draws, [10, 50, 90])
        rows.append({
            "scenario_id": sc["scenario_id"],
            "policy_lever": sc["policy_lever"],
            "primary_metric": sc["primary_metric"],
            "baseline_value": sc["baseline_value"],
            "modeled_effect_p10": round(float(p10), 4),
            "modeled_effect_p50": round(float(p50), 4),
            "modeled_effect_p90": round(float(p90), 4),
            "cost_tier": sc["cost_tier"],
            "eval_indicator": sc["eval_indicator"],
            "unintended_risk": sc["unintended_risk"],
            "synthetic": True,
            "causal_claim_prohibited": True,
        })

    df = pd.DataFrame(rows).sort_values("modeled_effect_p50", ascending=False).reset_index(drop=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT_DIR / "phase4_policy_simulation_summary.csv", index=False)

    payload = {
        "metadata": {
            "agent": "CAOS-IWPDA-JI-v1.0",
            "phase": "PHASE_4_POLICY_SIMULATION",
            "seed": SEED,
            "n_draws": N_DRAWS,
            "disclaimer": DISCLAIMER,
            "mse_scenarios_loaded": int(len(mse)),
            "upstream_control_baseline": round(b_upstream, 4),
        },
        "results": rows,
    }
    (REPORT_DIR / "phase4_policy_simulation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot uncertainty bands (p10 - p50 - p90)
    plot_df = df.sort_values("modeled_effect_p50", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y_pos = np.arange(len(plot_df))
    colors = {
        "ZERO_COST_COMMUNITY": "#1f7a8c",
        "LOW": "#2a9d8f",
        "MODERATE": "#e76f51",
    }
    for idx, (_, r) in enumerate(plot_df.iterrows()):
        c = colors[r["cost_tier"]]
        ax.plot([r["modeled_effect_p10"] * 100, r["modeled_effect_p90"] * 100], [idx, idx],
                color=c, linewidth=4, solid_capstyle="round", alpha=0.85)
        ax.scatter(r["modeled_effect_p50"] * 100, idx, color="#1d3557", zorder=4, s=55)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["policy_lever"], fontsize=9.5)
    ax.set_xlabel("Modeled Relative Effect / Gain (% points or % reduction, p10–p50–p90)", fontsize=9.5)
    ax.set_title("CAOS-IWPDA-JI v1.0 — Phase 4 Synthetic Policy Scenario Bounds\n(S0_SYNTHETIC, seed=4248, n=2,000 draws; NOT causal real-world proof)", fontsize=10.5, pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # Legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="#1f7a8c", lw=4, label="Zero-Cost Community"),
        Line2D([0], [0], color="#2a9d8f", lw=4, label="Low Cost"),
        Line2D([0], [0], color="#e76f51", lw=4, label="Moderate Cost"),
        Line2D([0], [0], marker="o", color="#1d3557", lw=0, label="Median (p50)"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "phase4_policy_comparison.png", dpi=160)
    plt.close(fig)

    return df, payload


if __name__ == "__main__":
    summary_df, _ = run_simulations()
    print(f"Phase 4 simulations complete ({len(summary_df)} scenarios, seed={SEED}, draws={N_DRAWS}):")
    print(summary_df[["scenario_id", "policy_lever", "modeled_effect_p10", "modeled_effect_p50", "modeled_effect_p90", "cost_tier"]].to_string(index=False))
