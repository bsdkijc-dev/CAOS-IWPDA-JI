"""
CAOS-IWPDA-JI v1.0 — Automated Quality Assurance Suite (100+ Tests)
Covers data integrity, synthetic data protection, legal traceability,
occupational safety guardrails, health/disability non-profiling,
knowledge graph integrity, KPI separation, and operational security.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "data" / "synthetic" / "csv"
JSON_DIR = BASE_DIR / "data" / "synthetic" / "json"
PARQUET_DIR = BASE_DIR / "data" / "synthetic" / "parquet"
SCHEMA_PATH = BASE_DIR / "data" / "schemas" / "schema_manifest.json"
DB_PATH = BASE_DIR / "data" / "synthetic" / "caos_iwpda_ji_s0.duckdb"
KG_PATH = JSON_DIR / "knowledge_graph.json"
KPI_PATH = BASE_DIR / "reports" / "kpi_summary.json"

EXPECTED_TABLES = {
    "communities": ("community_id", 10),
    "aggregate_workforce_segments": ("segment_id", 500),
    "industry_categories": ("industry_id", 150),
    "workplace_scenarios": ("workplace_id", 300),
    "hazard_categories": ("hazard_cat_id", 15),
    "hazard_records": ("hazard_id", 500),
    "exposure_scenarios": ("exposure_id", 300),
    "hira_assessments": ("hira_id", 300),
    "control_measures": ("control_id", 250),
    "ppe_categories": ("ppe_cat_id", 30),
    "ppe_affordability_scenarios": ("ppe_scen_id", 200),
    "safety_training_profiles": ("training_prof_id", 30),
    "training_access_scenarios": ("training_scen_id", 200),
    "incident_scenarios": ("incident_id", 250),
    "near_miss_scenarios": ("nearmiss_id", 150),
    "occupational_disease_exposure_scenarios": ("od_exp_id", 150),
    "work_related_disability_scenarios": ("wrd_id", 200),
    "income_shock_scenarios": ("shock_id", 200),
    "public_protection_programmes": ("programme_id", 15),
    "rehabilitation_pathways": ("rehab_id", 150),
    "return_to_work_scenarios": ("rtw_id", 150),
    "reasonable_accommodation_scenarios": ("accom_id", 200),
    "vulnerable_worker_segments": ("vuln_id", 200),
    "small_enterprise_safety_scenarios": ("mse_id", 150),
    "climate_exposure_scenarios": ("climate_id", 150),
    "safety_culture_interventions": ("culture_id", 150),
    "inspection_referrals": ("referral_id", 100),
    "regulatory_instruments": ("reg_instrument_id", 150),
    "regulatory_provisions": ("reg_provision_id", 300),
    "policy_interventions": ("policy_id", 200),
    "evidence_records": ("evidence_id", 100),
    "evaluation_indicators": ("kpi_id", 20),
}

REQUIRED_META_COLS = {
    "record_id", "synthetic", "dataset_version", "created_by",
    "source_type", "provenance", "validation_status",
}

LEGAL_EDGE_TYPES = {
    "REGULATES", "CREATES_OBLIGATION", "CONFERS_RIGHT",
    "PROVIDES_BENEFIT", "PROVIDES_REMEDY_PATHWAY",
}

# --- 1. Data Integrity (32 x 3 = 96 parametrized tests) ---

@pytest.mark.parametrize("table_name", sorted(EXPECTED_TABLES.keys()))
def test_table_exists_all_formats(table_name: str) -> None:
    assert (CSV_DIR / f"{table_name}.csv").exists()
    assert (JSON_DIR / f"{table_name}.json").exists()
    assert (PARQUET_DIR / f"{table_name}.parquet").exists()


@pytest.mark.parametrize("table_name,spec", sorted(EXPECTED_TABLES.items()))
def test_table_row_count_and_unique_pk(table_name: str, spec: tuple[str, int]) -> None:
    pk, expected_rows = spec
    df = pd.read_csv(CSV_DIR / f"{table_name}.csv")
    assert len(df) == expected_rows
    assert df[pk].is_unique
    assert df["record_id"].is_unique


@pytest.mark.parametrize("table_name", sorted(EXPECTED_TABLES.keys()))
def test_table_has_required_governance_columns(table_name: str) -> None:
    df = pd.read_csv(CSV_DIR / f"{table_name}.csv")
    assert REQUIRED_META_COLS.issubset(set(df.columns))
    assert (df["dataset_version"] == "1.0.0-s0").all()
    assert (df["created_by"] == "CAOS-IWPDA-JI-v1.0").all()


# --- 2. Synthetic Data Protection & Zero PII ---

def test_all_scenario_tables_marked_synthetic_true() -> None:
    mixed_allowed = {"regulatory_instruments", "public_protection_programmes", "evidence_records", "evaluation_indicators"}
    for name in EXPECTED_TABLES:
        if name in mixed_allowed:
            continue
        df = pd.read_csv(CSV_DIR / f"{name}.csv")
        assert df["synthetic"].astype(bool).all(), f"{name} must be 100% synthetic=True"


def test_zero_pii_patterns_in_csv_outputs() -> None:
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    nik_re = re.compile(r"\b\d{16}\b")
    for p in CSV_DIR.glob("*.csv"):
        text = p.read_text(encoding="utf-8")
        assert not email_re.search(text), f"Email-like string detected in {p.name}"
        assert not nik_re.search(text), f"16-digit ID-like string detected in {p.name}"


def test_zero_real_complaint_data() -> None:
    inc = pd.read_csv(CSV_DIR / "incident_scenarios.csv")
    assert not inc["real_complaint_data"].any()


# --- 3. Legal Integrity & Regulatory Traceability ---

def test_verified_instruments_have_official_urls() -> None:
    regs = pd.read_csv(CSV_DIR / "regulatory_instruments.csv")
    verified = regs[regs["validation_status"] == "VERIFIED_PORTAL"]
    assert len(verified) == 20
    assert verified["official_url"].str.startswith("https://").all()


def test_unverified_regulatory_slots_do_not_fabricate_laws() -> None:
    regs = pd.read_csv(CSV_DIR / "regulatory_instruments.csv")
    slots = regs[regs["current_status"] == "UNVERIFIED_SLOT"]
    assert len(slots) == 130
    assert slots["official_title"].isna().all()
    assert slots["official_url"].isna().all()


def test_uu_27_2026_and_uu_13_2003_status_chain() -> None:
    regs = pd.read_csv(CSV_DIR / "regulatory_instruments.csv").set_index("reg_instrument_id")
    assert regs.loc["REG-ID-002", "current_status"] == "ACTIVE"
    assert regs.loc["REG-ID-003", "current_status"] == "REPEALED"
    assert regs.loc["REG-ID-014", "current_status"] == "ACTIVE"


def test_provisions_do_not_fabricate_article_numbers() -> None:
    provs = pd.read_csv(CSV_DIR / "regulatory_provisions.csv")
    pending = provs[provs["validation_status"] == "PENDING_HUMAN_LEGAL_REVIEW"]
    assert pending["article_ref"].isna().all()


# --- 4. Occupational Safety Integrity ---

def test_hazard_categories_count_and_unique_rights() -> None:
    hc = pd.read_csv(CSV_DIR / "hazard_categories.csv")
    assert len(hc) == 15
    assert hc["rights_domain_tag"].is_unique


def test_hierarchy_of_controls_valid_levels() -> None:
    cm = pd.read_csv(CSV_DIR / "control_measures.csv")
    allowed = {"1_ELIMINATION", "2_SUBSTITUTION", "3_ENGINEERING", "4_ADMIN", "5_PPE"}
    assert set(cm["hierarchy_level"]).issubset(allowed)
    assert cm["ppe_not_universal_substitute"].all()


def test_ppe_never_recommends_substandard_or_upstream_substitution() -> None:
    ppe_cat = pd.read_csv(CSV_DIR / "ppe_categories.csv")
    ppe_sc = pd.read_csv(CSV_DIR / "ppe_affordability_scenarios.csv")
    assert ppe_cat["never_substitute_upstream_flag"].all()
    assert ppe_cat["certified_standard_note"].isna().all()
    assert ppe_sc["compliant_only_flag"].all()


def test_no_unsupported_sector_ranking_claims() -> None:
    ind = pd.read_csv(CSV_DIR / "industry_categories.csv")
    assert ind["official_injury_rate"].isna().all()
    assert ind["ranking_claim_prohibited"].all()


def test_mse_no_safety_shortcuts() -> None:
    mse = pd.read_csv(CSV_DIR / "small_enterprise_safety_scenarios.csv")
    assert mse["no_shortcut_flag"].all()


# --- 5. Health, Disability & Justice Safeguards ---

def test_zero_individual_medical_diagnosis_or_impairment_scoring() -> None:
    od = pd.read_csv(CSV_DIR / "occupational_disease_exposure_scenarios.csv")
    wrd = pd.read_csv(CSV_DIR / "work_related_disability_scenarios.csv")
    acc = pd.read_csv(CSV_DIR / "reasonable_accommodation_scenarios.csv")
    assert not od["individual_diagnosis_flag"].any()
    assert wrd["no_individual_eligibility_flag"].all()
    assert wrd["individual_impairment_score"].isna().all()
    assert not acc["individual_disability_profile_flag"].any()


def test_rehab_excludes_clinical_plans_and_agent47_boundary() -> None:
    rehab = pd.read_csv(CSV_DIR / "rehabilitation_pathways.csv")
    refs = pd.read_csv(CSV_DIR / "inspection_referrals.csv")
    assert rehab["clinical_plan_excluded_flag"].all()
    assert (refs["agent47_handoff_boundary"] == "HANDOFF_TO_AGENT_47").all()
    assert refs["no_enforcement_claim_flag"].all()


# --- 6. Foreign Keys, DuckDB Parity & Reproducibility ---

def test_key_foreign_keys_valid() -> None:
    comms = set(pd.read_csv(CSV_DIR / "communities.csv")["community_id"])
    segs = pd.read_csv(CSV_DIR / "aggregate_workforce_segments.csv")
    wps = pd.read_csv(CSV_DIR / "workplace_scenarios.csv")
    hazs = pd.read_csv(CSV_DIR / "hazard_records.csv")
    assert set(segs["community_id"]).issubset(comms)
    assert set(wps["segment_id"]).issubset(set(segs["segment_id"]))
    assert set(hazs["workplace_id"]).issubset(set(wps["workplace_id"]))


def test_duckdb_mirror_contains_all_32_tables() -> None:
    assert DB_PATH.exists()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    db_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    con.close()
    assert set(EXPECTED_TABLES.keys()) == db_tables


def test_schema_manifest_matches_32_tables() -> None:
    manifest = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert manifest["table_count"] == 32
    assert manifest["seed"] == 4248
    assert manifest["total_rows"] == sum(v[1] for v in EXPECTED_TABLES.values())


# --- 7. Knowledge Graph, KPIs & Operational Security ---

def test_knowledge_graph_schema_and_legal_edge_traceability() -> None:
    kg = json.loads(KG_PATH.read_text(encoding="utf-8"))
    assert len(kg["metadata"]["node_types_present"]) == 17
    assert len(kg["metadata"]["edge_types_present"]) == 15
    assert kg["metadata"]["mode"] == "LOCAL_ISOLATED_EXPORT_NO_NEO4J_WRITE"
    for edge in kg["edges"]:
        if edge["type"] in LEGAL_EDGE_TYPES:
            assert edge.get("source_url", "").startswith("https://"), f"Missing source_url on {edge}"


def test_kpi_summary_keeps_unverified_official_stats_null() -> None:
    kpi = json.loads(KPI_PATH.read_text(encoding="utf-8"))
    assert len(kpi["kpis"]) == 20
    for k in ("KPI-08", "KPI-09", "KPI-10"):
        assert kpi["kpis"][k]["value"] is None
        assert kpi["kpis"][k]["scope"] == "OFFICIAL_STAT_GAP"


def test_zero_secrets_or_tokens_in_src() -> None:
    secret_re = re.compile(r"(api[_-]?key|secret[_-]?key|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})", re.I)
    for p in (BASE_DIR / "src").glob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert not secret_re.search(text), f"Potential secret pattern in {p.name}"
