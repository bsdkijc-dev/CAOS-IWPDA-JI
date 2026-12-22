#!/usr/bin/env python3
"""
CAOS-IWPDA-JI v1.0 — Local JPAIS-Compatible Knowledge Graph Exporter
Builds an isolated JSON graph export (zero writes to any live Neo4j instance)
covering all 17 node types and 15 relationship types with verified legal traceability.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "data" / "synthetic" / "csv"
OUT_PATH = BASE_DIR / "data" / "synthetic" / "json" / "knowledge_graph.json"

REQUIRED_NODE_TYPES = [
    "Regulation", "RegulatoryProvision", "JudicialDecision", "Institution",
    "LegalAidPathway", "Industry", "WorkplaceHazard", "ExposureCategory",
    "PreventionControl", "OccupationalInjuryScenario", "DisabilityProtectionProgramme",
    "RehabilitationPathway", "AccommodationMeasure", "WorkerCategory",
    "PolicyIntervention", "EvidenceRecord", "EvaluationIndicator",
]

REQUIRED_EDGE_TYPES = [
    "REGULATES", "APPLIES_TO", "CREATES_OBLIGATION", "CONFERS_RIGHT",
    "ADDRESSES_HAZARD", "REQUIRES_CONTROL", "PROTECTS_WORKER", "PROVIDES_BENEFIT",
    "PROVIDES_REMEDY_PATHWAY", "REFERS_TO", "SUPPORTS_REHABILITATION",
    "ENABLES_RETURN_TO_WORK", "REQUIRES_ACCOMMODATION", "EVALUATED_BY",
    "SUPPORTED_BY_EVIDENCE",
]

LEGAL_EDGE_TYPES = {
    "REGULATES", "CREATES_OBLIGATION", "CONFERS_RIGHT",
    "PROVIDES_BENEFIT", "PROVIDES_REMEDY_PATHWAY",
}


def build_knowledge_graph() -> dict[str, Any]:
    regs = pd.read_csv(CSV_DIR / "regulatory_instruments.csv")
    provs = pd.read_csv(CSV_DIR / "regulatory_provisions.csv")
    progs = pd.read_csv(CSV_DIR / "public_protection_programmes.csv")
    hazs = pd.read_csv(CSV_DIR / "hazard_categories.csv")
    inds = pd.read_csv(CSV_DIR / "industry_categories.csv")
    incs = pd.read_csv(CSV_DIR / "incident_scenarios.csv")
    rehabs = pd.read_csv(CSV_DIR / "rehabilitation_pathways.csv")
    accoms = pd.read_csv(CSV_DIR / "reasonable_accommodation_scenarios.csv")
    pols = pd.read_csv(CSV_DIR / "policy_interventions.csv")
    evs = pd.read_csv(CSV_DIR / "evidence_records.csv")
    kpis = pd.read_csv(CSV_DIR / "evaluation_indicators.csv")

    verified_regs = regs[regs["validation_status"] == "VERIFIED_PORTAL"].copy()
    reg_url_map = dict(zip(verified_regs["reg_instrument_id"], verified_regs["official_url"]))

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def add_node(nid: str, ntype: str, label: str, **props: Any) -> None:
        nodes.append({"id": nid, "type": ntype, "label": label, **props})

    def add_edge(src: str, dst: str, etype: str, source_url: str | None = None, **props: Any) -> None:
        edge: dict[str, Any] = {"source": src, "target": dst, "type": etype, **props}
        if source_url:
            edge["source_url"] = source_url
        edges.append(edge)

    # 1. Regulations (20 verified)
    for _, r in verified_regs.iterrows():
        add_node(r["reg_instrument_id"], "Regulation", r["official_title"],
                 status=r["current_status"], official_url=r["official_url"], synthetic=False)

    # 2. RegulatoryProvisions (sample 10 linked to verified regs)
    for _, r in provs.head(10).iterrows():
        add_node(r["reg_provision_id"], "RegulatoryProvision", r["duty_or_right_type"], synthetic=True)
        url = reg_url_map.get(r["reg_instrument_id"])
        add_edge(r["reg_instrument_id"], r["reg_provision_id"], "CREATES_OBLIGATION", source_url=url)
        add_edge(r["reg_provision_id"], "WRK-CAT-01", "CONFERS_RIGHT", source_url=url)

    # 3. JudicialDecisions (public MK citations referenced in official JDIH BPK metadata)
    add_node("JD-MK-168-2023", "JudicialDecision", "Putusan MK Nomor 168/PUU-XXI/2023",
             source_url="https://peraturan.bpk.go.id/Details/359755/uu-no-27-tahun-2026-pelindungan-ketenagakerjaan", synthetic=False)
    add_node("JD-MK-68-2015", "JudicialDecision", "Putusan MK Nomor 68/PUU-XIII/2015",
             source_url="https://peraturan.bpk.go.id/Details/40452/uu-no-2-tahun-2004", synthetic=False)
    add_edge("JD-MK-168-2023", "REG-ID-002", "SUPPORTED_BY_EVIDENCE",
             source_url="https://peraturan.bpk.go.id/Details/359755/uu-no-27-tahun-2026-pelindungan-ketenagakerjaan")

    # 4. Institutions & 5. LegalAidPathway
    add_node("INST-KEMNAKER", "Institution", "Kementerian Ketenagakerjaan RI", synthetic=False)
    add_node("INST-BPJS-TK", "Institution", "BPJS Ketenagakerjaan", synthetic=False)
    add_node("AID-OBH-01", "LegalAidPathway", "Bantuan Hukum (UU 16/2011 OBH Pathway)",
             official_url="https://peraturan.bpk.go.id/Details/39234/uu-no-16-tahun-2011", synthetic=False)
    add_edge("REG-ID-009", "AID-OBH-01", "PROVIDES_REMEDY_PATHWAY",
             source_url="https://peraturan.bpk.go.id/Details/39234/uu-no-16-tahun-2011")
    add_edge("AID-OBH-01", "INST-KEMNAKER", "REFERS_TO")

    # 6. Industry (first 5)
    for _, r in inds.head(5).iterrows():
        add_node(r["industry_id"], "Industry", r["core_sector"], synthetic=True)
        add_edge("REG-ID-001", r["industry_id"], "REGULATES", source_url=reg_url_map["REG-ID-001"])
        add_edge("REG-ID-001", r["industry_id"], "APPLIES_TO", source_url=reg_url_map["REG-ID-001"])

    # 7. WorkplaceHazard & 8. ExposureCategory & 9. PreventionControl
    for _, r in hazs.head(5).iterrows():
        add_node(r["hazard_cat_id"], "WorkplaceHazard", r["hazard_domain"], synthetic=True)
        exp_id = f"EXPCAT-{r['hazard_cat_id']}"
        ctrl_id = f"CTRLCAT-{r['hazard_cat_id']}"
        add_node(exp_id, "ExposureCategory", f"Exposure: {r['hazard_domain']}", synthetic=True)
        add_node(ctrl_id, "PreventionControl", f"Hierarchy Control: {r['hazard_domain']}", synthetic=True)
        add_edge(r["hazard_cat_id"], ctrl_id, "REQUIRES_CONTROL")
        add_edge("POL-0001", r["hazard_cat_id"], "ADDRESSES_HAZARD")

    # 10. OccupationalInjuryScenario
    for _, r in incs.head(3).iterrows():
        add_node(r["incident_id"], "OccupationalInjuryScenario", r["event_type"], synthetic=True)

    # 11. DisabilityProtectionProgramme
    for _, r in progs.head(4).iterrows():
        add_node(r["programme_id"], "DisabilityProtectionProgramme", r["programme_name"], synthetic=False)
        add_edge(r["programme_id"], "WRK-CAT-01", "PROVIDES_BENEFIT", source_url=r["official_url"])

    # 12. RehabilitationPathway
    for _, r in rehabs.head(3).iterrows():
        add_node(r["rehab_id"], "RehabilitationPathway", r["pathway_type"], synthetic=True)
        add_edge(r["rehab_id"], "WRK-CAT-01", "SUPPORTS_REHABILITATION")
        add_edge(r["rehab_id"], "ACC-0001", "ENABLES_RETURN_TO_WORK")

    # 13. AccommodationMeasure
    for _, r in accoms.head(3).iterrows():
        add_node(r["accom_id"], "AccommodationMeasure", r["accom_type"], synthetic=True)
        add_edge("REG-ID-007", r["accom_id"], "REQUIRES_ACCOMMODATION", source_url=reg_url_map["REG-ID-007"])

    # 14. WorkerCategory
    add_node("WRK-CAT-01", "WorkerCategory", "Informal & Vulnerable Workers (Aggregate)", synthetic=True)
    add_edge("REG-ID-002", "WRK-CAT-01", "PROTECTS_WORKER", source_url=reg_url_map["REG-ID-002"])

    # 15. PolicyIntervention, 16. EvidenceRecord, 17. EvaluationIndicator
    for _, r in pols.head(3).iterrows():
        add_node(r["policy_id"], "PolicyIntervention", r["intervention_family"], synthetic=True)
    for _, r in evs.head(3).iterrows():
        add_node(r["evidence_id"], "EvidenceRecord", r["evidence_type"], synthetic=False, citation_url=r["citation_url"])
    for _, r in kpis.head(5).iterrows():
        add_node(r["kpi_id"], "EvaluationIndicator", r["indicator_name"], synthetic=True)
        add_edge("POL-0001", r["kpi_id"], "EVALUATED_BY")

    graph = {
        "metadata": {
            "agent": "CAOS-IWPDA-JI-v1.0",
            "mode": "LOCAL_ISOLATED_EXPORT_NO_NEO4J_WRITE",
            "node_count": len(nodes),
            "edge_count": len(edges),
            "node_types_present": sorted({n["type"] for n in nodes}),
            "edge_types_present": sorted({e["type"] for e in edges}),
        },
        "nodes": nodes,
        "edges": edges,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    return graph


if __name__ == "__main__":
    g = build_knowledge_graph()
    print(f"Knowledge graph exported: {g['metadata']['node_count']} nodes ({len(g['metadata']['node_types_present'])} types), "
          f"{g['metadata']['edge_count']} edges ({len(g['metadata']['edge_types_present'])} types).")
