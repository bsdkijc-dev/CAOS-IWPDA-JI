# CAOS-IWPDA-JI v1.0 (Justice Innovation Edition)

**Community Affordable Occupational Safety Justice, Preventable-Injury Accountability & Work-Related Disability Rights Protection Agent** (Micro-Agent 48)  
*JPAIS–IJC Justice Innovation & Social Recovery Lab | Zero-Cost Community Edition*

## Disclaimer & Role Boundary
This repository is a **research prototype** using fully synthetic pilot data (`S0_SYNTHETIC`, `seed=4248`). It is **not** a court, regulator, labour inspector, legal representative, medical practitioner, occupational health specialist, insurance adjudicator, or employer representative. Nothing here constitutes legal advice, a certified K3 inspection, a medical diagnosis, or an official benefit eligibility determination.

## Quick Start (Local CPU-Only, Zero Cost)
```bash
python3 src/generate_synthetic_data.py
python3 src/knowledge_graph.py
python3 src/evaluate_kpis.py
pytest -v
```

## Key Components
- `data/synthetic/{csv,json,parquet}/`: 32 interoperable relational tables (`5,940` total rows across pilot targets).
- `data/synthetic/caos_iwpda_ji_s0.duckdb`: Local DuckDB analytical mirror.
- `data/synthetic/json/knowledge_graph.json`: Isolated JPAIS-compatible knowledge graph (17 node types, 15 edge types; zero live Neo4j writes).
- `reports/kpi_summary.json`: 20 Justice-Innovation KPIs separating synthetic pilot metrics from documented official-statistic gaps (`null`).
- `tests/test_caos_iwpda_ji.py`: 114 automated pytest QA checks.

## Non-Duplication Boundaries
Coordinates cleanly with Agents 08, 09, 13, 16, 17, 24, 34, 39, 44, 46, and 47 (labour inspection enforcement remains with Agent 47; wage recovery with Agent 46; assistive tech access/repair with Agent 34; general DRR with Agent 24).
