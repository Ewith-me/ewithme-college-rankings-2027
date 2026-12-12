# eWith.me 2027 Global College Rankings (Open Data & Reproducible Solver)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25125193.svg)](https://doi.org/10.5281/zenodo.25125193)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Open dataset, codebook, and reproducible mathematical solver powering the **eWith.me 2027 Global MBA & Engineering College Rankings** ([ewith.me/colleges](https://ewith.me/colleges)).

## Coverage

| Discipline | Institutions | Countries | OpenAlex & ROR Matched | Master Elo Range | Live Leaderboard |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MBA** | 1,112 | 94 | 1,095 (98.5%) | 1012.80 – 2067.01 | [ewith.me/colleges/mba](https://ewith.me/colleges/mba) |
| **Engineering** | 952 | 93 | 944 (99.2%) | 1090.78 – 2093.41 | [ewith.me/colleges/engineering](https://ewith.me/colleges/engineering) |
| **Total** | **2,064** | **94+** | **2,039 (98.8%)** | — | [ewith.me/colleges/methodology](https://ewith.me/colleges/methodology) |

## Why Elo Instead of 10-Point Scores?

Traditional 10-point university scores saturate at `9.9`–`10.0` across top-30 institutions. eWith.me publishes **1500-centered Bradley-Terry-Luce (BTL-MLE) Elo ratings** both overall (`master_elo`) and across all 6 evaluation pillars (`academics_elo`, `placements_elo`, `research_elo`, `faculty_quality_elo`, `admission_competitiveness_elo`, `popularity_elo`), alongside:

- **4 Stakeholder Profile Elos** (`profile_balanced_elo`, `profile_career_roi_elo`, `profile_research_first_elo`, `profile_pure_outcome_elo`)
- **Intake-Adjusted Value-Added Outcomes** (`ia_outcome_elo`, `ia_outcome_rank`)
- **90% Bootstrap Rank Bands** (`rank_band_90_low`, `rank_band_90_high`)
- **Evidence Reliability Index** (`eri`, 0–100)
- **Joinable Bibliometric IDs** (`openalex_id`, `ror_id`, `openalex_works_5yr`, `openalex_mean_citedness_2yr`, `openalex_h_index`, `openalex_oa_share_5yr`)

## Repository Structure

- `data/ewithme_mba_rankings_2027.csv` — 1,112 MBA programs
- `data/ewithme_engineering_rankings_2027.csv` — 952 Engineering programs
- `data/ewithme_college_rankings_2027.json` — Combined structured JSON
- `data/ewithme_rankings_2027_codebook.csv` — 40-column data dictionary
- `src/solve_rankings_v24.mjs` — Offline v2.4 mathematical solver
- `audit/solver_v24_audit_report.json` — Convergence & top-15 verification report
- `datapackage.json` — Frictionless Data Package descriptor
- `CITATION.cff` — Machine-readable citation metadata

## License & Attribution

Data and documentation are released under **CC BY 4.0**. Please attribute **eWith.me** (`https://ewith.me/colleges`).
