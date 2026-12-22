# EcoDiscover-X acquisition and readiness
**Date:** 19 December 2026. Government-first search of 26 documented sources (14 government-priority and 12 secondary entries, including government research through GBIF). Source scores are qualitative rubric estimates (geographic relevance 30, annotation quality 25, access 20, license clarity 15, reproducibility 10), not measured model accuracy.

## Verified downloads
| Dataset | Owner/type | Actual acquisition |
|---|---|---|
| [G01: NWDP District Boundary (District NWIC GeoJSON)](https://nwdp.nwic.gov.in/dataset/district-boundary) | Government-hosted Survey of India district boundary | 71,238,839 byte ZIP of district boundaries; extracted unique district geometry |
| [G02: District Statistical Handbook 2024-2025](https://nilgiris.nic.in/document/district-statistical-handbook-2024-2025/) | District administration | 5,498,119 byte 2024–25 handbook, 48 documented review-only climate cells |
| [G03: IMD 0.25° daily gridded rainfall](https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html) | India Meteorological Department | 2024 and 2025 original 0.25° daily grids, 2,193 district-center daily records |
| [R01: Occurrence of plant species in areas around Kolacamby in the southern Nilgiris](https://cloud.gbif.org/asia/resource?r=ncf-nrp-plants-surveys) | Nature Conservation Foundation | 495 DwC-A plant occurrence rows; NBR study area per publisher, no polygon verification |
| [R02: Occurrence records of mammals from Western Ghats 2023–2026](https://cloud.gbif.org/asia/resource?r=anam-mammals-2023-26) | Nature Conservation Foundation | 4,139 DwC-A mammal occurrence rows, 471 strictly district-located; DOI [10.15468/yv8qss](https://doi.org/10.15468/yv8qss) |
| [R03: GBIF sound and still-image occurrence pilot](https://techdocs.gbif.org/en/data-publishing/multimedia-publishing) | GBIF-mediated citizen science | 32 local audio + 56 wildlife photos, 2 image failures; separate media/occurrence licenses checked |
| [R04: ESC-10 noise subset](https://github.com/karolpiczak/ESC-50) | Research benchmark | 20 WAV external noise controls, original license/attribution documentation |

All are static or historical snapshots. No live sensor stream or real-time dataset was obtained. 146 raw files totalling 338,639,663 bytes; derived tables and raw data included as separate folders.

## Restricted/unavailable and next actions
- Government BSI/ZSI/NBA/TNBB/Forest Department/NTCA/WII sources screened (see G05–G10 and G11–G14). Government census/report imagery is not verified training media. No original licensed Nilgiris camera-trap set or camera deployment metadata obtained. Request written access from custodian, not report screenshot extraction.
- [R05: A collection of fully-annotated soundscape recordings from Western Ghats](https://zenodo.org/records/16881041) repository inaccessible for file/rights verification; not downloaded. [R06: India Ecoacoustics Network Type A, Type B, background](https://www.biorxiv.org/content/10.64898/2026.07.20.739496v1) research preprint and archive links identified but licenses/actual precise geography need item-level checks; not downloaded.
- [R07: Wildlife Insights public project data](https://www.wildlifeinsights.org/get-started/download/public-downloads) does not yield a verified local camera-trap download here; access/permissions may be required. Rajaji imagery is outside the target district and excluded. Source register records all these leads.
- Verified NBR geometry and habitat/elevation/forest-type layers missing; IMD rainfall provides coarse context, not sensor-weather proof. Temperature handbook requires independent verification; no imputation.
- GBIF pilot intentionally bounded; 117 eligible candidates not selected, five downloads failed/capped. Image and audio initial sampling plus precision search are documented. Expand on separate version only after rights/geographic review.

## Readiness scores
Five subjective criteria: geographic relevance (25), label/domain validity (25), sample adequacy/diversity (20), license/provenance (15), leakage/reproducibility (15).
| Target | Geo /25 | Labels /25 | Adequacy /20 | Rights /15 | Repro /15 | Score /100 |
|---|---:|---:|---:|---:|---:|---:|
| Wildlife audio | 18 | 12 | 6 | 14 | 8 | 58 |
| Wildlife photos (supplementary, not target camera domain) | 17 | 9 | 6 | 14 | 8 | 54 |
| Required genuine camera-trap images | 0 | 0 | 0 | 0 | 0 | 0 |
| Ecological metadata | 19 | 20 | 15 | 12 | 10 | 76 |

**Overall target readiness = 46/100** (40% audio, 30% genuine camera traps, 30% ecological metadata: 0.4×58 + 0.3×0 + 0.3×76 = 46). Supplementary images do not substitute for the missing target modality. These conservative subjective scores assess data fitness, not algorithm performance. 
**Not ready for validated multimodal training/evaluation.** Usable for limited, independent encoder and metadata ingestion smoke tests. No genuine paired evidence, cross-modal corroboration labels, fully annotated sounds, independent site test or camera-trap domain evaluation. Raw materials, source IDs and all failures documented. For scientific experiments on EcoDiscover-X's evidence-corroboration novelty, obtain co-deployed data with site/day/pseudonymous deployment metadata, modality detection coverage/effort, documented mismatches, independent expert labels and realistic noise/conflict conditions. Use pre-registered species and site/session holdouts, avoid treating missing sensors as absence, and evaluate only on independently verified test records.
