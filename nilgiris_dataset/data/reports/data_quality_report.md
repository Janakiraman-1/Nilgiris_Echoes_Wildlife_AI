# Data quality report — 19 December 2026
This is a geographically screened pilot, not a certified training benchmark.
| Asset | Downloaded | Readable/structurally validated | Eligible provisional partition |
|---|---:|---:|---:|
| Wildlife audio | 32 | 32 | 27 |
| External noise audio | 20 | 20 | 20 (negative controls) |
| Wildlife photographs (not verified camera traps) | 56 | 54 | 33 |
| Genuine camera-trap media | 0 | 0 | 0 |
| NCF occurrence rows | 4634 | 4634 parsed | 900 context-eligible across source-defined NBR and strict district; filter district separately |
| IMD daily grid rows | 2193 | 2193 valid nonnegative | 2193 (coarse context only) |
| Handbook numeric cells | 48 | 48 transcribed | 0 (review) |
| All raw files | 146 | 144 excluding two truncated images | see manifests |

**Media:** all 52 audio decoded natively; no resampling, denoising, frequency rejection or automatic rare-species deletion. Native sample rate/channel/codec properties, duration, RMS, clipping and decoded PCM checksum are stored. Qualitative listening and event boundaries were not independently verified. For images, Pillow full decode, dimensions, brightness, Laplacian variance and dHash computed for readable files. Two truncated files failed decode and were excluded; one exact duplicate audio excluded; one dHash candidate (distance 4) retained and grouped. Low-volume and unusual sounds are not equated to noise. dHash is not definitive, and PCM checks do not find arbitrary time-shifted or lossy near-duplicate audio. Audio label conflicts were inspected only for detected exact duplicates, not all possible biological misidentifications.

**Metadata:** 4,634 occurrence rows read from original archives; no rows dropped for rarity. 4,562 have GBIF interpreted species keys, 72 unresolved retain raw names. There are 424 unique source/name mapping rows, not 424 confirmed unique species. Source row and original names retained; synonyms limited to observed GBIF mappings. Date validation supports partial ISO dates; no spatial imputation; no validated observation-level habitat/effort. The official handbook (printed p18/p23) contains questionable totals and an implausible reported temperature value; all 48 transcriptions are flagged for review, not automatically corrected or used to train. The IMD time axis, dimensions and units were read with SciPy; 2,193 selected records valid. Climate aggregation is not field-level measurement.

**Acquisition:** 210 individually screened GBIF media candidates in the log; 88 downloaded, 117 not selected, 5 failed/capped (one audio over 12 MiB and four photo HTTP 503). A bounded pilot, not all records in GBIF; image cap 6 MiB. Original files remain unchanged; incomplete .part files none at package time. All raw files have SHA-256, byte counts, paths and provenance; exact paths and removed/duplicate rows are in manifests. API pages, ZIP containers, NetCDF headers/arrays, PDF readability and CSV/text were inspected. Detection of every semantic metadata defect, near duplicate, wildlife label or silent environmental artifact cannot be certified.

**Leakage:** provisional connected-component grouping by occurrence, contributor within dataset, session and duplicate links. Group/hash disjointness passed for train/val/test/unknown. No held-out taxon in known partitions. Missing site/deployment IDs mean independent site/deployment disjointness cannot be certified; possible pretraining overlap also untested. Train/validation/test counts are too small for reliable performance metrics. Review/noise data are not to be mixed into held-out evaluation without re-partitioning.

**Acceptance:** file readability check identified and preserved two failures; training manifests exclude those. Missing camera-traps, genuine pairings, verified annotations and NBR polygon are unmet acceptance criteria. This pilot is suitable for data-loader/encoder sanity checks and research planning only. Source and license register plus transformation log document decisions.
