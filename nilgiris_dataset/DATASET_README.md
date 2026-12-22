# EcoDiscover-X — Nilgiris dataset acquisition pilot
**Private research archive | snapshot: 19 December 2026**

This dataset follows the supplied architecture: independent wildlife audio, vision, ecological context, explicit unknown/review and noise pools. The previous research recommendation was recovered from FINAL_RECOMMENDED_NOVELTY.md. The original PS2_1.pdf was not available in the workspace or the searched saved files; this package therefore follows the supplied acquisition brief and architecture rather than claiming the PDF was re-read.

## Inventory
- 32 source-labelled local wildlife audio files (26 canonical labels), 20 external ESC-10 noise clips.
- 56 licensed wildlife photographs (54 readable, 36 reported species), **zero confirmed camera-trap images**.
- 4,634 institutionally published occurrence records, 713 strictly district-located by reported uncertainty.
- 2,193 daily IMD rainfall grid records and 48 separate handbook review-only cells.
- Official district polygon, raw national boundary, original NCF archives and raw IMD grids.

All source data remain native. 146 raw files, 338,639,663 bytes. See data/reports/DATASET_ACQUISITION_SUMMARY.md for readiness and blockers.

## Directory layout
- data/raw: unchanged source media, government downloads and source metadata/archives. PRIVATE.
- data/interim: selected district geometry before reprojection.
- data/processed/audio and images: indexes pointing to raw native assets, not lossy re-encoding.
- data/processed/metadata: ecological metadata, species mapping and district geometry.
- data/manifests: complete hashes, audio/image manifests, explicit empty camera_trap_manifest.csv, candidate and acquisition logs, duplicates/removals, transformation audit.
- data/splits: six manifest partitions (train, validation, test, unknown_pool, noise_pool, review_pool).
- data/reports: source/license register, geographic and quality and class reports, machine-readable stats.

## Use
Python 3.11+; install dependencies with pip install -r requirements.txt; system tools GDAL ogr2ogr, ffmpeg and ffprobe; pdfinfo (Poppler) for the snapshot validator. From this folder:
```bash
python prepare_dataset.py
python train_val_test_split.py
python validate_dataset.py
# optionally specify a pre-registered task holdout
python train_val_test_split.py --holdout-species 'Macaca radiata'
```
The validator verifies the frozen snapshot counts and hashes; update snapshot expectations if extending the corpus. Preparation reads raw files; it updates derived tables only. For this snapshot, processed indexes are lightweight, portable pointers to native files. Never random-split clips, views or duplicate-linked records. Use the media manifest relative_path, quality status, weak-label scope, and partition ID; classifiers may use records only where the task design supports them. For Perch/BirdNET, decode/resample on demand using model-specific requirements; preserve untouched originals, especially insect/amphibian frequencies. For BioCLIP, use readable independent photos for initial tests; MegaDetector's wildlife-camera domain and performance are **not** validated here. Do not treat citizen-science photos as a camera-trap benchmark. Context records are historical/coarse; do not turn absent occurrence records into species absence or block rare animals on habitat grounds. No cross-modal links are supplied: each independent observation has one modality and relationship unavailable. Unknown pool is task-heldout known species; noise_pool is separately labeled external environmental controls. Review pool holds low certainty/excluded/related samples rather than deleting them.

## Reproduce acquisition or extend
The frozen snapshot avoids needing network. To acquire fresh data into a **separate copy**, preserving this raw snapshot, run acquire_reference_data.py, geography.py via prepare_dataset.py --rebuild-boundary (or call build_boundary before media query), acquire_imd.py, acquire_taxonomy_context.py, acquire_media.py, acquire_precise_images.py, acquire_noise.py, then preparation and splitting above. Consult the source register and per-file licenses first. GBIF querying used bounded pages, file-size caps and disk checks. The first-stage and precision-stage scripts re-use existing raw files; a fresh response may change over time. Failed downloads and candidates not selected are logged. Current scripts do not implement HTTP Range resumption; failed file transfers restart within caps; completed files are skipped. For larger runs use approved GBIF bulk download with account, source licensing filters and a versioned manifest. Do not interpret this pilot as comprehensive.

## Licensing and confidentiality
See data/reports/DATASET_LICENSE_REGISTER.csv and per-file creators, links and licenses in media manifests. NCF occurrences CC BY 4.0; GBIF wildlife assets screened for CC BY/CC0 on both occurrence and media; attribution remains mandatory for CC BY. ESC-10 selected clips CC BY 3.0 with full original credits; the full ESC-50 metadata and documentation are not implied to be CC BY for commercial use. Official NWDP boundary subject to attribution and portal reuse policy. IMD historical rainfall for research/noncommercial use; secure permissions for any commercial use or public redistribution. District handbook has reproduction-policy/third-party caveats. Do not re-publish this whole ZIP or put it in a public hackathon repository. Raw metadata and originals can expose sensitive species locations (including EXIF and linkable IDs); retain privately, publish only reviewed de-identified aggregates and permitted subsets. Source media are not published or relicensed by this package.

## Main missing datasets
Genuine camera-trap files and deployment/site/sequence metadata; authorized NBR polygon; local annotated continuous soundscapes and noise; co-deployed independent linked observations; validated habitat/elevation/protected-area and temperature layers; larger multi-site independent benchmark. Use the included camera-trap data request template.
