# Compressed copy

This copy was reduced in size on 22 Dec 2026. File names, paths and file count under `data/` are unchanged.

- **Photos** (`data/raw/images`): JPEGs re-saved at quality 82 with 4:2:0 chroma, same pixel dimensions, EXIF kept. The two truncated JPEGs (GBIF-4863538985-0, GBIF-6131573765-0), one already-small JPEG (GBIF-5069816487-0) and the WebP are original bytes.
- **Audio** (`data/raw/audio`): the eleven 32-bit integer WAVs were stored as 24-bit WAVs at the same sample rate and channels. All other audio is original bytes.
- **District map** (`district_nwic_geojson.zip`): coordinates rounded to 1 cm. The inner zip uses LZMA: Python's `zipfile` and 7-Zip can open it; some built-in unzip tools cannot.

Checksums, byte counts and quality measures in the manifests were regenerated with `prepare_dataset.py` and `train_val_test_split.py`, and describe the files in this copy. `media_acquisition.csv`, `noise_acquisition.csv` and `reference_acquisition.json` still hold the checksums of the original downloads. "Original preserved" wording elsewhere in the docs refers to the uncompressed dataset, so keep that copy.
