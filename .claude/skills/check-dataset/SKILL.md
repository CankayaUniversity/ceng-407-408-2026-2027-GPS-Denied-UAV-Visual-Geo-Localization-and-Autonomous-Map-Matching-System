---
name: check-dataset
description: Check that the UAV-VisLoc dev and val regions are complete and usable - frames, maps and CSV metadata - without touching test data. Use after downloading or uploading data, before an experiment, or when a region does not load.
---

# Check the dataset

Agent-neutral procedure. The check only reads: it lists the folders and reads the CSV files, and opens no image.

## 1. Rules
- Check **dev** and **val** only, which is the default. `--allow-test` is for the final evaluation, and only if a
  human approved it.
- Never commit data, and never change the original CSV files or images to make the check pass.

## 2. Find the data
The check uses `UAV_GEOLOC_DATA_DIR` (from the environment or `.env`, else `data`). The regions are in
`uav_visloc/<region>/`, as listed in `configs/uav_visloc_splits.yaml`.

- **Local:** the data must have been downloaded. How: `docs/colab-mcp.md`, "Sync Datasets & Cached Features". It is
  many gigabytes, so agents ask a human first.
- **Team data on Drive:** run the check in a Colab session where the Drive is mounted and linked (same section), with
  `UAV_GEOLOC_DATA_DIR` set to the linked data folder.

## 3. Run
```sh
uv run python scripts/check_dataset.py
```
On Colab: `python scripts/check_dataset.py`. Options: `--split val`, `--data-dir <folder>`.

Example:
```text
region  split         frames  missing  map
01      dev              3/3        0  yes
07      val              3/3        0  yes
region 07: metadata not usable: Row 0 in <file>.csv is missing heading/Phi1
1 of 2 region(s) complete in <folder>
```
Exit code 0: all complete. 1: at least one region is not. 2: wrong call, or a locked split.

## 4. What to do
| Result | Meaning | Next step |
|---|---|---|
| `no CSV` and map `MISSING` for all regions | Wrong data folder | Check `UAV_GEOLOC_DATA_DIR` |
| `no CSV` for one region | Region not downloaded or linked | Get the region again |
| `missing` above 0 | The upload or download stopped halfway | Repeat it; existing files are kept |
| map `MISSING` | A map file is missing; some maps come in parts | Get all files under `satellite_map` in the manifest |
| `metadata not usable` | The CSV lacks values the loader needs. Only the first problem is shown | Compare it with the original dataset. If the values are missing there too, the team decides |

- `photo(s) taken on the ground are not used` is only a note. The loader leaves these photos out, because they show no
  map (region 06 has six of them). A flight that is listed out of order is sorted by time.
- The official `height` is above sea level. The loader subtracts `ground_elevation_m` from the manifest.
- Never fill in missing headings, heights or positions with guessed values. They are ground truth, so the results
  would be wrong without anyone noticing.
- Leaving a region out changes the experiment. That is a team decision too, and belongs in the issue.
- `dataset.allow_missing_frames: true` accepts missing images, not unusable metadata. Results from a partial flight
  must be reported as partial.

## 5. What it does not check
Broken images, wrong values that are still numbers, and whether the map covers the flight. To look at a region, load
it in the GCS interface with real UAV photos.

## 6. Report
Give the table, the exit code, and the regions that cannot be used with the reason. Leave out private paths, and links
or IDs of Drive folders.
