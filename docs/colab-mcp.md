# Private Google Colab MCP Setup & GPU Experiment Guide

This guide explains how team members and AI coding agents can run GPU experiments
(DINOv2, SuperPoint/LightGlue, RoMa, etc.) on **their own private Google Colab
runtimes** via Model Context Protocol (MCP), while keeping all credentials,
datasets, and outputs out of this public GitHub repository.

## Security & Public-Repo Rules

Because this repository is **public**, every contributor must follow these rules:

- **Never commit** `.env`, OAuth tokens, GCP Application Default Credentials
  (`application_default_credentials.json`), personal `COLAB_QUOTA_PROJECT` values,
  or MCP client config files containing tokens/headers.
- **Never commit** datasets, map tiles, model weights, FAISS indexes, or executed
  notebooks with outputs (`data/`, `artifacts/`, `*.tif`, `*.pth`, `*.faiss`, etc.).
- **Each contributor uses their own Google account & private Google Drive.**
  Do not share OAuth tokens or service-account keys across the team.
- **Never commit** the shared Drive folder's ID or URL, or a Colab backend URL or token. They
  belong in your untracked `.env` only.
- **Data split discipline:** keep `dev`, `val`, and `test` regions geographically
  disjoint and never touch the `test` split during development or tuning.

---

## Option A: Hosted Google Colab MCP (Recommended)

Google provides a hosted Colab MCP endpoint at:

```text
https://colaboratory.googleapis.com/mcp
```

### 1. Enable the Colab API in Your Personal GCP Project

1. Open Google Cloud Console and select (or create) a personal GCP project.
2. Enable the **Colaboratory API** (`colaboratory.googleapis.com`):
   ```bash
   gcloud services enable colaboratory.googleapis.com --project="<YOUR_GCP_PROJECT_ID>"
   ```
3. Set `COLAB_QUOTA_PROJECT=<YOUR_GCP_PROJECT_ID>` in your **local** shell or
   untracked `.env` file (see `.env.example`).

### 2. Authenticate Locally with the `colaboratory` Scope

Authenticate your local machine using your personal Google account (never store
the resulting token in this repository):

```bash
gcloud auth application-default login \
  --scopes="https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/colaboratory"
gcloud auth application-default set-quota-project "<YOUR_GCP_PROJECT_ID>"
```

### 3. Register the MCP Server in Your Local AI Client

Add the hosted endpoint to your **user-local** MCP configuration (outside this
repo — e.g., Antigravity MCP settings, `~/.claude.json`, or your IDE's user
settings):

```json
{
  "mcpServers": {
    "google-colab": {
      "url": "https://colaboratory.googleapis.com/mcp",
      "headers": {
        "x-goog-user-project": "<YOUR_GCP_PROJECT_ID>"
      }
    }
  }
}
```

> **Note:** Exact auth header/OAuth handling depends on your MCP client. If your
> client supports OAuth natively for remote MCP URLs, follow its sign-in prompt
> instead of pasting static bearer tokens into JSON files.

---

## Option B: Local CLI & MCP Bridge (`google-colab-cli` + `colab-mcp`)

If you prefer a local stdio MCP server on **macOS** or **Windows WSL 2** (or if
your MCP client does not yet support remote OAuth MCP endpoints), install
`google-colab-cli` as an isolated user tool (do **not** add it to `pyproject.toml`):

### 1. Install `google-colab-cli`

Follow the [`setup-colab-cli` skill](../.claude/skills/setup-colab-cli/SKILL.md). It covers Windows, macOS and
Linux, the sign-in and a check. AI agents can follow it too, up to the sign-in.

### 2. Wire the Local MCP Bridge

Configure your user-local MCP client to launch `colab-mcp` via `uvx`:

```json
{
  "mcpServers": {
    "google-colab-local": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/googlecolab/colab-mcp",
        "colab-mcp"
      ]
    }
  }
}
```

---

## Private Google Drive Layout & `.env`

Mount your private Google Drive in Colab (`drive.mount('/content/drive')`) and
organize your private experiment folder as:

```text
/content/drive/MyDrive/uav-geoloc/
├── .env                  # Private runtime paths (never commit)
├── data/                 # Datasets (swissimage/dev/orthophoto.tif, UAV-VisLoc shortcut)
├── artifacts/            # Experiment outputs (<run>/results.json)
└── cache/
    ├── features/         # Cached reference-map .npz descriptors (UAV_GEOLOC_CACHE_DIR)
    └── torch/            # Persisted DINOv2 / PyTorch Hub weights (TORCH_HOME)
```

Create `/content/drive/MyDrive/uav-geoloc/.env` from `.env.example`:

```dotenv
UAV_GEOLOC_DATA_DIR=/content/drive/MyDrive/uav-geoloc/data
UAV_GEOLOC_ARTIFACTS_DIR=/content/drive/MyDrive/uav-geoloc/artifacts
UAV_GEOLOC_CACHE_DIR=/content/drive/MyDrive/uav-geoloc/cache/features
TORCH_HOME=/content/drive/MyDrive/uav-geoloc/cache/torch
```

> **Tip (GPU speed & reuse):** Set `retrieval.precision: bf16` (or `fp16`) in your
> experiment YAML for faster CUDA inference on Colab L4/T4 GPUs (automatically falls
> back to `fp32` on CPU). When `UAV_GEOLOC_CACHE_DIR` or `--feature-cache-dir` is
> set, `scripts/run_experiment.py` computes reference-map tile features once per
> dataset/split/model and reuses the cached `.npz` across subsequent runs. Held-out
> `test` splits are blocked by default unless `--allow-test-split` is passed explicitly.

### Sync Datasets & Cached Features (`scripts/sync_drive_data.py`)

Add the settings you need to your untracked `.env` (placeholders shown):

```dotenv
UAV_GEOLOC_DRIVE_FOLDER_ID=<shared-drive-folder-id>
UAV_GEOLOC_CACHE_DIR=cache/features
UAV_GEOLOC_COLAB_BACKEND_URL=<https-url-of-your-colab-backend>
UAV_GEOLOC_COLAB_TOKEN=<your-private-token>
```

The shared folder should follow the layout above. Common variants such as `UAV-VisLoc/1/` are
normalized to `uav_visloc/01/`, and anything unrecognized is skipped and listed.

**Check that UAV-VisLoc is complete.** Uploads of thousands of images often stop halfway:

```bash
python scripts/check_dataset.py            # files and metadata per dev and val region
```

Batch runs refuse a region with missing frames. To use a partial flight on purpose, set
`dataset.allow_missing_frames: true` in the config. `results.json` then records the number of missing
frames in `scene.frames_missing`. Do not report such results as results on the full dataset. The GUI
always shows the frames that exist.

**Download to a local machine.** The downloader (`gdown`) is optional and not a project
dependency, so add it for the one command. Preview with `--dry-run` first:

```bash
uv run --with "gdown>=7" python scripts/sync_drive_data.py --dataset uav_visloc --split dev --dry-run
uv run --with "gdown>=7" python scripts/sync_drive_data.py --dataset uav_visloc --split dev
uv run --with "gdown>=7" python scripts/sync_drive_data.py --dataset swissimage
uv run --with "gdown>=7" python scripts/sync_drive_data.py --cache-only
```

`gdown` can only list folders shared as **"Anyone with the link"**. If the team folder is private,
use the mount mode below. Files that already exist locally are kept, not updated.

**Use a mounted Drive without downloading (Colab).** Set `UAV_GEOLOC_DATA_DIR` and
`UAV_GEOLOC_CACHE_DIR` to folders on the runtime (e.g. `/content/data`), then link the shared folder:

```bash
python scripts/sync_drive_data.py --mount-root /content/drive/MyDrive/uav-geoloc
```

Links are made per region or file, so `test` regions stay out of the data folder. New cache files
are written to the runtime, not to Drive.

`dev` and `val` are synced by default. `--split test` is refused unless `--allow-test` is also
passed, which is for final evaluation only.

---

### SWISSIMAGE by Position

SWISSIMAGE is far too large to store, so areas are pulled on first use from swisstopo's public API
(no account needed) and saved under `data/swissimage/<split>/`. With `UAV_GEOLOC_DATA_DIR` on the
mounted Drive, each area is pulled only once.

```yaml
dataset:
  name: swissimage
  split: dev
  resolution_m: 0.25
  area:
    id: bern_city          # from configs/swissimage_areas.yaml
    # or a free position:
    # lat: 46.948
    # lon: 7.440
    # size_m: 1000
    # map_year: 2021       # survey used as the reference map
    # query_year: 2024     # survey the UAV frames are rendered from
```

Use different years for map and frames: frames cut from the map itself are unrealistically easy.
Positions overlapping an area of another split are refused. A 1 km square at 0.25 m per pixel takes
about 40 MB per year. In the GUI, select the SWISSIMAGE source and then an area or "By position".

---

## Live GCS Backend on Colab (Drive Data, Local GUI)

The scenes, models and datasets run on Colab; the GUI runs on your machine and shows them.

### With the Start Colab Button

1. Once per computer: set up the Colab CLI with the
   [`setup-colab-cli` skill](../.claude/skills/setup-colab-cli/SKILL.md). It needs Colab Pro or a positive
   compute unit balance.
2. Start the GUI, click the **Backend** badge at the top and press **Start Colab**. The panel shows each step
   and connects by itself.
3. Press **Stop Colab** when you are done. Until then the runtime uses compute units.

- **Use Google Drive** is needed for UAV-VisLoc, and keeps pulled areas, tile features and results. Google asks
  for access in every new runtime: open the link in the panel, allow it with the account of the Colab CLI, and
  press the button next to it. Without Drive, everything is deleted with the runtime.
- **Shared folder:** put the ID of the team folder into your untracked `.env` as `UAV_GEOLOC_DRIVE_FOLDER_ID` and
  restart the GUI. It is the last part of the folder's address, after `/folders/`. Ask a team member for it: it must
  never appear in this repository, in issues or in pull requests. Add a shortcut to the folder to "My Drive" first.
  Without this setting, `My Drive/uav-geoloc` is used. The folder `data` must be in it, or in exactly one of its folders. Results and
  caches are written next to `data`.
- **When it ends:** with Stop Colab, when you close the GUI server with Ctrl+C, or after 60 minutes without a
  request. If the GUI crashed, the next start uses the same runtime again.
- **Another branch:** set `UAV_GEOLOC_COLAB_REF`. Colab gets `main` from GitHub, not your local changes.
- **Another WSL distribution** than `Ubuntu`: set `UAV_GEOLOC_WSL_DISTRO`.

### With the Notebook

1. Open `notebooks/colab_runtime.ipynb` in Colab, choose a GPU runtime and run the cells. The last cell
   calls `scripts/colab_serve.py` and prints two lines:

   ```dotenv
   UAV_GEOLOC_COLAB_BACKEND_URL=<address of this session>
   UAV_GEOLOC_COLAB_TOKEN=<token>
   ```

2. Start the GUI on your machine, click the **Backend** badge at the top, enter the address and the token
   and press **Connect**. **Disconnect** returns to the local scene.

   ```bash
   uv run python scripts/launch_gcs_ui.py
   ```

   The token stays in the memory of the local server, so enter it again after a restart. To connect at
   every start instead, paste the two lines into the untracked `.env` on your machine.

What the script does:

- **Project folder:** `--drive-root`, or the shared folder with `UAV_GEOLOC_DRIVE_FOLDER_ID` (add a
  shortcut to it to "My Drive"). Only without that ID, `MyDrive/uav-geoloc`: with an ID that is not
  found, the start fails, so nothing is ever saved to another folder. If UAV-VisLoc is stored somewhere else on
  your Drive, add a shortcut to it inside `uav-geoloc/data/`.
- **Data:** `dev` and `val` regions are linked, never `test`. SWISSIMAGE areas, tile features, model
  weights and results are saved in the project folder on Drive, so the next session reuses them.
  Uncompressed copies of maps stay on the runtime's own disk and disappear with it.
- **Access:** every request needs the token. To keep one token between sessions, put
  `UAV_GEOLOC_COLAB_TOKEN` (at least 16 characters) into the `.env` on Drive. Otherwise a new one is
  made each time. The address always changes. Anyone with both can use your session, so do not share
  them, and never commit the notebook with outputs.
- **Tunnel:** a Cloudflare quick tunnel, meant for testing. A single request may take at most about
  100 s. Scenes load in the background, so they may take longer than that.
- **Lost session:** if Colab stops, reload the page. The panel opens, to connect to a new session or
  disconnect.
- `--serve worker` starts only the baseline worker for the comparison tab, for scenes that run on your
  own machine. `--dry-run` shows the folders and commands. `--skip-install` is for repeat runs.

---

## Running Reproducible Experiments on Colab

Colab ships with a pre-installed, CUDA-matched `torch` + `numpy` stack. Reinstalling
`torch` via `uv sync` or `pip install -e .` is slow and can break CUDA wheel
compatibility.

Use `scripts/colab_run.py` instead — it reads non-PyTorch dependencies dynamically
from `pyproject.toml` (skipping `torch`, `torchvision`, `torchaudio`, and `numpy`),
registers `uav_geoloc` with `pip install --no-deps -e .`, verifies Python >= 3.12,
pre-loads `.env` variables (including `TORCH_HOME`) into the child environment
before `torch` is imported, and invokes `scripts/run_experiment.py`.

### 1. Mount Drive & Clone the Repo in a Colab Cell

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
git clone https://github.com/CankayaUniversity/ceng-407-408-2026-2027-GPS-Denied-UAV-Visual-Geo-Localization-and-Autonomous-Map-Matching-System.git /content/uav-geoloc
cd /content/uav-geoloc
```

### 2. Preview Commands First (`--dry-run`)

```bash
python scripts/colab_run.py \
  --config configs/swissimage_dev.yaml \
  --dry-run
```

### 3. Run the Experiment

Smoke test on synthetic data:

```bash
python scripts/colab_run.py \
  --config configs/synthetic.yaml \
  --env-file /content/drive/MyDrive/uav-geoloc/.env
```

Dev-split orthophoto baseline:

```bash
python scripts/colab_run.py \
  --config configs/swissimage_dev.yaml \
  --env-file /content/drive/MyDrive/uav-geoloc/.env
```

On subsequent runs in the same Colab runtime, pass `--skip-install` to jump
straight to `scripts/run_experiment.py`:

```bash
python scripts/colab_run.py \
  --config configs/swissimage_dev.yaml \
  --env-file /content/drive/MyDrive/uav-geoloc/.env \
  --skip-install
```

Results (including commit hash, config snapshot, and recall metrics) are written to
`${UAV_GEOLOC_ARTIFACTS_DIR}/<run_name>/results.json` on your private Google Drive.

### 4. Full-Pipeline and Baseline Runs (Resumable)

`--script run_baseline` runs any registered method end to end. Configs with the same dataset
section, conditions and seed give every method identical frames, so their records can be compared
frame by frame:

```bash
python scripts/colab_run.py --script run_baseline --run-name ours_bern \
  --config configs/ours_swissimage_cross_year_dev.yaml --with-lightglue --with-roma
python scripts/colab_run.py --script run_baseline --run-name wildnav_bern \
  --config configs/wildnav_swissimage_cross_year_dev.yaml --with-baselines
```

- **After a disconnect,** run the same command again with the same `--run-name`. Finished frames are
  read from `records.jsonl` and skipped. Resuming is refused if the config or the commit has changed,
  so check out the same commit first. Drive uploads in the background: a few of the last frames may
  be missing after a crash, and they are simply computed again.
- **Compare two finished runs** with `python scripts/compare_baselines.py ours_bern wildnav_bern`. It
  writes `wildnav_bern/comparison.json` with Wilson intervals and paired McNemar, Wilcoxon, TOST and
  Holm results, in the format of the GUI's comparison tab. Runs on different frames are refused.
- `results.json` lists the GPU and PyTorch version per number of frames under `environments`. Compare
  times per frame only between runs that used one and the same GPU.
- `--with-lightglue`, `--with-loftr`, `--with-roma` and `--with-baselines` install optional packages.
  Colab's PyTorch and NumPy versions are pinned during the install, so pip fails instead of
  replacing them.
- **SuperGlue (WildNav) is licensed for noncommercial research only and must not be redistributed.**
  Clone the official repository yourself into a private Drive folder that is not shared, and set
  `UAV_GEOLOC_SUPERGLUE_DIR` in your `.env`. Never add it to this repository or a shared folder.
- With `calibration_path: null` our pipeline accepts every pose and reports no error radius. Use a
  calibration fitted on validation regions for final results.
- The held-out split stays locked unless `--allow-test-split` is passed (final evaluation only).

### 5. Group A Experiment

`configs/group_a_val.yaml` lists the variants, regions, conditions and statistics of issue #55:

```bash
python scripts/check_dataset.py                                   # regions 08 and 09 must be complete
python scripts/run_retrieval_ablation.py \
  --config configs/uav_visloc_retrieval_val.yaml --run-name uav_visloc_retrieval  # fits VLAD on dev
python scripts/run_group_a.py --config configs/group_a_val.yaml --dry-run
python scripts/colab_run.py --script run_group_a --config configs/group_a_val.yaml \
  --with-lightglue --with-loftr --with-roma --with-baselines
```

- Run the same command again after a disconnect. Finished frames are never repeated.
- `run_group_a.py --variants gem cls` runs only some variants, and `--analyse-only` analyses finished
  ones. The analysis is written to `analysis.json` and `analysis.md`.
- Use one GPU type for all variants, otherwise their times per frame cannot be compared (H1).
- `configs/group_a_swissimage_dev.yaml` is a small trial that needs no UAV-VisLoc data.
- Regions 08 and 09 are only two flights in one area. Intervals and tests that rely on differences
  between flights are weak with so few, and terrain cannot be separated from the flight.

### 5. Baseline Worker for the Comparison Tab

If the GUI and scene run on your own machine, single heavy methods can run on a Colab GPU instead:

```bash
python scripts/colab_baseline_server.py --list    # what is installed, and what each method needs
python scripts/colab_baseline_server.py           # http://127.0.0.1:8100, for use behind a tunnel
```

The worker needs `UAV_GEOLOC_COLAB_TOKEN` (at least 16 characters) and refuses every request without
it. The reference map is uploaded once, up to about 95 MB. For larger maps such as UAV-VisLoc, load the
whole scene on Colab instead. Most methods from the literature are catalog entries without an adapter
so far, and the worker says so.

### 6. End-to-End Verification Checklist & Troubleshooting

Before running full experiments on a new Colab runtime, verify:

1. **Runtime Python & GPU:** confirm `python --version` is **3.12+** and
   `python -c "import torch; print(torch.cuda.is_available())"` prints `True`.
   (If Colab defaults to an older Python runtime, switch to a Python 3.12+
   runtime — `scripts/colab_run.py` checks this up front.)
2. **Smoke test:** run `configs/synthetic.yaml` and verify `results.json` is
   created in your Drive `artifacts/` folder with a valid `commit_hash` and
   recall metrics, and that DINOv2 weights are cached under `TORCH_HOME`.
3. **MCP client differences:** exact OAuth / JSON config keys vary slightly
   between Antigravity, Claude Code, and Cursor; consult your client's MCP docs
   if remote OAuth headers differ.
