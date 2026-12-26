---
name: run-gcs-ui
description: Run the web GCS interface of this project locally or with Google Colab as the backend, choose settings that give meaningful results, and stop it again. Use when asked to start, open, try or demo the GCS UI, load a scene or region, or localize a frame in it.
---

# Run the GCS interface

Agent-neutral procedure. Run the commands from the repository root. If `uv sync` has not been run yet, do that first.

## 1. Start
```sh
uv run python scripts/launch_gcs_ui.py
```
Agents: add `--no-browser` and start it in the background. Without `ornek_harita.tif` and `karolar.npz` in the data
folder it starts with a synthetic map. The first start downloads the DINOv2 weights. `--stub` avoids that, but only
for testing the interface.

Ready when it prints `GCS Viewer running at http://127.0.0.1:8000`. If the port is in use, the interface may already be
running: open it, or add `--port 8001`. Do not stop a program you did not start.

`.env` is only read at the start, so restart the interface after changing it.

## 2. Local or Colab
| | Local | Colab |
|---|---|---|
| Good for | Interface, synthetic maps, small areas | Real UAV data, Stage 3 and 4 |
| Data | Your data folder | The team's Drive folder, no local download |
| Stage 3 and 4 models | Need optional packages that `uv sync` does not install | Installed at the start |

**Colab:** once per computer, follow the `setup-colab-cli` skill. Then click the **Backend** badge, tick **Use Google
Drive**, press **Start Colab**, open the approval link, allow access, and press **I have allowed it**.
- It uses the compute units of the human's account. Agents: ask before every start, and leave the approval to the
  human.
- Colab runs `main` from GitHub, not your local changes. For a pushed branch, set `UAV_GEOLOC_COLAB_REF`.

## 3. Load a scene
1. Choose the source and the split. Use `dev` or `val`. The `test` split is locked: never start with `--allow-test`
   during development.
2. Leave **Stub extractor** off. A red bar is shown while the stub model is active.
3. For UAV-VisLoc, set **Query frames** to **Real UAV photos** and choose the region. Regions that
   cannot be loaded are greyed out with the reason.
4. Press **Load Scene**. A large region can take several minutes the first time. Tile features are then cached.
5. Optional: press **Preload all models** next to Stage 3 and 4, so the first query with them is fast.
6. Click on the map to localize. Choose the matcher under Stage 3 and `roma` under Stage 4 for the full pipeline.

**Results that must not be reported as accuracy:**
- with the stub model: its descriptors mean nothing
- with **Map crops** or synthetic maps: the query is cut from the map itself, which is far too easy
- single clicks: numbers for the report come from the `run-experiment` skill

## 4. Stop
1. With Colab: press **Stop Colab** and wait until it has stopped. Check with `colab sessions` (on Windows inside WSL):
   no `uav-gcs` may be listed. If one is left, run `colab stop -s uav-gcs`.
2. Stop the server with Ctrl+C. That also ends the Colab runtime. Killing the process does not, so agents must do
   step 1 first.

## 5. If something fails
| Problem | Fix |
|---|---|
| A source shows `[MISSING]` | The data is not in the data folder, or Colab was started without Google Drive |
| "missing heading/Phi1" or missing frames | The region's data is incomplete: run `scripts/check_dataset.py` |
| "VLAD+PCA must be fitted on 'dev'" | VLAD is not available for a `val` scene. Use GeM or CLS |
| `ModuleNotFoundError` in Stage 3 or 4 | The optional package is missing locally. Use Colab |
| The first RoMa query on Colab ends with a timeout | Press **Preload all models** and wait until it says ready |
| Start Colab fails | Steps 5 to 7 of the `setup-colab-cli` skill |

## 6. Report
Say what is running and at which address, the source, split, region and model, and whether a Colab runtime is still
active. Leave out Colab addresses, tokens and Drive links.
