# GPS Denied UAV Visual Geo Localization and Autonomous Map Matching System

Satellite-based navigation is the main positioning source for UAVs, but it fails under jamming, spoofing, or infrastructure damage, and inertial sensors drift over time. This project estimates a UAV's horizontal position, heading, and altitude above ground, together with a reliability measure, from daytime frames of a downward-looking RGB camera. The analysis runs at the ground control station (GCS): the vehicle only transmits frames and telemetry, and GCS communication is simulated in the experiments.

The system uses pre-trained models, so no intensive training is needed. It follows a coarse-to-fine workflow. Map tile features are indexed for fast retrieval, candidate tiles are selected around the last reliable position, and a fast re-ranking step narrows them down. A dense matcher then runs only on the top one to three candidates to give the final pose. A confidence score rejects ambiguous estimations, and each accepted result comes with an error radius calibrated to contain the true position with 90% probability. During a communication outage, the search region expands with elapsed time.

The pipeline is evaluated on public UAV satellite datasets with geographically disjoint development, validation, and test regions, plus an additional dataset to test generalization. Factors such as initial position uncertainty, heading error, terrain, altitude, frame interval, SNR, and outage duration are tested at three or more levels. Results are compared against an open-source baseline using paired statistical tests and shown on a web-based GCS interface.

## Team Members

| Name | Student ID |
|----------|---------------|
| Ali Burak Karalı | 202211037 |
| Ediz Taha Aslan | 202311014 |
| Emir Kaan Ertuğrul | 202211024 |
| Gönenç Narin | 202311056 |
| Yasin Vardar | 202311082 |

## Web GCS Viewer

Launch the local web-based GCS visualization interface (backed by PyTorch DINOv2):

```bash
uv run python scripts/launch_gcs_ui.py
```

By default it loads `data/ornek_harita.tif` + `data/karolar.npz` when present, or falls back to a synthetic map (`--synthetic`). Pass `--stub` to preview the UI offline without loading DINOv2 weights.

### Static Vercel Deployment

To regenerate the static bundle under `web/` (configured via `vercel.json` for direct static hosting on Vercel without Python serverless size limits):

```bash
uv run python scripts/export_gcs_static.py --output web
```

Connect the GitHub repository to Vercel (or run `vercel --prod`) and Vercel will serve `web/` directly.

## GPU Experiments (Google Colab MCP)

To run GPU experiments on a private Google Colab runtime via MCP without reinstalling Colab's CUDA PyTorch or committing credentials/datasets, see [docs/colab-mcp.md](docs/colab-mcp.md) and `scripts/colab_run.py`.
