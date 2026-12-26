"""Web-based Ground Control Station (GCS) visualization interface (WP6)."""

from uav_geoloc.gcs_ui.backends import (
    BackendError,
    ExecutionBackend,
    LocalBackend,
    RemoteHTTPBackend,
)
from uav_geoloc.gcs_ui.engine import (
    GCSSceneEngine,
    load_experiment_artifacts,
    make_offline_stub_extractor,
)
from uav_geoloc.gcs_ui.export import export_static_bundle
from uav_geoloc.gcs_ui.jobs import (
    SweepJobManager,
    compare_runs,
    export_experiment_config,
)
from uav_geoloc.gcs_ui.schema import (
    GCSArtifactPayload,
    LocalizationPayload,
    MapMetadataPayload,
    PerturbationStepPayload,
    TileCandidatePayload,
    encode_jpeg_data_url,
    encode_png_bytes,
    encode_png_data_url,
    load_gcs_payload,
    save_gcs_payload,
)
from uav_geoloc.gcs_ui.server import (
    GCSHTTPServer,
    create_gcs_server,
    dispatch_request,
    load_index_html,
)
from uav_geoloc.gcs_ui.sources import DataSourceRegistry

__all__ = [
    "BackendError",
    "DataSourceRegistry",
    "ExecutionBackend",
    "GCSArtifactPayload",
    "GCSHTTPServer",
    "GCSSceneEngine",
    "LocalBackend",
    "LocalizationPayload",
    "MapMetadataPayload",
    "PerturbationStepPayload",
    "RemoteHTTPBackend",
    "SweepJobManager",
    "TileCandidatePayload",
    "compare_runs",
    "create_gcs_server",
    "dispatch_request",
    "encode_jpeg_data_url",
    "encode_png_bytes",
    "encode_png_data_url",
    "export_experiment_config",
    "export_static_bundle",
    "load_experiment_artifacts",
    "load_gcs_payload",
    "load_index_html",
    "make_offline_stub_extractor",
    "save_gcs_payload",
]
