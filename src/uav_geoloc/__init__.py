"""GNSS-denied UAV visual geo-localization."""

from uav_geoloc.features import (
    DinoV2Extractor,
    VladPCA,
    fit_kmeans,
    gem_pool,
    l2_normalize,
    vlad_encode,
)
from uav_geoloc.pose import (
    CandidatePoseResult,
    CandidateTile,
    DenseMatcher,
    DenseMatchResult,
    PoseEstimate,
    RoMaMatcher,
    SimilarityTransform,
    estimate_pose_from_candidates,
    extract_4dof_pose,
    fit_similarity_ransac,
)
from uav_geoloc.retrieval import (
    FaissTileIndex,
    RetrievalMatch,
    TileRetriever,
    compute_retrieval_recall,
    expand_radius,
    preprocess_query,
)

__version__ = "0.1.0"

__all__ = [
    "CandidatePoseResult",
    "CandidateTile",
    "DenseMatchResult",
    "DenseMatcher",
    "DinoV2Extractor",
    "FaissTileIndex",
    "PoseEstimate",
    "RetrievalMatch",
    "RoMaMatcher",
    "SimilarityTransform",
    "TileRetriever",
    "VladPCA",
    "__version__",
    "compute_retrieval_recall",
    "estimate_pose_from_candidates",
    "expand_radius",
    "extract_4dof_pose",
    "fit_kmeans",
    "fit_similarity_ransac",
    "gem_pool",
    "l2_normalize",
    "preprocess_query",
    "vlad_encode",
]
