"""GNSS-denied UAV visual geo-localization."""

from uav_geoloc.features import (
    DinoV2Extractor,
    VladPCA,
    fit_kmeans,
    gem_pool,
    l2_normalize,
    vlad_encode,
)
from uav_geoloc.matching import (
    CandidateRerankResult,
    LocalMatcher,
    LocalMatchResult,
    RansacVerificationResult,
    RerankSummary,
    SuperPointLightGlueMatcher,
    rerank_candidates,
    verify_matches_ransac,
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

__version__ = "0.1.0"

__all__ = [
    "CandidatePoseResult",
    "CandidateRerankResult",
    "CandidateTile",
    "DenseMatchResult",
    "DenseMatcher",
    "DinoV2Extractor",
    "LocalMatchResult",
    "LocalMatcher",
    "PoseEstimate",
    "RansacVerificationResult",
    "RerankSummary",
    "RoMaMatcher",
    "SimilarityTransform",
    "SuperPointLightGlueMatcher",
    "VladPCA",
    "__version__",
    "estimate_pose_from_candidates",
    "extract_4dof_pose",
    "fit_kmeans",
    "fit_similarity_ransac",
    "gem_pool",
    "l2_normalize",
    "rerank_candidates",
    "verify_matches_ransac",
    "vlad_encode",
]
