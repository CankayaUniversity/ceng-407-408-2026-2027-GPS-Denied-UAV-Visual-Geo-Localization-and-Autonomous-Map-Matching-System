"""GNSS-denied UAV visual geo-localization."""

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
    "CandidateTile",
    "DenseMatchResult",
    "DenseMatcher",
    "PoseEstimate",
    "RoMaMatcher",
    "SimilarityTransform",
    "__version__",
    "estimate_pose_from_candidates",
    "extract_4dof_pose",
    "fit_similarity_ransac",
]
