"""Every tunable threshold lives here, so tuning against the Evaluation set touches one file."""

from dataclasses import asdict, dataclass

# Person detectors: rtmlib YOLOX trained on HumanArt (Apache-2.0). Their ONNX graphs include NMS.
# Measured on this machine's CPU (16 threads, 1080p input): tiny ~85 ms/frame, m ~570 ms/frame.
_RTM = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
DET_MODELS: dict[str, tuple[str, tuple[int, int]]] = {
    "tiny": (_RTM + "yolox_tiny_8xb8-300e_humanart-6f3252f9.zip", (416, 416)),
    "m": (_RTM + "yolox_m_8xb8-300e_humanart-c2c7a14a.zip", (640, 640)),
}

# RTMPose body models (COCO-17, trained on Body7), the ones rtmlib's Body solution uses.
POSE_MODELS: dict[str, tuple[str, tuple[int, int]]] = {
    "s": (_RTM + "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip", (192, 256)),
    "m": (_RTM + "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip", (192, 256)),
    "x": (_RTM + "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip", (288, 384)),
}


@dataclass(frozen=True)
class Config:
    # Capture protocol (see docs/adr/0001). Breaking it adds a protocol warning but doesn't stop the run.
    min_fps: float = 50.0

    det_model: str = "tiny"  # key into DET_MODELS; gym boxers are large and close, tiny is usually enough
    det_score_thr: float = 0.1  # keep low-confidence boxes: ByteTrack's second pass uses them

    # ByteTrack. Match thresholds are IoU *distances*: 1 - IoU x score (high passes), 1 - IoU (low pass).
    track_high_thr: float = 0.5  # detections at or above this get first-pass matching
    track_new_thr: float = 0.6  # an unmatched detection needs this score to start a track
    track_match_thr: float = 0.8  # first pass: confirmed + lost tracks vs high detections
    track_low_match_thr: float = 0.5  # second pass: still-unmatched tracks vs low detections
    track_tentative_match_thr: float = 0.7  # new tracks need a second hit to be confirmed
    track_buffer_s: float = 1.0  # how long a lost track can come back with the same ID

    # Pose (RTMPose, COCO-17) and normalisation.
    pose_model: str = "m"  # key into POSE_MODELS
    pose_kpt_thr: float = 0.3  # keypoints below this confidence are masked (NaN), never filled in
    upright_max_tilt_deg: float = 30.0  # torso within this of vertical counts as upright for Body scale
    body_scale_min_frames: int = 20  # fewer upright frames than this -> Body scale from all frames + warning
    torso_tolerance: float = 0.35  # frame unreliable when its torso length is off Body scale by more than this

    def to_dict(self) -> dict:
        return asdict(self)
