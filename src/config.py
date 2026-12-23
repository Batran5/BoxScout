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
    body_scale_window_s: float = 1.0  # rolling Body scale: median upright torso within this window (0 = one per clip).
                                      # Camera moves and cuts change a boxer's size 0.7-1.8x (ADR 0002)
    torso_tolerance: float = 0.35  # frame unreliable when its torso length is off Body scale by more than this

    # A hand behind the boxer's own body: the model still guesses a wrist there, so it is masked (src/keypoints.py).
    # Chosen on 116 hand-judged crops: finds 17 of 25 hidden or misplaced wrists, and masks 2 of 91 in view
    hidden_min_back: float = 0.2  # back to the camera: shoulders this far apart, in torso lengths, right one on the right
    hidden_max_side: float = 1.3  # and the wrist within this many torso half-widths of the torso's midline

    # Punch detection (src/events.py). The rules (docs/plan-v0.md, 2026-12-09 grilling):
    #   "extension": the arm lengthens (shoulder-to-wrist distance, Body scales)
    #   "approach":  the glove closes on the Opponent's head or torso (Approach, Body scales)
    #   "extension_approach": the extension rule, keeping only Punches whose glove closes on the Opponent
    #   "model":     a small trained model plus the approach rule (src/punch_model.py, ADR 0005). Off by default
    punch_rule: str = "approach"  # ADR 0002
    model_path: str = "data/models/punch_model.npz"  # "model" only; made by python -m src.punch_model
    # Extension = shoulder-to-wrist distance in Body scales.
    # Tune these on one boxer's Evaluation-set labels, report on another (python -m src.evaluate --tune).
    punch_min_peak_ext: float = 0.8  # arm must reach at least this far out (guard sits around 0.4-0.6)
    punch_min_rise: float = 0.3  # and extend by at least this much from where it started
    punch_min_speed: float = 2.5  # peak outward speed, Body scales per second
    punch_min_elbow_deg: float = 150.0  # elbow nearly straight at the peak (hooks/uppercuts are missed: v0)
    punch_max_out_s: float = 0.4  # the outward phase can't take longer than this
    punch_max_return_s: float = 0.6  # the arm must come back within this
    punch_return_frac: float = 0.5  # "came back" = lost this share of the rise
    punch_refractory_s: float = 0.1  # two Punches by the same hand can't peak closer than this
    punch_min_above_hips: float = -0.5  # wrist at the peak at least this high above the hip centre (Body scales):
    # body shots end near hip height (down to -0.3 seen), a hand on the floor / reach for the legs much lower (-0.74)
    # approach rule only (the timing, return, tilt, hips and refractory settings above are shared).
    # Tuned on green + white, held out on red + red2 (2026-12-22, 30 fps development numbers).
    punch_min_approach: float = 0.3  # the glove gets at least this much nearer the target
    punch_max_target_d: float = 0.8  # and ends within this distance of it (99 = no limit)
    punch_min_approach_speed: float = 4.0  # closing speed, Body scales per second
    punch_approach_min_elbow_deg: float = 0.0  # elbow at the peak (0 = no check)
    # Hidden hands: the glove can't be seen, so the shoulder has to show the Punch (approach rule only)
    punch_hidden_min_turn: float = 0.4  # the punching shoulder swings this far ahead of the other and back (0 = off)
    punch_hidden_gap_s: float = 0.25  # but not this close to a Punch already found by the same glove
    # extension_approach rule only: the extension settings above, then drop Punches that don't close on the Opponent.
    # Tuned on green (boxing_clip1); both boxers' tunings chose no Approach check, only the distance limit
    punch_filter_min_approach: float = 0.0  # Approach from the start to the peak (0 = no check)
    punch_filter_max_target_d: float = 1.5  # glove-target distance at the peak (99 = no check)
    event_max_tilt_deg: float = 50.0  # torso further than this from vertical (e.g. on the floor): no Punch, no Guard down

    # Habits (src/features.py).
    guard_below_nose: float = 0.7  # Guard down: wrist more than this many Body scales below the nose.
    # Fitted on hand-judged glove up/down crops (green, boxing_clip1), held-out balanced accuracy 0.80 on red;
    # the old rule (wrist below the shoulder line) scored 0.55: the wrist sits at the base of a raised glove
    habit_min_down_s: float = 0.1  # Guard down must last this long to count
    return_window_s: float = 0.5  # Return drop: look this long after the Punch comes back
    habit_min_observed: float = 0.5  # a habit window needs this share of frames with the wrist visible

    # Report (src/stats.py, src/report.py). Flags need all of these on the pooled rounds (ADR 0001).
    flag_min_n: int = 30  # Punches with a known yes/no, per hand per Habit
    flag_min_lower: float = 0.5  # Wilson 95% lower bound of the yes rate
    flag_min_coverage: float = 0.6  # pooled Visibility coverage (over all frames) of each hand the Habit uses
    # ... and a rate clearly above the boxer's Usual rate: the same check while not punching (src/usual.py)
    usual_within_s: float = 20.0  # compare a Punch with quiet moments at most this far away, in the same round
    usual_gap_s: float = 1.0  # quiet = at least this far from every detected Punch of that boxer
    usual_min_turn: float = 0.5  # a shoulder turn this big may be a missed Punch, so it isn't quiet either (0 = off)
    usual_step_s: float = 0.25  # try a moment this often
    usual_min_windows: int = 10  # fewer known answers than this -> Usual rate unknown for that Punch
    usual_block_s: float = 10.0  # Punches in the same block are resampled together for the rise's CI
    style_hint_share: float = 0.6  # no Guard style given and a hand Guard down this much: ask whether it is their style
    stats_block_s: float = 1.0  # block length of the bootstrap for means (frames are correlated)
    stats_n_boot: int = 1000
    evidence_pad_s: float = 1.5  # Evidence clip: this long before the Punch starts and after it ends
    evidence_max: int = 10  # Evidence clips per Flag, spread across the clip

    def to_dict(self) -> dict:
        return asdict(self)
