"""Every tunable threshold lives here, so tuning against the Evaluation set touches one file."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    # Capture protocol (see docs/adr/0001). Breaking it adds a protocol warning but doesn't stop the run.
    min_fps: float = 50.0

    def to_dict(self) -> dict:
        return asdict(self)
