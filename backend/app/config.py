import os
from dataclasses import dataclass
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    model_dir: Path
    origins: list[str]

    @classmethod
    def from_environment(cls):
        return cls(
            Path(os.environ.get("AQUASENSE_DATA_DIR", BACKEND / "data")).resolve(),
            Path(
                os.environ.get("AQUASENSE_MODEL_DIR", BACKEND / "trained_models")
            ).resolve(),
            os.environ.get(
                "AQUASENSE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(","),
        )
