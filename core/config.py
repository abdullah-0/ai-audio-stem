from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """One source of env truth. Feature code reads settings, never os.environ."""

    app_env: str = "local"

    # Upload + storage
    max_upload_mb: int = 30
    data_dir: Path = REPO_ROOT / "data" / "jobs"

    # Job retention: finished job dirs (and their in-memory records) are pruned once
    # they are older than this. Bounds disk growth and clears orphans left by a restart.
    job_retention_hours: float = 6.0
    cleanup_interval_minutes: float = 30.0

    # Separation model (HT-Demucs fine-tuned bag): vocals / drums / bass / other.
    demucs_model: str = "htdemucs_ft"
    # Instrument model (HT-Demucs 6-source): adds guitar + piano (the POC's 2+ instruments).
    instruments_model: str = "htdemucs_6s"

    # CORS (comma-separated origins; "*" for local dev)
    cors_origins: str = "*"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def is_local(self) -> bool:
        return self.app_env.lower() == "local"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def job_retention_seconds(self) -> float:
        return self.job_retention_hours * 3600.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
