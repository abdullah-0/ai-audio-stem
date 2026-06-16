import time
from enum import Enum

from pydantic import BaseModel, Field


class JobStatusEnum(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStatus(BaseModel):
    """In-memory DTO describing one separation job (no DB in this POC)."""

    id: str
    status: JobStatusEnum
    progress: float = 0.0  # 0-100
    current_step: str = ""
    original_filename: str
    created_at: float = Field(default_factory=time.time)  # epoch seconds, for retention sweeps
    error: str | None = None
    stems: dict[str, str] = {}  # stem name (or "original") -> download URL path
    reference_used: bool = False  # True if reference-guided matching was applied
    reference_window: str | None = None  # e.g. "12.0s-18.0s" (for display)
