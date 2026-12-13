"""Application configuration, secure credential preservation, and cost guardrails."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Preserve existing OS environment variables (override=False) while loading optional .env
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


# Estimated USD costs per API call for transparent cost tracking & hard budget guards
IMAGE_COST_ESTIMATES_USD: dict[str, dict[str, float]] = {
    "gpt-image-2.6-sunburst": {"low": 0.015, "medium": 0.045, "high": 0.160, "auto": 0.045},
    "gpt-image-2.6-flare": {"low": 0.008, "medium": 0.022, "high": 0.075, "auto": 0.022},
    "gpt-image-2.5-sunburst": {"low": 0.015, "medium": 0.045, "high": 0.160, "auto": 0.045},
    "gpt-image-2.5-flare": {"low": 0.008, "medium": 0.022, "high": 0.075, "auto": 0.022},
    "gpt-image-2": {"low": 0.012, "medium": 0.040, "high": 0.150, "auto": 0.040},
}
DEFAULT_NEMOTRON_CALL_ESTIMATE_USD = 0.004


@dataclass(frozen=True)
class Settings:
    root_dir: Path
    data_dir: Path
    projects_dir: Path
    exports_dir: Path
    samples_dir: Path
    static_dir: Path

    mode: str  # "offline_demo" | "live"
    allow_paid_api_calls: bool
    max_book_cost_usd: float

    nvidia_api_key: str
    nvidia_base_url: str
    nemotron_model: str
    nemotron_vl_model: str

    openai_api_key: str
    openai_image_model: str
    openai_image_quality: str
    openai_portrait_size: str
    openai_scene_size: str

    max_characters_per_book: int
    max_scenes_per_chapter: int
    max_total_scenes_per_book: int
    max_verification_retries: int
    enable_nemotron_vl_verification: bool

    host: str
    port: int

    @property
    def can_use_live_nemotron(self) -> bool:
        return (
            self.mode == "live"
            and self.allow_paid_api_calls
            and bool(self.nvidia_api_key.strip())
        )

    @property
    def can_use_live_gpt_image(self) -> bool:
        return (
            self.mode == "live"
            and self.allow_paid_api_calls
            and bool(self.openai_api_key.strip())
        )

    @property
    def effective_mode(self) -> str:
        if self.can_use_live_nemotron and self.can_use_live_gpt_image:
            return "live"
        if self.can_use_live_nemotron or self.can_use_live_gpt_image:
            return "hybrid"
        return "offline_demo"

    def estimate_image_cost(self, quality: str | None = None) -> float:
        q = (quality or self.openai_image_quality or "medium").lower()
        model_costs = IMAGE_COST_ESTIMATES_USD.get(
            self.openai_image_model, IMAGE_COST_ESTIMATES_USD["gpt-image-2.6-sunburst"]
        )
        return model_costs.get(q, 0.045)


def load_settings() -> Settings:
    data_dir = ROOT_DIR / "data"
    projects_dir = data_dir / "projects"
    exports_dir = data_dir / "exports"
    samples_dir = ROOT_DIR / "samples"
    static_dir = ROOT_DIR / "static"

    for directory in (data_dir, projects_dir, exports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    raw_mode = os.getenv("BOOK_ME_UP_MODE", "offline_demo").strip().lower()
    mode = "live" if raw_mode == "live" else "offline_demo"

    return Settings(
        root_dir=ROOT_DIR,
        data_dir=data_dir,
        projects_dir=projects_dir,
        exports_dir=exports_dir,
        samples_dir=samples_dir,
        static_dir=static_dir,
        mode=mode,
        allow_paid_api_calls=_env_bool("ALLOW_PAID_API_CALLS", False),
        max_book_cost_usd=_env_float("MAX_BOOK_COST_USD", 2.50),
        nvidia_api_key=os.getenv("NVIDIA_API_KEY", ""),
        nvidia_base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        nemotron_model=os.getenv("NEMOTRON_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        nemotron_vl_model=os.getenv("NEMOTRON_VL_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_image_model=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2.6-sunburst"),
        openai_image_quality=os.getenv("OPENAI_IMAGE_QUALITY", "medium"),
        openai_portrait_size=os.getenv("OPENAI_PORTRAIT_SIZE", "1024x1024"),
        openai_scene_size=os.getenv("OPENAI_SCENE_SIZE", "1536x1024"),
        max_characters_per_book=max(1, _env_int("MAX_CHARACTERS_PER_BOOK", 6)),
        max_scenes_per_chapter=max(1, _env_int("MAX_SCENES_PER_CHAPTER", 2)),
        max_total_scenes_per_book=max(1, _env_int("MAX_TOTAL_SCENES_PER_BOOK", 16)),
        max_verification_retries=max(0, _env_int("MAX_VERIFICATION_RETRIES", 1)),
        enable_nemotron_vl_verification=_env_bool("ENABLE_NEMOTRON_VL_VERIFICATION", True),
        host=os.getenv("HOST", "127.0.0.1"),
        port=_env_int("PORT", 8000),
    )
