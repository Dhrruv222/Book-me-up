"""Pydantic data models for Book Me Up."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PipelineStage(str, Enum):
    QUEUED = "queued"
    PARSING = "parsing"
    ANALYZING_BOOK = "analyzing_book"
    GENERATING_CHARACTERS = "generating_characters"
    SELECTING_SCENES = "selecting_scenes"
    ILLUSTRATING_SCENES = "illustrating_scenes"
    COMPLETED = "completed"
    FAILED = "failed"


class PoseBucket(str, Enum):
    FRONTAL = "frontal"
    THREE_QUARTER_LEFT = "three_quarter_left"
    THREE_QUARTER_RIGHT = "three_quarter_right"
    PROFILE_LEFT = "profile_left"
    PROFILE_RIGHT = "profile_right"
    HIGH_ANGLE = "high_angle"
    LOW_ANGLE = "low_angle"


class BookParagraph(BaseModel):
    index: int
    text: str  # Exact, unmodified verbatim paragraph from source book


class BookChapter(BaseModel):
    index: int
    title: str
    paragraphs: list[BookParagraph]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.paragraphs)


class HeadPose(BaseModel):
    yaw: float = 0.0   # degrees (-90 left profile to +90 right profile)
    pitch: float = 0.0  # degrees (-45 down to +45 up)
    roll: float = 0.0   # degrees (-45 tilt left to +45 tilt right)
    bucket: PoseBucket = PoseBucket.FRONTAL


class FacialGeometrySignature(BaseModel):
    """Permanent mathematical facial & structural invariants (separated from temporary state)."""

    backend: str = "scientific_cv"
    face_detected: bool = False
    face_bbox: list[float] = Field(default_factory=list)  # normalized [x, y, w, h]
    facial_width_height_ratio: float = 0.0
    jaw_to_cheek_ratio: float = 0.0
    eye_spacing_ratio: float = 0.0
    eye_aspect_ratio: float = 0.0
    nose_length_ratio: float = 0.0
    mouth_width_ratio: float = 0.0
    chin_proportion: float = 0.0
    cheekbone_prominence: float = 0.0
    body_head_to_shoulder_ratio: float = 0.0
    normalized_landmarks: list[list[float]] = Field(default_factory=list)
    structural_embedding: list[float] = Field(default_factory=list)
    color_palette_lab: list[list[float]] = Field(default_factory=list)
    anatomical_descriptors: list[str] = Field(default_factory=list)


class TemporaryVisualState(BaseModel):
    """Scene-specific temporary visual attributes (excluded from permanent identity distance)."""

    head_pose: HeadPose = Field(default_factory=HeadPose)
    expression_coefficients: dict[str, float] = Field(default_factory=dict)
    lighting_mean_luma: float = 0.5
    lighting_contrast: float = 0.2


class CachedReferenceView(BaseModel):
    """A single visual reference entry inside a character's identity cache."""

    ref_id: str
    image_path: str  # relative path inside project directory
    is_canonical: bool = False
    pose_bucket: PoseBucket = PoseBucket.FRONTAL
    head_pose: HeadPose = Field(default_factory=HeadPose)
    quality_score: float = 1.0
    identity_similarity_to_canonical: float = 1.0
    source_scene_id: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class CharacterIdentity(BaseModel):
    """Persistent character identity combining narrative spec, visual anchor, and geometry cache."""

    character_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    role: str = ""
    is_human: bool = True
    species_or_type: str = "human"
    spoiler_safe_description: str = ""

    # Strictly separated permanent identity vs. temporary mutable attire/state
    permanent_physical_traits: str = ""
    distinguishing_features: list[str] = Field(default_factory=list)
    typical_attire: str = ""
    age_appearance: str = ""
    build_and_proportions: str = ""
    palette_hint: list[str] = Field(default_factory=list)
    first_appearance_chapter: int = 0

    # Generated canonical portrait & geometry-aware cache
    canonical_portrait_path: str | None = None
    geometry_signature: FacialGeometrySignature | None = None
    canonical_state: TemporaryVisualState | None = None
    cached_references: list[CachedReferenceView] = Field(default_factory=list)


class WorldLocation(BaseModel):
    name: str
    description: str
    atmosphere: str = ""
    lighting_motif: str = ""


class VisualStyleBible(BaseModel):
    art_direction: str = "Cinematic literary painterly realism, 35mm anamorphic film lighting, rich atmospheric depth"
    color_palette: str = "Warm candlelight amber, twilight slate blue, muted antique parchment tones"
    lighting_style: str = "Volumetric chiaroscuro with motivated practical light sources"
    texture_and_medium: str = "Fine oil-and-gouache cinematic concept art with crisp facial fidelity"
    era_and_world_tone: str = ""


class VerificationReport(BaseModel):
    passed: bool = True
    overall_score: float = 1.0
    geometry_score: float = 1.0
    appearance_score: float = 1.0
    proportion_score: float = 1.0
    vl_narrative_score: float | None = None
    pose_adjusted: bool = True
    issues: list[str] = Field(default_factory=list)
    repair_guidance: str = ""
    per_character_scores: dict[str, float] = Field(default_factory=dict)
    verifier_backend: str = "scientific_cv"


class SceneIllustration(BaseModel):
    scene_id: str
    chapter_index: int
    after_paragraph_index: int
    title: str
    caption: str
    narrative_beat: str
    character_ids: list[str] = Field(default_factory=list)
    location_name: str = ""
    target_pose: PoseBucket = PoseBucket.THREE_QUARTER_RIGHT
    camera_angle: str = "medium cinematic shot"
    lighting: str = ""
    mood: str = ""
    temporary_character_states: dict[str, str] = Field(default_factory=dict)
    cinematic_prompt: str = ""
    image_path: str | None = None
    references_used: list[str] = Field(default_factory=list)
    retries_used: int = 0
    verification: VerificationReport | None = None
    status: str = "pending"  # pending | generating | verified | accepted_with_warning | failed


class CostLedger(BaseModel):
    estimated_usd: float = 0.0
    budget_cap_usd: float = 2.50
    nemotron_calls: int = 0
    nemotron_vl_calls: int = 0
    image_generations: int = 0
    image_edits: int = 0
    retries: int = 0
    cache_hits: int = 0
    mode: str = "offline_demo"


class PipelineProgress(BaseModel):
    stage: PipelineStage = PipelineStage.QUEUED
    percent: int = 0
    message: str = "Queued for automatic processing..."
    characters_completed: int = 0
    characters_total: int = 0
    scenes_completed: int = 0
    scenes_total: int = 0
    updated_at: str = Field(default_factory=utc_now_iso)
    error: str | None = None


class BookProject(BaseModel):
    project_id: str
    source_filename: str
    created_at: str = Field(default_factory=utc_now_iso)
    title: str = "Untitled Book"
    author: str = "Unknown Author"
    spoiler_safe_overview: str = ""
    world_overview: str = ""
    timeline_summary: str = ""
    relationships_summary: list[str] = Field(default_factory=list)
    style_bible: VisualStyleBible = Field(default_factory=VisualStyleBible)
    locations: list[WorldLocation] = Field(default_factory=list)
    chapters: list[BookChapter] = Field(default_factory=list)
    characters: list[CharacterIdentity] = Field(default_factory=list)
    scenes: list[SceneIllustration] = Field(default_factory=list)
    progress: PipelineProgress = Field(default_factory=PipelineProgress)
    cost: CostLedger = Field(default_factory=CostLedger)
    cv_backend_active: str = "scientific_cv"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_word_count(self) -> int:
        return sum(len(p.text.split()) for ch in self.chapters for p in ch.paragraphs)
