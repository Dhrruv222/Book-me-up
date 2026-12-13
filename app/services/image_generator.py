"""OpenAI GPT Image Reference-Conditioned Generator + Zero-Cost Offline Demo Synthesizer.

Live Mode (`BOOK_ME_UP_MODE=live` & `ALLOW_PAID_API_CALLS=true` & `OPENAI_API_KEY` set):
  - Canonical Portraits: `client.images.generate` with clean neutral framing & permanent identity specs.
  - Scene Illustrations: `client.images.edit` passing immutable canonical reference(s) + pose-matched
    cached reference(s) with `input_fidelity="high"` (for supported GPT Image models) and explicit
    `Image N` semantic role-binding instructions.

Offline Demo Mode (default — $0.00 API cost):
  - Deterministic, visually expressive Pillow/NumPy studio portrait & widescreen cinematic scene
    renderer that preserves each character's unique mathematical facial geometry (jaw taper,
    eye spacing, eye color, scars, hair silhouette, or non-human anatomy) across pose yaw shifts,
    lighting shifts, and environments — enabling full end-to-end testing & quantitative CV evaluation
    with zero paid API charges.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from openai import BadRequestError, NotFoundError, OpenAI
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from app.config import Settings
from app.models import (
    CachedReferenceView,
    CharacterIdentity,
    CostLedger,
    PoseBucket,
    SceneIllustration,
    VisualStyleBible,
)
from app.services.geometry_engine import pose_bucket_canonical_angles


class BudgetExceededError(RuntimeError):
    """Raised when an API call would exceed the configured per-book USD cost ceiling."""


def _hex_to_rgb(hex_str: str, fallback: tuple[int, int, int] = (72, 92, 114)) -> tuple[int, int, int]:
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
        except ValueError:
            pass
    return fallback


def _blend(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] * (1 - t) + c2[0] * t),
        int(c1[1] * (1 - t) + c2[1] * t),
        int(c1[2] * (1 - t) + c2[2] * t),
    )


def _char_seed_params(character: CharacterIdentity) -> dict[str, Any]:
    """Deterministic permanent anatomical & chromatic traits for offline demo rendering."""
    digest = hashlib.sha256(character.character_id.encode("utf-8")).digest()
    u = [b / 255.0 for b in digest]
    traits_low = (character.permanent_physical_traits + " " + " ".join(character.distinguishing_features)).lower()

    # Permanent facial geometry parameters (preserved across all chapters!)
    jaw_taper = 0.68 if ("angular" in traits_low or "tapered" in traits_low or "slender" in traits_low) else (
        0.92 if "square" in traits_low else 0.72 + u[0] * 0.20
    )
    face_w_ratio = 0.72 if "elongated" in traits_low else (0.86 if "square" in traits_low else 0.74 + u[1] * 0.14)
    eye_spacing = 0.48 if "wide-set" in traits_low else 0.38 + u[2] * 0.10
    nose_len = 0.28 + u[3] * 0.08
    shoulder_scale = 1.45 if ("broad-shouldered" in traits_low or "tall" in traits_low) else (
        1.12 if "slender" in traits_low else 1.18 + u[4] * 0.25
    )

    # Skin & hair & eyes from textual cues or deterministic seed
    if "porcelain" in traits_low or "pale" in traits_low:
        skin = (232, 214, 202)
    elif "weathered" in traits_low:
        skin = (206, 172, 148)
    else:
        skin = _blend((226, 196, 172), (168, 126, 98), u[5] * 0.75)

    if "auburn" in traits_low:
        hair = (108, 42, 28)
    elif "platinum" in traits_low:
        hair = (224, 226, 232)
    elif "silver-streaked" in traits_low or "black hair" in traits_low:
        hair = (40, 44, 54)
    else:
        hair = _blend((42, 34, 30), (145, 96, 52), u[6])

    if "grey-green" in traits_low:
        eye_color = (96, 134, 124)
    elif "ice-blue" in traits_low or "blue" in traits_low:
        eye_color = (92, 162, 204)
    elif "amber" in traits_low:
        eye_color = (236, 168, 44)
    elif "dark brown" in traits_low:
        eye_color = (64, 42, 30)
    else:
        eye_color = (76, 108, 126)

    primary_col = _hex_to_rgb(character.palette_hint[0], (56, 70, 88)) if character.palette_hint else (56, 70, 88)
    accent_col = _hex_to_rgb(character.palette_hint[1], (182, 126, 66)) if len(character.palette_hint) > 1 else (182, 126, 66)

    return {
        "jaw_taper": jaw_taper,
        "face_w_ratio": face_w_ratio,
        "eye_spacing": eye_spacing,
        "nose_len": nose_len,
        "shoulder_scale": shoulder_scale,
        "skin": skin,
        "hair": hair,
        "eye_color": eye_color,
        "has_scar": "scar" in traits_low,
        "long_hair": ("braid" in traits_low or "tied back" in traits_low or "auburn" in traits_low or "platinum" in traits_low),
        "primary_col": primary_col,
        "accent_col": accent_col,
        "is_avian_clockwork": ("raven" in traits_low or "clockwork" in traits_low or "wings" in traits_low or "beak" in traits_low),
    }


class GPTImageGenerator:
    """Reference-conditioned GPT Image generator with strict cost guard and offline demo renderer."""

    HIGH_FIDELITY_SUPPORTED_MODELS = {"gpt-image-1", "gpt-image-1.5"}
    FALLBACK_MODEL_CHAIN = [
        "gpt-image-2.6-sunburst",
        "gpt-image-2.6-flare",
        "gpt-image-2.5-sunburst",
        "gpt-image-2.5-flare",
        "gpt-image-2",
    ]

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: OpenAI | None = None
        self._resolved_model: str | None = None
        if settings.can_use_live_gpt_image:
            self._client = OpenAI(api_key=settings.openai_api_key)

    def _candidate_models(self) -> list[str]:
        if self._resolved_model:
            return [self._resolved_model] + [m for m in self.FALLBACK_MODEL_CHAIN if m != self._resolved_model]
        ordered = [self.settings.openai_image_model] + self.FALLBACK_MODEL_CHAIN
        seen: list[str] = []
        for m in ordered:
            if m and m not in seen:
                seen.append(m)
        return seen

    def _save_api_response_image(self, resp: Any, output_path: Path) -> Path:
        if not getattr(resp, "data", None):
            raise RuntimeError("GPT Image returned empty data list.")
        item = resp.data[0]
        b64 = getattr(item, "b64_json", None)
        if b64:
            raw_bytes = base64.b64decode(b64)
        elif getattr(item, "url", None):
            dl = httpx.get(item.url, timeout=90.0, follow_redirects=True)
            dl.raise_for_status()
            raw_bytes = dl.content
        else:
            raise RuntimeError("GPT Image response contained neither b64_json nor url.")

        # Normalize to PNG cleanly via Pillow regardless of wire format (jpeg/webp/png)
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.convert("RGB").save(output_path, format="PNG")
        return output_path

    def _live_generate_with_fallback(self, prompt: str, preferred_size: str) -> Any:
        assert self._client is not None
        last_err: Exception | None = None

        for model_id in self._candidate_models():
            # Attempt 1: Full requested parameters
            param_variants = [
                {
                    "model": model_id,
                    "prompt": prompt,
                    "size": preferred_size,
                    "quality": self.settings.openai_image_quality,
                    "output_format": "png",
                },
                # Attempt 2: Omit legacy output_format / quality if newer 2.6 schema rejects them
                {
                    "model": model_id,
                    "prompt": prompt,
                    "size": preferred_size,
                },
                # Attempt 3: Standard universal 1024x1024 square fallback
                {
                    "model": model_id,
                    "prompt": prompt,
                    "size": "1024x1024",
                },
                # Attempt 4: Bare model + prompt
                {
                    "model": model_id,
                    "prompt": prompt,
                },
            ]
            for kwargs in param_variants:
                try:
                    resp = self._client.images.generate(**kwargs)
                    self._resolved_model = model_id
                    return resp
                except (BadRequestError, NotFoundError) as exc:
                    last_err = exc
                    msg = str(exc).lower()
                    # If the model itself does not exist, jump straight to next candidate model
                    if "does not exist" in msg or ("param" in msg and "'model'" in msg):
                        break
                    continue

        if last_err is not None:
            raise last_err
        raise RuntimeError("No valid OpenAI GPT Image model succeeded.")

    def _compose_inline_board(self, ref_files: list[Path], temp_board_path: Path) -> Path:
        tile = 480
        pad = 12
        n = len(ref_files)
        board = Image.new("RGB", (n * tile + (n + 1) * pad, tile + 2 * pad + 32), (22, 24, 30))
        draw = ImageDraw.Draw(board)
        font = ImageFont.load_default()
        for idx, p in enumerate(ref_files):
            x = pad + idx * (tile + pad)
            with Image.open(p) as im:
                fitted = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (tile, tile))
            board.paste(fitted, (x, pad))
            draw.text((x + 8, pad + tile + 8), f"Ref {idx + 1}", fill=(235, 230, 220), font=font)
        temp_board_path.parent.mkdir(parents=True, exist_ok=True)
        board.save(temp_board_path, format="PNG")
        return temp_board_path

    def _live_edit_with_fallback(
        self, ref_files: list[Path], prompt: str, preferred_size: str, fallback_board_path: Path
    ) -> Any:
        assert self._client is not None
        last_err: Exception | None = None
        capped_refs = ref_files[:4]

        for model_id in self._candidate_models():
            # Variant 1: Multi-file (or single-file) edit with configured size/quality
            # Variant 2: Multi-file edit with minimal kwargs (GPT Image 2.5/2.6 deprecates input_fidelity)
            # Variant 3: Single composited reference board (if endpoint expects a single image stream)
            single_board: Path | None = None
            for variant_idx in (1, 2, 3, 4):
                files_to_send = capped_refs
                if variant_idx >= 3 and len(capped_refs) > 1:
                    if single_board is None:
                        single_board = self._compose_inline_board(capped_refs, fallback_board_path)
                    files_to_send = [single_board]

                opened = [open(p, "rb") for p in files_to_send]
                try:
                    img_arg: Any = opened if len(opened) > 1 else opened[0]
                    if variant_idx == 1:
                        kwargs: dict[str, Any] = {
                            "model": model_id,
                            "image": img_arg,
                            "prompt": prompt,
                            "size": preferred_size,
                            "quality": self.settings.openai_image_quality,
                        }
                        if model_id in self.HIGH_FIDELITY_SUPPORTED_MODELS:
                            kwargs["input_fidelity"] = "high"
                    elif variant_idx == 2:
                        kwargs = {
                            "model": model_id,
                            "image": img_arg,
                            "prompt": prompt,
                            "size": preferred_size,
                        }
                    elif variant_idx == 3:
                        kwargs = {
                            "model": model_id,
                            "image": img_arg,
                            "prompt": prompt,
                            "size": "1024x1024",
                        }
                    else:
                        kwargs = {
                            "model": model_id,
                            "image": img_arg,
                            "prompt": prompt,
                        }

                    resp = self._client.images.edit(**kwargs)
                    self._resolved_model = model_id
                    return resp
                except (BadRequestError, NotFoundError) as exc:
                    last_err = exc
                    msg = str(exc).lower()
                    if "does not exist" in msg or ("param" in msg and "'model'" in msg):
                        break
                    continue
                finally:
                    for fh in opened:
                        fh.close()

        if last_err is not None:
            raise last_err
        raise RuntimeError("No valid OpenAI GPT Image edit call succeeded.")

    def _check_and_charge(self, cost: CostLedger, is_edit: bool, is_retry: bool = False) -> None:
        if is_edit:
            cost.image_edits += 1
        else:
            cost.image_generations += 1
        if is_retry:
            cost.retries += 1

        if self.settings.can_use_live_gpt_image:
            est = self.settings.estimate_image_cost()
            if cost.estimated_usd + est > cost.budget_cap_usd:
                raise BudgetExceededError(
                    f"Estimated cost (${cost.estimated_usd + est:.2f}) exceeds budget cap (${cost.budget_cap_usd:.2f})."
                )
            cost.estimated_usd = round(cost.estimated_usd + est, 4)

    # ------------------------------------------------------------------
    # Canonical Character Portrait Generation
    # ------------------------------------------------------------------
    def generate_canonical_portrait(
        self,
        character: CharacterIdentity,
        style_bible: VisualStyleBible,
        output_path: Path,
        cost: CostLedger,
    ) -> Path:
        """Create the permanent canonical character identity portrait before any scene generation."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if self._client is not None:
            self._check_and_charge(cost, is_edit=False)
            prompt = self._build_canonical_portrait_prompt(character, style_bible)
            resp = self._live_generate_with_fallback(prompt, self.settings.openai_portrait_size)
            return self._save_api_response_image(resp, output_path)

        # Offline zero-cost studio portrait renderer
        self._check_and_charge(cost, is_edit=False)
        self._render_offline_canonical_portrait(character, output_path)
        return output_path

    def _build_canonical_portrait_prompt(
        self, character: CharacterIdentity, style_bible: VisualStyleBible
    ) -> str:
        distinguishing = ", ".join(character.distinguishing_features) or "distinctive memorable features"
        if character.is_human:
            return (
                f"Canonical character identity studio portrait of {character.name} ({character.role}). "
                f"Framing: centered head-and-shoulders frontal portrait looking straight toward camera, "
                f"neutral composed expression, even soft studio key lighting on a clean matte dark-slate backdrop "
                f"so facial geometry is completely unobstructed and crystal clear. "
                f"Permanent identity: {character.permanent_physical_traits}. "
                f"Distinguishing features: {distinguishing}. "
                f"Age & build: {character.age_appearance}, {character.build_and_proportions}. "
                f"Default attire: {character.typical_attire}. "
                f"Art direction: {style_bible.art_direction}. Medium: {style_bible.texture_and_medium}. "
                f"No text, no frame borders, no watermarks."
            )
        return (
            f"Canonical character design study of {character.name} ({character.species_or_type}, {character.role}). "
            f"Framing: clean centered full-form studio view on an uncluttered neutral matte dark-slate backdrop "
            f"with crisp even lighting revealing exact silhouette, surface materials, markings, and proportions. "
            f"Permanent anatomy & features: {character.permanent_physical_traits}. "
            f"Distinguishing markings: {distinguishing}. "
            f"Art direction: {style_bible.art_direction}. Medium: {style_bible.texture_and_medium}. "
            f"No text, no watermarks."
        )

    # ------------------------------------------------------------------
    # Reference-Conditioned Scene Generation
    # ------------------------------------------------------------------
    def generate_scene_illustration(
        self,
        scene: SceneIllustration,
        characters_with_refs: list[tuple[CharacterIdentity, list[tuple[CachedReferenceView, Path]]]],
        style_bible: VisualStyleBible,
        output_path: Path,
        cost: CostLedger,
        board_path: Path | None = None,
        repair_guidance: str = "",
        is_retry: bool = False,
        synthetic_drift: float = 0.0,
    ) -> tuple[Path, list[str]]:
        """Generate a cinematic scene conditioned on canonical + pose-matched character references."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        used_ref_ids: list[str] = []

        if self._client is not None:
            ref_files: list[Path] = []
            binding_lines: list[str] = []

            if board_path is not None and board_path.exists():
                ref_files.append(board_path)
                binding_lines.append(
                    "Image 1 is a labeled multi-character canonical reference sheet. "
                    "Strictly preserve each named character's exact facial geometry, eye shape, jawline, "
                    "build, and distinguishing marks from their labeled panel."
                )
                for _, refs in characters_with_refs:
                    used_ref_ids.extend(r.ref_id for r, _ in refs)
            else:
                img_idx = 1
                for char, refs in characters_with_refs:
                    for ref, abs_path in refs:
                        if not abs_path.exists():
                            continue
                        ref_files.append(abs_path)
                        used_ref_ids.append(ref.ref_id)
                        anat = (
                            f" ({', '.join(char.geometry_signature.anatomical_descriptors)})"
                            if char.geometry_signature and char.geometry_signature.anatomical_descriptors
                            else ""
                        )
                        role_desc = (
                            f"Image {img_idx} is the IMMUTABLE CANONICAL IDENTITY of {char.name}{anat}. "
                            f"Preserve exact permanent facial structure, distinguishing features, and proportions."
                            if ref.is_canonical
                            else f"Image {img_idx} is a verified {ref.pose_bucket.value.replace('_', ' ')} angle reference of {char.name}. "
                            f"Use it for perspective continuity while keeping Image {img_idx - 1}'s exact identity."
                        )
                        binding_lines.append(role_desc)
                        img_idx += 1

            full_prompt = self._build_bound_scene_prompt(
                scene, characters_with_refs, style_bible, binding_lines, repair_guidance
            )

            self._check_and_charge(cost, is_edit=bool(ref_files), is_retry=is_retry)
            if ref_files:
                fallback_board = output_path.parent.parent / "cache" / f"{scene.scene_id}_inline_board.png"
                resp = self._live_edit_with_fallback(
                    ref_files=ref_files,
                    prompt=full_prompt,
                    preferred_size=self.settings.openai_scene_size,
                    fallback_board_path=fallback_board,
                )
            else:
                resp = self._live_generate_with_fallback(full_prompt, self.settings.openai_scene_size)

            self._save_api_response_image(resp, output_path)
            return output_path, used_ref_ids

        # Offline zero-cost demo scene renderer (honors character geometry + pose + lighting!)
        for _, refs in characters_with_refs:
            used_ref_ids.extend(r.ref_id for r, _ in refs)
        self._check_and_charge(cost, is_edit=bool(used_ref_ids), is_retry=is_retry)
        self._render_offline_scene(
            scene=scene,
            characters=[c for c, _ in characters_with_refs],
            output_path=output_path,
            synthetic_drift=synthetic_drift,
        )
        return output_path, used_ref_ids

    def _build_bound_scene_prompt(
        self,
        scene: SceneIllustration,
        characters_with_refs: list[tuple[CharacterIdentity, list[tuple[CachedReferenceView, Path]]]],
        style_bible: VisualStyleBible,
        binding_lines: list[str],
        repair_guidance: str,
    ) -> str:
        temp_states = []
        for c, _ in characters_with_refs:
            st = scene.temporary_character_states.get(c.character_id)
            if st:
                temp_states.append(f"{c.name} temporary scene state: {st}.")
        parts = [
            "REFERENCE IDENTITY BINDINGS:",
            *binding_lines,
            "",
            "CINEMATIC SCENE SPECIFICATION:",
            scene.cinematic_prompt,
            *temp_states,
            f"Camera angle: {scene.camera_angle}. Target orientation: {scene.target_pose.value.replace('_', ' ')}.",
            f"Lighting: {scene.lighting}. Global visual cohesion: {style_bible.art_direction}; {style_bible.color_palette}.",
            "Maintain recognizable permanent character identities from the reference images regardless of changes in angle, lighting, emotion, or clothing. No text, labels, borders, or watermarks.",
        ]
        if repair_guidance:
            parts.append(f"CRITICAL CONTINUITY CORRECTION FROM PREVIOUS DRAFT: {repair_guidance}")
        return "\n".join(p for p in parts if p is not None)

    # ------------------------------------------------------------------
    # High-Craft Procedural Offline Renderer (Zero API Cost Demo & Benchmark)
    # ------------------------------------------------------------------
    def _render_offline_canonical_portrait(self, character: CharacterIdentity, output_path: Path) -> None:
        size = 640
        img = self._make_radial_backdrop(size, size, (22, 26, 34), (48, 56, 70))
        params = _char_seed_params(character)

        if character.is_human:
            self._draw_human_character(
                img=img,
                cx=size // 2,
                cy=int(size * 0.43),
                scale=1.0,
                params=params,
                yaw_deg=0.0,
                pitch_deg=0.0,
                lighting_tint=(255, 246, 232),
                mood="composed",
                drift=0.0,
            )
        else:
            self._draw_non_human_character(
                img=img,
                cx=size // 2,
                cy=int(size * 0.50),
                scale=1.05,
                params=params,
                yaw_deg=0.0,
                lighting_tint=(255, 240, 210),
                drift=0.0,
            )

        img = self._apply_cinematic_finish(img, vignette_strength=0.28)
        img.save(output_path, format="PNG")

    def _render_offline_scene(
        self,
        scene: SceneIllustration,
        characters: list[CharacterIdentity],
        output_path: Path,
        synthetic_drift: float = 0.0,
    ) -> None:
        w, h = 960, 620
        low_text = (scene.lighting + " " + scene.mood + " " + scene.narrative_beat + " " + scene.location_name).lower()

        # Scene atmospheric color grading driven by narrative context
        if "sapphire" in low_text or "observatory" in low_text or "dome" in low_text or "starlight" in low_text:
            top_col, bot_col, glow_col = (12, 24, 52), (26, 56, 98), (110, 192, 255)
        elif "archway" in low_text or "fog" in low_text or "mist" in low_text or "tide" in low_text:
            top_col, bot_col, glow_col = (20, 32, 44), (48, 66, 78), (225, 184, 110)
        elif "lantern" in low_text or "workshop" in low_text or "lamp" in low_text or "fire" in low_text:
            top_col, bot_col, glow_col = (24, 22, 30), (62, 42, 32), (248, 178, 86)
        else:
            top_col, bot_col, glow_col = (22, 28, 42), (52, 58, 72), (230, 190, 130)

        img = self._make_vertical_gradient(w, h, top_col, bot_col)
        self._draw_scene_environment(img, low_text, glow_col)

        # Position featured characters with natural cinematic staging & target head pose
        yaw, pitch = pose_bucket_canonical_angles(scene.target_pose)
        num_c = max(1, len(characters))
        slot_xs = (
            [w // 2]
            if num_c == 1
            else ([int(w * 0.35), int(w * 0.67)] if num_c == 2 else [int(w * 0.25), int(w * 0.52), int(w * 0.78)])
        )

        for idx, char in enumerate(characters[:3]):
            params = _char_seed_params(char)
            cx = slot_xs[idx]
            cy = int(h * (0.48 if char.is_human else 0.44))
            scale = 0.72 if num_c == 1 else (0.62 if num_c == 2 else 0.52)
            # Subtle per-character yaw variation so characters face toward each other naturally
            char_yaw = yaw if idx == 0 else (-yaw * 0.7 if abs(yaw) > 10 else -22.0)

            if char.is_human:
                self._draw_human_character(
                    img=img,
                    cx=cx,
                    cy=cy,
                    scale=scale,
                    params=params,
                    yaw_deg=char_yaw,
                    pitch_deg=pitch,
                    lighting_tint=glow_col,
                    mood=scene.mood.lower(),
                    drift=synthetic_drift,
                )
            else:
                self._draw_non_human_character(
                    img=img,
                    cx=cx,
                    cy=cy,
                    scale=scale * 0.95,
                    params=params,
                    yaw_deg=char_yaw,
                    lighting_tint=glow_col,
                    drift=synthetic_drift,
                )

        img = self._apply_cinematic_finish(img, vignette_strength=0.38)
        img.save(output_path, format="PNG")

    def _make_radial_backdrop(
        self, w: int, h: int, outer: tuple[int, int, int], inner: tuple[int, int, int]
    ) -> Image.Image:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt(((xx - w * 0.5) / (w * 0.6)) ** 2 + ((yy - h * 0.42) / (h * 0.6)) ** 2)
        t = np.clip(1.0 - dist, 0.0, 1.0)[:, :, None]
        arr = (np.array(outer, dtype=np.float32) * (1.0 - t) + np.array(inner, dtype=np.float32) * t).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    def _make_vertical_gradient(
        self, w: int, h: int, top: tuple[int, int, int], bottom: tuple[int, int, int]
    ) -> Image.Image:
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        arr = (np.array(top, dtype=np.float32) * (1.0 - t) + np.array(bottom, dtype=np.float32) * t)
        arr = np.broadcast_to(arr, (h, w, 3)).astype(np.uint8).copy()
        return Image.fromarray(arr, mode="RGB")

    def _draw_scene_environment(self, img: Image.Image, cues: str, glow_col: tuple[int, int, int]) -> None:
        w, h = img.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)

        # Atmospheric light shafts / celestial orb
        gx, gy = int(w * 0.52), int(h * 0.24)
        for radius, alpha in [(240, 26), (160, 38), (90, 56), (36, 95)]:
            d.ellipse([gx - radius, gy - radius, gx + radius, gy + radius], fill=(*glow_col, alpha))

        # Architectural silhouettes matching story cues
        if "dome" in cues or "observatory" in cues or "astrolabe" in cues:
            for r in (210, 155, 105):
                d.ellipse([w // 2 - r, int(h * 0.08) - r // 3, w // 2 + r, int(h * 0.08) + r], outline=(218, 186, 122, 110), width=3)
            for i in range(6):
                ang = math.radians(15 + i * 30)
                x2 = int(w // 2 + math.cos(ang) * 420)
                y2 = int(h * 0.9 - math.sin(ang) * 380)
                d.line([(w // 2, 0), (x2, y2)], fill=(140, 180, 220, 45), width=2)
        elif "archway" in cues or "harbor" in cues or "stone" in cues or "mist" in cues:
            d.arc([int(w * 0.12), int(h * 0.06), int(w * 0.88), int(h * 1.15)], 180, 360, fill=(92, 112, 128, 130), width=22)
            # Mist layers
            for y_band, a in [(int(h * 0.68), 40), (int(h * 0.78), 55), (int(h * 0.86), 70)]:
                d.rectangle([0, y_band, w, h], fill=(175, 195, 210, a))
        else:
            # Interior architectural beams & warm window light
            for x_beam in (int(w * 0.10), int(w * 0.88)):
                d.rectangle([x_beam, 0, x_beam + 28, h], fill=(16, 14, 18, 140))
            d.polygon(
                [(int(w * 0.42), 0), (int(w * 0.62), 0), (int(w * 0.78), h), (int(w * 0.25), h)],
                fill=(*glow_col, 24),
            )

        # Ground/horizon depth plane
        d.rectangle([0, int(h * 0.78), w, h], fill=(12, 14, 20, 125))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=1.5))
        img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))

    def _draw_human_character(
        self,
        img: Image.Image,
        cx: int,
        cy: int,
        scale: float,
        params: dict[str, Any],
        yaw_deg: float,
        pitch_deg: float,
        lighting_tint: tuple[int, int, int],
        mood: str,
        drift: float = 0.0,
    ) -> None:
        """Render a character with faithful permanent facial geometry + pose/lighting variation.

        When `drift > 0` (used strictly for controlled ablation benchmarking), facial geometry
        ratios and palette are perturbed to simulate uncached text-only generation drift.
        """
        d = ImageDraw.Draw(img, "RGBA")
        # Apply optional controlled drift ONLY when benchmarking uncached baseline
        fwr = params["face_w_ratio"] * (1.0 + drift * 0.34)
        jaw_taper = max(0.55, min(1.05, params["jaw_taper"] * (1.0 - drift * 0.28)))
        eye_spacing = max(0.30, min(0.60, params["eye_spacing"] * (1.0 + drift * 0.25)))
        shoulder_scale = params["shoulder_scale"] * (1.0 - drift * 0.22)

        head_h = int(200 * scale)
        head_w = int(head_h * fwr)
        yaw_shift = int((yaw_deg / 70.0) * head_w * 0.26)
        pitch_shift = int((-pitch_deg / 45.0) * head_h * 0.14)

        skin = _blend(params["skin"], lighting_tint, 0.14)
        if drift > 0.1:
            skin = _blend(skin, (140, 118, 138), min(0.55, drift * 0.6))
        skin_shadow = _blend(skin, (38, 28, 32), 0.34)
        hair = params["hair"] if drift < 0.2 else _blend(params["hair"], (185, 142, 90), min(0.65, drift * 0.7))
        coat = _blend(params["primary_col"], lighting_tint, 0.12)
        accent = params["accent_col"]

        # Shoulders & torso (consistent build_and_proportions)
        sh_w = int(head_w * shoulder_scale)
        neck_w = int(head_w * 0.34)
        neck_top = cy + int(head_h * 0.40)
        sh_top = cy + int(head_h * 0.56)
        d.polygon(
            [
                (cx - sh_w, cy + int(head_h * 1.45)),
                (cx - int(sh_w * 0.88), sh_top + int(head_h * 0.08)),
                (cx - neck_w, sh_top),
                (cx + neck_w, sh_top),
                (cx + int(sh_w * 0.88), sh_top + int(head_h * 0.08)),
                (cx + sh_w, cy + int(head_h * 1.45)),
            ],
            fill=(*coat, 255),
        )
        # Collar / lapel detail
        d.polygon(
            [
                (cx - int(neck_w * 1.25), sh_top),
                (cx, sh_top + int(head_h * 0.34)),
                (cx + int(neck_w * 1.25), sh_top),
            ],
            fill=(*accent, 210),
        )
        # Neck
        d.rectangle([cx - neck_w // 2, neck_top, cx + neck_w // 2, sh_top + int(12 * scale)], fill=(*skin_shadow, 255))

        # Back hair silhouette
        if params["long_hair"]:
            d.ellipse(
                [
                    cx - int(head_w * 0.62) - yaw_shift // 3,
                    cy - int(head_h * 0.56),
                    cx + int(head_w * 0.62) - yaw_shift // 3,
                    cy + int(head_h * 0.68),
                ],
                fill=(*hair, 255),
            )

        # Sculpted face polygon preserving permanent cheekbone + jaw_taper + chin proportions
        cheek_x = head_w // 2
        jaw_x = int((head_w / 2.0) * jaw_taper)
        chin_x = int(jaw_x * 0.42)
        face_poly = [
            (cx, cy - int(head_h * 0.50)),                                  # Crown
            (cx + int(cheek_x * 0.94), cy - int(head_h * 0.30)),            # Right temple
            (cx + cheek_x, cy - int(head_h * 0.02)),                        # Right cheekbone
            (cx + jaw_x, cy + int(head_h * 0.28)),                          # Right jaw
            (cx + chin_x, cy + int(head_h * 0.46)),                         # Right chin
            (cx, cy + int(head_h * 0.50)),                                  # Chin apex
            (cx - chin_x, cy + int(head_h * 0.46)),                         # Left chin
            (cx - jaw_x, cy + int(head_h * 0.28)),                          # Left jaw
            (cx - cheek_x, cy - int(head_h * 0.02)),                        # Left cheekbone
            (cx - int(cheek_x * 0.94), cy - int(head_h * 0.30)),            # Left temple
        ]
        d.polygon(face_poly, fill=(*skin, 255))

        # Directional rim/cheekbone shading
        shade_side = 1 if yaw_deg >= 0 else -1
        d.polygon(
            [
                (cx + shade_side * int(cheek_x * 0.2), cy - int(head_h * 0.35)),
                (cx + shade_side * cheek_x, cy - int(head_h * 0.02)),
                (cx + shade_side * jaw_x, cy + int(head_h * 0.28)),
                (cx, cy + int(head_h * 0.50)),
            ],
            fill=(*skin_shadow, 78),
        )

        # Hairline & top hair volume
        d.chord(
            [
                cx - int(head_w * 0.56),
                cy - int(head_h * 0.58),
                cx + int(head_w * 0.56),
                cy + int(head_h * 0.04),
            ],
            start=185,
            end=355,
            fill=(*hair, 255),
        )

        # Eyes (preserving permanent eye_spacing and eye_color, shifted cleanly by head yaw/pitch!)
        eye_y = cy - int(head_h * 0.09) + pitch_shift
        half_ipd = int((head_w * eye_spacing) / 2.0)
        eye_rx = max(5, int(head_w * 0.115))
        eye_ry = max(3, int(head_h * 0.046))

        for side in (-1, 1):
            ex = cx + side * half_ipd + yaw_shift
            # Foreshorten far eye slightly on strong yaw
            foreshorten = 0.78 if (side * yaw_deg < -18) else 1.0
            rx = max(3, int(eye_rx * foreshorten))
            d.ellipse([ex - rx, eye_y - eye_ry, ex + rx, eye_y + eye_ry], fill=(242, 239, 235, 255))
            ir = max(2, int(eye_ry * 0.92))
            d.ellipse([ex - ir, eye_y - ir, ex + ir, eye_y + ir], fill=(*params["eye_color"], 255))
            pr = max(1, ir // 2)
            d.ellipse([ex - pr, eye_y - pr, ex + pr, eye_y + pr], fill=(22, 22, 26, 255))
            # Eyebrow
            brow_y = eye_y - int(head_h * 0.085)
            d.line(
                [(ex - rx - 2, brow_y + (2 if "tense" in mood else 0)), (ex + rx + 2, brow_y)],
                fill=(*_blend(hair, (25, 22, 22), 0.3), 240),
                width=max(2, int(3.5 * scale)),
            )

        # Distinguishing permanent brow scar if present in narrative
        if params["has_scar"] and drift < 0.35:
            sx = cx - half_ipd + yaw_shift
            d.line(
                [(sx - int(10 * scale), eye_y - int(22 * scale)), (sx + int(4 * scale), eye_y - int(4 * scale))],
                fill=(242, 222, 214, 215),
                width=max(2, int(2.5 * scale)),
            )

        # Nose bridge & tip (permanent nose_len)
        nx = cx + int(yaw_shift * 1.15)
        nose_top = eye_y + int(head_h * 0.02)
        nose_bot = nose_top + int(head_h * params["nose_len"] * 0.85)
        d.line([(nx, nose_top), (nx + int(yaw_shift * 0.15), nose_bot)], fill=(*skin_shadow, 200), width=max(2, int(3 * scale)))
        d.arc(
            [nx - int(head_w * 0.08), nose_bot - int(6 * scale), nx + int(head_w * 0.08), nose_bot + int(6 * scale)],
            0,
            180,
            fill=(*skin_shadow, 210),
            width=max(2, int(2.5 * scale)),
        )

        # Mouth (temporary expression adapts to scene mood!)
        my = cy + int(head_h * 0.25) + pitch_shift
        mw = int(head_w * 0.19)
        lip_col = _blend(skin_shadow, (152, 78, 76), 0.55)
        if "wonder" in mood or "awe" in mood:
            d.ellipse([cx + yaw_shift - mw // 2, my - int(4 * scale), cx + yaw_shift + mw // 2, my + int(7 * scale)], fill=(72, 38, 42, 225), outline=(*lip_col, 240))
        elif "smile" in mood or "composed" in mood:
            d.arc([cx + yaw_shift - mw, my - int(7 * scale), cx + yaw_shift + mw, my + int(8 * scale)], 15, 165, fill=(*lip_col, 245), width=max(2, int(3 * scale)))
        else:
            d.line([(cx + yaw_shift - mw, my), (cx + yaw_shift + mw, my)], fill=(*lip_col, 245), width=max(2, int(3 * scale)))

    def _draw_non_human_character(
        self,
        img: Image.Image,
        cx: int,
        cy: int,
        scale: float,
        params: dict[str, Any],
        yaw_deg: float,
        lighting_tint: tuple[int, int, int],
        drift: float = 0.0,
    ) -> None:
        """Render distinctive non-human fictional character (e.g., clockwork raven / construct / creature)."""
        d = ImageDraw.Draw(img, "RGBA")
        body_col = _blend(params["primary_col"], lighting_tint, 0.15)
        accent = params["accent_col"]
        if drift > 0.15:
            body_col = _blend(body_col, (70, 140, 150), min(0.7, drift))
            accent = _blend(accent, (190, 60, 140), min(0.7, drift))

        s = scale
        facing = -1 if yaw_deg < -12 else 1

        # Articulated wings / torso silhouette (perspective-foreshortened cleanly by yaw_deg!)
        wing_span = int(170 * s * (1.0 + drift * 0.45))
        left_wing_span = int(wing_span * (1.15 if yaw_deg < -12 else (0.55 if yaw_deg > 12 else 1.0)))
        right_wing_span = int(wing_span * (1.15 if yaw_deg > 12 else (0.55 if yaw_deg < -12 else 1.0)))
        body_rx = int(78 * s * (1.0 - drift * 0.28))
        body_ry = int(105 * s * (1.0 + drift * 0.25))
        # Left & right feathered/metallic wings
        d.polygon(
            [
                (cx - int(25 * s), cy - int(20 * s)),
                (cx - left_wing_span, cy - int(75 * s)),
                (cx - int(left_wing_span * 0.85), cy + int(55 * s)),
                (cx - int(20 * s), cy + int(70 * s)),
            ],
            fill=(*_blend(body_col, (20, 18, 22), 0.25), 250),
            outline=(*accent, 230),
        )
        d.polygon(
            [
                (cx + int(25 * s), cy - int(20 * s)),
                (cx + right_wing_span, cy - int(75 * s)),
                (cx + int(right_wing_span * 0.85), cy + int(55 * s)),
                (cx + int(20 * s), cy + int(70 * s)),
            ],
            fill=(*_blend(body_col, (20, 18, 22), 0.20), 250),
            outline=(*accent, 230),
        )
        # Core armored body
        d.ellipse([cx - body_rx, cy - body_ry + int(28 * s), cx + body_rx, cy + body_ry + int(28 * s)], fill=(*body_col, 255), outline=(*accent, 240), width=max(2, int(4 * s)))
        # Mechanical/geometric chest plate ribs
        for dy in (-10, 20, 50):
            d.arc([cx - int(52 * s), cy + int(dy * s), cx + int(52 * s), cy + int((dy + 42) * s)], 15, 165, fill=(*accent, 220), width=max(2, int(3 * s)))

        # Head & luminous amber lens eyes + metallic beak
        hx, hy = cx + int(facing * 10 * s), cy - int(92 * s)
        hr = int(56 * s)
        d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(*body_col, 255), outline=(*accent, 245), width=max(2, int(3 * s)))
        # Beak / crest
        d.polygon(
            [
                (hx + facing * int(hr * 0.82), hy - int(8 * s)),
                (hx + facing * int(hr * 1.65), hy + int(8 * s)),
                (hx + facing * int(hr * 0.78), hy + int(24 * s)),
            ],
            fill=(164, 174, 186, 255),
            outline=(68, 74, 84, 255),
        )
        # Glowing signature eyes
        for side in (-1, 1):
            ex = hx + side * int(22 * s) + facing * int(8 * s)
            ey = hy - int(4 * s)
            er = max(6, int(14 * s))
            d.ellipse([ex - er - 4, ey - er - 4, ex + er + 4, ey + er + 4], fill=(*params["eye_color"], 95))
            d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(*params["eye_color"], 255), outline=(44, 34, 24, 255), width=2)
            d.ellipse([ex - er // 3, ey - er // 3, ex + er // 3, ey + er // 3], fill=(255, 248, 220, 255))

    def _apply_cinematic_finish(self, img: Image.Image, vignette_strength: float = 0.30) -> Image.Image:
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt(((xx - w / 2.0) / (w * 0.65)) ** 2 + ((yy - h / 2.0) / (h * 0.65)) ** 2)
        vig = np.clip(1.0 - vignette_strength * (dist ** 2), 0.45, 1.0)[:, :, None]
        finished = np.clip(arr * vig, 0, 255).astype(np.uint8)
        return Image.fromarray(finished, mode="RGB")
