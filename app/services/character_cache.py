"""Geometry-Aware Character Identity Cache & Pose-Bucketed Reference Selector.

Core principles:
1. Canonical Anchor Immutability: The original canonical character portrait is ALWAYS
   retained and ALWAYS supplied first to prevent multi-chapter visual identity drift.
2. Intelligent Pose-Bucket Growth: As verified scenes produce clean alternative angles
   (e.g., three-quarter left, profile right), cropped face/character references are cached
   by pose bucket so later scenes reuse existing references instead of generating turnarounds.
3. Reference Board Preparation: When a scene contains multiple characters, Pillow composes
   crisp labeled reference panels so GPT Image maps each character cleanly by explicit label.
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from app.models import (
    CachedReferenceView,
    CharacterIdentity,
    PoseBucket,
)
from app.services.geometry_engine import GeometryEngine, pose_bucket_canonical_angles


class CharacterIdentityCache:
    """Manages persistent visual + geometric character identities across an entire book."""

    MAX_NON_CANONICAL_REFS = 5
    ADMISSION_MIN_IDENTITY_SCORE = 0.70

    def __init__(self, geometry_engine: GeometryEngine) -> None:
        self.geometry = geometry_engine

    def register_canonical(
        self,
        character: CharacterIdentity,
        project_dir: Path,
        relative_portrait_path: str,
    ) -> CharacterIdentity:
        """Analyze canonical portrait and establish the immutable root identity record."""
        abs_path = project_dir / relative_portrait_path
        sig, state = self.geometry.analyze_image(abs_path, is_human=character.is_human)

        character.canonical_portrait_path = relative_portrait_path
        character.geometry_signature = sig
        character.canonical_state = state

        canonical_ref = CachedReferenceView(
            ref_id=f"{character.character_id}_canonical",
            image_path=relative_portrait_path,
            is_canonical=True,
            pose_bucket=state.head_pose.bucket,
            head_pose=state.head_pose,
            quality_score=1.0,
            identity_similarity_to_canonical=1.0,
            source_scene_id=None,
        )
        # Preserve any existing non-canonical entries only if re-registering, keeping canonical first
        non_canonical = [r for r in character.cached_references if not r.is_canonical]
        character.cached_references = [canonical_ref] + non_canonical
        return character

    def retrieve_references(
        self,
        character: CharacterIdentity,
        target_pose: PoseBucket,
        max_refs: int = 2,
    ) -> tuple[list[CachedReferenceView], bool]:
        """Retrieve immutable canonical anchor + closest cached pose reference.

        Returns:
            (selected_references, pose_cache_hit)
        """
        if not character.cached_references:
            return [], False

        canonical = next((r for r in character.cached_references if r.is_canonical), character.cached_references[0])
        selected = [canonical]

        if max_refs <= 1 or len(character.cached_references) == 1:
            return selected, False

        target_yaw, target_pitch = pose_bucket_canonical_angles(target_pose)
        candidates = [r for r in character.cached_references if not r.is_canonical]
        if not candidates:
            return selected, False

        # Score candidates by angular proximity to target_pose + identity fidelity
        def _rank(ref: CachedReferenceView) -> float:
            exact_bonus = 25.0 if ref.pose_bucket == target_pose else 0.0
            ang_dist = math.hypot(ref.head_pose.yaw - target_yaw, ref.head_pose.pitch - target_pitch)
            fidelity_bonus = ref.identity_similarity_to_canonical * 20.0
            return exact_bonus + fidelity_bonus - ang_dist * 0.55

        best = max(candidates, key=_rank)
        ang_dist = math.hypot(best.head_pose.yaw - target_yaw, best.head_pose.pitch - target_pitch)
        # Only include secondary pose ref if it genuinely helps the requested angle (avoid redundant frontal duplicates)
        if best.pose_bucket == target_pose or (target_pose != PoseBucket.FRONTAL and ang_dist <= 38.0):
            selected.append(best)
            return selected, True

        return selected, False

    def admit_verified_view(
        self,
        character: CharacterIdentity,
        project_dir: Path,
        scene_image_path: Path,
        scene_id: str,
        verification_score: float,
        region_hint: tuple[float, float, float, float] | None = None,
    ) -> CachedReferenceView | None:
        """Selectively grow the pose-bucket cache from a verified scene illustration.

        Never overwrites or degrades the canonical anchor. Only admits clean,
        high-confidence views that fill a new pose bucket or improve an existing bucket.
        """
        if character.geometry_signature is None:
            return None
        if verification_score < self.ADMISSION_MIN_IDENTITY_SCORE:
            return None

        cand_sig, cand_state = self.geometry.analyze_image(
            scene_image_path, is_human=character.is_human, region_hint=region_hint
        )
        comp = self.geometry.compare_identities(
            canonical_sig=character.geometry_signature,
            candidate_sig=cand_sig,
            candidate_state=cand_state,
            is_human=character.is_human,
        )
        id_sim = float(comp["overall_score"])
        if id_sim < self.ADMISSION_MIN_IDENTITY_SCORE:
            return None

        bucket = cand_state.head_pose.bucket
        # Skip adding another frontal view if canonical is already frontal
        canonical = next((r for r in character.cached_references if r.is_canonical), None)
        if canonical and canonical.pose_bucket == bucket and bucket == PoseBucket.FRONTAL:
            return None

        existing_in_bucket = next(
            (r for r in character.cached_references if not r.is_canonical and r.pose_bucket == bucket),
            None,
        )
        # Only replace existing bucket entry if new view has meaningfully stronger identity fidelity
        if existing_in_bucket and id_sim <= existing_in_bucket.identity_similarity_to_canonical + 0.03:
            return None

        # Crop a clean padded reference tile around the character using Pillow
        crop_rel_path = f"cache/{character.character_id}_{bucket.value}_{uuid.uuid4().hex[:6]}.png"
        crop_abs_path = project_dir / crop_rel_path
        crop_abs_path.parent.mkdir(parents=True, exist_ok=True)
        self._save_padded_reference_crop(
            scene_image_path=scene_image_path,
            output_path=crop_abs_path,
            bbox=cand_sig.face_bbox,
            region_hint=region_hint,
        )

        new_ref = CachedReferenceView(
            ref_id=f"{character.character_id}_{bucket.value}_{uuid.uuid4().hex[:6]}",
            image_path=crop_rel_path,
            is_canonical=False,
            pose_bucket=bucket,
            head_pose=cand_state.head_pose,
            quality_score=round(verification_score, 4),
            identity_similarity_to_canonical=round(id_sim, 4),
            source_scene_id=scene_id,
        )

        # Update cache while strictly preserving canonical anchor at index 0
        kept = [r for r in character.cached_references if r.is_canonical or r.pose_bucket != bucket]
        non_canon = [r for r in kept if not r.is_canonical]
        non_canon.append(new_ref)
        non_canon.sort(key=lambda r: r.identity_similarity_to_canonical, reverse=True)
        non_canon = non_canon[: self.MAX_NON_CANONICAL_REFS]
        canon_list = [r for r in kept if r.is_canonical]
        character.cached_references = canon_list + non_canon
        return new_ref

    def _save_padded_reference_crop(
        self,
        scene_image_path: Path,
        output_path: Path,
        bbox: list[float],
        region_hint: tuple[float, float, float, float] | None = None,
    ) -> None:
        with Image.open(scene_image_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
            if region_hint is not None:
                rx, ry, rw, rh = region_hint
                base_x, base_y = int(rx * w), int(ry * h)
                base_w, base_h = max(64, int(rw * w)), max(64, int(rh * h))
            else:
                base_x, base_y, base_w, base_h = 0, 0, w, h

            if len(bbox) == 4:
                bx, by, bw, bh = bbox
                pad_x = bw * 0.45
                pad_y = bh * 0.45
                x0 = max(0, base_x + int((bx - pad_x) * base_w))
                y0 = max(0, base_y + int((by - pad_y) * base_h))
                x1 = min(w, base_x + int((bx + bw + pad_x) * base_w))
                y1 = min(h, base_y + int((by + bh + pad_y) * base_h))
            else:
                x0, y0, x1, y1 = base_x, base_y, base_x + base_w, base_y + base_h

            if x1 - x0 < 64 or y1 - y0 < 64:
                crop = rgb.crop((base_x, base_y, min(w, base_x + base_w), min(h, base_y + base_h)))
            else:
                crop = rgb.crop((x0, y0, x1, y1))

            crop = ImageOps.fit(crop, (512, 512), method=Image.Resampling.LANCZOS)
            crop.save(output_path, format="PNG")

    def build_reference_board(
        self,
        labeled_images: list[tuple[str, Path]],
        output_path: Path,
    ) -> Path:
        """Compose a crisp labeled multi-character reference sheet for multi-character scenes."""
        if not labeled_images:
            raise ValueError("Cannot build reference board with zero images.")

        tile_size = 480
        label_h = 44
        pad = 16
        cols = min(len(labeled_images), 3)
        rows = math.ceil(len(labeled_images) / cols)

        board_w = cols * tile_size + (cols + 1) * pad
        board_h = rows * (tile_size + label_h) + (rows + 1) * pad
        board = Image.new("RGB", (board_w, board_h), (24, 24, 28))
        draw = ImageDraw.Draw(board)
        font = ImageFont.load_default()

        for idx, (label, img_path) in enumerate(labeled_images):
            r = idx // cols
            c = idx % cols
            x = pad + c * (tile_size + pad)
            y = pad + r * (tile_size + label_h + pad)

            with Image.open(img_path) as im:
                tile = ImageOps.fit(
                    ImageOps.exif_transpose(im).convert("RGB"),
                    (tile_size, tile_size),
                    method=Image.Resampling.LANCZOS,
                )
            board.paste(tile, (x, y))
            draw.rectangle([x, y + tile_size, x + tile_size, y + tile_size + label_h], fill=(16, 17, 22))
            draw.text((x + 12, y + tile_size + 14), label[:56], fill=(238, 232, 220), font=font)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        board.save(output_path, format="PNG")
        return output_path
