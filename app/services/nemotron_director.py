"""NVIDIA Nemotron Narrative Intelligence, Chapter Direction & Vision Verification.

Supports:
  - Live NVIDIA NIM API (`https://integrate.api.nvidia.com/v1`) via OpenAI-compatible SDK
    using configured Nemotron text and Nemotron Vision-Language models.
  - Zero-cost deterministic offline analyzer that parses ANY uploaded book dynamically
    (character extraction, physical traits, non-human detection, scene selection,
    cinematic prompt direction) so the full prototype runs end-to-end without paid API calls.
"""

from __future__ import annotations

import base64
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from openai import OpenAI

from app.config import DEFAULT_NEMOTRON_CALL_ESTIMATE_USD, Settings
from app.models import (
    BookChapter,
    CharacterIdentity,
    CostLedger,
    PoseBucket,
    SceneIllustration,
    VisualStyleBible,
    WorldLocation,
)

STOP_PROPER_NOUNS = {
    "The", "A", "An", "And", "But", "Or", "If", "As", "At", "In", "On", "Of", "To", "For",
    "With", "From", "By", "Into", "Over", "Under", "Across", "Through", "Chapter", "Part",
    "Prologue", "Epilogue", "Section", "He", "She", "They", "We", "You", "It", "His", "Her",
    "Their", "Its", "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "What", "Why", "How", "Not", "No", "Yes", "Now", "Then", "Still", "Even", "Slowly",
    "Suddenly", "Before", "After", "While", "Until", "Because", "Rain", "Wind", "Night",
    "Day", "Light", "Dark", "Water", "Sea", "Sky", "Look", "One", "Two", "Three", "Forty",
    "Ten", "Captain", "Lady", "Lord", "Sir", "Doctor", "Professor", "King", "Queen",
}

NON_HUMAN_KEYWORDS = {
    "raven", "clockwork", "dragon", "robot", "android", "automaton", "creature", "wolf",
    "cat", "hound", "owl", "spirit", "ghost", "golem", "alien", "serpent", "griffin",
    "phoenix", "monster", "mech", "cyborg", "fox", "bear", "falcon", "beak", "feathers",
    "wings", "claws", "scales", "tail", "tentacles", "lenses",
}

VISUAL_ACTION_KEYWORDS = {
    "glow", "glowed", "glowing", "flare", "flared", "lantern", "shadow", "shadows", "storm",
    "fog", "mist", "burst", "stepped", "knelt", "kneeling", "towering", "arched", "dome",
    "golden", "sapphire", "amber", "emerald", "crimson", "silver", "staircase", "archway",
    "ocean", "stars", "starlight", "map", "fire", "flame", "blade", "sword", "saber",
    "mirror", "window", "cathedral", "forest", "mountain", "castle", "harbor", "lighthouse",
    "astrolabe", "compass", "wings", "eyes", "whispered", "astonishment", "awe",
}

POSE_CYCLE = [
    PoseBucket.THREE_QUARTER_RIGHT,
    PoseBucket.THREE_QUARTER_LEFT,
    PoseBucket.FRONTAL,
    PoseBucket.PROFILE_RIGHT,
    PoseBucket.LOW_ANGLE,
    PoseBucket.HIGH_ANGLE,
]


def _is_license_or_frontmatter_chapter(chapter: BookChapter) -> bool:
    """Detect publisher/Project Gutenberg license chapters so we don't illustrate boilerplate.

    Note: The chapter text itself remains 100% preserved in the reader and PDF export.
    """
    sample = (chapter.title + "\n" + chapter.full_text[:1800]).lower()
    gutenberg_hits = sum(
        1
        for kw in (
            "project gutenberg",
            "gutenberg literary archive foundation",
            "www.gutenberg.org",
            "full project gutenberg license",
            "terms of use",
        )
        if kw in sample
    )
    if gutenberg_hits >= 2:
        return True
    if len(chapter.full_text.strip()) < 160 and any(
        t in chapter.title.lower() for t in ("contents", "copyright", "cover", "title page")
    ):
        return True
    return False


def _extract_json_block(raw: str) -> dict[str, Any]:
    """Robustly parse JSON from an LLM response (stripping markdown fences or <think> blocks)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if "<think>" in cleaned:
        # If reasoning model left an unclosed <think> before emitting JSON, drop prefix up to last </think> or first '{'
        brace_pos = cleaned.find("{")
        if brace_pos != -1:
            cleaned = cleaned[brace_pos:]
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "entity"


class NemotronDirector:
    """Whole-book literary comprehension, cinematic direction, and VL quality verification."""

    FALLBACK_TEXT_MODELS = [
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "nvidia/nemotron-3-ultra-550b-a55b",
    ]

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: OpenAI | None = None
        self._resolved_text_model: str | None = None
        if settings.can_use_live_nemotron:
            self._client = OpenAI(
                base_url=settings.nvidia_base_url,
                api_key=settings.nvidia_api_key,
            )

    def _candidate_text_models(self) -> list[str]:
        if self._resolved_text_model:
            return [self._resolved_text_model] + [
                m for m in self.FALLBACK_TEXT_MODELS if m != self._resolved_text_model
            ]
        ordered = [self.settings.nemotron_model] + self.FALLBACK_TEXT_MODELS
        seen: list[str] = []
        for m in ordered:
            if m and m not in seen:
                seen.append(m)
        return seen

    def _call_nemotron_json(
        self,
        messages: list[dict[str, str]],
        cost: CostLedger,
        temperature: float = 0.35,
        max_tokens: int = 8192,
    ) -> dict[str, Any]:
        """Call NVIDIA NIM Nemotron with automatic model & reasoning-truncation resilience."""
        assert self._client is not None
        last_err: Exception | None = None
        for model_id in self._candidate_text_models():
            try:
                resp = self._client.chat.completions.create(
                    model=model_id,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                self._record_call(cost, is_vl=False)
                msg = resp.choices[0].message
                raw_content = msg.content or ""
                if not raw_content.strip():
                    # Some reasoning models return text in reasoning_content if content wasn't emitted
                    raw_content = getattr(msg, "reasoning_content", "") or ""
                parsed = _extract_json_block(raw_content)
                self._resolved_text_model = model_id
                return parsed
            except Exception as exc:
                last_err = exc
                continue
        if last_err is not None:
            raise last_err
        raise RuntimeError("No valid NVIDIA Nemotron model returned valid JSON.")

    def _record_call(self, cost: CostLedger, is_vl: bool = False) -> None:
        if is_vl:
            cost.nemotron_vl_calls += 1
        else:
            cost.nemotron_calls += 1
        if self.settings.can_use_live_nemotron:
            cost.estimated_usd = round(cost.estimated_usd + DEFAULT_NEMOTRON_CALL_ESTIMATE_USD, 4)

    # ------------------------------------------------------------------
    # Stage 1: Whole-Book Narrative Understanding
    # ------------------------------------------------------------------
    def analyze_book(
        self,
        title: str,
        author: str,
        chapters: list[BookChapter],
        cost: CostLedger,
    ) -> dict[str, Any]:
        """Read the entire book and return overview, style bible, characters, and locations."""
        if self._client is not None and cost.estimated_usd < cost.budget_cap_usd:
            try:
                return self._analyze_book_live(title, author, chapters, cost)
            except Exception as exc:
                # Fall back safely rather than crashing mid-book
                fallback = self._analyze_book_offline(title, author, chapters)
                fallback["director_note"] = f"Live Nemotron fallback triggered: {exc}"
                return fallback
        return self._analyze_book_offline(title, author, chapters)

    def _condense_long_book_for_context(self, chapters: list[BookChapter], max_chars: int = 44000) -> str:
        story_chapters = [ch for ch in chapters if not _is_license_or_frontmatter_chapter(ch)] or chapters
        full_blocks = [f"=== {ch.title} ===\n{ch.full_text}" for ch in story_chapters]
        joined = "\n\n".join(full_blocks)
        if len(joined) <= max_chars:
            return joined

        # Hierarchical budget allocation: keep full openings + sampled narrative beats across EVERY chapter
        per_ch_budget = max(900, max_chars // max(1, len(story_chapters)))
        condensed: list[str] = []
        for ch in story_chapters:
            text = ch.full_text
            if len(text) <= per_ch_budget:
                condensed.append(f"=== {ch.title} ===\n{text}")
            else:
                head = text[: int(per_ch_budget * 0.55)]
                tail = text[-int(per_ch_budget * 0.35) :]
                condensed.append(f"=== {ch.title} ===\n{head}\n[...]\n{tail}")
        return "\n\n".join(condensed)

    def _analyze_book_live(
        self,
        title: str,
        author: str,
        chapters: list[BookChapter],
        cost: CostLedger,
    ) -> dict[str, Any]:
        assert self._client is not None
        book_excerpt = self._condense_long_book_for_context(chapters)
        max_chars = self.settings.max_characters_per_book

        system_prompt = (
            "You are a senior film director, literary analyst, and visual production designer. "
            "Analyze the complete book carefully. Ignore publisher/Project Gutenberg license or "
            "copyright pages. Separate PERMANENT character visual identity "
            "(facial structure, jawline, eye shape/color, nose, skin tone, build, scars, species) "
            "from TEMPORARY traits (clothing, injuries, emotions). Keep the story overview and "
            "character descriptions strictly SPOILER-SAFE for a reader opening the book. "
            "Keep internal reasoning brief and return ONLY valid JSON matching the requested schema."
        )
        user_prompt = f"""Book Title (detected): {title}
Author (detected): {author}
Maximum recurring characters to profile: {max_chars}

FULL BOOK TEXT:
{book_excerpt}

Return JSON with this exact structure:
{{
  "title": "Refined book title",
  "author": "Author name",
  "spoiler_safe_overview": "2-3 evocative spoiler-safe sentences introducing premise and tone",
  "world_overview": "2-3 sentences describing the world, era, architecture, and atmosphere",
  "timeline_summary": "Brief non-spoiler arc of major chapter progression",
  "relationships_summary": ["Character A & Character B: concise relationship"],
  "style_bible": {{
    "art_direction": "Cohesive cinematic illustration style",
    "color_palette": "Dominant book-wide color palette",
    "lighting_style": "Lighting direction and atmosphere",
    "texture_and_medium": "Artistic medium and brush/film finish",
    "era_and_world_tone": "Historical/genre visual atmosphere"
  }},
  "locations": [
    {{
      "name": "Location Name",
      "description": "Visual architectural and environmental details",
      "atmosphere": "Mood and sensory texture",
      "lighting_motif": "Signature lighting"
    }}
  ],
  "characters": [
    {{
      "name": "Full Name",
      "aliases": ["Nickname"],
      "role": "Short role label",
      "is_human": true,
      "species_or_type": "human or specific creature/construct",
      "spoiler_safe_description": "2 engaging spoiler-safe sentences for the reader",
      "permanent_physical_traits": "Detailed permanent facial geometry, eye shape/color, hair, skin, build or non-human anatomy",
      "distinguishing_features": ["Scar on left brow", "Amber glass eyes"],
      "typical_attire": "Default clothing/accessories when not overridden by scene",
      "age_appearance": "Approximate visual age",
      "build_and_proportions": "Height, shoulders, silhouette",
      "palette_hint": ["#2f3b4c", "#c58c4b", "#8a3e2e"],
      "first_appearance_chapter": 0
    }}
  ]
}}"""

        parsed = self._call_nemotron_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            cost=cost,
            temperature=0.35,
            max_tokens=8192,
        )
        return self._normalize_book_analysis(parsed, fallback_title=title, fallback_author=author)

    def _normalize_book_analysis(
        self, data: dict[str, Any], fallback_title: str, fallback_author: str
    ) -> dict[str, Any]:
        style_raw = data.get("style_bible") or {}
        style_bible = VisualStyleBible(
            art_direction=style_raw.get("art_direction")
            or VisualStyleBible().art_direction,
            color_palette=style_raw.get("color_palette") or VisualStyleBible().color_palette,
            lighting_style=style_raw.get("lighting_style") or VisualStyleBible().lighting_style,
            texture_and_medium=style_raw.get("texture_and_medium")
            or VisualStyleBible().texture_and_medium,
            era_and_world_tone=style_raw.get("era_and_world_tone") or "",
        )

        locations = [
            WorldLocation(
                name=loc.get("name", "Key Setting"),
                description=loc.get("description", ""),
                atmosphere=loc.get("atmosphere", ""),
                lighting_motif=loc.get("lighting_motif", ""),
            )
            for loc in (data.get("locations") or [])[:6]
            if isinstance(loc, dict) and loc.get("name")
        ]

        characters: list[CharacterIdentity] = []
        seen_ids: set[str] = set()
        for raw_c in (data.get("characters") or [])[: self.settings.max_characters_per_book]:
            if not isinstance(raw_c, dict) or not raw_c.get("name"):
                continue
            cid = _slugify(raw_c["name"])
            if cid in seen_ids:
                cid = f"{cid}_{len(characters)+1}"
            seen_ids.add(cid)
            characters.append(
                CharacterIdentity(
                    character_id=cid,
                    name=str(raw_c["name"]).strip(),
                    aliases=[str(a) for a in (raw_c.get("aliases") or []) if a],
                    role=str(raw_c.get("role") or "Recurring Character"),
                    is_human=bool(raw_c.get("is_human", True)),
                    species_or_type=str(raw_c.get("species_or_type") or ("human" if raw_c.get("is_human", True) else "non-human")),
                    spoiler_safe_description=str(raw_c.get("spoiler_safe_description") or ""),
                    permanent_physical_traits=str(raw_c.get("permanent_physical_traits") or ""),
                    distinguishing_features=[str(f) for f in (raw_c.get("distinguishing_features") or []) if f],
                    typical_attire=str(raw_c.get("typical_attire") or ""),
                    age_appearance=str(raw_c.get("age_appearance") or ""),
                    build_and_proportions=str(raw_c.get("build_and_proportions") or ""),
                    palette_hint=[str(p) for p in (raw_c.get("palette_hint") or []) if p],
                    first_appearance_chapter=int(raw_c.get("first_appearance_chapter") or 0),
                )
            )

        return {
            "title": str(data.get("title") or fallback_title).strip(),
            "author": str(data.get("author") or fallback_author).strip(),
            "spoiler_safe_overview": str(data.get("spoiler_safe_overview") or "").strip(),
            "world_overview": str(data.get("world_overview") or "").strip(),
            "timeline_summary": str(data.get("timeline_summary") or "").strip(),
            "relationships_summary": [str(r) for r in (data.get("relationships_summary") or []) if r],
            "style_bible": style_bible,
            "locations": locations,
            "characters": characters,
        }

    # ------------------------------------------------------------------
    # Stage 2: Per-Chapter Scene Selection & Cinematic Prompt Direction
    # ------------------------------------------------------------------
    def direct_chapter_scenes(
        self,
        chapter: BookChapter,
        book_title: str,
        world_overview: str,
        style_bible: VisualStyleBible,
        characters: list[CharacterIdentity],
        locations: list[WorldLocation],
        max_scenes: int,
        cost: CostLedger,
    ) -> list[SceneIllustration]:
        """Select the highest-impact scenes in a chapter and craft detailed cinematic prompts."""
        if _is_license_or_frontmatter_chapter(chapter):
            return []
        if self._client is not None and cost.estimated_usd < cost.budget_cap_usd:
            try:
                return self._direct_chapter_live(
                    chapter, book_title, world_overview, style_bible, characters, locations, max_scenes, cost
                )
            except Exception:
                return self._direct_chapter_offline(
                    chapter, book_title, style_bible, characters, locations, max_scenes
                )
        return self._direct_chapter_offline(
            chapter, book_title, style_bible, characters, locations, max_scenes
        )

    def _direct_chapter_live(
        self,
        chapter: BookChapter,
        book_title: str,
        world_overview: str,
        style_bible: VisualStyleBible,
        characters: list[CharacterIdentity],
        locations: list[WorldLocation],
        max_scenes: int,
        cost: CostLedger,
    ) -> list[SceneIllustration]:
        assert self._client is not None
        numbered_paras = "\n\n".join(f"[P{p.index}] {p.text}" for p in chapter.paragraphs)
        char_briefs = []
        for c in characters:
            anat = (
                ", ".join(c.geometry_signature.anatomical_descriptors)
                if c.geometry_signature and c.geometry_signature.anatomical_descriptors
                else ""
            )
            char_briefs.append(
                f"- id={c.character_id} | name={c.name} | human={c.is_human} | "
                f"permanent={c.permanent_physical_traits} | anatomy={anat} | attire={c.typical_attire}"
            )
        loc_briefs = [f"- {loc.name}: {loc.description} ({loc.lighting_motif})" for loc in locations]

        prompt = f"""Book: {book_title}
World Context: {world_overview}
Global Style Bible: {style_bible.art_direction}; palette: {style_bible.color_palette}; lighting: {style_bible.lighting_style}; medium: {style_bible.texture_and_medium}

ESTABLISHED RECURRING CHARACTERS:
{chr(10).join(char_briefs)}

KNOWN LOCATIONS:
{chr(10).join(loc_briefs)}

CHAPTER {chapter.index + 1}: {chapter.title}
{numbered_paras[:26000]}

Select up to {max_scenes} visually unforgettable scenes that genuinely enhance the reading experience.
For each scene, return JSON:
{{
  "scenes": [
    {{
      "after_paragraph_index": 0,
      "title": "Evocative short scene title",
      "caption": "1-sentence atmospheric literary caption",
      "narrative_beat": "What happens visually in this exact moment",
      "character_ids": ["exact_character_id"],
      "location_name": "Location name",
      "target_pose": "frontal | three_quarter_left | three_quarter_right | profile_left | profile_right | high_angle | low_angle",
      "camera_angle": "e.g., 35mm medium-wide low-angle cinematic shot",
      "lighting": "Specific motivated light sources, shadows, reflections",
      "mood": "Emotional atmosphere",
      "temporary_character_states": {{"exact_character_id": "current expression, posture, clothing condition"}},
      "cinematic_prompt": "Rich cinematic illustration prompt weaving book context, chapter setting, exact character actions/emotions, composition, lens depth, and style bible. No text or speech bubbles."
    }}
  ]
}}"""

        parsed = self._call_nemotron_json(
            messages=[
                {
                    "role": "system",
                    "content": "You are a master cinematographer and literary illustrator director. Keep reasoning concise and output ONLY valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            cost=cost,
            temperature=0.4,
            max_tokens=6144,
        )
        valid_ids = {c.character_id for c in characters}
        max_p = max(0, len(chapter.paragraphs) - 1)

        scenes: list[SceneIllustration] = []
        for idx, raw_s in enumerate((parsed.get("scenes") or [])[:max_scenes]):
            if not isinstance(raw_s, dict):
                continue
            p_idx = max(0, min(max_p, int(raw_s.get("after_paragraph_index", 0))))
            cids = [cid for cid in (raw_s.get("character_ids") or []) if cid in valid_ids]
            raw_pose = str(raw_s.get("target_pose") or "three_quarter_right").lower().strip()
            try:
                pose = PoseBucket(raw_pose)
            except ValueError:
                pose = PoseBucket.THREE_QUARTER_RIGHT

            scenes.append(
                SceneIllustration(
                    scene_id=f"ch{chapter.index + 1}_sc{idx + 1}",
                    chapter_index=chapter.index,
                    after_paragraph_index=p_idx,
                    title=str(raw_s.get("title") or f"{chapter.title} — Scene {idx + 1}"),
                    caption=str(raw_s.get("caption") or ""),
                    narrative_beat=str(raw_s.get("narrative_beat") or ""),
                    character_ids=cids,
                    location_name=str(raw_s.get("location_name") or ""),
                    target_pose=pose,
                    camera_angle=str(raw_s.get("camera_angle") or "medium cinematic shot"),
                    lighting=str(raw_s.get("lighting") or style_bible.lighting_style),
                    mood=str(raw_s.get("mood") or "cinematic"),
                    temporary_character_states={
                        k: str(v)
                        for k, v in (raw_s.get("temporary_character_states") or {}).items()
                        if k in valid_ids
                    },
                    cinematic_prompt=str(raw_s.get("cinematic_prompt") or ""),
                )
            )
        scenes.sort(key=lambda s: s.after_paragraph_index)
        return scenes

    # ------------------------------------------------------------------
    # Stage 3: Nemotron Vision-Language Scene Verification
    # ------------------------------------------------------------------
    def verify_scene_with_vl(
        self,
        scene: SceneIllustration,
        scene_image_path: Path,
        character_refs: list[tuple[CharacterIdentity, Path]],
        cost: CostLedger,
    ) -> dict[str, Any] | None:
        """Use Nemotron VL to evaluate character recognizability, narrative accuracy, and style."""
        if (
            self._client is None
            or not self.settings.enable_nemotron_vl_verification
            or cost.estimated_usd >= cost.budget_cap_usd
        ):
            return None

        def _img_b64(path: Path) -> str:
            return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "You are a visual continuity supervisor comparing canonical character portraits "
                    "against a newly generated book scene illustration. Account for intended changes "
                    "in pose, camera angle, lighting, expression, and clothing — judge ONLY true "
                    "identity drift (wrong face structure, wrong species, missing signature traits), "
                    "broken proportions, or narrative mismatch.\n"
                    f"Scene Beat: {scene.narrative_beat}\n"
                    f"Target Mood/Lighting: {scene.mood} | {scene.lighting}\n"
                    "Return ONLY JSON: {\"passed\": true/false, \"narrative_score\": 0.0-1.0, "
                    "\"identity_score\": 0.0-1.0, \"issues\": [\"...\"], \"repair_guidance\": \"...\"}"
                ),
            }
        ]
        for char, ref_path in character_refs[:3]:
            content.append({"type": "text", "text": f"Canonical Reference for {char.name} ({char.species_or_type}):"})
            content.append({"type": "image_url", "image_url": {"url": _img_b64(ref_path)}})
        content.append({"type": "text", "text": "Generated Scene Illustration to Verify:"})
        content.append({"type": "image_url", "image_url": {"url": _img_b64(scene_image_path)}})

        try:
            resp = self._client.chat.completions.create(
                model=self.settings.nemotron_vl_model,
                messages=[{"role": "user", "content": content}],
                temperature=0.15,
                max_tokens=512,
            )
            self._record_call(cost, is_vl=True)
            return _extract_json_block(resp.choices[0].message.content or "{}")
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Offline Deterministic Literary & Cinematic Analyzer ($0.00 API Cost)
    # ------------------------------------------------------------------
    def _analyze_book_offline(
        self, title: str, author: str, chapters: list[BookChapter]
    ) -> dict[str, Any]:
        full_text = "\n\n".join(ch.full_text for ch in chapters)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", full_text) if len(s.strip()) > 20]

        # Extract candidate proper-noun character names dynamically from the book
        name_counter: Counter[str] = Counter()
        full_name_map: dict[str, str] = {}

        # Detect Title + Name patterns (e.g., Captain Julian Mercer, Lady Isolde Vane, Mara Lindholm)
        multi_word_re = re.compile(
            r"\b((?:Captain|Lady|Lord|Doctor|Professor|Sir|Inspector|King|Queen)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?|[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b"
        )
        for m in multi_word_re.findall(full_text):
            tokens = m.split()
            if tokens[0] in STOP_PROPER_NOUNS and tokens[0] not in {"Captain", "Lady", "Lord", "Doctor", "Sir"}:
                continue
            if any(w in {"Chapter", "Sunken", "Archway", "Observatory", "Harbor", "Clockmaker", "Lantern", "Glass", "Astrolabe"} for w in tokens):
                continue
            # Prefer human-like names (filter out places preceded by "of" or "the")
            if re.search(rf"\b(?:of|the|in|at|below|toward)\s+{re.escape(m)}\b", full_text):
                continue
            key = tokens[1] if tokens[0] in {"Captain", "Lady", "Lord", "Doctor", "Sir"} and len(tokens) > 1 else tokens[0]
            full_name_map[key] = m
            name_counter[key] += 2

        # Single capitalized names (including non-human names like Bramble)
        single_re = re.compile(r"(?<=[a-z,;\"'\s—-])\b([A-Z][a-z]{2,})\b")
        for token in single_re.findall(full_text):
            if token in STOP_PROPER_NOUNS:
                continue
            if re.search(rf"\b(?:of|the|below|toward|inside)\s+{re.escape(token)}\b", full_text):
                continue
            name_counter[token] += 1

        # Build recurring characters from top candidates
        palette_bank = [
            ["#3a4a5e", "#b56a3c", "#d8c4a8"],
            ["#283342", "#6e7f91", "#c9b39c"],
            ["#8b4a2b", "#d99b26", "#2c353d"],
            ["#1f4d3f", "#d7dde6", "#9eb7cc"],
            ["#4e334d", "#c78f52", "#dfd1be"],
            ["#31423a", "#9c5e3a", "#cfd5d8"],
        ]

        characters: list[CharacterIdentity] = []
        used_names: set[str] = set()
        for base_name, count in name_counter.most_common(18):
            if len(characters) >= self.settings.max_characters_per_book:
                break
            if count < 2:
                continue
            display_name = full_name_map.get(base_name, base_name)
            if display_name in used_names or any(base_name in u for u in used_names):
                continue
            # Ensure it's mentioned in a sentence with action/description
            char_sents = [
                s for s in sentences if re.search(rf"\b{re.escape(base_name)}\b", s)
            ]
            if not char_sents:
                continue

            combined_context = " ".join(char_sents[:4])
            # Check non-human keywords ONLY in tight local windows around THIS character's name
            # so human characters sharing a sentence with a creature are never misclassified.
            local_windows = re.findall(
                rf".{{0,35}}\b{re.escape(base_name)}\b.{{0,95}}",
                combined_context,
                flags=re.IGNORECASE,
            )
            local_ctx = " ".join(local_windows).lower()
            non_human_hits = [
                kw for kw in NON_HUMAN_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", local_ctx)
            ]
            # Extra check: human titles (Captain, Lady, Lord, Doctor, Sir) strongly indicate human
            has_human_title = any(
                display_name.startswith(t + " ") for t in ("Captain", "Lady", "Lord", "Doctor", "Professor", "Sir")
            )
            is_human = has_human_title or len(non_human_hits) == 0

            # Find first chapter of appearance
            first_ch = 0
            for ch in chapters:
                if re.search(rf"\b{re.escape(base_name)}\b", ch.full_text):
                    first_ch = ch.index
                    break

            # Extract distinguishing visual snippets from sentences describing this character
            distinguishing = self._extract_visual_features(combined_context, is_human=is_human)
            attire = self._extract_attire_snippet(combined_context)
            desc_sentence = char_sents[0]
            if len(char_sents) > 1 and len(desc_sentence) < 130:
                desc_sentence = f"{desc_sentence} {char_sents[1]}"

            # Derive spoiler-safe summary (never leaking final chapter twists)
            early_sents = [
                s for s in char_sents if s in chapters[first_ch].full_text
            ] or char_sents[:1]
            spoiler_safe = early_sents[0][:240].strip()

            species = "human" if is_human else (non_human_hits[0] if non_human_hits else "fictional creature")
            role = (
                "Protagonist"
                if len(characters) == 0
                else ("Companion" if not is_human else "Key Recurring Character")
            )
            used_names.add(display_name)
            characters.append(
                CharacterIdentity(
                    character_id=_slugify(display_name),
                    name=display_name,
                    aliases=[base_name] if base_name != display_name else [],
                    role=role,
                    is_human=is_human,
                    species_or_type=species,
                    spoiler_safe_description=spoiler_safe,
                    permanent_physical_traits=desc_sentence[:320],
                    distinguishing_features=distinguishing,
                    typical_attire=attire,
                    age_appearance="adult" if is_human else "timeless",
                    build_and_proportions=(
                        "broad-shouldered tall build"
                        if "broad-shouldered" in local_ctx or "tall" in local_ctx
                        else ("slender regal silhouette" if "slender" in local_ctx else "balanced athletic proportions")
                    ),
                    palette_hint=palette_bank[len(characters) % len(palette_bank)],
                    first_appearance_chapter=first_ch,
                )
            )

        if not characters:
            characters.append(
                CharacterIdentity(
                    character_id="protagonist",
                    name="The Protagonist",
                    role="Central Figure",
                    is_human=True,
                    species_or_type="human",
                    spoiler_safe_description=f"The central figure guiding the reader through {title}.",
                    permanent_physical_traits="Expressive eyes, balanced facial structure, weathered traveler demeanor.",
                    distinguishing_features=["expressive gaze", "defined jawline"],
                    typical_attire="Practical layered coat suited to the story's setting",
                    palette_hint=palette_bank[0],
                    first_appearance_chapter=0,
                )
            )

        # Extract locations from chapter headings & atmospheric phrases
        locations: list[WorldLocation] = []
        for ch in chapters[:5]:
            loc_name = re.sub(r"^(?:chapter|part|section)\s*\d*\s*[:\-—]?\s*", "", ch.title, flags=re.IGNORECASE).strip()
            if not loc_name:
                loc_name = f"Setting of {ch.title}"
            opening = ch.paragraphs[0].text[:220] if ch.paragraphs else ""
            locations.append(
                WorldLocation(
                    name=loc_name,
                    description=opening,
                    atmosphere="Richly atmospheric, tactile cinematic environment",
                    lighting_motif=self._infer_lighting(ch.full_text),
                )
            )

        # Spoiler-safe overview from opening chapter without spoiling climax
        ch0_intro = " ".join(p.text for p in chapters[0].paragraphs[:2]) if chapters else ""
        overview_sents = re.split(r"(?<=[.!?])\s+", ch0_intro)
        spoiler_safe_overview = " ".join(overview_sents[:2]).strip()
        if not spoiler_safe_overview:
            spoiler_safe_overview = f"An atmospheric visual journey through {title} by {author}."

        relationships = []
        if len(characters) >= 2:
            relationships.append(f"{characters[0].name} & {characters[1].name}: Central narrative bond driving the journey.")
        if len(characters) >= 3:
            relationships.append(f"{characters[0].name} & {characters[2].name}: Converging paths across key chapters.")

        style_bible = VisualStyleBible(
            art_direction="Cinematic literary realism with painterly brushwork, expressive facial fidelity, and 35mm film framing",
            color_palette=self._infer_palette(full_text),
            lighting_style=self._infer_lighting(full_text),
            texture_and_medium="Rich oil-and-gouache cinematic concept illustration with atmospheric depth",
            era_and_world_tone=f"Immersive visual world tailored faithfully to {title}",
        )

        return {
            "title": title,
            "author": author,
            "spoiler_safe_overview": spoiler_safe_overview,
            "world_overview": (
                f"Spanning {len(chapters)} chapters across {len(locations)} vivid settings, "
                f"the world of {title} blends tactile architecture with dramatic light and shadow."
            ),
            "timeline_summary": " → ".join(ch.title for ch in chapters[:8]),
            "relationships_summary": relationships,
            "style_bible": style_bible,
            "locations": locations,
            "characters": characters,
        }

    def _extract_visual_features(self, text: str, is_human: bool) -> list[str]:
        patterns = [
            r"(?:sharp|square|angular|elongated|oval)\s+(?:jawline|jaw|face)",
            r"(?:high|prominent)\s+cheekbones",
            r"(?:grey-green|dark brown|ice-blue|amber|emerald|hazel|blue|green|brown)\s+(?:eyes|glass lenses|lenses)",
            r"(?:pale\s+crescent\s+scar|scar\s+[^,.;]+)",
            r"(?:crooked|straight|aquiline)\s+nose",
            r"(?:auburn|platinum|silver-streaked\s+black|dark|golden|red|white)\s+hair",
            r"(?:tarnished\s+copper|articulated\s+brass|glowing\s+amber|steel\s+beak)[^,.;]*",
        ]
        found: list[str] = []
        for pat in patterns:
            for m in re.findall(pat, text, flags=re.IGNORECASE):
                cleaned = m.strip()
                if cleaned and cleaned.lower() not in {f.lower() for f in found}:
                    found.append(cleaned)
        if not found:
            return ["distinctive facial structure", "expressive gaze"] if is_human else ["distinctive silhouette", "signature coloration"]
        return found[:5]

    def _extract_attire_snippet(self, text: str) -> str:
        m = re.search(
            r"(?:wore|wearing|draped in|clad in|dressed in)\s+([^.;]+)",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            return m.group(1).strip()[:140]
        m2 = re.search(r"([a-z\s-]+(?:coat|greatcoat|cloak|mantle|vest|robe|armor|jacket))", text, flags=re.IGNORECASE)
        if m2:
            return m2.group(1).strip()[:100]
        return "Period-accurate layered attire matching the narrative setting"

    def _infer_lighting(self, text: str) -> str:
        low = text.lower()
        if "sapphire" in low or "starlight" in low or "bioluminescent" in low:
            return "Luminous sapphire rim light balanced with warm brass highlights"
        if "lantern" in low or "oil lamp" in low or "candle" in low:
            return "Warm amber lantern glow cutting through cool rain-soaked twilight"
        if "fog" in low or "mist" in low or "storm" in low:
            return "Silver coastal mist with dramatic stormy chiaroscuro backlighting"
        return "Volumetric natural cinematography with warm key light and cool shadows"

    def _infer_palette(self, text: str) -> str:
        low = text.lower()
        tokens = []
        for word, desc in [
            ("amber", "warm lantern amber"),
            ("sapphire", "deep oceanic sapphire"),
            ("emerald", "rich emerald velvet"),
            ("copper", "burnished copper & brass"),
            ("silver", "misty coastal silver"),
            ("gold", "radiant starlight gold"),
        ]:
            if word in low:
                tokens.append(desc)
        return ", ".join(tokens[:4]) if tokens else "Warm candlelight amber, deep slate blue, antique parchment"

    def _direct_chapter_offline(
        self,
        chapter: BookChapter,
        book_title: str,
        style_bible: VisualStyleBible,
        characters: list[CharacterIdentity],
        locations: list[WorldLocation],
        max_scenes: int,
    ) -> list[SceneIllustration]:
        if not chapter.paragraphs:
            return []

        # Score every paragraph for visual richness + character presence
        scored: list[tuple[float, int, list[CharacterIdentity]]] = []
        for p in chapter.paragraphs:
            words = set(re.findall(r"[a-z]+", p.text.lower()))
            visual_hits = len(words & VISUAL_ACTION_KEYWORDS)
            present_chars = [
                c
                for c in characters
                if re.search(rf"\b{re.escape(c.name.split()[0])}\b", p.text)
                or any(re.search(rf"\b{re.escape(a)}\b", p.text) for a in c.aliases)
                or re.search(rf"\b{re.escape(c.name)}\b", p.text)
            ]
            score = visual_hits * 2.0 + len(present_chars) * 2.5 + min(2.0, len(p.text) / 220.0)
            scored.append((score, p.index, present_chars))

        # Pick well-spaced top paragraphs across the chapter
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen: list[tuple[int, list[CharacterIdentity]]] = []
        min_gap = max(1, len(chapter.paragraphs) // (max_scenes + 1))
        for _, p_idx, p_chars in scored:
            if len(chosen) >= max_scenes:
                break
            if all(abs(p_idx - existing_idx) >= min_gap for existing_idx, _ in chosen):
                chosen.append((p_idx, p_chars))
        if not chosen:
            chosen = [(0, scored[0][2])]

        chosen.sort(key=lambda x: x[0])
        loc_name = locations[chapter.index].name if chapter.index < len(locations) else chapter.title

        scenes: list[SceneIllustration] = []
        for s_idx, (p_idx, present_chars) in enumerate(chosen):
            para_text = chapter.paragraphs[p_idx].text
            active_chars = present_chars[:3] if present_chars else characters[:1]
            cids = [c.character_id for c in active_chars]
            pose = POSE_CYCLE[(chapter.index * 2 + s_idx) % len(POSE_CYCLE)]
            lighting = self._infer_lighting(para_text + " " + chapter.title)

            char_specs = "; ".join(
                f"{c.name} ({c.species_or_type}: {c.permanent_physical_traits[:120]}; wearing {c.typical_attire[:80]})"
                for c in active_chars
            )
            cam_options = [
                "35mm medium-wide cinematic shot, shallow depth of field",
                "Low-angle dramatic two-shot with atmospheric foreground depth",
                "Close-medium dramatic portrait angle with motivated rim lighting",
                "Wide establishing cinematic frame with characters anchored on rule-of-thirds",
            ]
            camera = cam_options[(chapter.index + s_idx) % len(cam_options)]
            mood = (
                "Wonder and luminous revelation"
                if any(w in para_text.lower() for w in ("awe", "astonishment", "starlight", "map", "parted"))
                else ("Tense mystery and quiet resolve" if any(w in para_text.lower() for w in ("storm", "grimly", "accused", "defensively", "mist")) else "Atmospheric literary drama")
            )

            short_beat = para_text.split(".")[0].strip() + "."
            scene_title = f"{chapter.title.split(':')[-1].strip()} — Moment {s_idx + 1}"
            cinematic_prompt = (
                f"Cinematic book illustration for '{book_title}', {chapter.title}. "
                f"Setting: {loc_name}. "
                f"Narrative action: {para_text[:340]} "
                f"Characters featured: {char_specs}. "
                f"Camera & composition: {camera}, subject head orientation {pose.value.replace('_', ' ')}. "
                f"Lighting: {lighting}. Mood: {mood}. "
                f"Style: {style_bible.art_direction}. Palette: {style_bible.color_palette}. "
                f"Medium: {style_bible.texture_and_medium}. Strictly no text, captions, or watermarks."
            )

            scenes.append(
                SceneIllustration(
                    scene_id=f"ch{chapter.index + 1}_sc{s_idx + 1}",
                    chapter_index=chapter.index,
                    after_paragraph_index=p_idx,
                    title=scene_title,
                    caption=short_beat[:180],
                    narrative_beat=para_text[:320],
                    character_ids=cids,
                    location_name=loc_name,
                    target_pose=pose,
                    camera_angle=camera,
                    lighting=lighting,
                    mood=mood,
                    temporary_character_states={
                        c.character_id: f"Reacting in {mood.lower()}, {pose.value.replace('_', ' ')} angle"
                        for c in active_chars
                    },
                    cinematic_prompt=cinematic_prompt,
                )
            )
        return scenes
