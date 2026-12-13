"""Linear, predictable, zero-manual-intervention Book Me Up pipeline orchestrator."""

from __future__ import annotations

import threading
import traceback
from pathlib import Path

from app.config import Settings
from app.models import (
    BookProject,
    CharacterIdentity,
    CostLedger,
    PipelineProgress,
    PipelineStage,
    SceneIllustration,
    utc_now_iso,
)
from app.services.book_parser import parse_book_file
from app.services.character_cache import CharacterIdentityCache
from app.services.geometry_engine import GeometryEngine
from app.services.image_generator import BudgetExceededError, GPTImageGenerator
from app.services.nemotron_director import NemotronDirector
from app.services.verifier import IllustrationVerifier
from app.storage import ProjectStore


class BookIllustrationPipeline:
    """Executes the linear end-to-end book illustration pipeline automatically."""

    def __init__(self, settings: Settings, store: ProjectStore) -> None:
        self.settings = settings
        self.store = store
        self.geometry = GeometryEngine()
        self.cache = CharacterIdentityCache(self.geometry)
        self.director = NemotronDirector(settings)
        self.generator = GPTImageGenerator(settings)
        self.verifier = IllustrationVerifier(self.geometry, self.director)

    def create_and_start_project(
        self,
        project_id: str,
        source_file_path: Path,
        original_filename: str,
        run_async: bool = True,
    ) -> BookProject:
        """Parse book immediately (verbatim), persist project, and launch linear processing."""
        title, author, chapters = parse_book_file(source_file_path, original_filename=original_filename)
        project = BookProject(
            project_id=project_id,
            source_filename=original_filename,
            title=title,
            author=author,
            chapters=chapters,
            cv_backend_active=self.geometry.backend_name,
            cost=CostLedger(
                estimated_usd=0.0,
                budget_cap_usd=self.settings.max_book_cost_usd,
                mode=self.settings.effective_mode,
            ),
            progress=PipelineProgress(
                stage=PipelineStage.ANALYZING_BOOK,
                percent=8,
                message="Reading the entire book to understand characters, world, and timeline...",
            ),
        )
        self.store.save(project)

        if run_async:
            worker = threading.Thread(
                target=self.run_project,
                args=(project_id,),
                name=f"book-pipeline-{project_id}",
                daemon=True,
            )
            worker.start()
        else:
            self.run_project(project_id)

        return self.store.load(project_id) or project

    def _update_progress(
        self,
        project: BookProject,
        stage: PipelineStage,
        percent: int,
        message: str,
        error: str | None = None,
    ) -> None:
        project.progress.stage = stage
        project.progress.percent = max(0, min(100, percent))
        project.progress.message = message
        project.progress.characters_completed = sum(
            1 for c in project.characters if c.canonical_portrait_path
        )
        project.progress.characters_total = len(project.characters)
        project.progress.scenes_completed = sum(
            1 for s in project.scenes if s.status in {"verified", "accepted_with_warning"}
        )
        project.progress.scenes_total = len(project.scenes)
        project.progress.updated_at = utc_now_iso()
        if error is not None:
            project.progress.error = error
        self.store.save(project)

    def run_project(self, project_id: str) -> BookProject:
        """Run all linear pipeline stages automatically without user intervention."""
        project = self.store.load(project_id)
        if project is None:
            raise ValueError(f"Project '{project_id}' not found.")

        project_dir = self.store.project_dir(project_id)

        try:
            # ------------------------------------------------------------------
            # Stage 1: Whole-Book Narrative Intelligence (Nemotron)
            # ------------------------------------------------------------------
            self._update_progress(
                project,
                PipelineStage.ANALYZING_BOOK,
                12,
                "Nemotron is reading the complete book, mapping characters, relationships, and settings...",
            )
            analysis = self.director.analyze_book(
                title=project.title,
                author=project.author,
                chapters=project.chapters,
                cost=project.cost,
            )
            project.title = analysis["title"]
            project.author = analysis["author"]
            project.spoiler_safe_overview = analysis["spoiler_safe_overview"]
            project.world_overview = analysis["world_overview"]
            project.timeline_summary = analysis["timeline_summary"]
            project.relationships_summary = analysis["relationships_summary"]
            project.style_bible = analysis["style_bible"]
            project.locations = analysis["locations"]
            project.characters = analysis["characters"]
            self.store.save(project)

            # ------------------------------------------------------------------
            # Stage 2: Canonical Character Identity Creation & Geometry Caching
            # (MUST finish before any scene illustration is generated!)
            # ------------------------------------------------------------------
            total_chars = max(1, len(project.characters))
            self._update_progress(
                project,
                PipelineStage.GENERATING_CHARACTERS,
                22,
                f"Establishing permanent visual identities for {len(project.characters)} recurring characters...",
            )
            for idx, character in enumerate(project.characters):
                rel_path = f"characters/{character.character_id}_canonical.png"
                abs_path = project_dir / rel_path
                try:
                    self.generator.generate_canonical_portrait(
                        character=character,
                        style_bible=project.style_bible,
                        output_path=abs_path,
                        cost=project.cost,
                    )
                    self.cache.register_canonical(
                        character=character,
                        project_dir=project_dir,
                        relative_portrait_path=rel_path,
                    )
                except BudgetExceededError as exc:
                    project.metadata["budget_notice"] = str(exc)
                    break

                pct = 22 + int(((idx + 1) / total_chars) * 26)
                self._update_progress(
                    project,
                    PipelineStage.GENERATING_CHARACTERS,
                    pct,
                    f"Cached canonical identity & facial geometry for {character.name} ({idx + 1}/{total_chars})...",
                )

            # ------------------------------------------------------------------
            # Stage 3: Per-Chapter Scene Selection & Cinematic Prompt Direction
            # ------------------------------------------------------------------
            self._update_progress(
                project,
                PipelineStage.SELECTING_SCENES,
                50,
                "Directing cinematic scenes chapter by chapter...",
            )
            selected_scenes: list[SceneIllustration] = []
            remaining_scene_budget = self.settings.max_total_scenes_per_book

            for ch in project.chapters:
                if remaining_scene_budget <= 0:
                    break
                ch_limit = min(self.settings.max_scenes_per_chapter, remaining_scene_budget)
                ch_scenes = self.director.direct_chapter_scenes(
                    chapter=ch,
                    book_title=project.title,
                    world_overview=project.world_overview,
                    style_bible=project.style_bible,
                    characters=project.characters,
                    locations=project.locations,
                    max_scenes=ch_limit,
                    cost=project.cost,
                )
                selected_scenes.extend(ch_scenes)
                remaining_scene_budget -= len(ch_scenes)

            project.scenes = selected_scenes
            self.store.save(project)

            # ------------------------------------------------------------------
            # Stage 4: Reference-Conditioned Scene Generation + Verification + Cache Growth
            # ------------------------------------------------------------------
            char_map: dict[str, CharacterIdentity] = {c.character_id: c for c in project.characters}
            total_scenes = max(1, len(project.scenes))
            self._update_progress(
                project,
                PipelineStage.ILLUSTRATING_SCENES,
                58,
                f"Illustrating {len(project.scenes)} cinematic scenes with persistent character anchors...",
            )

            for idx, scene in enumerate(project.scenes):
                scene.status = "generating"
                self.store.save(project)

                featured_chars = [char_map[cid] for cid in scene.character_ids if cid in char_map]
                chars_with_refs = []
                total_ref_count = 0

                for char in featured_chars[:3]:
                    refs, cache_hit = self.cache.retrieve_references(
                        character=char,
                        target_pose=scene.target_pose,
                        max_refs=2,
                    )
                    if cache_hit:
                        project.cost.cache_hits += 1
                    abs_pairs = [
                        (r, project_dir / r.image_path)
                        for r in refs
                        if (project_dir / r.image_path).exists()
                    ]
                    chars_with_refs.append((char, abs_pairs))
                    total_ref_count += len(abs_pairs)

                # Compose a clean labeled multi-character reference sheet when >3 individual refs are present
                board_path: Path | None = None
                if total_ref_count > 3:
                    labeled = []
                    for c, pairs in chars_with_refs:
                        for r, p in pairs:
                            tag = "CANONICAL" if r.is_canonical else r.pose_bucket.value.upper()
                            labeled.append((f"{c.name} [{tag}]", p))
                    if labeled:
                        board_path = self.cache.build_reference_board(
                            labeled_images=labeled[:6],
                            output_path=project_dir / "cache" / f"{scene.scene_id}_ref_board.png",
                        )

                scene_rel_path = f"scenes/{scene.scene_id}.png"
                scene_abs_path = project_dir / scene_rel_path
                repair_guidance = ""
                best_report = None
                best_region_pairs = []

                try:
                    for attempt in range(self.settings.max_verification_retries + 1):
                        _, used_ref_ids = self.generator.generate_scene_illustration(
                            scene=scene,
                            characters_with_refs=chars_with_refs,
                            style_bible=project.style_bible,
                            output_path=scene_abs_path,
                            cost=project.cost,
                            board_path=board_path,
                            repair_guidance=repair_guidance,
                            is_retry=(attempt > 0),
                        )
                        scene.references_used = used_ref_ids
                        scene.retries_used = attempt

                        report, region_pairs = self.verifier.verify_scene(
                            scene=scene,
                            scene_image_path=scene_abs_path,
                            characters=featured_chars,
                            project_dir=project_dir,
                            cost=project.cost,
                        )
                        best_report = report
                        best_region_pairs = region_pairs
                        if report.passed:
                            break
                        repair_guidance = report.repair_guidance

                    scene.image_path = scene_rel_path
                    scene.verification = best_report
                    scene.status = (
                        "verified"
                        if (best_report is None or best_report.passed)
                        else "accepted_with_warning"
                    )

                    # Grow the pose-bucket cache intelligently from high-confidence verified scenes
                    if best_report is not None and best_report.overall_score >= 0.72:
                        for char, region in best_region_pairs:
                            char_score = best_report.per_character_scores.get(
                                char.character_id, best_report.overall_score
                            )
                            self.cache.admit_verified_view(
                                character=char,
                                project_dir=project_dir,
                                scene_image_path=scene_abs_path,
                                scene_id=scene.scene_id,
                                verification_score=char_score,
                                region_hint=region,
                            )

                except BudgetExceededError as exc:
                    scene.status = "failed"
                    project.metadata["budget_notice"] = str(exc)
                    self.store.save(project)
                    break

                pct = 58 + int(((idx + 1) / total_scenes) * 40)
                self._update_progress(
                    project,
                    PipelineStage.ILLUSTRATING_SCENES,
                    pct,
                    f"Illustrated & verified scene {idx + 1}/{total_scenes}: {scene.title}",
                )

            # ------------------------------------------------------------------
            # Stage 5: Finalize
            # ------------------------------------------------------------------
            verified_scores = [
                s.verification.overall_score
                for s in project.scenes
                if s.verification is not None
            ]
            project.metadata["mean_consistency_score"] = (
                round(sum(verified_scores) / len(verified_scores), 4) if verified_scores else 1.0
            )
            project.metadata["total_cached_views"] = sum(
                len(c.cached_references) for c in project.characters
            )

            self._update_progress(
                project,
                PipelineStage.COMPLETED,
                100,
                "Your illustrated edition is ready to read and download as PDF.",
            )
            return project

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            project.metadata["traceback"] = traceback.format_exc()[-1500:]
            self._update_progress(
                project,
                PipelineStage.FAILED,
                project.progress.percent,
                f"Processing interrupted: {err_msg}",
                error=err_msg,
            )
            return project
