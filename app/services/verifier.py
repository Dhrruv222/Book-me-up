"""Two-Tier Automatic Image Consistency Verifier.

Tier 1 (Local Computational CV — $0.00 cost):
  Evaluates pose-compensated facial geometry, body proportions, and chromatic/structural
  appearance against each character's immutable canonical identity.

Tier 2 (Nemotron Vision-Language — Selective / Live Mode):
  Evaluates narrative accuracy, artistic cohesion, non-human anatomy, and borderline cases,
  producing targeted repair guidance if a single guided retry is warranted.
"""

from __future__ import annotations

from pathlib import Path

from app.models import (
    CharacterIdentity,
    CostLedger,
    SceneIllustration,
    VerificationReport,
)
from app.services.geometry_engine import GeometryEngine
from app.services.nemotron_director import NemotronDirector


class IllustrationVerifier:
    """Automatic consistency checker with pose/expression tolerance and selective regeneration."""

    PASS_THRESHOLD = 0.66
    VL_BORDERLINE_UPPER = 0.80

    def __init__(self, geometry_engine: GeometryEngine, director: NemotronDirector) -> None:
        self.geometry = geometry_engine
        self.director = director

    @staticmethod
    def _character_region_hints(num_chars: int) -> list[tuple[float, float, float, float]]:
        """Expected horizontal spatial regions for 1, 2, or 3 featured characters."""
        if num_chars <= 1:
            return [(0.12, 0.04, 0.76, 0.92)]
        if num_chars == 2:
            return [(0.02, 0.04, 0.50, 0.92), (0.48, 0.04, 0.50, 0.92)]
        return [
            (0.0, 0.04, 0.36, 0.92),
            (0.32, 0.04, 0.36, 0.92),
            (0.64, 0.04, 0.36, 0.92),
        ]

    def verify_scene(
        self,
        scene: SceneIllustration,
        scene_image_path: Path,
        characters: list[CharacterIdentity],
        project_dir: Path,
        cost: CostLedger,
    ) -> tuple[VerificationReport, list[tuple[CharacterIdentity, tuple[float, float, float, float]]]]:
        """Compare generated scene illustration against canonical character identities."""
        if not characters:
            return (
                VerificationReport(
                    passed=True,
                    overall_score=0.90,
                    geometry_score=0.90,
                    appearance_score=0.90,
                    proportion_score=0.90,
                    verifier_backend=self.geometry.backend_name,
                ),
                [],
            )

        hints = self._character_region_hints(len(characters))
        geom_scores: list[float] = []
        app_scores: list[float] = []
        prop_scores: list[float] = []
        overall_scores: list[float] = []
        per_char: dict[str, float] = {}
        issues: list[str] = []
        guidance_parts: list[str] = []
        region_pairs: list[tuple[CharacterIdentity, tuple[float, float, float, float]]] = []

        for idx, char in enumerate(characters[:3]):
            region = hints[min(idx, len(hints) - 1)]
            region_pairs.append((char, region))
            if char.geometry_signature is None:
                continue

            cand_sig, cand_state = self.geometry.analyze_image(
                scene_image_path, is_human=char.is_human, region_hint=region
            )
            comp = self.geometry.compare_identities(
                canonical_sig=char.geometry_signature,
                candidate_sig=cand_sig,
                candidate_state=cand_state,
                is_human=char.is_human,
            )
            score = float(comp["overall_score"])
            per_char[char.character_id] = round(score, 4)
            overall_scores.append(score)
            geom_scores.append(float(comp["geometry_score"]))
            app_scores.append(float(comp["appearance_score"]))
            prop_scores.append(float(comp["proportion_score"]))

            if score < self.PASS_THRESHOLD:
                issues.append(
                    f"{char.name} identity drift detected (score={score:.2f}, "
                    f"geom={comp['geometry_score']:.2f}, app={comp['appearance_score']:.2f})"
                )
                anat = ", ".join(char.geometry_signature.anatomical_descriptors) or char.permanent_physical_traits[:90]
                guidance_parts.append(
                    f"Restore {char.name}'s exact canonical identity ({anat}; {', '.join(char.distinguishing_features[:3])})."
                )

        mean_overall = sum(overall_scores) / len(overall_scores) if overall_scores else 0.85
        mean_geom = sum(geom_scores) / len(geom_scores) if geom_scores else 0.85
        mean_app = sum(app_scores) / len(app_scores) if app_scores else 0.85
        mean_prop = sum(prop_scores) / len(prop_scores) if prop_scores else 0.85

        # Tier 2: Nemotron Vision-Language check (only when live VL enabled & score is borderline or non-human present)
        vl_narrative_score: float | None = None
        has_non_human = any(not c.is_human for c in characters)
        should_call_vl = has_non_human or (mean_overall < self.VL_BORDERLINE_UPPER)
        if should_call_vl:
            ref_pairs = [
                (c, project_dir / c.canonical_portrait_path)
                for c in characters[:3]
                if c.canonical_portrait_path and (project_dir / c.canonical_portrait_path).exists()
            ]
            vl_result = self.director.verify_scene_with_vl(scene, scene_image_path, ref_pairs, cost)
            if vl_result is not None:
                vl_id = float(vl_result.get("identity_score", mean_overall))
                vl_narrative_score = round(float(vl_result.get("narrative_score", 0.85)), 4)
                mean_overall = 0.55 * mean_overall + 0.45 * vl_id
                for vl_issue in vl_result.get("issues") or []:
                    if vl_issue:
                        issues.append(f"VL: {vl_issue}")
                if vl_result.get("repair_guidance"):
                    guidance_parts.append(str(vl_result["repair_guidance"]))

        passed = (mean_overall >= self.PASS_THRESHOLD) and not any(
            v < (self.PASS_THRESHOLD - 0.08) for v in per_char.values()
        )

        report = VerificationReport(
            passed=passed,
            overall_score=round(mean_overall, 4),
            geometry_score=round(mean_geom, 4),
            appearance_score=round(mean_app, 4),
            proportion_score=round(mean_prop, 4),
            vl_narrative_score=vl_narrative_score,
            pose_adjusted=True,
            issues=issues,
            repair_guidance=" ".join(guidance_parts).strip(),
            per_character_scores=per_char,
            verifier_backend=self.geometry.backend_name,
        )
        return report, region_pairs
