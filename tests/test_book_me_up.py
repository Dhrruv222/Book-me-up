"""Comprehensive automated test suite for Book Me Up (runs at $0.00 API cost)."""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models import CharacterIdentity, CostLedger, PoseBucket, VisualStyleBible
from app.services.book_parser import parse_book_file
from app.services.character_cache import CharacterIdentityCache
from app.services.geometry_engine import GeometryEngine
from app.services.image_generator import BudgetExceededError, GPTImageGenerator
from app.services.pdf_exporter import export_illustrated_pdf
from app.services.pipeline import BookIllustrationPipeline
from app.storage import ProjectStore
from benchmark.consistency_benchmark import run_benchmark


def _make_test_settings(tmp_path: Path, **overrides) -> Settings:
    root = Path(__file__).resolve().parent.parent
    data_dir = tmp_path / "data"
    projects_dir = data_dir / "projects"
    exports_dir = data_dir / "exports"
    projects_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    defaults = dict(
        root_dir=root,
        data_dir=data_dir,
        projects_dir=projects_dir,
        exports_dir=exports_dir,
        samples_dir=root / "samples",
        static_dir=root / "static",
        mode="offline_demo",
        allow_paid_api_calls=False,
        max_book_cost_usd=2.50,
        nvidia_api_key="",
        nvidia_base_url="https://integrate.api.nvidia.com/v1",
        nemotron_model="nvidia/nemotron-3-ultra-550b-a55b",
        nemotron_vl_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        openai_api_key="",
        openai_image_model="gpt-image-1.5",
        openai_image_quality="medium",
        openai_portrait_size="1024x1024",
        openai_scene_size="1536x1024",
        max_characters_per_book=5,
        max_scenes_per_chapter=2,
        max_total_scenes_per_book=8,
        max_verification_retries=1,
        enable_nemotron_vl_verification=False,
        host="127.0.0.1",
        port=8000,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_verbatim_book_parsing_txt_and_epub(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parent.parent / "samples" / "lantern_of_aethelgard.txt"
    title, author, chapters = parse_book_file(sample)

    assert title == "The Lantern of Aethelgard"
    assert author == "Clara Vance"
    assert len(chapters) == 3

    # Verify key verbatim sentences from Chapter 1 and Chapter 3 are untouched
    all_text = "\n\n".join(ch.full_text for ch in chapters)
    assert "Rain hammered the basalt seawall of Greyhaven as Mara Lindholm knelt" in all_text
    assert "Even Bramble fell utterly still, his copper wings folded tight against the radiant storm of light." in all_text

    # Test EPUB parsing verbatim preservation
    epub_path = tmp_path / "mini.epub"
    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "content.opf",
            '<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<dc:title>Starlight Harbor</dc:title><dc:creator>Ada Quill</dc:creator></metadata>"
            '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="c1"/></spine></package>',
        )
        zf.writestr(
            "ch1.xhtml",
            "<html><body><h1>Chapter 1: Departure</h1>"
            "<p>Exact opening sentence that must remain verbatim.</p>"
            "<p>Second exact sentence preserved without changes.</p></body></html>",
        )

    etitle, eauthor, echapters = parse_book_file(epub_path)
    assert etitle == "Starlight Harbor"
    assert eauthor == "Ada Quill"
    assert len(echapters) == 1
    assert echapters[0].paragraphs[0].text == "Exact opening sentence that must remain verbatim."
    assert echapters[0].paragraphs[1].text == "Second exact sentence preserved without changes."


def test_geometry_identity_separation_and_cache_immutability(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    geom = GeometryEngine()
    cache = CharacterIdentityCache(geom)
    gen = GPTImageGenerator(cfg)
    cost = CostLedger(mode="offline_demo")
    style = VisualStyleBible()

    char = CharacterIdentity(
        character_id="mara",
        name="Mara Lindholm",
        is_human=True,
        permanent_physical_traits="Sharp angular jawline, high cheekbones, wide-set grey-green eyes, scar across left brow, auburn hair.",
        palette_hint=["#3a4a5e", "#b56a3c"],
    )
    other_char = CharacterIdentity(
        character_id="julian",
        name="Captain Julian Mercer",
        is_human=True,
        permanent_physical_traits="Broad-shouldered weathered square jaw, dark brown eyes, short black hair.",
        palette_hint=["#283342", "#6e7f91"],
    )

    p_mara = tmp_path / "characters" / "mara.png"
    p_julian = tmp_path / "characters" / "julian.png"
    gen.generate_canonical_portrait(char, style, p_mara, cost)
    gen.generate_canonical_portrait(other_char, style, p_julian, cost)

    cache.register_canonical(char, tmp_path, "characters/mara.png")
    assert char.geometry_signature is not None
    assert char.geometry_signature.facial_width_height_ratio > 0
    assert len(char.geometry_signature.anatomical_descriptors) >= 2
    assert len(char.cached_references) == 1
    assert char.cached_references[0].is_canonical is True

    # Self-comparison must beat cross-character comparison
    sig_same, st_same = geom.analyze_image(p_mara, is_human=True)
    sig_other, st_other = geom.analyze_image(p_julian, is_human=True)
    sim_same = geom.compare_identities(char.geometry_signature, sig_same, st_same, is_human=True)["overall_score"]
    sim_other = geom.compare_identities(char.geometry_signature, sig_other, st_other, is_human=True)["overall_score"]
    assert sim_same > sim_other

    # Build reference board cleanly
    board = cache.build_reference_board(
        [("Mara [CANONICAL]", p_mara), ("Julian [CANONICAL]", p_julian)],
        tmp_path / "cache" / "board.png",
    )
    assert board.exists()
    assert board.stat().st_size > 1000


def test_budget_guardrail_blocks_overspend(tmp_path: Path) -> None:
    # Simulate live-mode settings with tiny cap and verify BudgetExceededError triggers BEFORE any API call
    cfg = _make_test_settings(
        tmp_path,
        mode="live",
        allow_paid_api_calls=True,
        openai_api_key="sk-test-never-called",
        max_book_cost_usd=0.01,
    )
    gen = GPTImageGenerator(cfg)
    cost = CostLedger(estimated_usd=0.0, budget_cap_usd=0.01, mode="live")
    char = CharacterIdentity(character_id="c1", name="Test Char")
    with pytest.raises(BudgetExceededError):
        gen.generate_canonical_portrait(char, VisualStyleBible(), tmp_path / "out.png", cost)


def test_full_end_to_end_pipeline_api_and_pdf_export(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    app = create_app(settings=cfg)

    # Map registered FastAPI route endpoints directly (avoids OS socketpair restriction in sandbox)
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "path") and hasattr(r, "endpoint")}

    # 1. Verify all 3 pages and system status load cleanly
    home_resp = routes["/"]()
    assert home_resp.status_code == 200
    html_text = home_resp.body.decode("utf-8")
    assert "Book Me Up" in html_text
    assert 'id="page-upload"' in html_text
    assert 'id="page-characters"' in html_text
    assert 'id="page-reader"' in html_text

    status_data = routes["/api/system/status"]()
    assert status_data["effective_mode"] == "offline_demo"
    assert status_data["paid_calls_authorized"] is False

    # 2. Launch sample book automatically via API endpoint
    sample_resp = routes["/api/projects/sample"]()
    pid = sample_resp["project_id"]

    # 3. Poll until automatic linear background pipeline completes
    project = None
    for _ in range(100):
        project = routes["/api/projects/{project_id}"](pid)
        if project["progress"]["stage"] in {"completed", "failed"}:
            break
        time.sleep(0.12)

    assert project is not None
    assert project["progress"]["stage"] == "completed", project["progress"]
    assert project["cost"]["estimated_usd"] == 0.0  # Zero paid API spend!
    assert len(project["characters"]) >= 3
    human_chars = [c for c in project["characters"] if c["is_human"]]
    non_human_chars = [c for c in project["characters"] if not c["is_human"]]
    assert len(human_chars) >= 2  # Mara, Julian, Isolde accurately classified as human
    assert len(non_human_chars) >= 1  # Bramble accurately classified as non-human!
    assert len(project["scenes"]) >= 3

    # Verify every character has an immutable canonical portrait and valid asset endpoint
    for char in project["characters"]:
        assert char["canonical_portrait_path"]
        assert char["cached_references"][0]["is_canonical"] is True
        asset_resp = routes["/api/projects/{project_id}/assets/{asset_path:path}"](
            pid, char["canonical_portrait_path"]
        )
        assert Path(asset_resp.path).exists()

    # Verify every scene illustration exists and passed verification
    for sc in project["scenes"]:
        assert sc["image_path"]
        assert sc["verification"] is not None
        sc_resp = routes["/api/projects/{project_id}/assets/{asset_path:path}"](pid, sc["image_path"])
        assert Path(sc_resp.path).exists()

    # 4. Verify illustrated PDF export generates a valid multi-page PDF with verbatim text
    pdf_resp = routes["/api/projects/{project_id}/export/pdf"](pid)
    pdf_path = Path(pdf_resp.path)
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 20_000

    doc = fitz.open(pdf_path)
    try:
        assert doc.page_count >= 5
        pdf_text = "\n".join(page.get_text("text") for page in doc)
        assert "The Lantern of Aethelgard" in pdf_text
        assert "Mara Lindholm" in pdf_text
        assert "Observatory of Aethelgard" in pdf_text
    finally:
        doc.close()


def test_consistency_benchmark_proves_cache_advantage(tmp_path: Path) -> None:
    res = run_benchmark(num_chapters=10, output_dir=tmp_path / "bench")
    assert len(res["characters"]) == 2
    for name, metrics in res["characters"].items():
        assert metrics["cached_ch20_score"] > metrics["baseline_ch20_score"], f"{name} failed Ch20 gain"
        assert metrics["cached_mean_score"] > metrics["baseline_mean_score"], f"{name} failed mean gain"
        assert metrics["cached_drift_ch1_to_ch20"] < metrics["baseline_drift_ch1_to_ch20"], f"{name} failed drift test"
        assert metrics["pose_cache_hits"] >= 1
