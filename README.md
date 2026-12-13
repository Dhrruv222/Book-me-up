# Book Me Up — Automated Cinematic Book Illustration

Transform text-only books (`.txt`, `.md`, `.epub`, `.pdf`) into cinematically illustrated reading editions with zero manual prompt editing, character approvals, or scene selection.

**Upload a book → Discover its characters → Read an immersive illustrated edition.**

## Highlights

- **Verbatim Narrative Preservation:** Original book prose is never shortened, rewritten, or altered; illustrations anchor cleanly between paragraphs.
- **Linear, Zero-Intervention Pipeline:**
  1. **NVIDIA Nemotron** reads the entire book (characters, relationships, timeline, world, spoiler-safe overview, and global style bible).
  2. **OpenAI GPT Image** establishes a permanent canonical portrait for every recurring character *before* any scene is illustrated.
  3. **Geometry-Aware Character Identity Caching** extracts permanent facial/structural invariants separated from temporary pose, expression, and lighting, pins the immutable canonical anchor, and grows a pose-bucketed visual cache as verified angles are created.
  4. **Nemotron** directs chapter-by-chapter scenes with rich cinematic prompts; **GPT Image (`images.edit`, `input_fidelity="high"`)** renders scenes conditioned on canonical + pose-matched character references.
  5. **Two-Tier Automatic Verification** (local computational CV + optional Nemotron VL semantic check) catches identity drift and performs at most one guided retry while respecting hard per-book USD cost limits.
- **Native Windows 11 (No WSL):** Runs natively on Windows 11 + Python 3.13 with a 3-tier pluggable CV backend (`MediaPipe` → `OpenCV` → `NumPy/SciPy/scikit-image`).
- **Three-Page Editorial Interface:** Upload → Characters & Context → Illustrated Reader (with reading themes, chapter navigation, lightbox, and one-click Illustrated PDF export).

## Quick Start (Native Windows 11)

```powershell
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt

# 2. Launch the server (defaults safely to free offline_demo mode — $0.00 API spend)
python run.py
```

Open `http://127.0.0.1:8000` in your browser, upload any `.txt`/`.md`/`.epub`/`.pdf` book, or click **Illustrate Sample Book**.

## Enabling Live NVIDIA Nemotron & OpenAI GPT Image APIs

Existing Windows environment variables (`NVIDIA_API_KEY`, `OPENAI_API_KEY`) are always preserved. To enable paid live generation explicitly:

1. Copy `.env.example` to `.env`.
2. Ensure `NVIDIA_API_KEY` and `OPENAI_API_KEY` are set (either in Windows environment variables or `.env`).
3. Set `BOOK_ME_UP_MODE=live`, `ALLOW_PAID_API_CALLS=true`, and your preferred `MAX_BOOK_COST_USD` cap.

## Testing & Consistency A/B Benchmark

```powershell
# Run full automated test suite ($0.00 API cost)
pytest -v

# Run 20-chapter character consistency benchmark (With vs. Without Geometry-Aware Caching)
python benchmark/consistency_benchmark.py
```

See [docs/RESEARCH_AND_ARCHITECTURE.md](docs/RESEARCH_AND_ARCHITECTURE.md) for the complete technical evaluation of GPT Image conditioning, MediaPipe/OpenCV/DECA/FLAME/EMOCA trade-offs, non-human character consistency, and architecture design.
