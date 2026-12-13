# Book Me Up — Technical Research, Critical Evaluation & Architecture

## 1. Executive Summary

**Book Me Up** is a native Windows 11 application that converts text-only books (`.txt`, `.md`, `.epub`, `.pdf`) into cinematically illustrated editions with zero manual intervention:

> **Upload a book → Discover its characters → Read an immersive illustrated edition.**

This document captures the pre-implementation engineering research across reference-conditioned image generation, facial geometry analysis, 3D parametric face modeling, non-human character consistency, automated verification, and cost-controlled linear orchestration.

---

## 2. Critical Evaluation: GPT Image & Geometry-Aware Character Caching

### 2.1 Can GPT Image Directly Interpret Numerical Facial Geometry?

**No.** OpenAI's GPT Image models (`gpt-image-1`, `gpt-image-1.5`, and newer variants accessed via `client.images.generate` and `client.images.edit`) condition on **input pixels (reference images)** and **natural-language prompts**. They do not expose latent cross-attention hooks, FLAME shape parameter channels (`β ∈ ℝ^100`), or ControlNet spatial conditioning tensors.

Prompting GPT Image with raw decimals (e.g., `"fWHR=1.84, jaw_to_cheek=0.79"`) does not enforce metric geometry and wastes context tokens.

### 2.2 Where Geometry-Aware Character Identity Caching Delivers Real Value

Rather than forcing numerical coordinates into text prompts, geometry-aware caching is high-leverage across **four concrete control points** compatible with the GPT Image API:

1. **Immutable Canonical Anchor Pinning (Anti-Drift Root):**
   - Inspired by *StoryDiffusion*'s consistent anchoring and *Story2Board*'s Latent Panel Anchoring, each recurring character receives **one canonical neutral studio portrait** before any scene is generated.
   - Every scene generation passes this original canonical portrait as `Image 1` (or labeled character slot) via `client.images.edit(..., input_fidelity="high")` with explicit semantic role binding in the prompt.
   - **Critical rule:** Never chain scene $N$ strictly off scene $N-1$'s output without the canonical anchor; sequential chaining causes compounding identity drift across 20+ chapters.

2. **Pose-Bucketed Visual Reference Selection (Intelligent Cache Growth):**
   - Each verified character appearance is computationally analyzed for head orientation `(yaw, pitch, roll)` and mapped into discrete viewing buckets: `frontal`, `three_quarter_left`, `three_quarter_right`, `profile_left`, `profile_right`, `high_angle`, `low_angle`.
   - When Nemotron directs a later scene requiring a three-quarter profile, the cache supplies **both** the immutable canonical portrait (identity lock) and the closest verified cached angle (perspective guide) — eliminating redundant turnaround API calls while preventing out-of-distribution angle hallucination.
   - Only high-confidence verified crops can enter or replace a pose bucket; the canonical anchor is immutable.

3. **Geometry-to-Language Anatomical Translation (Reinforced Text Anchoring):**
   - Normalized facial geometry ratios (fWHR, jaw-to-cheek taper, eye spacing, eye aspect ratio, nose proportion, lower-third chin ratio) are deterministically translated into concise, consistent qualitative anatomical descriptors (e.g., *"oval face, defined tapered jawline, wide-set almond eyes, straight medium nose"*) stored as **permanent identity traits**, strictly separated from **temporary scene traits** (expression, pose, attire, lighting, injuries).

4. **Two-Tier Post-Generation Verification & Targeted Repair:**
   - **Tier 1 (Local Computational CV — \$0 cost, <150ms):** Compares generated character crops against the canonical identity using Procrustes-aligned landmark geometry, pose-compensated invariant ratios, expression-masked distance (ignoring mouth opening/smile shifts), body proportion checks, and perceptual/HOG appearance embeddings.
   - **Tier 2 (Nemotron Vision-Language Semantic Check):** Triggered selectively for borderline CV scores, non-human characters, or multi-character narrative checks (`nvidia/nemotron-3.5-super-vl-120b-a12b` or configured NIM VL model). Outputs structured defect diagnoses to guide at most 1–2 targeted retries, avoiding runaway API spend.

### 2.3 Why Synthetic Wireframe / 3D-Mesh Pose Rendering Was Rejected

Converting facial landmarks into synthetic wireframe sketches or clay 3D head renders to feed into GPT Image without a ControlNet channel introduces **domain bleed**: GPT Image often copies wireframe lines or plastic 3D shading into the cinematic illustration. Real verified illustrated crops from the character's pose-bucket cache have **zero domain gap** and preserve both artistic medium and facial structure.

---

## 3. Adaptation of Academic Story-Visualization Research

| Research Project | Core Mechanism (Open Weights) | Practical Adaptation for Closed-API GPT Image |
|---|---|---|
| **StoryDiffusion** | Consistent Self-Attention across panel batches | Book-wide **Visual Style Bible** + shared immutable **Canonical Character Anchors** across all chapters |
| **Story2Board** | LLM Director + Latent Panel Anchoring + RAVM | **Nemotron Narrative Director** emitting structured beat lists + explicit `Image N` role bindings + canonical pinning |
| **StoryMaker** | Multi-character layout & wardrobe separation | Separate **Permanent Identity Spec** vs. **Temporary Scene State**; composite labeled reference boards when >2 characters appear |
| **InstantID** | InsightFace identity embedding injection | Local identity embedding & facial geometry verification + pose-aware reference retrieval |
| **ControlNet** | OpenPose / Depth spatial conditioning | **Pose-bucketed reference selection** + explicit Nemotron camera framing, lens, lighting, and gaze choreography |

---

## 4. Library Evaluation Matrix (Native Windows 11, Python 3.13, 4 GB VRAM)

| Library | License | Native Windows 11 + Py 3.13 | Compute / VRAM | Decision & Rationale |
|---|---|---|---|---|
| **MediaPipe Face Landmarker** | Apache 2.0 | Conditional (`0.10.x` wheels historically capped at Py 3.12; newer releases adding 3.13) | CPU, ~25ms/img | **Supported as Priority Backend #1** when installed (478 landmarks, 52 ARKit blendshapes, 4×4 pose matrix). Never hard-required to prevent Py 3.13 install breakage. |
| **MediaPipe Pose Landmarker** | Apache 2.0 | Same as above | CPU, ~30ms/img | **Supported alongside Face Landmarker** for shoulder/torso/limb proportion invariants. |
| **OpenCV (`opencv-contrib-python`)** | Apache 2.0 | Official Py 3.13 Windows wheels | CPU, ~15ms/img | **Recommended Backend #2**: `FaceDetectorYN` (YuNet), `FacemarkLBF`, `FaceRecognizerSF` (SFace cosine identity), `solvePnP` head pose, LAB color & affine alignment. |
| **NumPy** | BSD-3 | Native (installed `2.4.2`) | CPU | **Core dependency** for vector math, ratio extraction, histograms, and cosine metrics. |
| **SciPy** | BSD-3 | Native (installed `1.17.0`) | CPU | **Core dependency** for Procrustes shape alignment, Wasserstein palette distance, and similarity metrics. |
| **Pillow** | HPND | Native (installed `12.1.1`) | CPU | **Core dependency** for portrait cropping, labeled multi-character reference sheets, WebP/PNG encoding, and PDF prep. |
| **scikit-image** | BSD-3 | Native (installed `0.25.2`) | CPU | **Core dependency** powering HOG structural descriptors, LAB color space, and zero-external-weight Backend #3 fallback. |
| **DECA** | Non-commercial research | **Broken natively** (needs legacy PyTorch ~1.12 + PyTorch3D C++/CUDA build; docs advise WSL2) | High GPU VRAM | **REJECTED.** Incompatible with native Windows 11 + Py 3.13 + commercial/general licensing; GPT Image cannot ingest FLAME vectors. |
| **FLAME** | Strict non-commercial (MPI-IS gated) | Asset-only (requires manual license registration) | N/A | **REJECTED.** Non-commercial license restriction and low ROI over pose-compensated 2.5D landmarks + neural embeddings. |
| **EMOCA** | Non-commercial research | **Broken natively** (built atop DECA + PyTorch3D) | High GPU VRAM | **REJECTED.** Same Windows/PyTorch3D/license blockers; ARKit blendshapes or expression-masked landmark distances solve expression decoupling cleanly on CPU. |

### Resulting 3-Tier Pluggable Geometry Backend

`app/services/geometry_engine.py` automatically detects the strongest available native backend at runtime:
1. **Tier A (`mediapipe`)**: MediaPipe Tasks `FaceLandmarker` + `PoseLandmarker` (if installed + `.task` models present).
2. **Tier B (`opencv`)**: OpenCV `FaceDetectorYN` / Haar + `FacemarkLBF` + `solvePnP` + `FaceRecognizerSF` (if `cv2` is installed).
3. **Tier C (`scientific_cv`)**: Pure `NumPy` + `SciPy` + `scikit-image` + `Pillow` salient-face geometry, bilateral yaw/pitch estimator, body-silhouette ratio analyzer, LAB color Earth Mover's signature, and HOG structural embedding — guaranteeing **100% out-of-the-box execution on native Windows 11 + Python 3.13** with zero WSL or fragile C++ builds.

---

## 5. Non-Human Fictional Character Consistency

For non-human characters (dragons, robots, animals, spirits, aliens), human facial landmarks do not apply. The pipeline branches automatically when `character.is_human == False`:

1. **Canonical Multi-Angle Anchor:** Generates a clear full-form canonical character study highlighting silhouette, markings, color palette, and distinguishing appendages.
2. **Structural + Chromatic + Semantic Fingerprinting (CLIP/DINOv2 Principle):**
   - Extracts a **multi-scale HOG spatial-structure vector** (analogous to DINOv2's patch-level structural integrity) + **CIELAB dominant color palette distribution** (Earth Mover's / Wasserstein distance) + **aspect/silhouette proportion ratios**.
   - If optional local ONNX CLIP/DINOv2 models are present, fuses normalized visual embeddings into the similarity vector.
   - Pairs computational verification with **Nemotron VL semantic verification** to confirm species anatomy, markings, and proportions.

---

## 6. Linear System Architecture

```text
[Page 1: Upload Book (.txt/.md/.epub/.pdf)]
        │
        ▼
[1. BookParser] ──► Verbatim Chapters & Paragraph Indexing (zero text mutation)
        │
        ▼
[2. Nemotron Director — Whole-Book Pass]
        ├── Book Title, Author, Spoiler-Safe Overview
        ├── Global Visual Style Bible
        ├── World & Environment Anchors
        └── Recurring Characters (Permanent Identity vs. Temporary Traits, is_human)
        │
        ▼
[3. Canonical Character Forge + Geometry-Aware Cache]
        ├── GPT Image: 1 Canonical Portrait per recurring character
        ├── GeometryEngine: Extract permanent facial/body/non-human signature
        └── CharacterIdentityCache: Store immutable canonical + pose buckets
        │  (Page 2 live updates automatically as portraits complete)
        ▼
[4. Nemotron Director — Per-Chapter Scene Selection]
        └── Selects high-impact moments anchored to exact paragraph indices
            with cinematic prompts, camera angles, target poses, lighting
        │
        ▼
[5. Scene Generation + Verification + Cache Growth Loop]
        ├── Retrieve Canonical Anchor + Best Pose-Bucket Reference(s)
        ├── Compose Labeled Reference Board (if >2 characters)
        ├── GPT Image `images.edit` (`input_fidelity="high"`)
        ├── Tier 1 CV Verification + Optional Tier 2 Nemotron VL Check
        ├── Selective Guided Retry (capped at max_retries=1 to control cost)
        └── Admit High-Confidence Crop into Pose Bucket Cache (canonical immutable)
        │
        ▼
[6. Illustrated Reader (Page 3) + One-Click ReportLab PDF Export]
```

### Cost & Credential Safety Architecture
- **Credentials:** Loaded via `python-dotenv` with `override=False`, preserving existing Windows environment variables (`OPENAI_API_KEY`, `NVIDIA_API_KEY`) without ever logging or exposing keys to the browser.
- **Cost Guard:** Every book run tracks exact estimated USD spend (`CostTracker`), enforces a configurable `MAX_BOOK_COST_USD` ceiling, and defaults safely to `offline_demo` mode when keys are absent or live billing is not explicitly enabled — guaranteeing zero unauthorized API charges.
