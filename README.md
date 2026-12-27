# Short Video QA Pipeline

An offline Python pipeline that renders vertical short-video variants for several sample accounts and checks every render before it can be handed to a person for approval. It lays out the source clip (hook text on top, creator cam, gameplay), applies a color grade and loudness normalization, writes per-account captions, and runs a set of QA gates: a cinematic-clean quality gate, a profanity bleep check, a nudity and suggestive-content gate, and a caption guard. A render that fails any gate is blocked. A render that passes every gate ends as a `pending_approval` plan that needs a signed human approval file. The pipeline never posts, schedules or uploads anything.

The sample topic is GTA 6. All sample media is generated (drawn shapes and a cartoon face, no real footage or people), and all creator names (`Nova Plays`, `Harbor Plays`, `Pixel Pilot` and others) and account names (`sample_clips_ig`, `@sample_shorts_yt` and others) are fictional sample data.

- Live demo (static record of the QA gates on sample data): https://imatejada1989-pixel.github.io/short-video-qa-pipeline/

## What it does

- Detects the source layout: full-width top cam, top picture-in-picture, bottom picture-in-picture, or letterboxed with no cam. A cam is never invented.
- Renders one variant per account at 1080x1920, 30 fps, with the account's own hook font and color, the shared Miami Vice grade (`luts/miami_vice_s35.cube`) and two-pass loudness normalization to about -14 LUFS.
- Applies a content policy: only the stream (gameplay and the creator's own cam) and the stream chat may appear. Browser chrome, player controls and other computer UI are rejected.
- Generates deterministic per-account captions, titles and hashtags, with creator credit.
- Runs the cinematic-clean quality gate: resolution, fps, duration, bitrates, loudness, clipping, silence, black and frozen frames, sharpness, hook legibility, letterbox, cam position, color grade and watermark corners. A passing render gets a sidecar file with its sha256.
- Checks that profanity has been bleeped.
- Runs the nudity gate: NudeNet 640m on a frame every 0.5 s, a stricter rule for the first second (the thumbnail), a skin-ratio signal and a caption word list. `BLOCK` and `REVIEW` both stop the file. If the scan cannot run, the gate fails closed and the file is refused.
- Runs the caption guard: no clip or sequence numbers, no stream timestamps, no file references, local paths or file-host URLs, and no wording likely to trip platform moderation. Hashtag caps and the YouTube title shape are checked too.
- Builds a schedule plan in `pending_approval` state with platform posting caps, and refuses the dry-run dispatch check unless an approval file signed by the owner matches the plan's sha256.

## How it works

```
source clip
  -> render per-account variant (layout, hook, grade, loudness, bleep)
  -> cinematic-clean quality gate
  -> bleep check
  -> nudity gate (fails closed)
  -> caption guard
  -> BLOCKED, or READY_FOR_HUMAN_APPROVAL (pending_approval plan)
  -> signed human approval
  -> dry-run dispatch check (nothing is posted)
```

The flow is specified in [`flow.tla`](flow.tla) (TLA+ sketch, checked with TLC) and [`flow.mmd`](flow.mmd) (Mermaid statechart). The safety, liveness and security checks are listed in [`INVARIANTS.md`](INVARIANTS.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `pipeline_v2/` | Accounts and render profiles, layout detection, content policy, rendering, captions, planner, quality gate and CLI |
| `gates/nudity_gate.py` | Nudity and suggestive-content gate (CLI and module) |
| `caption_guard.py` | Caption, title and comment checks |
| `hooks/comment_builder.py` | Follow-up comment builder with its own checks |
| `luts/` | `miami_vice_s35.cube`, the LUT used by every account, and the generator script that creates it |
| `samples/` | `make_sample_media.py` generates the fictional sample media in `samples/media/`; sample schedule and hooks plan (sample data) |
| `scene_notes.json`, `scene_auto.json` | Sample scene-specific caption lines keyed by fictional clip names (sample data) |
| `tests/` | Test suite and `run_all.py` |
| `flow.tla`, `flow.cfg`, `flow.mmd`, `INVARIANTS.md` | Flow specification, TLC config, statechart and invariants |
| `docs/index.html` | Static demo page for GitHub Pages (sample data) |

## Setup

Requirements: Python 3.10 or newer, and `ffmpeg` and `ffprobe` on the PATH.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install numpy pillow nudenet onnxruntime opencv-python-headless
pip install faster-whisper   # optional, used for word-level transcripts
python3 samples/make_sample_media.py
```

`make_sample_media.py` writes the layout frames. The synthetic source clip `samples/media/sample_source_novaplays_top_cam.mp4` is generated on first use by the tests.

## Model setup

The nudity gate uses the NudeNet 640m model, which is not included in this repository (about 104 MB). Download `640m.onnx` from the NudeNet releases (https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.onnx), put it at `pipeline_v2/models/640m.onnx`, or point `NUDENET_MODEL_PATH` at it:

```bash
mkdir -p pipeline_v2/models
curl -L -o pipeline_v2/models/640m.onnx https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.onnx
export NUDENET_MODEL_PATH="$PWD/pipeline_v2/models/640m.onnx"
```

The model used to verify this repository has sha256 `04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb`.

Without the model, the nudity gate fails closed: scans return an error (exit code 3) and delivery checks refuse the file. Tests that need a real scan check this fail-closed behavior instead of passing.

## How to run

```bash
# Preview the six account captions for a clip name
python3 -m pipeline_v2.cli captions novaplays-146-00h27m39s-0206.mp4

# Render the per-account variants of the sample clip
python3 -m pipeline_v2.cli render samples/media/sample_source_novaplays_top_cam.mp4 --out-dir renders

# Scan a render with the nudity gate
python3 gates/nudity_gate.py scan renders/sample_source_novaplays_top_cam__sample_clips_ig.mp4 --json

# Build and validate a pending_approval plan
python3 -m pipeline_v2.cli plan samples/media/sample_source_novaplays_top_cam.mp4 --out plan.json
python3 -m pipeline_v2.cli validate-plan plan.json
```

Recording an approval (`record-approval`) and the dry-run check (`check-gate`) are separate steps for the owner. Neither one posts anything.

## How to test

```bash
python3 tests/run_all.py
```

The suite renders the sample clip at production settings, so a full run takes about 15 minutes. Test artifacts are written to `tests/outputs/` and are not part of the repository.

To check the flow model (needs Java and `tla2tools.jar`):

```bash
java -cp tla2tools.jar tlc2.TLC -deadlock -config flow.cfg flow.tla
```

## Sample data

All sample media, captions, scene notes, schedules, creator names and account handles in this repository are fictional sample data. No client data, real footage or real account data is included.

## Licenses and third-party notices

- The Miami Vice LUTs in `luts/` are generated by `luts/generate_miami_vice_lut.py` in this repository.
- NudeNet (https://github.com/notAI-tech/NudeNet) is a separate dependency and is not bundled. The PyPI package metadata lists the MIT license; the license file in the NudeNet GitHub repository is the GNU Affero General Public License v3.0. Check the upstream terms before redistributing the library or the 640m model.
- Fonts named in the render profiles (Anton, Bebas Neue, Montserrat, Inter, DejaVu Sans, Liberation Sans) are resolved from the system and are not bundled.
- `ffmpeg` is called as an external program and is not bundled.

## Author

Ymairis Tejada
