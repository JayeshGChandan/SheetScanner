# SheetScanner — Automated OMR Test Grader

An end-to-end optical-mark-recognition (OMR) system that **generates** printable
bubble-sheet exams, **grades** them from a scan or phone photo, and produces
**per-student results plus item-analysis statistics** — exposed through a CLI and a
Streamlit web app.

![Graded sheet](assets/graded_demo.png)

*Green = correct answer · Red = student's wrong choice · Yellow = flagged for review (blank / multiple-marked).*

## What it does

1. **Generate** answer sheets (`omr/sheet_generator.py`) with four corner **ArUco
   markers** (for a reliable perspective warp) and a **QR code** encoding the student/exam id.
2. **Detect & warp** (`omr/detector.py`) — recover a perfect top-down view from a
   skewed photo using the ArUco markers, falling back to classic contour detection.
3. **Grade** (`omr/grader.py`) — measure each bubble's *fill ratio* and classify every
   question as `CORRECT`, `WRONG`, `BLANK`, `MULTIPLE`, or `AMBIGUOUS`.
4. **Identify** (`omr/identity.py`) — decode the QR to tie each result to a student.
5. **Analyse** (`omr/analytics.py`) — emit `results.csv`, per-question difficulty &
   distractor analysis, and a score-distribution histogram.

## How this differs from the original

This project began as a fork of the classic
[PyImageSearch bubble-sheet tutorial](https://pyimagesearch.com/2016/10/03/bubble-sheet-multiple-choice-scanner-and-test-grader-using-omr-python-and-opencv/),
which is a single notebook that grades one hard-coded 5-question image. The original
notebook is preserved in [`notebooks/`](notebooks/) for reference. Key changes:

| Original tutorial | This project |
|---|---|
| Picks the darkest bubble — **silently mis-grades blanks & double-marks** | Fill-ratio thresholds → explicit `BLANK` / `MULTIPLE` / `AMBIGUOUS` flags |
| Hard-coded 5-question answer key | YAML exam config (any size), validated |
| Grades a single image via GUI `imshow` | Batch-grades a folder → CSV + item analysis; CLI **and** web app |
| Corner detection crashes if the paper contour isn't found | ArUco-marker warp (robust to skew) with contour fallback |
| No notion of *who* the sheet belongs to | QR-encoded student id |
| No evaluation | Self-contained accuracy harness (`scripts/evaluate.py`) |

## Results

`scripts/evaluate.py` generates sheets with known random answers (incl. blanks and
double-marks), grades them, and compares against ground truth:

| Condition | Sheets located | Per-question accuracy | Blank/multiple recall |
|---|---|---|---|
| Flat | 200 / 200 | 100.0% | 100.0% |
| Distorted (simulated perspective + noise) | 200 / 200 | 100.0% | 100.0% |

> Note: "distorted" applies a synthetic perspective warp and Gaussian noise to imitate a
> phone photo; it is not a substitute for a real-camera test set, but it exercises the
> ArUco-based rectification path end-to-end.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) make a printable sheet (ArUco markers + QR for student S001)
python cli.py generate --config config/exam_example.yaml --id S001

# 2) grade a single image or a whole folder
python cli.py grade --input data/samples --config config/exam_example.yaml --out data/output

# 3) web app
streamlit run app/streamlit_app.py

# 4) reproduce the evaluation
python scripts/evaluate.py --n 200 --distort
```

## Exam configuration

Exams are plain YAML ([`config/exam_example.yaml`](config/exam_example.yaml)):

```yaml
exam_id: EXAM-101
num_questions: 5
choices_per_q: 5
answer_key: [B, E, A, D, B]   # letters or 0-based ints
fill_threshold: 0.45          # min filled ratio to count a bubble as marked
ambiguity_margin: 0.12        # flag AMBIGUOUS if top-2 bubbles are this close
layout: { ... }               # bubble/marker geometry (px)
```

## Project structure

```
omr/
  config.py            exam config loading + validation
  geometry.py          single source of truth for bubble & marker coordinates
  sheet_generator.py   printable sheet: ArUco markers + QR + bubble grid
  detector.py          ArUco warp (contour fallback); reuses notebook transforms
  identity.py          QR student-id decode (OpenCV, no zbar dependency)
  grader.py            fill-ratio scoring + blank/multiple/ambiguous + annotation
  analytics.py         results.csv + item analysis + score histogram
app/streamlit_app.py   upload → graded results + CSV download
cli.py                 `generate` / `grade` commands
scripts/evaluate.py    self-contained accuracy harness
tests/                 config, grader (round-trip), identity
notebooks/             original PyImageSearch fork, kept for reference
```

## Testing

```bash
pytest          # 15 tests: config validation, classification logic, round-trip grading, QR
```

## Limitations / future work

- Single-column layout; multi-column sheets would need layout extension in `geometry.py`.
- Evaluation distortion is synthetic — a real photographed test set is the natural next step.
- A learned filled/empty classifier could replace the fill-ratio heuristic for noisy scans.
