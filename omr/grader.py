"""Grade a warped OMR sheet.

Because the detector returns a canonical top-down page, we know exactly where every
bubble is (geometry.bubble_center) and sample it directly -- no fragile contour
matching needed. For each bubble we measure a *fill ratio* (dark pixels inside the
bubble / bubble area) and classify each question as:

  CORRECT / WRONG   -- exactly one bubble clearly filled
  BLANK             -- no bubble filled
  MULTIPLE          -- two or more bubbles filled
  AMBIGUOUS         -- one bubble filled but a runner-up is too close to be sure

This fixes the original tutorial's silent "darkest bubble always wins" behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .config import ExamConfig
from .detector import locate_and_warp
from .geometry import bubble_center

# Question statuses
CORRECT = "CORRECT"
WRONG = "WRONG"
BLANK = "BLANK"
MULTIPLE = "MULTIPLE"
AMBIGUOUS = "AMBIGUOUS"

# Statuses that a human should review rather than trust.
REVIEW_STATUSES = {BLANK, MULTIPLE, AMBIGUOUS}

# Fraction of the printed bubble radius we sample, to stay inside the printed ring.
_SAMPLE_RADIUS_FRAC = 0.75


@dataclass
class QuestionResult:
    index: int                       # 0-based question number
    selected: Optional[int]          # chosen choice index, or None
    correct_answer: int
    status: str
    fill_ratios: List[float] = field(default_factory=list)

    @property
    def is_correct(self) -> bool:
        return self.status == CORRECT

    @property
    def needs_review(self) -> bool:
        return self.status in REVIEW_STATUSES


@dataclass
class SheetResult:
    results: List[QuestionResult]
    student_id: Optional[str] = None
    warp_method: str = ""

    @property
    def num_correct(self) -> int:
        return sum(r.is_correct for r in self.results)

    @property
    def score(self) -> float:
        if not self.results:
            return 0.0
        return 100.0 * self.num_correct / len(self.results)

    @property
    def flagged(self) -> List[QuestionResult]:
        return [r for r in self.results if r.needs_review]


def _fill_ratio(thresh: np.ndarray, center, radius: int) -> float:
    """Fraction of pixels inside the bubble that are marked (white in `thresh`)."""
    mask = np.zeros(thresh.shape, dtype="uint8")
    cv2.circle(mask, (int(center[0]), int(center[1])), radius, 255, -1)
    area = cv2.countNonZero(mask)
    if area == 0:
        return 0.0
    marked = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
    return marked / float(area)


def _classify(ratios: List[float], correct: int, cfg: ExamConfig) -> QuestionResult:
    filled = [i for i, r in enumerate(ratios) if r >= cfg.fill_threshold]
    order = sorted(range(len(ratios)), key=lambda i: ratios[i], reverse=True)
    top1 = ratios[order[0]]
    top2 = ratios[order[1]] if len(ratios) > 1 else 0.0

    if len(filled) == 0:
        status, selected = BLANK, None
    elif len(filled) >= 2:
        status, selected = MULTIPLE, None
    elif (top1 - top2) < cfg.ambiguity_margin:
        status, selected = AMBIGUOUS, filled[0]
    else:
        selected = filled[0]
        status = CORRECT if selected == correct else WRONG

    return QuestionResult(
        index=-1, selected=selected, correct_answer=correct,
        status=status, fill_ratios=ratios,
    )


def grade_warped(warped: np.ndarray, cfg: ExamConfig, warp_method: str = "") -> SheetResult:
    """Grade an already-warped canonical page."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    radius = max(1, int(cfg.layout.bubble_radius * _SAMPLE_RADIUS_FRAC))

    results: List[QuestionResult] = []
    for q in range(cfg.num_questions):
        ratios = [
            _fill_ratio(thresh, bubble_center(cfg, q, c), radius)
            for c in range(cfg.choices_per_q)
        ]
        qr = _classify(ratios, cfg.answer_key[q], cfg)
        qr.index = q
        results.append(qr)

    return SheetResult(results=results, warp_method=warp_method)


def grade_image(image: np.ndarray, cfg: ExamConfig, student_id: Optional[str] = None) -> SheetResult:
    """Locate, warp and grade a raw sheet image."""
    warp = locate_and_warp(image, cfg)
    result = grade_warped(warp.warped, cfg, warp_method=warp.method)
    result.student_id = student_id
    return result


# --- annotation -------------------------------------------------------------
_GREEN = (0, 170, 0)
_RED = (0, 0, 255)
_YELLOW = (0, 200, 255)


def annotate(warped: np.ndarray, result: SheetResult, cfg: ExamConfig) -> np.ndarray:
    """Draw grading feedback on a copy of the warped page."""
    out = warped.copy() if warped.ndim == 3 else cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    r = cfg.layout.bubble_radius

    for qr in result.results:
        # always mark the correct answer in green
        cx, cy = bubble_center(cfg, qr.index, qr.correct_answer)
        cv2.circle(out, (cx, cy), r + 3, _GREEN, 2)

        if qr.status == WRONG and qr.selected is not None:
            sx, sy = bubble_center(cfg, qr.index, qr.selected)
            cv2.circle(out, (sx, sy), r + 3, _RED, 2)
        elif qr.needs_review:
            # flag the row for human review, to the right of the last bubble
            fx = cfg.layout.margin_left + cfg.choices_per_q * cfg.layout.choice_spacing
            cv2.putText(out, qr.status, (fx, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, _YELLOW, 2)

    cv2.putText(out, f"Score: {result.score:.1f}%", (cfg.layout.page_width - 260, 218),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, _RED, 2)
    return out
