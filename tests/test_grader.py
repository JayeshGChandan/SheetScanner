"""Round-trip tests: generate a sheet, fill known bubbles, grade, assert.

This is the project's core correctness proof -- it needs no scanner or sample image.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from omr.config import load_exam_config
from omr.geometry import bubble_center
from omr.grader import (
    AMBIGUOUS, BLANK, CORRECT, MULTIPLE, WRONG,
    grade_image, grade_warped,
)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "exam_example.yaml"


@pytest.fixture
def cfg():
    return load_exam_config(CONFIG)


@pytest.fixture
def blank_sheet(cfg):
    from omr.sheet_generator import generate_sheet
    return generate_sheet(cfg, student_id="S999")


def fill(sheet, cfg, q, choice, ratio=1.0):
    """Darken a bubble. ratio<1 fills a smaller inner disc (partial mark)."""
    cx, cy = bubble_center(cfg, q, choice)
    r = max(1, int((cfg.layout.bubble_radius - 2) * ratio))
    cv2.circle(sheet, (cx, cy), r, (0, 0, 0), -1)


def test_all_correct_scores_100(cfg, blank_sheet):
    for q, ans in enumerate(cfg.answer_key):
        fill(blank_sheet, cfg, q, ans)
    result = grade_warped(blank_sheet, cfg)
    assert result.score == 100.0
    assert all(r.status == CORRECT for r in result.results)


def test_mixed_statuses(cfg, blank_sheet):
    key = cfg.answer_key
    fill(blank_sheet, cfg, 0, key[0])                       # correct
    wrong = (key[1] + 1) % cfg.choices_per_q
    fill(blank_sheet, cfg, 1, wrong)                        # wrong
    # q2 left blank
    fill(blank_sheet, cfg, 3, 0)                            # multiple-marked
    fill(blank_sheet, cfg, 3, 1)
    fill(blank_sheet, cfg, 4, key[4])                       # correct

    result = grade_warped(blank_sheet, cfg)
    statuses = [r.status for r in result.results]
    assert statuses[0] == CORRECT
    assert statuses[1] == WRONG
    assert statuses[2] == BLANK
    assert statuses[3] == MULTIPLE
    assert statuses[4] == CORRECT
    assert result.num_correct == 2
    # blank + multiple should be flagged for review
    assert {r.index for r in result.flagged} == {2, 3}


@pytest.mark.parametrize("ratios, correct, expected, selected", [
    ([0.0, 0.9, 0.0, 0.0, 0.0], 1, CORRECT, 1),    # clean correct mark
    ([0.9, 0.0, 0.0, 0.0, 0.0], 1, WRONG, 0),      # clean wrong mark
    ([0.0, 0.0, 0.0, 0.0, 0.0], 1, BLANK, None),   # nothing marked
    ([0.0, 0.8, 0.7, 0.0, 0.0], 1, MULTIPLE, None),# two over threshold
    ([0.0, 0.50, 0.41, 0.0, 0.0], 1, AMBIGUOUS, 1),# one over, runner-up too close
])
def test_classify_logic(cfg, ratios, correct, expected, selected):
    from omr.grader import _classify
    qr = _classify(ratios, correct, cfg)
    assert qr.status == expected
    assert qr.selected == selected


def test_grade_image_via_aruco(cfg, blank_sheet):
    # full pipeline: detector (ArUco warp) + grader, on a flat generated sheet
    for q, ans in enumerate(cfg.answer_key):
        fill(blank_sheet, cfg, q, ans)
    result = grade_image(blank_sheet, cfg, student_id="S999")
    assert result.warp_method == "aruco"
    assert result.score == 100.0
    assert result.student_id == "S999"
