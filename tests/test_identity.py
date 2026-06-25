from pathlib import Path

from omr.config import load_exam_config
from omr.identity import read_identity
from omr.sheet_generator import generate_sheet

CONFIG = Path(__file__).resolve().parents[1] / "config" / "exam_example.yaml"


def test_reads_student_and_exam_from_qr():
    cfg = load_exam_config(CONFIG)
    sheet = generate_sheet(cfg, student_id="S042")
    ident = read_identity(sheet)
    assert ident.student_id == "S042"
    assert ident.exam_id == "EXAM-101"


def test_missing_qr_returns_empty_identity():
    import numpy as np
    blank = np.full((400, 400, 3), 255, dtype=np.uint8)
    ident = read_identity(blank)
    assert ident.student_id is None
