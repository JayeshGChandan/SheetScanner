import textwrap
from pathlib import Path

import pytest

from omr.config import ConfigError, load_exam_config


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "exam.yaml"
    p.write_text(textwrap.dedent(body))
    return p


def test_loads_example_config():
    cfg = load_exam_config(Path(__file__).resolve().parents[1] / "config" / "exam_example.yaml")
    assert cfg.num_questions == 5
    assert cfg.choices_per_q == 5
    # letters B, E, A, D, B -> 0-based indices
    assert cfg.answer_key == [1, 4, 0, 3, 1]
    assert cfg.choice_letters == ["A", "B", "C", "D", "E"]


def test_accepts_integer_keys(tmp_path):
    cfg = load_exam_config(_write(tmp_path, """
        num_questions: 3
        choices_per_q: 4
        answer_key: [0, 3, 2]
    """))
    assert cfg.answer_key == [0, 3, 2]


def test_rejects_key_length_mismatch(tmp_path):
    with pytest.raises(ConfigError, match="answer_key has"):
        load_exam_config(_write(tmp_path, """
            num_questions: 3
            choices_per_q: 4
            answer_key: [0, 1]
        """))


def test_rejects_out_of_range_answer(tmp_path):
    with pytest.raises(ConfigError, match="out of range"):
        load_exam_config(_write(tmp_path, """
            num_questions: 2
            choices_per_q: 4
            answer_key: [0, E]
        """))


def test_rejects_missing_field(tmp_path):
    with pytest.raises(ConfigError, match="answer_key"):
        load_exam_config(_write(tmp_path, """
            num_questions: 2
            choices_per_q: 4
        """))
