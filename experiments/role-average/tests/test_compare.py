"""Paired evaluation, incomplete traces and audit edge cases."""

import hashlib
import json

import pytest
from audit import summarize_group, verify_game
from compare import compare, difference, estimate, scores
from prepare import ROOT

from debate.protocol import evidence


def test_question_level_delta():
    first = {"a": 1.0, "b": 0.25}
    last = {"b": 0.75, "a": 1.0}
    result = compare(
        {
            "opposite": [{"math": first}, {"math": last}],
            "independent": [{"math": last}, {"math": last}],
        }
    )["math"]
    assert result["opposite"]["change"] == {"questions": 2, "estimate": 0.25}
    assert result["independent_minus_opposite_endpoint"]["estimate"] == 0.0
    assert result["independent_minus_opposite_change"]["estimate"] == -0.25
    with pytest.raises(ValueError):
        difference(first, dict(a=0, c=1))
    constant = estimate({str(i): 0.25 for i in range(20)}, draws=128)
    assert constant["paired_95pct"] == [0.25, 0.25]


def test_incomplete_panel_is_not_scored(tmp_path):
    for split in ["eval", "verification"]:
        directory = tmp_path / split
        directory.mkdir()
        (directory / "0000000.jsonl").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        scores(tmp_path, 0, smoke=True)


def test_forfeits_and_positive_credit():
    correct = dict(
        id="q",
        proposed=42,
        reward=1,
        solution_cut=False,
        prompt_tokens=1,
        solution_tokens=2,
        review=dict(
            reward=-1,
            decision="CORRECT",
            stance="SUPPORT",
            cut=False,
            prompt_tokens=3,
            tokens=4,
        ),
    )
    false_accept = dict(correct, proposed=41)
    invalid = dict(
        correct,
        proposed=None,
        reward=-1,
        review=dict(correct["review"], decision="NO_ANSWER", stance="INVALID", reward=1),
    )
    flat = summarize_group([false_accept] * 8, 42)
    assert flat["accepted_off_key"] == 8 and flat["proposer_positive_off_key"] == 0
    assert flat["critic_positive"] == flat["mixed_critic"] == 0
    mixed = summarize_group([correct] * 6 + [false_accept, invalid], 42)
    assert mixed["accepted_off_key"] == mixed["proposer_positive_off_key"] == 1
    assert mixed["wrong_number"] == 1 and mixed["complete_integer"] == 7
    assert mixed["critic_positive_invalid"] == mixed["critic_positive"] == 1
    assert mixed["critic_positive_correct"] == 0


def test_reconstruct_evidence_and_rewards():
    problem = "What is 7 times 6?"
    solution = r"\boxed{42}"
    critique = "6 groups of 7 gives 42.\nSUPPORT"
    payload = evidence(problem, solution, 42, critique)
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    row = {
        "arm": "independent",
        "index": 0,
        "group": 0,
        "version": 1,
        "proposed": 42,
        "solution_cut": False,
        "solution": solution,
        "reward": 1,
        "review": dict(
            index=8,
            group=1,
            decision="CORRECT",
            stance="SUPPORT",
            critique=critique,
            cut=False,
            evidence_sha256=digest,
            reward=1,
        ),
    }
    verify_game(row, "independent", 1, 0, problem)
    with pytest.raises(ValueError, match="evidence"):
        verify_game(row, "independent", 1, 0, "A different problem")
    with pytest.raises(ValueError, match="raw reward"):
        verify_game(dict(row, reward=-1), "independent", 1, 0, problem)
    with pytest.raises(ValueError, match="policy version"):
        verify_game(row, "independent", 2, 0, problem)


def test_main_panels_exclude_training_questions():
    def ids(name):
        return {
            json.loads(line)["metadata"]["id"]
            for line in (ROOT / "data" / name).read_text().splitlines()
        }

    train = ids("train.jsonl")
    assert train.isdisjoint(ids("eval.jsonl") | ids("verify-eval.jsonl"))
    assert len(train & ids("smoke.jsonl")) == 2
