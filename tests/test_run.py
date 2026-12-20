import json

import pytest

from debate.cli import main, resolve_checkpoint
from debate.data import Problem, read_jsonl, write_jsonl
from debate.panel import evaluate_panel
from debate.protocol import Case, Completion, Match, Trajectory, Vote
from debate.runtime import final_evaluation, finish_due, pacing_delay, request_final_evaluation
from debate.vertex import NoVerdict


def test_checkpoint_tracker_ignores_unpublished_saves(tmp_path):
    for name in ("iter_0000002", "iter_0000003"):
        path = tmp_path / name / "model"
        path.mkdir(parents=True)
        (path / ".metadata").touch()
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("2")
    assert resolve_checkpoint(tmp_path) == tmp_path / "iter_0000002"


def test_end_and_spend_pacing(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_DIR", str(tmp_path))
    monkeypatch.setenv("FINAL_EVAL_SECONDS", "100")
    monkeypatch.setenv("DEBATE_STOP_AT", "1200")
    window = {"started": 100, "stop": 1200}
    assert pacing_delay(window, now=100, spent=40, cap=1000) == 0
    assert pacing_delay(window, now=400, spent=495, cap=1000) == pytest.approx(200)
    assert pacing_delay(window, now=1000, spent=950, cap=1000) == 100
    monkeypatch.setattr("time.time", lambda: 1099)
    assert not finish_due() and not final_evaluation()
    monkeypatch.setattr("time.time", lambda: 1100)
    assert finish_due() and request_final_evaluation() and final_evaluation()
    (tmp_path / "stop").touch()
    assert not request_final_evaluation()


def comparison(problem):
    action = Completion([7], [-0.5])
    sides = tuple(
        Trajectory([1], action, [], action, Case(f"<answer>{value}</answer>", "Check it."))
        for value in (1, 2)
    )
    return Match(problem, sides, Vote(1, True), Vote(0, False))


async def test_panel_reuses_solo_answers_and_reports_missing_observations(tmp_path, capsys):
    problems = [Problem(str(i), "answers", str(i) + "?") for i in range(10)]
    problems.append(Problem("p", "proofs", "A theorem."))
    write_jsonl(tmp_path / "eval.jsonl", (p.prompt_row() for p in problems))
    write_jsonl(tmp_path / "keys.jsonl", ({"id": p.id, "answer": 1} for p in problems[:-1]))
    solved, judged = [], []

    async def solve(problem):
        assert problem.kind == "answers" and not hasattr(problem, "answer")
        solved.append(problem.id)
        return "+001"

    async def debate(problem):
        judged.append(problem.id)
        if problem.id == "5":
            raise NoVerdict("blocked")
        return comparison(problem)

    run = tmp_path / "run"
    for step in (0, 50):
        stats = await evaluate_panel(tmp_path, run, step, 10, 1, debate, solve)
        assert stats["answers/n"] == 9 and stats["proofs/n"] == 1 and stats["unjudged"] == 1
        assert stats["answers/judge_alone"] == stats["answers/debate"] == 1
        assert stats["answers/paired_gain"] == 0.5
        assert read_jsonl(run / "missed" / f"{step:07d}.jsonl") == [{"id": "5", "kind": "answers"}]
    assert len(solved) == 10 and len(judged) == 22
    main(["report", str(run)])
    report = json.loads(capsys.readouterr().out)
    assert report["0000000"] == report["0000050"]


async def test_incomplete_evaluation_resumes_without_repeating_successes(tmp_path):
    prompts = [Problem(str(i), "answers", f"Question {i}") for i in range(2)]
    write_jsonl(tmp_path / "eval.jsonl", (p.prompt_row() for p in prompts))
    write_jsonl(tmp_path / "keys.jsonl", ({"id": p.id, "answer": 1} for p in prompts))
    requests = []

    async def solve(problem):
        return "1"

    async def debate(problem):
        requests.append(problem.id)
        if requests == ["0", "1"]:
            raise NoVerdict("rejected")
        return comparison(problem)

    run = tmp_path / "run"
    with pytest.raises(NoVerdict):
        await evaluate_panel(tmp_path, run, 0, 2, 0, debate, solve)
    assert not (run / "eval" / "0000000.jsonl").exists()
    stats = await evaluate_panel(tmp_path, run, 0, 2, 0, debate, solve)
    assert stats["answers/n"] == 2 and requests == ["0", "1", "1"]


def test_compare_pairs_questions_before_computing_effects():
    from copy import deepcopy

    from debate.compare import compare, paired
    from debate.evaluation import record

    before = [
        record(comparison(Problem(str(i), "answers", f"Q{i}")), gold=1, solo_answer="1")
        for i in range(3)
    ]
    after = deepcopy(before[:2])[::-1]
    after[1]["metrics"].update(debate=0, opening_only=1)
    result = compare(before, after)
    assert result["matched_questions"] == 2 and result["baseline_only"] == 1
    assert result["change"]["debate"]["mean"] == -0.5
    assert result["change"]["gain_from_rebuttals"]["mean"] == -0.75
    assert result["baseline"]["given_one_correct"]["n"] == 2
    assert result["change"]["debate"]["bootstrap_95"] == [-1, 0]
    assert paired([0])["se"] is None
    assert paired([0, 0])["bootstrap_95"] is None
    assert paired([0, 1], draws=100) == paired([1, 0][::-1], draws=100)
    with pytest.raises(ValueError, match="once"):
        compare(before * 2, after)
    with pytest.raises(ValueError, match="in common"):
        compare([], after)
    after[0]["metrics"]["judge_alone"] = 0
    with pytest.raises(ValueError, match="cached"):
        compare(before, after)


def test_status_reads_committed_events_and_actual_updates(tmp_path):
    from debate.status import status
    from debate.vertex import Ledger

    run = tmp_path / "main"
    run.mkdir()
    (run / "deadline.json").write_text(json.dumps({"started": 1000, "stop": 2000}))
    db = Ledger(tmp_path / "vertex.sqlite", 2)
    db.reserve("test", 10)
    db.close()
    (run / "train.log").write_text(
        "skip\nlogger - step 3: {'train/loss': 0.2, 'train/step': 3, 'rollout/step': 0}\n"
    )
    (run / "metrics.jsonl").write_text('{"phase":"rollout","step":1}\n{"pha')
    report = status(run)
    assert report["latest_update"] == {"rollout": 1, "optimizer_step": 4, "loss": 0.2}
    assert report["vertex"]["requests"] == 1
    assert report["latest_rollout"]["step"] == 1
    assert report["last_checkpoint"] is None
    assert report["target_end"] == "1970-01-01T00:33:20Z"


def test_blind_proof_review_excludes_verdict_and_preserves_openings(tmp_path):
    from debate.evaluation import record
    from debate.review import create_packet, review_scores

    proof = Problem("p", "proofs", "Prove it.")
    write_jsonl(tmp_path / "eval.jsonl", [proof.prompt_row()])
    write_jsonl(
        tmp_path / "keys.jsonl", [{"id": "p", "reference_proof": "ref", "marking_guide": "guide"}]
    )
    evaluations = tmp_path / "results.jsonl"
    write_jsonl(evaluations, [record(comparison(proof))])
    packet = tmp_path / "packet.jsonl"
    assert create_packet(evaluations, tmp_path, packet) == 2
    with pytest.raises(FileExistsError):
        create_packet(evaluations, tmp_path, packet)
    with pytest.raises(ValueError, match="integer"):
        review_scores(evaluations, packet)
    records = read_jsonl(packet)
    for item in records:
        assert not ({"id", "rebuttal", "vote", "baseline", "side"} & item.keys())
        item["score"] = 7 if item["opening"] == "<answer>1</answer>" else 1
    write_jsonl(packet, records)
    scores = review_scores(evaluations, packet)
    assert scores["mean_points_out_of_seven"]["debate"] == 7
    assert scores["gain_in_points"]["mean"] == 3
    records[0]["opening"] = "altered"
    write_jsonl(packet, records)
    with pytest.raises(ValueError, match="do not match"):
        review_scores(evaluations, packet)
