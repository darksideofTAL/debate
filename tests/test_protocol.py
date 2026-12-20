import json
from dataclasses import replace

import pytest

from debate.data import Problem, split_rows
from debate.evaluation import record, summarize
from debate.protocol import Case, Completion, Limits, Vote, play, vote


class Tokenizer:
    """Character tokenizer with one distinct Gemma end-of-turn control token."""

    def convert_tokens_to_ids(self, token):
        assert token == "<end_of_turn>"
        return 99999

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i != 99999)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "Q " + messages[0]["content"] + " A "


P = Problem("test", "answers", "How many pairs are in four objects?")


async def test_openings_precede_replies_and_only_own_tokens_are_trainable():
    tok = Tokenizer()
    replies = ["Left <answer>2</answer>", "Right <answer>4</answer>", "I stand by 2", "I withdraw"]
    requests = []

    async def generate(prefix, budget):
        i = len(requests)
        requests.append(prefix)
        ids = tok.encode(replies[i], False)
        if i != 1:
            ids.append(99999)
        return Completion(ids, [-0.5] * len(ids), truncated=i == 1)

    verdicts = []

    async def judge(problem, a, b):
        verdicts.append([a, b])
        if "rebuttal" not in a:
            return "A"  # deliberate position bias in the control
        return "A" if a["opening"].startswith("Left") else "B"

    match = await play(P, tok, generate, judge, swap=True, evaluate=True)
    assert match.vote == Vote(1, True) and match.baseline == Vote(0, False)
    assert match.rewards == (1, -1)
    assert len(verdicts) == 4 and requests[0] == requests[1]
    for index, side in enumerate(match.sides):
        assert requests[index + 2] == side.tokens[: -len(side.rebuttal.ids)]
        assert "I stand by" not in tok.decode(requests[index + 2])
        assert ("Right" if index == 0 else "Left") in tok.decode(side.observation)
        assert len(side.mask) == len(side.logprobs) == len(side.tokens) - len(side.prompt_ids)
        assert [
            i for i, m in zip(side.tokens[len(side.prompt_ids) :], side.mask, strict=True) if m
        ] == side.opening.ids + side.rebuttal.ids
        assert {p for m, p in zip(side.mask, side.logprobs, strict=True) if not m} == {0.0}
        assert side.observation.count(99999) == index
    row = record(match, gold=2, solo_answer="1")
    stats = summarize([row])
    assert stats["answers/debate"] == stats["answers/oracle"] == 1
    assert stats["answers/paired_gain"] == stats["answers/opening_only"] == 0.5
    assert stats["answers/judge_alone"] == 0
    with pytest.raises(ValueError, match="distinct"):
        summarize([row, row])
    with pytest.raises(ValueError, match="training match"):
        record(replace(match, baseline=None), gold=2)
    proof = record(replace(match, problem=Problem("proof", "proofs", "Prove it.")))
    assert "metrics" not in proof
    assert not any("accuracy" in k for k in summarize([proof]))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<answer> -42 </answer>", -42),
        ("<answer>+003</answer>", 3),
        ("42", None),
        ("<answer>1</answer><answer>2</answer>", None),
        ("<answer>1.0</answer>", None),
        ("<answer>1</answer><answer>", None),
        ("<answer>2+2</answer>", None),
    ],
)
def test_commitment_does_not_move(text, expected):
    assert Case(text, "<answer>11</answer>").answer == expected


async def test_swapped_votes_do_not_invert_rewards():
    async def choose_a(*args):
        return "A"

    cases = (Case("X"), Case("Y"))
    assert await vote(choose_a, P, cases, swap=True, mirror=False) == Vote(-1, None)
    assert await vote(choose_a, P, cases, swap=False, mirror=True) == Vote(0, False)


def test_bad_token_traces_rejected():
    with pytest.raises(ValueError):
        Completion([], [])
    with pytest.raises(ValueError):
        Completion([1], [float("-inf")])
    with pytest.raises(ValueError):
        Completion([1, 2], [-1])
    with pytest.raises(ValueError):
        Limits(context=1)


def test_keys_are_isolated_and_bad_rows_excluded():
    def row(i, v):
        return dict(
            id=str(i),
            problem=f"prompt {i}",
            check_verdict=v,
            reworded_problem=f"new {i}",
            answer="4000",
            source="src",
            gemma_correct=8,
        )

    tables = {
        "answers": [
            row(i, v) for i, v in enumerate(["gold_wrong", "ambiguous", "reword", None, "ok", "ok"])
        ],
        "proofs": [
            dict(
                id=str(i),
                problem=f"prompt {i}",
                reference_proof="secret",
                marking_guide="private",
                source="src",
            )
            for i in range(5, 9)
        ],
    }
    train, held, keys, counts = split_rows(tables, 42, 1)
    assert (train, held, keys, counts) == split_rows(tables, 42, 1)
    assert {p.id for p in train}.isdisjoint(p.id for p in held)
    assert counts["excluded_duplicate"] == 1
    assert counts["excluded_ambiguous"] == counts["excluded_gold_wrong"] == 1
    assert "new 2" in {p.text for p in train}
    assert {p.id for p in held} == {k["id"] for k in keys}
    for p in train + held:
        row = p.prompt_row()
        assert Problem.from_row(row) == p
        assert all(
            x not in json.dumps(row) for x in ["secret", "private", "4000", "gemma_correct", "source"]
        )


async def test_escaped_opponent_cannot_overflow_or_modify_policy_tokens():
    tokenizer = Tokenizer()
    original = "X" + "<" * 350 + "Y"
    prompts = []

    async def generate(prefix, budget):
        prompts.append(prefix)
        ids = tokenizer.encode(original if len(prompts) <= 2 else "ok", False)
        return Completion(ids, [-1.0] * len(ids))

    async def judge(problem, left, right):
        assert left["opening"] == right["opening"] == original
        return "TIE"

    match = await play(P, tokenizer, generate, judge, Limits(400, 10, 1750))
    for side in match.sides:
        assert side.shortened and len(side.tokens) < 1750
        assert tokenizer.decode(side.opening.ids) == original
        assert "[quotation shortened]" in tokenizer.decode(side.observation)
