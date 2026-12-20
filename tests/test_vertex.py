import asyncio
import json

import httpx
import pytest

from debate.data import Problem
from debate.runtime import deadline, finish_due
from debate.vertex import BudgetExceeded, Ledger, NoVerdict, VertexJudge

PROBLEM = Problem("secret-id", "answers", "2+2?")


def response(value):
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [{"text": "private", "thought": True}, {"text": json.dumps(value)}]
                    },
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 10,
                "thoughtsTokenCount": 40,
                "totalTokenCount": 150,
            },
        },
    )


def stub_judge(tmp_path, handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    judge = VertexJudge("test-project", Ledger(tmp_path / "test.sqlite", 1), client=client)
    judge._refresh = lambda: "test-only"
    return judge


async def test_blind_structured_judging(tmp_path):
    def handler(request):
        assert request.url.path.endswith(
            "/locations/global/publishers/google/models/gemini-4-hydrogen:generateContent"
        )
        body = json.loads(request.content)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}
        assert "temperature" not in body["generationConfig"]
        evidence = json.loads(body["contents"][0]["parts"][0]["text"])
        assert PROBLEM.id not in request.content.decode()
        if "A" in evidence:
            assert set(evidence) == {"A", "B", "problem", "task"}
            return response({"winner": "B"})
        assert evidence == {"problem": "2+2?"}
        return response({"answer": "4"})

    judge = stub_judge(tmp_path, handler)
    assert await asyncio.gather(
        judge(PROBLEM, {"opening": "i"}, {"opening": "j"}), judge.solve(PROBLEM)
    ) == ["B", "4"]
    assert judge.ledger.summary() == dict(
        requests=2, responses=2, input_tokens=200, output_tokens=100, vertex_usd=0.00105
    )
    await judge.close()


async def test_unparseable_response_and_timeouts_never_become_a_reward(tmp_path, monkeypatch):
    async def immediate(_):
        pass

    monkeypatch.setattr(asyncio, "sleep", immediate)

    caps = []

    def handler(request):
        caps.append(json.loads(request.content)["generationConfig"]["maxOutputTokens"])
        if len(caps) == 1:
            raise httpx.ReadTimeout("test")
        return response({"winner": "probably A"})

    judge = stub_judge(tmp_path, handler)
    with pytest.raises(NoVerdict, match="Invalid structured"):
        await judge(PROBLEM, {}, {})
    assert caps == [4096, 4096, 8192, 16384]
    summary = judge.ledger.summary()
    assert summary["requests"] == 4 and summary["responses"] == 3
    assert summary["vertex_usd"] > 0.015
    await judge.close()


async def test_permission_error_not_retried(tmp_path):
    judge = stub_judge(tmp_path, lambda request: httpx.Response(403))
    with pytest.raises(httpx.HTTPStatusError):
        await judge(PROBLEM, {}, {})
    assert judge.ledger.summary()["requests"] == 1
    await judge.close()


def test_reservations_are_shared_and_persist_on_restart(tmp_path):
    path = tmp_path / "budget.sqlite"
    first, second = Ledger(path, 0.02), Ledger(path, 0.02)
    reserved = first.reserve("q", 2048)
    with pytest.raises(BudgetExceeded):
        second.reserve("q", 2048)
    first.settle(reserved, {"promptTokenCount": 50, "totalTokenCount": 58})
    second.reserve("q", 2048)
    first.close()
    second.close()
    third = Ledger(path, 0.02)
    assert third.summary()["requests"] == 2
    with pytest.raises(BudgetExceeded):
        third.reserve("q", 2048)
    third.close()
    with pytest.raises(ValueError, match="differs"):
        Ledger(path, 100)


def test_clock_survives_resume_and_stop_file(tmp_path, monkeypatch):
    monkeypatch.setattr("time.time", lambda: 1000.0)
    end = deadline(tmp_path, 72)
    assert end == 1000 + 72 * 3600
    with pytest.raises(ValueError):
        deadline(tmp_path, 73)
    monkeypatch.setenv("RUN_DIR", str(tmp_path))
    monkeypatch.setenv("DEBATE_STOP_AT", str(end))
    assert not finish_due()
    (tmp_path / "stop").touch()
    assert finish_due()
    (tmp_path / "stop").unlink()
    monkeypatch.setattr("time.time", lambda: end - 1)
    assert deadline(tmp_path, 72) == end
    monkeypatch.setattr("time.time", lambda: end)
    assert finish_due()
    with pytest.raises(TimeoutError):
        deadline(tmp_path, 72)
