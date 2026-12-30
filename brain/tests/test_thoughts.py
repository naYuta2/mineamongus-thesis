"""思考の要約の記録（mineland/aria/thoughts.py）。偽の OpenAI サーバーで、試合側に渡る返事が変わらないことを確かめる"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("langchain_openai")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langchain_core.output_parsers import JsonOutputParser  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

import core  # noqa: E402
import meeting_server as ms  # noqa: E402

TH = core.load_aria("thoughts")
ANSWER = '{"mode": "explore", "want": 7, "reason": "聞きたい", "trust": {"B": 30, "C": 60}, "reasons": {"B": "怪しい"}}'


@pytest.fixture
def api(monkeypatch):
    seen, conf = [], {"summary": "まずは離れよう", "fail": False}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path.rsplit("/", 1)[-1], body))
            code, tools = 200, body.get("tools")
            args = None
            if tools:
                fn = next(f for f in (t.get("function", t) for t in tools) if f["name"] in ("speak", "vote"))
                args = {"text": "Storage にいたよ", "trust": {"B": 30, "C": 60}} if fn["name"] == "speak" else {
                    "target": "skip", "reason": "決め手がない", "trust": {"B": 30, "C": 60}}
            if self.path.endswith("/chat/completions"):
                msg = {"role": "assistant", "content": ANSWER}
                res = {"id": "c", "object": "chat.completion", "created": 1, "model": "gpt-6-luna",
                       "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
                       "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}}
            elif conf["fail"] and (body.get("reasoning") or {}).get("summary"):
                code, res = 400, {"error": {"message": "summary not allowed sk-secret123", "type": "invalid_request_error"}}
            else:
                want = (body.get("reasoning") or {}).get("summary") and conf["summary"]
                out = [{"type": "reasoning", "id": "rs", "encrypted_content": "x",
                        "summary": [{"type": "summary_text", "text": conf["summary"]}] if want else []}]
                out.append({"type": "function_call", "id": "fc", "call_id": f"t{len(seen)}", "status": "completed",
                            "name": fn["name"], "arguments": json.dumps(args, ensure_ascii=False)} if tools else
                           {"type": "message", "id": "m", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "annotations": [], "text": ANSWER}]})
                res = {"id": "r", "object": "response", "created_at": 1, "model": "gpt-6-luna", "status": "completed",
                       "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "error": None, "output": out,
                       "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150,
                                 "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 40}}}
            data = json.dumps(res).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    TH._patch()
    TH._state.update(fails=0, ok=0, off=False, game=None, any_base=True)
    yield url, seen, conf
    TH._state.update(game=None, any_base=False, off=False)
    srv.shutdown()


class Tokens(BaseCallbackHandler):
    """Aria のトークンの数え方（mineland/aria/llm.py）と同じ所を読む"""
    def __init__(self):
        self.got = []

    def on_llm_end(self, response, **kw):
        out = response.llm_output or {}
        self.got.append((out.get("model_name"), (out.get("token_usage") or {}).get("prompt_tokens"),
                         (out.get("token_usage") or {}).get("completion_tokens")))


def aria_model(url, tok, **kw):
    return ChatOpenAI(model="gpt-6-luna", base_url=url, temperature=1.0, callbacks=[tok], max_retries=0,
                      reasoning_effort="low", max_completion_tokens=32768, **kw)


MSGS = [SystemMessage("OUTPUT (JSON)"), HumanMessage("次は？")]


def test_exploration_gets_the_same_reply_and_tokens(api, tmp_path):
    url, seen, _ = api
    before, after = Tokens(), Tokens()
    a = aria_model(url, before).invoke(MSGS)
    assert TH.install_game(str(tmp_path / "system"), lambda: "Noah", lambda: 8411)
    m = aria_model(url, after)
    b = m.invoke(MSGS)
    assert a.content == b.content == ANSWER and isinstance(b.content, str)
    assert before.got == after.got == [("gpt-6-luna", 100, 50)]
    assert (m | JsonOutputParser()).invoke(MSGS)["mode"] == "explore"
    (p0, b0), (p1, b1) = seen[0], seen[1]
    assert (p0, p1) == ("completions", "responses")
    assert b1["reasoning"] == {"effort": "low", "summary": "auto"} and b0["reasoning_effort"] == "low"     # 考える量は同じ
    assert b1["store"] is False and b1["max_output_tokens"] == b0["max_completion_tokens"] == 32768
    assert [x["content"] if isinstance(x["content"], str) else x["content"][0]["text"] for x in b1["input"]] == [
        x["content"] for x in b0["messages"]]                                                               # 文も同じ
    r = [json.loads(x) for x in (tmp_path / "system" / "thoughts.jsonl").read_text(encoding="utf-8").splitlines()][0]
    assert (r["who"], r["tick"], r["summary"], r["reasoning"], r["reply"]) == ("Noah", 8411, "まずは離れよう", 40, ANSWER)


def test_failure_falls_back_and_gives_up_after_three(api, tmp_path, capsys):
    url, seen, conf = api
    conf["fail"] = True
    TH.install_game(str(tmp_path / "system"), lambda: "Noah", lambda: 1)
    m = aria_model(url, Tokens())
    for _ in range(5):
        assert m.invoke(MSGS).content == ANSWER          # 試合は止まらない
    assert [p for p, _ in seen] == ["responses", "completions"] * 3 + ["completions"] * 2
    out = capsys.readouterr().out
    assert "頼むのをやめる" in out and "secret" not in out
    assert "secret" not in (tmp_path / "system" / "thoughts.jsonl").read_text(encoding="utf-8")


def test_other_models_and_untagged_calls_are_left_alone(api, tmp_path):
    url, seen, _ = api
    aria_model(url, Tokens()).invoke(MSGS)               # 会議サーバーで、記録しない試合
    TH.install_game(str(tmp_path / "system"), lambda: "Noah", lambda: 1)
    ChatOpenAI(model="gpt-4.1-mini", base_url=url).invoke(MSGS)
    TH._state["any_base"] = False
    aria_model(url, Tokens()).invoke(MSGS)               # OpenAI ではない呼び出し口
    assert [p for p, _ in seen] == ["completions"] * 3 and not (tmp_path / "system").exists()


@pytest.mark.parametrize("record", [True, False])
def test_meeting_server_records_every_kind(api, tmp_path, record):
    url, seen, _ = api
    roles = {"A": "imposter", "B": "crewmate", "C": "crewmate"}
    run = f"th{record}"
    ms.game_start(ms.StartRequest(
        run_id=run, history_root=str(tmp_path), options=ms.GameOptions(record_thoughts=record),
        model=ms.ModelSpec(name="gpt-6-luna", base_url=url), players=[ms.PlayerInfo(name=n, role=r) for n, r in roles.items()]))
    g = ms.GAMES[run]
    st = dict(run_id=run, meeting=1, tick=900, alive=list(roles), dead=[])
    was = ms.FAKE
    ms.FAKE = False
    try:
        ms.start_trust(g, ms.MeetingState(**st))
        r = ms.speak(ms.MeetingState(**st, agent="A"))
        v = ms.vote(ms.MeetingState(**st, agent="A"))
        want = core.ask_bid(ms.bid_model(g, "B", ms.MeetingState(**st)), "s", "u")
    finally:
        ms.FAKE = was
    assert r.message == "Storage にいたよ" and v.vote == "skip" and want[:2] == (7.0, "聞きたい")
    assert core.trust_store.latest(g.agent_dir("A"))["B"] == 30
    f = tmp_path / "system" / "brain" / "thoughts.jsonl"
    if not record:
        assert not f.exists() and not any((b.get("reasoning") or {}).get("summary") for _, b in seen)
        return
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    assert sorted({x["kind"] for x in rows}) == ["bid", "speak", "trust", "vote"] and all(x["summary"] for x in rows)
    talk = next(x for x in rows if x["kind"] == "speak")
    assert (talk["who"], talk["meeting"], talk["tick"]) == ("A", 1, 900) and "Storage にいたよ" in talk["reply"]
    # 要約は、ほかのエージェントに見えるところ（会議の発言・行動履歴）には出ない
    for p in tmp_path.rglob("*"):
        if p.is_file() and p.parts[len(tmp_path.parts)] == "agents":
            assert "まずは離れよう" not in p.read_text(encoding="utf-8")


def test_report(tmp_path):
    d = tmp_path / "system"
    (d / "brain").mkdir(parents=True)
    ex = [{"wall": 1, "who": "Noah", "kind": "reactive_planner", "meeting": None, "tick": 10, "input": 500, "reasoning": 80, "summary": "離れる", "reply": "{}"},
          {"wall": 2, "who": "Noah", "kind": "trust", "meeting": None, "tick": 11, "input": 500, "reasoning": 80, "summary": "", "reply": "{}"},
          {"wall": 3, "who": "Noah", "kind": "kill_module", "meeting": None, "tick": 12, "error": "BadRequest"}]
    mt = [{"wall": 4, "who": "Ethan", "kind": "speak", "meeting": 1, "tick": 20, "input": 9000, "reasoning": 300, "summary": "", "reply": "x"}]
    (d / "thoughts.jsonl").write_text("\n".join(map(json.dumps, ex)) + "\n{broken", encoding="utf-8")
    (d / "brain" / "thoughts.jsonl").write_text("\n".join(map(json.dumps, mt)), encoding="utf-8")
    r = TH.write_report(tmp_path)
    text = (d / "thoughts.md").read_text(encoding="utf-8")
    assert (r["calls"], r["summaries"]) == (4, 1)
    assert "| 会議：発言 | 0/1 | 9,000 | 300 | 0 |" in text and "| 探索：キル | 0/0 | — | — | 1 |" in text
    assert "探索：信頼度" in text and "tick 10　Noah（探索：次にすることを決める）" in text and "> 離れる" in text
    assert TH.write_report(tmp_path / "none") is None


def test_old_langchain_requests_are_converted_or_refused():
    """試合側の langchain-openai 0.0.2 が作る依頼（画像つき・JSON モード）を、同じ内容の Responses API の依頼に直す"""
    img = {"type": "image_url", "image_url": {"url": "data:,A", "detail": "low"}}
    params = {"model": "gpt-6-luna", "stream": False, "n": 1, "temperature": 1.0, "reasoning_effort": "low",
              "max_completion_tokens": 32768, "response_format": {"type": "json_object"}}
    msgs = [{"role": "system", "content": "JSON"}, {"role": "user", "content": [{"type": "text", "text": "見て"}, img]}]
    b = TH._to_responses(msgs, params)
    assert b["reasoning"] == {"summary": "auto", "effort": "low"} and b["max_output_tokens"] == 32768 and b["temperature"] == 1.0
    assert b["text"] == {"format": {"type": "json_object"}} and b["store"] is False
    assert b["input"][1]["content"] == [{"type": "input_text", "text": "見て"},
                                        {"type": "input_image", "image_url": "data:,A", "detail": "low"}]
    for bad in ({"seed": 1}, {"stop": ["x"]}, {"n": 2}):       # 黙って落とさず断る（元の呼び方に戻る）
        with pytest.raises(ValueError):
            TH._to_responses(msgs, {**params, **bad})
