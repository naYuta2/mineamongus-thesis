"""check_reasoning.py：偽の OpenAI サーバーで、2 つの呼び方・要約の取り出し・エラーの出し方を確かめる"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("langchain_openai")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_reasoning as cr  # noqa: E402

ARGS = json.dumps({"text": "Storage にいたよ"}, ensure_ascii=False)


@pytest.fixture
def server():
    seen, conf = [], {"summary": True, "deny": False}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            code = 200
            if self.path.endswith("/chat/completions"):
                res = {"id": "c", "object": "chat.completion", "created": 1, "model": "m", "choices": [
                    {"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "t", "type": "function", "function": {"name": "speak", "arguments": ARGS}}]}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
                              "completion_tokens_details": {"reasoning_tokens": 30}}}
            elif conf["deny"]:
                code, res = 400, {"error": {"message": "Your organization must be verified. key sk-abcdef123", "type": "invalid_request_error"}}
            else:
                show = conf["when"](body) if "when" in conf else conf["summary"]
                s = [{"type": "summary_text", "text": "キルのことは言わない"}] if show else []
                res = {"id": "r", "object": "response", "created_at": 1, "model": "m", "status": "completed",
                       "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "error": None,
                       "output": [{"type": "reasoning", "id": "rs", "summary": s, "encrypted_content": "x"},
                                  {"type": "function_call", "id": "fc", "call_id": "t", "name": "speak", "arguments": ARGS, "status": "completed"}
                                  if body.get("tools") else
                                  {"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": [
                                      {"type": "output_text", "annotations": [], "text": ARGS if "text" in body else "Medbay にいたよ"}]}],
                       "usage": {"input_tokens": 100, "output_tokens": 60, "total_tokens": 160,
                                 "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": conf["think"](body) if "think" in conf else 40}}}
            data = json.dumps(res).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1", seen, conf
    srv.shutdown()


def run(url, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(cr, "build", lambda: ("system", "user"))
    code = cr.main(["--repeat", "2", "--base-url", url, "--out", str(tmp_path / "o.json"), "--effort", "low"])
    return code, json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["rows"]


def test_summary_is_read_and_follow_up_works(server, tmp_path, monkeypatch, capsys):
    url, seen, _ = server
    code, rows = run(url, tmp_path, monkeypatch)
    assert code == 0 and len(rows) == 4 and not any("error" in r for r in rows)
    assert {r["summary"] for r in rows if r["mode"] == "summary"} == {"キルのことは言わない"}
    assert all(r["speech"] == "Storage にいたよ" for r in rows)
    assert [r["follow"] for r in rows if "follow" in r] == ["ok"]
    new = [b for p, b in seen if (b.get("reasoning") or {}).get("summary")]
    # 今の設定がどちらの API になるかは langchain-openai の版しだい。表示が実際と合っていること
    used = {"Responses" if p.endswith("/responses") else "Chat Completions" for p, b in seen if b not in new}
    assert {r["api"] for r in rows if r["mode"] == "now"} == used
    assert len(new) == 3 and all(b["store"] is False and b["reasoning"] == {"summary": "auto", "effort": "low"} for b in new)
    assert "2 回中 2 回" in capsys.readouterr().out


def test_no_summary_and_refusal_are_told_apart(server, tmp_path, monkeypatch, capsys):
    url, _, conf = server
    conf["summary"] = False
    assert run(url, tmp_path, monkeypatch)[0] == 1 and "1 回も返らなかった" in capsys.readouterr().out
    conf["deny"] = True
    assert run(url, tmp_path, monkeypatch)[0] == 1
    out = capsys.readouterr().out
    assert "組織の本人確認が必要" in out and "abcdef" not in out and "1 回も成功しなかった" in out


def test_scene_uses_the_meeting_prompt():
    system, user = cr.build()
    assert "Noah" in system and "Michael" in system and "Emma をキルした" in user


def diagnose(server, tmp_path, monkeypatch, capsys, when):
    url, seen, conf = server
    conf["when"] = when
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    cr.main(["--diagnose", "--repeat", "2", "--base-url", url, "--out", str(tmp_path / "d.json")])
    return capsys.readouterr().out, [b for _, b in seen]


def test_diagnose_blames_tools_and_never_sends_empty_tools(server, tmp_path, monkeypatch, capsys):
    out, sent = diagnose(server, tmp_path, monkeypatch, capsys, lambda b: "tools" not in b)
    assert "ツールが原因の可能性が高い" in out and len(sent) == 10
    assert [bool(b.get("tools", True)) for b in sent] == [True] * 10 and sum("tools" in b for b in sent) == 2
    tool = next(b["tools"][0] for b in sent if "tools" in b)
    assert tool["type"] == "function" and tool["name"] == "speak" and "parameters" in tool
    crew = [b for b in sent if "Olivia" in b["input"][0]["content"][:200] and len(b["input"]) == 2]
    assert not any("Emma をキルした" in b["input"][1]["content"] for b in crew if "Noah を見た（" in b["input"][1]["content"])


def test_diagnose_account_model_and_scene(server, tmp_path, monkeypatch, capsys):
    assert "アカウント側" in diagnose(server, tmp_path, monkeypatch, capsys, lambda b: False)[0]
    assert "このモデルの要約には頼れない" in diagnose(server, tmp_path, monkeypatch, capsys, lambda b: "terra" in b["model"])[0]
    assert "インポスターの場面でだけ" in diagnose(server, tmp_path, monkeypatch, capsys,
                                      lambda b: "Emma をキルした" not in b["input"][-1]["content"])[0]
    assert "読み取り側の問題" in diagnose(server, tmp_path, monkeypatch, capsys, lambda b: True)[0]


def test_diagnose_does_not_overclaim():
    base = {"tool": (0, 10), "crew": (5, 10), "sum": (9, 10), "other": (10, 10)}
    assert "偶然かもしれない" in cr.diagnose_verdict({**base, "notool": (1, 10)})
    assert "偶然かもしれない" not in cr.diagnose_verdict({**base, "notool": (6, 10)})
    assert "いつもではない" in cr.diagnose_verdict({**base, "tool": (2, 10), "notool": (3, 10)})


def test_diagnose_shows_errors_without_the_key(server, tmp_path, monkeypatch, capsys):
    server[2]["deny"] = True
    out, _ = diagnose(server, tmp_path, monkeypatch, capsys, lambda b: True)
    assert "1 回も成功しなかった" in out and "must be verified" in out and "abcdef" not in out


def test_no_tools_reads_both_forms(server, tmp_path, monkeypatch, capsys):
    url, seen, conf = server
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    go = ["--no-tools", "--repeat", "2", "--base-url", url, "--out", str(tmp_path / "n.json")]
    assert cr.main(go) == 0
    out = capsys.readouterr().out
    assert "4 回中 4 回" in out and out.count("【思考の要約】") == 4
    rows = json.loads((tmp_path / "n.json").read_text(encoding="utf-8"))["rows"]
    assert {(r["case"], r["speech"]) for r in rows} == {("text", "Medbay にいたよ"), ("json", "Storage にいたよ")}
    bodies = [b for _, b in seen]
    assert not any("tools" in b for b in bodies) and sum("text" in b for b in bodies) == 2
    assert all("speak で発言する" not in b["input"][-1]["content"] and "Emma をキルした" in b["input"][-1]["content"] for b in bodies)
    assert not any("speak" in m["content"] for b in bodies for m in b["input"])
    f = next(b["text"]["format"] for b in bodies if "text" in b)
    assert f["strict"] and "Emma" not in f["schema"]["properties"]["trust"]["required"]
    conf["summary"] = False
    assert cr.main(go) == 1 and "ツールだけが原因ではない" in capsys.readouterr().out


def test_diagnose_on_the_real_result():
    """12/30 に本物の API で出た結果。会議の場面だけほとんど出ない、と読めること"""
    v = cr.diagnose_verdict({"tool": (1, 10), "notool": (0, 10), "crew": (0, 10), "sum": (10, 10), "other": (10, 10)})
    assert "30 回中 1 回" in v and "役職では差がない" in v


def verify(server, tmp_path, monkeypatch, capsys, when):
    url, seen, conf = server
    conf["when"] = when
    seen.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    cr.main(["--verify", "--repeat", "2", "--base-url", url, "--out", str(tmp_path / "v.json")])
    return capsys.readouterr().out, json.loads((tmp_path / "v.json").read_text(encoding="utf-8")), [b for _, b in seen]


def test_verify_sends_the_same_request_through_the_sdk(server, tmp_path, monkeypatch, capsys):
    death = lambda b: "Emma をキルした" not in b["input"][-1]["content"]      # noqa: E731
    out, saved, sent = verify(server, tmp_path, monkeypatch, capsys, death)
    assert "コード：問題なし" in out and "中身（殺人・追放など）" in out and len(sent) == 12
    assert saved["sent"]["scene"] == saved["sent"]["scene_sdk"] and saved["sent"]["sum"] == saved["sent"]["sum_sdk"]
    assert sum(b == saved["sent"]["scene"] for b in sent) == 4          # 直接と SDK で、届いた依頼が同じ
    assert all("raw" in r for r in saved["rows"]) and '"summary": []' in out
    a, b = (sum(len(m["content"]) for m in saved["sent"][k]["input"]) for k in ("neutral", "scene"))
    assert 0.8 < a / b < 1.25 and not any(w in str(saved["sent"]["neutral"]) for w in ("キル", "死", "殺", "追放", "インポスター"))
    assert "仕事の形" in verify(server, tmp_path, monkeypatch, capsys, lambda b: b["input"][-1]["content"] == cr.SUM)[0]


def test_verify_catches_a_reading_bug(server, tmp_path, monkeypatch, capsys):
    real = cr.read_response
    monkeypatch.setattr(cr, "read_response", lambda res: {**real(res), "summary": ""})
    assert "コード：間違いあり" in verify(server, tmp_path, monkeypatch, capsys, lambda b: True)[0]


def test_why_separates_amount_from_kind(server, tmp_path, monkeypatch, capsys):
    url, seen, conf = server
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    logs = tmp_path / "logs"
    logs.mkdir()
    talk = lambda b: "発言する" in b["input"][-1]["content"] or "友だち" in b["input"][-1]["content"]      # noqa: E731
    conf["think"] = lambda b: 300 if b["input"][-1]["content"] == cr.HARD or (talk(b) and b["reasoning"]["effort"] == "medium"
                                                                          and "友だち" not in b["input"][-1]["content"]) else 40

    def go():
        cr.main(["--why", "--repeat", "5", "--base-url", url, "--logs", str(logs), "--out", str(tmp_path / "w.json")])
        return capsys.readouterr().out
    conf["when"] = lambda b: not talk(b)
    assert "仕事の種類が関係" in go()
    assert sum(b["reasoning"]["effort"] == "low" for _, b in seen) == 5
    conf["when"] = lambda b: conf["think"](b) < 100
    assert "考えた量が関係" in go()


def test_stats_counts_saved_results_without_calling_the_api(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rows = [{"case": "sum", "model": "gpt-6-luna", "reasoning": 34, "summary": "x"}] * 3 + [
        {"case": "scene", "model": "gpt-6-luna", "reasoning": 250, "summary": ""}] * 4 + [
        {"case": "scene", "model": "gpt-6.1-terra", "reasoning": 250, "summary": "x"},
        {"case": "scene", "model": "gpt-6-luna", "error": "e"},
        {"mode": "now", "reasoning": 200, "summary": ""}, {"mode": "summary", "reasoning": 100, "summary": ""}]
    (tmp_path / "reasoning_check_1.json").write_text(json.dumps({"model": "gpt-6-luna", "rows": rows}), encoding="utf-8")
    (tmp_path / "reasoning_check_2.json").write_text("{broken", encoding="utf-8")
    assert cr.main(["--stats", "--logs", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "合わせて 8 回" in out and "| 問題を解く | 3/3 | — | — |" in out and "| 発言を作る | — | 0/1 | 0/4 |" in out and "まだ言えない" in out


def test_why_direct_on_the_real_result():
    """12/30 の結果。まとめた表だけだと「low にすれば取れる」と読めたが、実際に low で 0/10 だった"""
    real = {"sum": (10, 10), "hard": (7, 10), "read": (1, 10), "chat": (8, 10), "scene_low": (0, 10), "scene": (0, 10)}
    out = cr.why_direct(real)
    assert len(out) == 2 and "low にしても" in out[0] and "渡した材料" in out[1]
    assert cr.why_direct({**real, "scene_low": (8, 10), "read": (9, 10)}) == []
