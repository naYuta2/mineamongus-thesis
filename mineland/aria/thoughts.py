"""思考の要約（reasoning summary）を、実際の試合のすべての LLM の呼び出しで頼み、返ってきたものを残す（--record-thoughts）。

OpenAI の API は生の内部思考を公開していない。受け取れるのは要約だけで、空のことも多い
（docs/progress/2026-12-30_reasoning_summary.md）。ここでは「試合の本物の呼び出しで、どのくらい返るか」を数え、返ったものは人が読める形で残す。

  - ChatOpenAI の一番内側（_generate）を包み、gpt-5・gpt-6 系の呼び出しに reasoning.summary を足す。プロンプトと考える量は変えない
  - ツールのない呼び出し（探索の全部と、会議の話したい度・信頼度）は、Responses API を直接呼ぶ。試合側の langchain-openai は
    古い版（0.0.2）で、要約を頼めないため。返事の文字列・トークンの数え方は今までと同じ形にして渡す（ゲーム側は違いに気づかない）
  - ツールのある呼び出し（会議の発言・投票）は、langchain-openai の新しい版の機能で頼む
  - 要約を頼む呼び方が失敗したら、元の呼び方でやり直す。一度も成功しないまま 3 回続けて失敗したら、頼むのをやめる（試合は止めない）
  - 要約はエージェントには見せない。1 回ごとに JSONL に書くだけ

残すもの：探索は history/system/thoughts.jsonl、会議は history/system/brain/thoughts.jsonl。
試合の最後に両方をまとめて history/system/thoughts.md（表と、返ってきた要約の全文）を作る。あとから作るときは

    python -m mineland.aria.thoughts <試合のフォルダ>/history

このファイルは mineland の他のファイルを読み込まない（会議サーバーの環境からも使うため）。
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

TAG = "thoughts"                 # 会議サーバーが model.metadata に付ける印（誰の・何の呼び出しか）
MAX_FAILS = 3
_lock = threading.Lock()
_state: Dict[str, Any] = {"installed": False, "fails": 0, "ok": 0, "off": False, "game": None}


def _openai_reasoning(model: Any) -> bool:
    """要約を頼める呼び出しか（OpenAI の考えるモデルで、別の呼び出し口ではない）"""
    if not re.match(r"(gpt-[5-9]|o\d)", str(getattr(model, "model_name", "") or "")):
        return False
    base = str(getattr(model, "openai_api_base", None) or "")
    return not base or "api.openai.com" in base or bool(_state.get("any_base"))


def _supports_tools_summary(model: Any) -> bool:
    return {"reasoning", "use_responses_api"} <= set(getattr(type(model), "model_fields", None) or {})


def _with_summary(model: Any) -> Any:
    """要約を頼む設定にした写し（ツールのある呼び出し用）。考える量は元の指定をそのまま引き継ぐ"""
    extra = dict(getattr(model, "model_kwargs", None) or {})
    effort = extra.pop("reasoning_effort", None) or getattr(model, "reasoning_effort", None)
    reasoning = {**(getattr(model, "reasoning", None) or {}), "summary": "auto"}
    if effort:
        reasoning.setdefault("effort", effort)
    return model.model_copy(update={"reasoning": reasoning, "reasoning_effort": None, "model_kwargs": extra,
                                    "use_responses_api": True})


# ── ツールのない呼び出し：Responses API を直接呼ぶ ─────────────────────
_IGNORE = {"n", "stream", "stop"}         # 1 件・流さない・区切りなし（指定があれば下で断る）


def _parts(role: str, content: Any) -> Any:
    if isinstance(content, str):
        return content
    out = []
    for c in content or []:
        if isinstance(c, str) or c.get("type") == "text":
            out.append({"type": "output_text" if role == "assistant" else "input_text",
                        "text": c if isinstance(c, str) else c.get("text", "")})
        elif c.get("type") == "image_url":
            img = c["image_url"] if isinstance(c["image_url"], dict) else {"url": c["image_url"]}
            out.append({"type": "input_image", "image_url": img["url"], "detail": img.get("detail", "auto")})
        else:
            raise ValueError(f"直接呼べない中身：{c.get('type')}")
    return out


def _to_responses(messages: List[dict], params: dict) -> dict:
    """Chat Completions の依頼を、同じ内容の Responses API の依頼（要約つき）に直す。知らない設定があれば断る（元の呼び方に戻る）"""
    p = {k: v for k, v in params.items() if v is not None}
    body: dict = {"model": p.pop("model"), "store": False, "reasoning": {"summary": "auto"},
                  "input": [{"role": m["role"], "content": _parts(m["role"], m.get("content"))} for m in messages]}
    if p.pop("reasoning_effort", None):
        body["reasoning"]["effort"] = params["reasoning_effort"]
    limit = [p.pop(k, None) for k in ("max_completion_tokens", "max_tokens")]
    if any(limit):
        body["max_output_tokens"] = limit[0] or limit[1]
    f = p.pop("response_format", None)
    if f:
        body["text"] = {"format": {"type": "json_schema", **f["json_schema"]} if f.get("type") == "json_schema" else f}
    for k in ("temperature", "top_p"):
        if k in p:
            body[k] = p.pop(k)
    if p.get("stop") or (p.get("n") or 1) != 1:
        raise ValueError("直接呼べない設定：stop / n")
    left = set(p) - _IGNORE
    if left:
        raise ValueError(f"直接呼べない設定：{', '.join(sorted(left))}")
    return body


def _request_of(model: Any, messages: Any, stop: Any, kwargs: dict) -> dict:
    if hasattr(model, "_create_message_dicts"):              # langchain-openai の古い版
        dicts, params = model._create_message_dicts(messages, stop)
        return _to_responses(dicts, {**params, **kwargs})
    payload = dict(model._get_request_payload(messages, stop=stop, **kwargs))
    return _to_responses(payload.pop("messages"), payload)


def _direct(model: Any, messages: Any, stop: Any, kwargs: dict) -> tuple:
    """(langchain に返す結果, 記録に足す項目)"""
    import httpx
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    body = _request_of(model, messages, stop, kwargs)
    key = getattr(model, "openai_api_key", None)
    key = key.get_secret_value() if hasattr(key, "get_secret_value") else key
    base = str(getattr(model, "openai_api_base", None) or "https://api.openai.com/v1").rstrip("/")
    res = httpx.post(base + "/responses", json=body, headers={"Authorization": f"Bearer {key}"}, timeout=120)
    if res.status_code != 200:
        raise RuntimeError(f"HTTP {res.status_code} {res.text[:200]}")
    d = res.json()
    text = "".join(c.get("text") or "" for o in d.get("output") or [] if o.get("type") == "message"
                   for c in o.get("content") or [] if c.get("type") == "output_text")
    if d.get("status") != "completed" or not text:
        raise RuntimeError(f"返事が途中で終わった（{d.get('status')}）")
    u = d.get("usage") or {}
    tin, tout = int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0)
    msg = AIMessage(content=text)
    if "usage_metadata" in (getattr(AIMessage, "model_fields", None) or {}):
        msg.usage_metadata = {"input_tokens": tin, "output_tokens": tout, "total_tokens": tin + tout}
    result = ChatResult(
        generations=[ChatGeneration(message=msg, generation_info={"finish_reason": "stop"})],
        llm_output={"token_usage": {"prompt_tokens": tin, "completion_tokens": tout, "total_tokens": tin + tout},
                    "model_name": model.model_name})
    items = [o for o in d.get("output") or [] if o.get("type") == "reasoning"]
    return result, dict(input=tin, output=tout, items=len(items), reply=text.strip()[:1500],
                        reasoning=(u.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
                        summary="\n".join(str(x.get("text") or "") for o in items for x in o.get("summary") or []).strip())


def _blocks(msg: Any) -> List[dict]:
    c = getattr(msg, "content", None)
    found = [b for b in c if isinstance(b, dict) and b.get("type") == "reasoning"] if isinstance(c, list) else []
    r = (getattr(msg, "additional_kwargs", None) or {}).get("reasoning")
    return found or ([r] if isinstance(r, dict) else [])


def summary_of(msg: Any) -> str:
    return "\n".join(str(s.get("text") or "") for b in _blocks(msg) for s in b.get("summary") or []
                     if isinstance(s, dict)).strip()


def _text(msg: Any) -> str:
    c = getattr(msg, "content", "")
    if isinstance(c, list):
        return "".join(b if isinstance(b, str) else str(b.get("text") or "") for b in c
                       if isinstance(b, str) or (isinstance(b, dict) and b.get("type") in ("text", "output_text")))
    return str(c or "")


def _reply(msg: Any) -> str:
    """そのとき出した答え（ツールの引数か、文）。要約と並べて読むため"""
    calls = [json.dumps(t.get("args") or {}, ensure_ascii=False) for t in getattr(msg, "tool_calls", None) or []]
    return (" ".join(calls) or _text(msg)).strip()[:1500]


def _write(path: Any, rec: dict) -> None:
    try:
        with _lock:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"[Thoughts] 書けなかった：{type(e).__name__}", file=sys.stderr)


def _context(model: Any) -> Optional[dict]:
    """この呼び出しの記録先と、誰の何の呼び出しか。記録しない呼び出しなら None"""
    tag = (getattr(model, "metadata", None) or {}).get(TAG)
    if tag:
        return dict(tag)
    return _state["game"]() if _state["game"] else None


def _module_of_stack() -> str:
    """呼び出し元のうち、mineland/aria の中で一番近いファイルの名前（例：reactive_planner）"""
    f = sys._getframe(1)
    while f is not None:
        fn = f.f_code.co_filename.replace("\\", "/")
        if "/mineland/aria/" in fn and Path(fn).name not in ("thoughts.py", "llm_timing.py", "llm.py", "patrol.py"):
            return Path(fn).stem
        f = f.f_back
    return "?"


def _patch() -> bool:
    """ChatOpenAI の _generate を包む。langchain-openai がなければ False"""
    if _state["installed"]:
        return True
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        return False
    orig = ChatOpenAI._generate

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        def plain_call():
            return orig(self, messages, stop=stop, run_manager=run_manager, **kwargs)
        ctx = None if _state["off"] or not _openai_reasoning(self) else _context(self)
        if ctx is None:
            return plain_call()
        path, tools = ctx.pop("file"), bool(kwargs.get("tools"))
        rec = {"wall": round(time.time(), 3), **ctx, "model": self.model_name, "tools": tools}
        try:
            if tools:
                if not _supports_tools_summary(self):
                    raise RuntimeError("この langchain-openai では、ツールのある呼び出しで要約を頼めない")
                result = orig(_with_summary(self), messages, stop=stop, run_manager=run_manager, **kwargs)
                msg = result.generations[0].message
                u = getattr(msg, "usage_metadata", None) or {}
                rec.update(input=u.get("input_tokens", 0), output=u.get("output_tokens", 0),
                           reasoning=(u.get("output_token_details") or {}).get("reasoning", 0),
                           items=len(_blocks(msg)), summary=summary_of(msg), reply=_reply(msg))
            else:
                result, more = _direct(self, messages, stop, kwargs)
                rec.update(more)
        except Exception as e:  # noqa: BLE001  要約のために試合を止めない
            text = re.sub(r"sk-[^\s'\"]+", "sk-****", f"{type(e).__name__}: {e}")[:300]
            busy = re.search(r"rate.?limit|429|overloaded|timeout|connection", text, re.I)
            with _lock:
                if not busy:
                    _state["fails"] += 1
                    if not _state["ok"] and _state["fails"] >= MAX_FAILS and not _state["off"]:
                        _state["off"] = True
                        print(f"[Thoughts] 要約を頼む呼び方が {MAX_FAILS} 回続けて失敗したので、頼むのをやめる：{text}", flush=True)
            _write(path, {**rec, "error": text})
            return plain_call()
        with _lock:
            _state["ok"] += 1
        _write(path, rec)
        return result

    ChatOpenAI._generate = _generate
    _state["installed"] = True
    return True


def install_game(system_dir: str, agent_fn: Callable[[], str], tick_fn: Callable[[], Any]) -> bool:
    """試合側：探索の LLM の呼び出し全部で要約を頼む"""
    if not _patch():
        return False
    path = str(Path(system_dir) / "thoughts.jsonl")

    def ctx() -> dict:
        try:
            tick = int(tick_fn())
        except Exception:  # noqa: BLE001
            tick = None
        return {"file": path, "who": agent_fn() or "?", "kind": _module_of_stack(), "meeting": None, "tick": tick}
    _state["game"] = ctx
    return True


def tag(root: Any, who: str, kind: str, meeting: int, tick: int) -> Dict[str, dict]:
    """会議サーバー側：model の metadata に付ける印"""
    return {TAG: {"file": str(Path(root) / "system" / "brain" / "thoughts.jsonl"), "who": who, "kind": kind,
                  "meeting": meeting, "tick": tick}}


# ── まとめ ───────────────────────────────────────────────────
KIND_JA = {"speak": "会議：発言", "vote": "会議：投票", "bid": "会議：話したい度・質問の相手", "trust": "会議：始めの信頼度",
           "reactive_planner": "探索：次にすることを決める", "kill_module": "探索：キル", "mission_module": "探索：タスク",
           "move_module": "探索：移動", "surveillance_module": "探索：監視カメラ", "report_module": "探索：通報",
           "emergency_module": "探索：緊急会議", "emergency_call": "探索：緊急会議", "codegen": "探索：動きのコードを書く",
           "semantic_memory": "探索：記憶の更新", "episodic_memory": "探索：記憶の更新", "meeting_reflector": "会議のあとの振り返り",
           "kill_witness": "探索：キルを見たとき"}


def _label(r: dict) -> str:
    if r.get("kind") == "trust" and r.get("meeting") is None:
        return "探索：信頼度"
    return KIND_JA.get(r.get("kind"), ("会議：" if r.get("meeting") is not None else "探索：") + str(r.get("kind")))


def load(history_dir: Any) -> List[dict]:
    rows = []
    for f in ("thoughts.jsonl", "brain/thoughts.jsonl"):
        p = Path(history_dir) / "system" / f
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return sorted(rows, key=lambda r: r.get("wall") or 0)


def table(rows: List[dict]) -> str:
    out = ["| 呼び出し | 要約が返った | 入力トークン（平均） | 思考トークン（平均） | 頼めなかった |", "|---|---|---|---|---|"]
    kinds = sorted({_label(r) for r in rows})

    def line(name: str, mine: List[dict]) -> str:
        ok = [r for r in mine if "error" not in r]
        avg = (lambda k: f"{sum(r.get(k) or 0 for r in ok) / len(ok):,.0f}") if ok else (lambda k: "—")
        return (f"| {name} | {sum(bool(r.get('summary')) for r in ok)}/{len(ok)} | {avg('input')} | {avg('reasoning')} | "
                f"{len(mine) - len(ok)} |")
    return "\n".join(out + [line(k, [r for r in rows if _label(r) == k]) for k in kinds] + [line("**合計**", rows)])


def write_report(history_dir: Any) -> Optional[dict]:
    """thoughts.md を書き、{"calls", "summaries", "table", "path"} を返す。記録がなければ None"""
    rows = load(history_dir)
    if not rows:
        return None
    got = [r for r in rows if r.get("summary")]
    errs = sorted({r["error"] for r in rows if r.get("error")})
    out = ["# 思考の要約", "", "OpenAI が作った要約で、生の内部思考ではない。空だった呼び出しは表の数だけに入っている。", "", table(rows), ""]
    if errs:
        out += ["頼めなかった理由：", ""] + [f"- {e}" for e in errs[:5]] + [""]
    out += [f"## 返ってきた要約（{len(got)} 件）", ""]
    for r in got:
        where = f"会議{r['meeting']}・" if r.get("meeting") is not None else ""
        quote = "\n".join("> " + x for x in r["summary"].splitlines())
        out += [f"### {where}tick {r.get('tick')}　{r.get('who')}（{_label(r)}）", "", quote, "", f"このときの答え：{r.get('reply') or '—'}", ""]
    if not got:
        out += ["1 件も返らなかった。", ""]
    path = Path(history_dir) / "system" / "thoughts.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return {"calls": len(rows), "summaries": len(got), "table": table(rows), "path": str(path)}


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("使い方：python -m mineland.aria.thoughts <試合のフォルダ>/history")
        return 2
    hist = Path(args[0])
    hist = hist if (hist / "system").is_dir() else hist / "history"
    r = write_report(hist)
    if r is None:
        print(f"{hist}/system に thoughts.jsonl がない（--record-thoughts を付けて回した試合だけ作れる）")
        return 1
    print(f"{r['table']}\n\n{r['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
