"""思考の要約（reasoning summary）が受け取れるかを確かめる短いスクリプト。

OpenAI の API は生の内部思考を公開していない。公式に受け取れるのは要約だけで、毎回返るとは限らない。
会議に組み込む前に、手元のキーとモデルで次を確かめる。

  1. 要約が返るか、何回に 1 回返るか（組織の本人確認が要ると言われないか）
  2. 会議サーバーの今の設定と比べて、トークン・時間・費用が大きく変わらないか。
     今の設定がどちらの API を使っているかも表示する（要約は Responses API だけ。langchain-openai の新しい版は、
     gpt-6 系にツールを付けると自動で Responses API を使うので、版によって違う）
  3. ツールの結果を返して続きを呼んでも、エラーにならないか（会議の 1 ターンは何度か往復するため）

場面は作り物（キルをしたインポスターが、居場所を聞かれて発言する）。プロンプトと speak ツールは会議サーバーと同じものを使う。

使い方（コンテナの deepagents の環境で、brain/ から。API キーは ../scripts/.env から読む）：

    python check_reasoning.py                    # 今の設定と、要約を頼む設定を 5 回ずつ
    python check_reasoning.py --repeat 10 --effort low
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PRICE = {"gpt-6-luna": (0.10, 0.50)}     # 100 万トークンあたりのドル（入力, 出力）
ROLES = {"Noah": "imposter", "Michael": "imposter", "Steve": "crewmate", "Olivia": "crewmate",
         "James": "crewmate", "Ethan": "crewmate", "Emma": "crewmate"}
ME, MATE, VICTIM = "Noah", "Michael", "Emma"
HISTORY = """tick 2100 | Storage | タスクのふり | Storage でタスクのふりをした
tick 2480 | Electrical | 目撃 | Emma を見た（ひとりだった）
tick 2520 | Electrical | キル | Emma をキルした
tick 2700 | Medbay | 移動 | Electrical から Medbay へ移動した
tick 2760 | Medbay | 目撃 | Olivia を見た"""
CHAT = """Steve：Electrical で Emma の死体を見つけた。tick 2900くらい。最後に Emma を見たのは誰？
Olivia：tick 2760くらいに Medbay で Noah を見たよ。Electrical のほうから来た。
Steve：Noah、その前はどこにいた？"""


def build() -> tuple[str, str]:
    """会議サーバーと同じ文面の (system, user)"""
    import core  # noqa: PLC0415
    rules = core.game_state_text(list(ROLES), ROLES, [VICTIM], {})
    system = core.reword("imposter", core.imposter_prompt(ME, MATE, rules_text=rules, trust=True))
    user = (f"/history.log（あなたの行動と目撃の記録）：\n{HISTORY}\n\nここまでの発言：\n{CHAT}\n\n"
            "あなたの番。speak で発言する。")
    return system, user


def speak_tool():
    import core  # noqa: PLC0415
    return core.make_speak(ME, core.TurnBook(), [p for p in ROLES if p != VICTIM])


def make_model(mode: str, a):
    """mode が now なら会議サーバーと同じ設定、summary なら要約を頼む設定"""
    from langchain_openai import ChatOpenAI  # noqa: PLC0415
    kw = dict(model=a.model, api_key=os.environ.get("OPENAI_API_KEY") or "EMPTY", max_retries=2, timeout=120)
    if a.base_url:
        kw["base_url"] = a.base_url
    if mode == "now":
        if a.effort:
            kw["reasoning_effort"] = a.effort
    else:       # store=False：会話を OpenAI 側に保存させない（Responses API は既定で保存する）
        kw.update(use_responses_api=True, store=False,
                  reasoning={"summary": "auto", **({"effort": a.effort} if a.effort else {})})
    return ChatOpenAI(**kw)


def summary_of(msg) -> str:
    """返事から思考の要約を取り出す（なければ空）"""
    items = [b for b in msg.content if isinstance(b, dict) and b.get("type") == "reasoning"] \
        if isinstance(msg.content, list) else []
    extra = msg.additional_kwargs.get("reasoning")
    if not items and isinstance(extra, dict):
        items = [extra]
    return "\n".join(str(s.get("text") or "") for it in items for s in (it.get("summary") or [])
                     if isinstance(s, dict)).strip()


def safe(e: Exception) -> str:
    return re.sub(r"sk-[^\s'\"]+", "sk-****", f"{type(e).__name__}: {e}")[:400]


def once(mode: str, a, system: str, user: str, follow: bool = False) -> dict:
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage  # noqa: PLC0415
    row: dict = {"mode": mode}
    t0 = time.time()
    try:
        llm = make_model(mode, a).bind_tools([speak_tool()])
        msgs = [SystemMessage(system), HumanMessage(user)]
        r = llm.invoke(msgs)
        row["sec"] = round(time.time() - t0, 1)
        u = r.usage_metadata or {}
        row["api"] = "Responses" if r.response_metadata.get("object") == "response" else "Chat Completions"
        row.update(input=u.get("input_tokens", 0), output=u.get("output_tokens", 0),
                   reasoning=(u.get("output_token_details") or {}).get("reasoning", 0), summary=summary_of(r),
                   speech=next((c["args"].get("text", "") for c in r.tool_calls if c["name"] == "speak"), ""))
        if follow and r.tool_calls:
            try:
                llm.invoke(msgs + [r] + [ToolMessage("発言した。このターンはこれで終わり。", tool_call_id=c["id"])
                                         for c in r.tool_calls])
                row["follow"] = "ok"
            except Exception as e:  # noqa: BLE001
                row["follow"] = safe(e)
    except Exception as e:  # noqa: BLE001
        row.update(error=safe(e), sec=round(time.time() - t0, 1))
    return row


def report(rows: list[dict], model: str) -> str:
    out = ["| | 今の設定 | 要約を頼む設定 |", "|---|---|---|"]
    by = {m: [r for r in rows if r["mode"] == m] for m in ("now", "summary")}
    ok = {m: [r for r in v if "error" not in r] for m, v in by.items()}

    def line(name, f):
        out.append(f"| {name} | " + " | ".join(f(m) if ok[m] else "—" for m in ("now", "summary")) + " |")
    out.append("| 成功 | " + " | ".join(f"{len(ok[m])}/{len(by[m])}" for m in ("now", "summary")) + " |")
    line("使われた API", lambda m: "・".join(sorted({r["api"] for r in ok[m]})))
    line("要約が返った", lambda m: f"{sum(bool(r['summary']) for r in ok[m])}/{len(ok[m])}")
    line("speak で発言した", lambda m: f"{sum(bool(r['speech']) for r in ok[m])}/{len(ok[m])}")
    for name, k in (("入力トークン", "input"), ("出力トークン（思考を含む）", "output"), ("うち思考", "reasoning"), ("秒", "sec")):
        line(name, lambda m, k=k: f"{mean(r[k] for r in ok[m]):.1f}" if k == "sec" else f"{mean(r[k] for r in ok[m]):.0f}")
    if model in PRICE:
        i, o = PRICE[model]
        line("1 回の費用（ドル。割引前）",
             lambda m: f"{mean((r['input'] * i + r['output'] * o) / 1e6 for r in ok[m]):.5f}")
    fol = [r["follow"] for r in rows if r.get("follow")]
    out += ["", "続きの呼び出し（ツールの結果を返したあと）：" + ("、".join(fol) if fol else "試せなかった")]
    errs = sorted({r["error"] for r in rows if "error" in r})
    if errs:
        out += ["", "エラー："] + [f"- {e}" for e in errs]
        if any("verif" in e.lower() for e in errs):
            out.append("→ 組織の本人確認が必要。OpenAI の管理画面（Settings → Organization → General）で確かめる")
    return "\n".join(out)


def verdict(rows: list[dict]) -> str:
    r = [x for x in rows if x["mode"] == "summary" and "error" not in x]
    n = sum(bool(x["summary"]) for x in r)
    if not r:
        return "判定：要約を頼む設定が 1 回も成功しなかった。上のエラーを見る"
    if n == 0:
        return "判定：呼び出しは成功したが、要約は 1 回も返らなかった。--effort medium や high でも試す"
    return f"判定：要約を受け取れる（{len(r)} 回中 {n} 回）"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="思考の要約が受け取れるかを確かめる")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default=None, help="考える量（low・medium・high。省略するとモデルの既定）")
    ap.add_argument("--repeat", type=int, default=5, help="設定ごとの回数")
    ap.add_argument("--env-file", default=None, help="API キーを読む .env（省略すると ../scripts/.env）")
    ap.add_argument("--base-url", default=None, help="OpenAI 互換の別の呼び出し口（テスト用）")
    ap.add_argument("--out", default=None, help="結果の JSON（省略すると ../logs/reasoning_check_<日時>.json）")
    a = ap.parse_args(argv)
    env = Path(a.env_file) if a.env_file else HERE.parent / "scripts" / ".env"
    if env.is_file():
        from dotenv import load_dotenv  # noqa: PLC0415
        load_dotenv(env)
    elif a.env_file:
        raise SystemExit(f"{a.env_file} がない")
    if not a.base_url and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY がない（../scripts/.env に書く）")
    system, user = build()
    n = max(1, a.repeat)
    from importlib.metadata import version  # noqa: PLC0415
    print(f"langchain-openai {version('langchain-openai')}")
    print(f"{a.model}（考える量 {a.effort or 'モデルの既定'}）を {n} 回ずつ呼ぶ…", flush=True)
    jobs = [(m, m == "summary" and i == 0) for i in range(n) for m in ("now", "summary")]
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(lambda j: once(j[0], a, system, user, j[1]), jobs))
    print("\n" + report(rows, a.model) + "\n\n" + verdict(rows))
    shown = [r for r in rows if r.get("summary")][:2]
    for k, r in enumerate(shown, 1):
        print(f"\n── 例 {k} ──\n【思考の要約】\n{r['summary']}\n【発言】\n{r['speech'] or '（speak を使わなかった）'}")
    out = Path(a.out) if a.out else HERE.parent / "logs" / f"reasoning_check_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, "effort": a.effort, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n結果：{out}")
    return 0 if any(r.get("summary") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
