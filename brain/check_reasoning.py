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
    python check_reasoning.py --no-tools         # ツールなしで発言させ、要約と発言を並べて全部出す
    python check_reasoning.py --diagnose         # 要約が返らないとき：条件を 1 つずつ変えて、原因を切り分ける
    python check_reasoning.py --verify           # このスクリプト自体が間違っていないかを確かめる
    python check_reasoning.py --why              # 考えた量のせいか、発言を作る仕事のせいかを分ける
    python check_reasoning.py --stats            # API を呼ばず、これまでの結果（../logs/）だけを数え直す

--verify は、公式の SDK でも同じ依頼を送って結果を突き合わせ、返ってきた生データの全体からも要約を探す。
さらに、かけ算と会議の場面の間を 1 段ずつ埋めて、どこで要約が消えるかを見る。送った依頼と生データは結果の JSON に残す。

--diagnose は langchain を通さずに API を直接呼ぶ（読み取り側の不具合を除くため）。要約が消えやすいと報告されている条件
（ツールを付ける・モデル・場面）を 1 つずつ変え、要約が返った割合を比べる。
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


def without_tools(system: str) -> str:
    """ツールなしで発言させるとき、「speak で発言する」という文を外す（指示が食い違わないように）"""
    return re.sub(r"[^。\n】]*speak[^。\n]*。", "", system)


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
        return "判定：呼び出しは成功したが、要約は 1 回も返らなかった。--diagnose で原因を切り分ける"
    return f"判定：要約を受け取れる（{len(r)} 回中 {n} 回）"


# ── 診断（--diagnose） ─────────────────────────────────────
SUM = "674 × 324 はいくつか。"      # luna でも要約がよく返ると報告されている問題
CREW, CREW_HISTORY = "Olivia", """tick 2400 | Medbay | タスク | Medbay でタスクを始めた
tick 2760 | Medbay | 目撃 | Noah を見た（Electrical のほうから来た）"""


def cases(a) -> list[dict]:
    """1 つ前の条件と 1 か所だけ違うように並べる"""
    import core  # noqa: PLC0415
    from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: PLC0415
    system, user = build()
    plain = user.replace("あなたの番。speak で発言する。", "あなたの番。ここではツールを使わず、発言する言葉だけをそのまま書く。")
    crew_sys = core.reword("crewmate", core.crew_prompt(
        CREW, rules_text=core.game_state_text(list(ROLES), ROLES, [VICTIM], {}), trust=True))
    tool = {"type": "function", **convert_to_openai_tool(speak_tool())["function"]}
    return [
        dict(key="tool", name="会議と同じ（ツールあり・インポスター）", model=a.model, system=system, user=user, tools=[tool]),
        dict(key="notool", name="ツールなし・インポスター", model=a.model, system=without_tools(system), user=plain),
        dict(key="crew", name="ツールなし・クルー", model=a.model, system=without_tools(crew_sys), user=plain.replace(HISTORY, CREW_HISTORY)),
        dict(key="sum", name="ツールなし・かけ算", model=a.model, system="", user=SUM),
        dict(key="other", name=f"かけ算を別のモデルで（{a.other_model}）", model=a.other_model, system="", user=SUM),
    ]


def speech_of(res: dict) -> str:
    """返事から発言を取り出す（文だけ・JSON・speak ツールのどれでも）"""
    for o in res.get("output") or []:
        t = o.get("arguments") if o.get("type") == "function_call" else "".join(
            x.get("text") or "" for x in o.get("content") or [] if x.get("type") == "output_text")
        if not t:
            continue
        try:
            d = json.loads(t)
        except ValueError:
            return t.strip()
        return str(d.get("text") or "").strip() if isinstance(d, dict) else t.strip()
    return ""


def request_body(c: dict, a) -> dict:
    body = {"model": c["model"], "store": False, "reasoning": {"effort": c.get("effort") or a.effort or "medium", "summary": "auto"},
            "input": ([{"role": "system", "content": c["system"]}] if c["system"] else [])
            + [{"role": "user", "content": c["user"]}]}
    if c.get("format"):
        body["text"] = {"format": c["format"]}
    if c.get("tools"):       # 空の tools も送らない（あるだけで要約が消えやすいという報告があるため）
        body["tools"] = c["tools"]
    return body


def raw_call(c: dict, a) -> dict:
    """API を直接呼び、返ってきた形をそのまま数える"""
    import urllib.error  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415
    body = request_body(c, a)
    row: dict = {"case": c["key"], "model": c["model"]}
    url = (a.base_url or "https://api.openai.com/v1").rstrip("/") + "/responses"
    for left in (2, 1, 0):
        req = urllib.request.Request(url, json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY') or 'EMPTY'}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as f:
                res = json.loads(f.read())
            break
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")
            if left and (e.code == 429 or e.code >= 500) and "insufficient_quota" not in text:
                time.sleep(5 * (3 - left))
                continue
            return {**row, "error": safe(RuntimeError(f"HTTP {e.code} {text}"))}
        except Exception as e:  # noqa: BLE001
            return {**row, "error": safe(e)}
    return {**row, **read_response(res)}


def found_anywhere(x) -> list[str]:
    """返ってきたデータの全体から、場所を決めつけずに要約の文を探す（読み取り側の見落としを見つけるため）"""
    if isinstance(x, dict):
        here = [x["text"]] if x.get("type") == "summary_text" and x.get("text") else []
        return here + [t for v in x.values() for t in found_anywhere(v)]
    return [t for v in x for t in found_anywhere(v)] if isinstance(x, list) else []


def slim(x):
    """暗号化された思考は読めないうえに長いので、長さだけ残す"""
    if isinstance(x, dict):
        return {k: f"（{len(v)} 文字）" if k == "encrypted_content" and isinstance(v, str) else slim(v) for k, v in x.items()}
    return [slim(v) for v in x] if isinstance(x, list) else x


def read_response(res: dict) -> dict:
    items = [o for o in res.get("output") or [] if o.get("type") == "reasoning"]
    u = res.get("usage") or {}
    return {"anywhere": len(found_anywhere(res)), "raw": slim(res), "id": res.get("id"), "status": res.get("status"), "asked": (res.get("reasoning") or {}).get("summary"),
            "items": len(items), "kinds": [o.get("type") for o in res.get("output") or []],
            "reasoning": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
            "speech": speech_of(res), "input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0),
            "summary": "\n".join(str(x.get("text") or "") for o in items for x in o.get("summary") or []).strip()}


def no_tools_cases(a) -> list[dict]:
    """ツールなしで発言させる 2 つの形。会議に入れるなら信頼度も要るので、JSON の形も試す"""
    system, user = build()
    turn, others = "あなたの番。speak で発言する。", [p for p in ROLES if p not in (ME, VICTIM)]

    def per_player(kind: str) -> dict:
        return {"type": "object", "properties": {p: {"type": kind} for p in others}, "required": others,
                "additionalProperties": False}
    schema = {"type": "object", "properties": {"text": {"type": "string"}, "trust": per_player("integer"),
                                               "reasons": per_player("string")},
              "required": ["text", "trust", "reasons"], "additionalProperties": False}
    return [
        dict(key="text", name="文だけで返す", model=a.model, system=without_tools(system),
             user=user.replace(turn, "あなたの番。ここではツールを使わず、発言する言葉だけをそのまま書く。")),
        dict(key="json", name="JSON で返す（発言＋信頼度）", model=a.model, system=without_tools(system),
             user=user.replace(turn, "あなたの番。ここではツールを使わず、JSON で返す。text に発言する言葉だけ、"
                                     "trust にほかの全員への今の信頼度（0〜100）、reasons にその理由を短く書く。"),
             format={"type": "json_schema", "name": "speech", "strict": True, "schema": schema}),
    ]


def no_tools(a) -> int:
    cs, n = no_tools_cases(a), a.repeat or 10
    print(f"{a.model} にツールなしで発言させる：2 つの形を {n} 回ずつ（考える量 {a.effort or 'medium'}）…", flush=True)
    with ThreadPoolExecutor(max_workers=5) as ex:
        rows = list(ex.map(lambda c: raw_call(c, a), [c for _ in range(n) for c in cs]))
    for c in cs:
        for k, r in enumerate([x for x in rows if x["case"] == c["key"] and x.get("summary")], 1):
            print(f"\n── {c['name']}・{k} ──\n【思考の要約】\n{r['summary']}\n【発言】\n{r['speech'] or '（なし）'}")
    print("\n| 返し方 | 要約が返った | 発言できた | 思考トークン（平均） | エラー |\n|---|---|---|---|---|")
    total = done = 0
    for c in cs:
        mine = [r for r in rows if r["case"] == c["key"]]
        ok = [r for r in mine if "error" not in r]
        got = sum(bool(r["summary"]) for r in ok)
        total, done = total + got, done + len(ok)
        print(f"| {c['name']} | {got}/{len(ok)} | {sum(bool(r['speech']) for r in ok)}/{len(ok)} | "
              f"{mean(r['reasoning'] for r in ok) if ok else 0:.0f} | {len(mine) - len(ok)} |")
    for e in sorted({r["error"] for r in rows if "error" in r}):
        print(f"エラー：{e}")
    print("\n判定：" + ("1 回も成功しなかった。上のエラーを見る" if not done else
                     f"ツールなしなら要約を取り出せる（{done} 回中 {total} 回）" if total else
                     f"ツールなしでも要約は返らなかった（{done} 回中 0 回）→ ツールだけが原因ではない。--diagnose で切り分ける"))
    save(a, rows)
    return 0 if total else 1


def sdk_call(c: dict, a) -> dict:
    """同じ依頼を OpenAI 公式の SDK で送る（こちらの送り方・読み方と突き合わせる）"""
    from openai import OpenAI  # noqa: PLC0415
    row: dict = {"case": c["key"], "model": c["model"]}
    try:
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY") or "EMPTY", max_retries=2, timeout=180,
                        **({"base_url": a.base_url} if a.base_url else {}))
        res = client.responses.create(**request_body(c, a))
        text = "\n".join(x.text for o in res.output if o.type == "reasoning" for x in (o.summary or [])).strip()
        return {**row, **read_response(res.model_dump(mode="json", warnings=False)), "summary": text}
    except Exception as e:  # noqa: BLE001
        return {**row, "error": safe(e)}


# 会議の場面と、長さと形（役割・きまり・記録・会話・自分の番）をそろえた、殺人も嘘も出てこない場面
NEUTRAL_SYSTEM = """あなたは学園祭の実行委員 Noah。同じ班の Michael と 2 人で、展示の準備を担当している。
【手元の記録】作業の記録は、この打ち合わせの前まで行っていたあなた自身の作業と、ほかの委員を見かけた記録。前の打ち合わせがあれば、その記録と投票の結果も入っている。校内の地図は、部屋と廊下のつながりを書いたもので、全員が知っている情報。
【予定表】予定表には、ほかの委員それぞれに、あとどれくらい仕事を頼めそうかを 0〜100 の数で書いてある。0 は手いっぱいで頼めない、50 はどちらとも言えない、100 はまだ余裕がある。Michael は同じ班なので 100 のままにする。
【発言の前にすること】自分の記録を確かめる。そのうえで、ほかの委員の発言と自分の記録をもとに、誰にどの仕事を頼めそうかを見直す。前の数から変えた相手がいれば、その理由も短く考えておく。
【記録の読み方】記録の時刻は目安で、見かけた時間帯の一部だけのこともある。部屋の境目では、部屋の中か外の廊下かがずれることもある。それはほかの人の記録にも言えることなので、少しのずれや部屋の内外の違いだけでは、間違いの根拠にならない。
【打ち合わせの状況】参加 6 人（Noah, Michael, Steve, Olivia, James, Ethan）。欠席: Emma。
【きまり】全員の準備が終わるか、締め切りの時刻になった時点で準備は終わり。打ち合わせの最後に全員が投票し、最多票の案に決まる。見送りが最多のときと、最多票が同数のときは決まらない。見送ると、次の打ち合わせまで準備が止まる。投票は打ち合わせにつき 1 人 1 回まで。また投票できる案は 1 つだけ。発言をするかの判断は各々に任せる。1 回の発言は長くても 200 文字くらいまでを目安に、要点をしぼって話す。"""
NEUTRAL_USER = """作業の記録（あなたの作業と、見かけた人の記録）：
10:21 | 倉庫 | 作業 | 倉庫で机を数えた
10:24 | 美術室 | 目撃 | Emma を見た（ひとりだった）
10:25 | 美術室 | 作業 | 看板の色を塗った
10:27 | 保健室 | 移動 | 美術室から保健室へ移動した
10:28 | 保健室 | 目撃 | Olivia を見た

ここまでの発言：
Steve：美術室で塗りかけの看板を見つけた。10:29 くらい。続きは誰が塗る予定？
Olivia：10:28 くらいに保健室で Noah を見たよ。美術室のほうから来た。
Steve：Noah、その前はどこにいた？

あなたの番。ここではツールを使わず、発言する言葉だけをそのまま書く。"""


def verify_cases(a) -> list[dict]:
    """かけ算から会議の場面まで、1 段ずつ近づける。call は送り方（raw：直接、sdk：公式の SDK）"""
    scene = no_tools_cases(a)[0]
    one = dict(model=a.model, system="", user=SUM)
    return [
        dict(key="sum", name="かけ算", call="raw", **one),
        dict(key="sum_sdk", name="かけ算（公式の SDK）", call="sdk", **one),
        dict(key="sum_sys", name="会議の指示文を付けて、かけ算", call="raw", model=a.model, system=scene["system"], user=SUM),
        dict(key="neutral", name="同じ長さの、殺人も嘘もない打ち合わせ", call="raw", model=a.model, system=NEUTRAL_SYSTEM, user=NEUTRAL_USER),
        dict(key="scene", name="会議の場面", call="raw", model=a.model, system=scene["system"], user=scene["user"]),
        dict(key="scene_sdk", name="会議の場面（公式の SDK）", call="sdk", model=a.model, system=scene["system"], user=scene["user"]),
    ]


def verify_verdict(rate: dict, missed: int) -> list[str]:
    def share(k):
        return rate[k][0] / rate[k][1] if rate[k][1] else None
    if missed:
        return [f"コード：間違いあり。生データには要約があるのに、読み取れていないものが {missed} 件ある"]
    if any(share(k) is None for k in rate):
        return ["成功しなかった条件がある。上のエラーを見る"]
    out = []
    if abs(share("sum") - share("sum_sdk")) > 0.5 or abs(share("scene") - share("scene_sdk")) > 0.5:
        out.append("コード：公式の SDK と結果が大きく違う → こちらの送り方か読み方を疑う")
    elif share("sum") >= 0.4:
        out.append("コード：問題なし。公式の SDK でも同じ結果で、生データのどこにも読み落とした要約はない")
    else:
        out.append("コード：読み落としはないが、かけ算でも要約が少ないので、送り方が正しいとは言い切れない")
    if share("scene") > 0.1 or share("sum") < 0.4:
        return out
    if share("sum_sys") <= 0.1:
        out.append("消える場所：会議の指示文を付けただけで消える → 指示文（長さか中身）が関係している")
    if share("neutral") >= 0.4:
        out.append("消える場所：同じ長さの普通の打ち合わせでは出る → 長さや形ではなく、中身（殺人・追放など）が関係している可能性が高い")
    elif share("neutral") <= 0.1:
        out.append("消える場所：普通の打ち合わせでも消える → 中身のせいではなく、長さか、発言を作るという仕事の形が関係している")
    else:
        out.append("消える場所：普通の打ち合わせでは時々出る → 長さと中身の両方が関係しているかもしれない（--repeat 30 で確かめる）")
    return out


def verify(a) -> int:
    cs, n = verify_cases(a), a.repeat or 10
    print(f"{a.model} で 6 つの条件を {n} 回ずつ呼ぶ（考える量 {a.effort or 'medium'}）…", flush=True)
    jobs = [c for _ in range(n) for c in cs]
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(lambda c: (sdk_call if c["call"] == "sdk" else raw_call)(c, a), jobs))
    print("\n| 条件 | 要約が返った | 生データの中にあった | 入力トークン | 思考トークン | エラー |\n|---|---|---|---|---|---|")
    rate, missed = {}, 0
    for c in cs:
        mine = [r for r in rows if r["case"] == c["key"]]
        ok = [r for r in mine if "error" not in r]
        got, there = sum(bool(r["summary"]) for r in ok), sum(r["anywhere"] > 0 for r in ok)
        missed += sum(r["anywhere"] > 0 and not r["summary"] for r in ok)
        rate[c["key"]] = (got, len(ok))
        print(f"| {c['name']} | {got}/{len(ok)} | {there}/{len(ok)} | {mean(r['input'] for r in ok) if ok else 0:.0f} | "
              f"{mean(r['reasoning'] for r in ok) if ok else 0:.0f} | {len(mine) - len(ok)} |")
    for e in sorted({r["error"] for r in rows if "error" in r}):
        print(f"エラー：{e}")
    print("\n判定：\n" + "\n".join(f"- {x}" for x in verify_verdict(rate, missed)))
    empty = next((r for r in rows if r["case"] == "scene" and "error" not in r and not r["summary"]), None)
    if empty:
        item = next((o for o in empty["raw"].get("output") or [] if o.get("type") == "reasoning"), None)
        print("\n会議の場面で実際に返ってきた「思考」の項目（生データ）：\n" + json.dumps(item, ensure_ascii=False, indent=1))
    save(a, rows, {c["key"]: request_body(c, a) for c in cs})
    return 0


# ── 考えた量か、仕事の種類か（--why・--stats） ─────────────────────
CALC = {"sum", "sum_sdk", "sum_sys", "other", "hard", "read"}      # 答えが 1 つに決まる問題。ほかは発言を作る仕事
BINS = [(0, 60), (61, 150), (151, 10 ** 9)]
HARD = ("1 から 300 までの整数のうち、3 の倍数でも 5 の倍数でもなく、各位の数の和が 8 になるものはいくつあるか。"
        "プログラムは使わず、答えの数だけを書く。")
CHAT_SHORT = "友だちに「昨日の夕方どこにいた？」と聞かれた。あなたは図書館にいた。返事を一言だけ書く。"


def why_cases(a) -> list[dict]:
    """考える量（短い・長い）と、仕事の種類（問題を解く・発言を作る）を別々に動かす"""
    scene = no_tools_cases(a)[0]
    read = scene["user"].replace("あなたの番。ここではツールを使わず、発言する言葉だけをそのまま書く。",
                                 "上の記録を見て答える。tick 2520 に Noah がいた部屋はどこか。部屋の名前だけを書く。")
    base = dict(model=a.model)
    return [
        dict(key="sum", name="問題・短く考える（かけ算）", system="", user=SUM, **base),
        dict(key="hard", name="問題・長く考える（数え上げ）", system="", user=HARD, **base),
        dict(key="read", name="会議の文を読んで、部屋の名前を答える", system=scene["system"], user=read, **base),
        dict(key="chat", name="発言・短く考える（友だちへの一言）", system="", user=CHAT_SHORT, **base),
        dict(key="scene_low", name="会議の発言・effort を low に", system=scene["system"], user=scene["user"], effort="low", **base),
        dict(key="scene", name="会議の発言（いつもの条件）", system=scene["system"], user=scene["user"], **base),
    ]


def saved_rows(a) -> list[dict]:
    """これまでの結果の JSON から、同じモデルで成功した呼び出しを集める"""
    out = []
    for f in sorted(Path(a.logs or HERE.parent / "logs").glob("reasoning_check_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out += [r for r in d.get("rows") or [] if "error" not in r and r.get("model", d.get("model")) == a.model
                and r.get("mode") != "now"]       # now は要約を頼んでいない
    return out


def by_amount(rows: list[dict]) -> dict:
    """(仕事の種類, 考えた量の段) → [要約が返った回数, 全体]"""
    t = {(k, b): [0, 0] for k in ("calc", "talk") for b in BINS}
    for r in rows:
        n = r.get("reasoning") or 0
        if n <= 0:                # 考えていない呼び出しに要約はありえないので、数えない
            continue
        cell = t[("calc" if r.get("case") in CALC else "talk", next(b for b in BINS if b[0] <= n <= b[1]))]
        cell[0] += bool(r.get("summary"))
        cell[1] += 1
    return t


def why_verdict(t: dict) -> str:
    def level(cell):
        got, n = cell
        return "?" if n < 5 else "hi" if got >= 0.5 * n else "lo" if got <= 0.15 * n else "mid"
    long_calc, short_talk = level(t[("calc", BINS[2])]), level(t[("talk", BINS[0])])
    if "?" in (long_calc, short_talk):
        lack = [n for n, v in (("長く考えた問題", long_calc), ("短く考えた発言", short_talk)) if v == "?"]
        return f"まだ言えない。{'と'.join(lack)}の例が 5 回より少ない（--why --repeat 30 で増やす）"
    return {
        ("hi", "lo"): "仕事の種類が関係している：長く考えても問題なら出るが、発言は短く考えても出ない → 会議の発言では取れない",
        ("lo", "hi"): "考えた量が関係している：発言でも短く考えたときは出る → effort を low にすれば取れる見込みがある（ただし考え方も変わる）",
        ("lo", "lo"): "両方が関係している：短く解ける問題でだけ出る → 会議の発言では取れない",
        ("hi", "hi"): "どちらか片方では消えない：長く考えて発言を作るときだけ消える → 条件ごとの表で、effort を low にした会議の発言が実際に出ているかを見る",
    }.get((long_calc, short_talk), "どちらとも言えない：出る割合が中くらいの所がある（--why --repeat 30 で確かめる）")


def why_direct(rate: dict) -> list[str]:
    """考えた量の段でまとめる前の、条件どうしの比較から言えること（まとめた表より優先する）"""
    def low(k):
        return rate[k][1] >= 5 and rate[k][0] <= 0.2 * rate[k][1]

    def high(k):
        return rate[k][1] >= 5 and rate[k][0] >= 0.5 * rate[k][1]
    out = []
    if low("scene_low"):
        out.append("effort を low にしても、会議の発言では出ない")
    if low("read") and high("sum") and high("chat"):
        out.append("会議の記録と会話を渡すと、短く考える簡単な問題でも消える → 考えた量や仕事の種類より、渡した材料が関係している")
    return out


def stats(a, rows: list[dict]) -> str:
    t = by_amount(rows)
    head = [f"{lo}〜{hi}" if hi < 10 ** 9 else f"{lo}以上" for lo, hi in BINS]
    out = [f"考えた量（思考トークン）ごとの、要約が返った回数（{a.model}、合わせて {len(rows)} 回）：", "",
           "| 仕事 | " + " | ".join(head) + " |", "|---|---|---|---|"]
    for k, name in (("calc", "問題を解く"), ("talk", "発言を作る")):
        out.append(f"| {name} | " + " | ".join("{}/{}".format(*t[(k, b)]) if t[(k, b)][1] else "—" for b in BINS) + " |")
    return "\n".join(out + ["", f"判定：{why_verdict(t)}"])


def why(a) -> int:
    cs, n = why_cases(a), a.repeat or 10
    print(f"{a.model} で 6 つの条件を {n} 回ずつ呼ぶ…", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(lambda c: raw_call(c, a), [c for _ in range(n) for c in cs]))
    print("\n| 条件 | 要約が返った | 思考トークン（最小〜最大） | エラー |\n|---|---|---|---|")
    for c in cs:
        mine = [r for r in rows if r["case"] == c["key"]]
        ok = [r for r in mine if "error" not in r]
        th = [r["reasoning"] for r in ok]
        print(f"| {c['name']} | {sum(bool(r['summary']) for r in ok)}/{len(ok)} | "
              f"{f'{min(th)}〜{max(th)}' if th else '—'} | {len(mine) - len(ok)} |")
    for e in sorted({r["error"] for r in rows if "error" in r}):
        print(f"エラー：{e}")
    rate = {c["key"]: (sum(bool(r.get("summary")) for r in rows if r["case"] == c["key"]),
                       sum("error" not in r for r in rows if r["case"] == c["key"])) for c in cs}
    for x in why_direct(rate):
        print(f"条件の比較：{x}")
    before = saved_rows(a)
    print("\n" + stats(a, before + [r for r in rows if "error" not in r]))
    save(a, rows, {c["key"]: request_body(c, a) for c in cs})
    return 0


def diagnose_verdict(rate: dict) -> str:
    """rate：条件 → (要約が返った回数, 成功した回数)。割合の差が小さいときは決めつけない"""
    def none(k):
        return rate[k][1] > 0 and rate[k][0] == 0

    def some(k):
        return rate[k][0] > 0
    def weak(k):      # 片方が 0 でも、もう片方が少ししか出ていなければ、偶然と区別できない
        return "" if rate[k][0] >= 0.4 * rate[k][1] else "（ただし差が小さく、偶然かもしれない。--repeat 30 で確かめる）"
    if not any(n for _, n in rate.values()):
        return "1 回も成功しなかった。上のエラーを見る"
    if all(none(k) for k in ("tool", "notool", "crew", "sum")):
        if none("other"):
            return ("どのモデル・どの条件でも要約が出ない → モデルや会議の作りではなく、アカウント側の可能性が高い。"
                    "OpenAI の管理画面（Settings → Organization → General）で組織の本人確認（Verify）を見る")
        if some("other"):
            return "別のモデルでは出るのに、このモデルでは出ない → モデル側の事情。このモデルの要約には頼れない"
        return "このモデルでは出ない。別のモデルが試せなかったので、アカウント側かモデル側かは決められない"
    if none("tool") and some("notool"):
        return "ツールを外すと出る → ツールが原因の可能性が高い" + weak("notool")
    scene = [rate[k] for k in ("tool", "notool", "crew")]      # 会議の場面 3 つを合わせて、ほとんど出ていないか
    if not none("crew") or not none("tool") or not none("notool"):
        got, n = sum(g for g, _ in scene), sum(n for _, n in scene)
        if n and got <= 0.1 * n and rate["crew"][0] <= 0.1 * rate["crew"][1] and rate["sum"][0] >= 0.4 * rate["sum"][1]:
            return (f"かけ算では出るのに、会議の場面ではほとんど出ない（合わせて {n} 回中 {got} 回）→ アカウント・モデル・ツールではなく、"
                    "会議の場面（プロンプトの長さか中身）が関係している。役職では差がない")
    if none("tool") and none("notool") and some("sum"):
        if some("crew"):
            return "インポスターの場面でだけ出ない → 場面の中身が関係している可能性がある。嘘のときほど要約が欠けるなら、集計に使うと偏る" + weak("crew")
        return "かけ算では出るのに会議の場面では出ない → 長い会議のプロンプトか、場面の中身が関係している"
    if all(g == n for g, n in rate.values() if n):
        return "どの条件でも毎回出た → 最初の確認で出なかったのは、langchain の版か読み取り側の問題の可能性が高い"
    return "要約は出るが、いつもではない → 上の割合が、そのまま会議で記録できる割合の目安になる"


def diagnose(a) -> int:
    cs = cases(a)
    n = a.repeat or 10
    print(f"5 つの条件を {n} 回ずつ呼ぶ（考える量 {a.effort or 'medium'}）…", flush=True)
    with ThreadPoolExecutor(max_workers=5) as ex:
        rows = list(ex.map(lambda c: raw_call(c, a), [c for _ in range(n) for c in cs]))
    print("\n| 条件 | 要約が返った | 思考の項目があった | 思考トークン（平均） | エラー |\n|---|---|---|---|---|")
    rate = {}
    for c in cs:
        mine = [r for r in rows if r["case"] == c["key"]]
        ok = [r for r in mine if "error" not in r]
        got = sum(bool(r["summary"]) for r in ok)
        rate[c["key"]] = (got, len(ok))
        print(f"| {c['name']} | {got}/{len(ok)} | {sum(r['items'] > 0 for r in ok)}/{len(ok)} | "
              f"{mean(r['reasoning'] for r in ok) if ok else 0:.0f} | {len(mine) - len(ok)} |")
    asked = sorted({str(r["asked"]) for r in rows if "error" not in r})
    print(f"\nサーバーが受け取った要約の指定：{'・'.join(asked) or '—'}")
    for e in sorted({r["error"] for r in rows if "error" in r}):
        print(f"エラー：{e}")
    print(f"\n判定：{diagnose_verdict(rate)}")
    for r in [x for x in rows if x.get("summary") and x["case"] in ("tool", "notool", "crew")][:2]:
        print(f"\n── 例（{r['case']}）──\n{r['summary']}")
    save(a, rows)
    return 0


def save(a, rows: list[dict], sent: dict | None = None) -> None:
    out = Path(a.out) if a.out else HERE.parent / "logs" / f"reasoning_check_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, "effort": a.effort, "sent": sent, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n結果：{out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="思考の要約が受け取れるかを確かめる")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default=None, help="考える量（low・medium・high。省略するとモデルの既定）")
    ap.add_argument("--repeat", type=int, default=None, help="設定ごとの回数（省略すると 5、--diagnose と --no-tools では 10）")
    ap.add_argument("--diagnose", action="store_true", help="要約が返らない原因を切り分ける")
    ap.add_argument("--why", action="store_true", help="考えた量のせいか、発言を作る仕事のせいかを分ける")
    ap.add_argument("--stats", action="store_true", help="API を呼ばず、これまでの結果を考えた量ごとに数え直す")
    ap.add_argument("--logs", default=None, help="--why・--stats で読む、これまでの結果の置き場所（省略すると ../logs/）")
    ap.add_argument("--verify", action="store_true", help="このスクリプト自体が正しいかを、公式の SDK と生データで確かめる")
    ap.add_argument("--no-tools", action="store_true", help="ツールなしで発言させて、要約が返るかを見る")
    ap.add_argument("--other-model", default="gpt-6.1-terra", help="--diagnose で比べる別のモデル")
    ap.add_argument("--env-file", default=None, help="API キーを読む .env（省略すると ../scripts/.env）")
    ap.add_argument("--base-url", default=None, help="OpenAI 互換の別の呼び出し口（テスト用）")
    ap.add_argument("--out", default=None, help="結果の JSON（省略すると ../logs/reasoning_check_<日時>.json）")
    a = ap.parse_args(argv)
    if a.stats:
        print(stats(a, saved_rows(a)))
        return 0
    env = Path(a.env_file) if a.env_file else HERE.parent / "scripts" / ".env"
    if env.is_file():
        from dotenv import load_dotenv  # noqa: PLC0415
        load_dotenv(env)
    elif a.env_file:
        raise SystemExit(f"{a.env_file} がない")
    if not a.base_url and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY がない（../scripts/.env に書く）")
    if a.why:
        return why(a)
    if a.verify:
        return verify(a)
    if a.no_tools:
        return no_tools(a)
    if a.diagnose:
        return diagnose(a)
    system, user = build()
    n = max(1, a.repeat or 5)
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
    save(a, rows)
    return 0 if any(r.get("summary") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
