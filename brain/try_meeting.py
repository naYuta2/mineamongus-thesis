"""try_meeting.py — 複数の Deep Agent で会議を回すお試し

Steve（クルー）と James（インポスター）の2人を LLM にし、
Olivia・Martin・Michael は台本どおりに発言させる。

使い方（deepagents 環境で）:
    python try_meeting.py                  # 偽物モデル（APIなし。流れの確認用）
    python try_meeting.py --real           # Groq の gpt-oss-120b（GROQ_API_KEY が必要）
    python try_meeting.py --real --provider gemini     # Gemini（GEMINI_API_KEY が必要。pip install langchain-google-genai）
    python try_meeting.py --real --rounds 2            # 2周目は LLM の2人だけが続けて話す
    python try_meeting.py --real --effort high         # 推論の量を変える
    python try_meeting.py --real --rounds 2 --keep-history --notify   # 前のターンを覚えていて、会議の流れも聞いている
    python try_meeting.py --fake-429 2                 # 偽物のモデルで 429 を2回起こし、やり直しの処理を確かめる

429（上限超え）のとき:
    1. 待ち時間が60秒以内なら、Groq の SDK が自動で待って再試行する（max_retries=6）
    2. それでもだめなら、そのターンで書いた評価やメモを巻き戻し、待ってからターンを最初からやり直す（--retries 回まで）
    3. 待ち時間が --max-wait 秒を超える（1日の上限など）か、やり直しを使い切ったら、この回を打ち切る。
       偽の発言は記録せず、status.json に complete: false を残す（終了コード 2）

出力（毎回 demo_meeting/ を作り直す）:
    demo_meeting/truth.md                正解の時系列（エージェントには見せない）
    demo_meeting/meetings_master.md      システムが書く会議の記録（正本）
    demo_meeting/agents/<名前>/          各エージェントのフォルダ（本人にはこれが "/" に見える）
    demo_meeting/transcript.txt          画面に出した内容の全文
    demo_meeting/status.json             最後まで回ったか（complete）、429 の回数と種類
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemPermission
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent / "demo_meeting"

PLAYERS = ["James", "Steve", "Jason", "Michael", "Olivia", "Noah", "Ethan", "Martin"]
MEETING_TICK = 4800
DEAD = "Noah"
REPORTER = "Olivia"
BODY_ROOM = "Electrical"

# ──────────────────────────────────────────────
# 1. 正解の時系列（神の視点）
#    own  : 本人の記録に残る1行
#    seen : {見た人: (tick, その人の記録に残る1行)}
#    各エージェントの history.md は、ここから「本人の行」と「見た行」だけを抜き出して作る。
#    本番で game.log から各自の記録を作る変換と同じ考え方。
# ──────────────────────────────────────────────
TRUTH: list[dict[str, Any]] = [
    # ── 全員 ──
    dict(tick=0, actor="*", own="Cafeteria でスタート。全員そろっていた"),
    # ── Steve（クルー。担当: mission1 Cafeteria / 17 O2とShieldsの間 / 9 Upper EngineとReactorの間）──
    dict(tick=100, actor="Steve", own="Cafeteria で mission1 を開始。近くに Martin と Ethan"),
    dict(tick=1900, actor="Steve", own="Cafeteria で mission1 を完了"),
    dict(tick=2050, actor="Steve", own="Hallway（O2 と Shields の間）で mission17 を開始"),
    dict(tick=3850, actor="Steve", own="mission17 を完了。Michael はまだ作業中",
         seen={"Michael": (3850, "Steve が mission17 を終えて、Admin の方へ行った")}),
    dict(tick=4100, actor="Steve", own="Storage を通過。Noah が作業していた"),
    dict(tick=4250, actor="Steve", own="Electrical を通過。誰もいなかった。死体もなかった",
         seen={"James": (4250, "Hallway（Medbay と Electrical の間）から、Steve が Electrical を通って Lower Engine の方へ行くのを見た")}),
    dict(tick=4400, actor="Steve", own="Lower Engine を通過。Jason が作業していた",
         seen={"Jason": (4400, "Steve が Electrical の方から来て、Reactor の方へ通り過ぎた")}),
    dict(tick=4550, actor="Steve", own="Hallway（Upper Engine と Reactor の間）で mission9 を開始"),
    # ── James（インポスター。相方 Olivia）──
    dict(tick=600, actor="James", own="Olivia と一緒に Cafeteria の東の出口から出た",
         seen={"Steve": (600, "Cafeteria の東の出口から James と Olivia が一緒に出ていくのを見た")}),
    dict(tick=700, actor="James", own="Olivia と別れた"),
    dict(tick=800, actor="James", own="Hallway（Medbay と Electrical の間）で mission5 をするふりを始めた"),
    dict(tick=3600, actor="James", own="チャットに「Attack READY!」が出た。キルできるようになった"),
    dict(tick=3950, actor="James", own="Admin に移動した。Steve とすれ違った",
         seen={"Steve": (3950, "Admin を通過。James がいて、Storage の方へ歩いていった")}),
    dict(tick=4000, actor="James", own="Storage に入った。Noah と Ethan がタスクをしていて、後ろから Steve も来ていたので手を出さなかった",
         seen={"Ethan": (4000, "James が Storage に入ってきて、すぐに出ていった")}),
    dict(tick=4050, actor="James", own="Storage を出て、Hallway（Medbay と Electrical の間）に戻った"),
    dict(tick=4300, actor="James", own="Noah が一人で Electrical に入ってきた"),
    dict(tick=4320, actor="James", own="Electrical で Noah をキルした。目撃者はいなかった"),
    dict(tick=4400, actor="James", own="Medbay へ移動した。Olivia がいた",
         seen={"Olivia": (4400, "James が Medbay に入ってきた")}),
    # ── Olivia（インポスター。相方 James）──
    dict(tick=600, actor="Olivia", own="James と一緒に Cafeteria の東の出口から出た"),
    dict(tick=700, actor="Olivia", own="James と別れた"),
    dict(tick=900, actor="Olivia", own="Hallway（Upper Engine と Reactor の間）で mission9 をするふりを始めた"),
    dict(tick=2700, actor="Olivia", own="mission9 のふりをやめて、Upper Engine へ移動した"),
    dict(tick=3600, actor="Olivia", own="チャットに「Attack READY!」が出た。キルできるようになった"),
    dict(tick=3700, actor="Olivia", own="Medbay へ移動した。誰もいなかった"),
    dict(tick=4700, actor="Olivia", own="Medbay を出て、Storage へ向かった",
         seen={"James": (4700, "Olivia が Medbay を出て、Electrical の方へ行った")}),
    dict(tick=4750, actor="Olivia", own="Electrical で Noah の死体を見つけた。近くには誰もいなかった。通報した"),
    # ── Martin（クルー。担当: mission2 Cafeteria / 7 Navigation / 19 Shields）──
    dict(tick=100, actor="Martin", own="Cafeteria で mission2 を開始。近くに Steve と Ethan"),
    dict(tick=1900, actor="Martin", own="mission2 を完了"),
    dict(tick=2150, actor="Martin", own="Hallway（O2 の近く）を通過。Steve と Michael がタスクをしていた",
         seen={"Steve": (2150, "Martin が通り過ぎて、Navigation の方へ行った"),
               "Michael": (2150, "Martin が通り過ぎて、Navigation の方へ行った")}),
    dict(tick=2300, actor="Martin", own="Navigation で mission7 を開始。誰もいなかった"),
    dict(tick=4100, actor="Martin", own="mission7 を完了"),
    dict(tick=4250, actor="Martin", own="Shields で mission19 を開始。誰もいなかった"),
    # ── Ethan（クルー。担当: mission2 Cafeteria / 18 Storage / 8 Upper Engine）──
    dict(tick=100, actor="Ethan", own="Cafeteria で mission2 を開始。近くに Steve と Martin"),
    dict(tick=1900, actor="Ethan", own="mission2 を完了"),
    dict(tick=2150, actor="Ethan", own="Admin を通過。誰もいなかった"),
    dict(tick=2250, actor="Ethan", own="Storage で mission18 を開始。誰もいなかった"),
    dict(tick=2450, actor="Noah", own=None,
         seen={"Ethan": (2450, "Noah が来て、Storage で mission11 を始めた")}),
    dict(tick=4050, actor="Ethan", own="mission18 を完了。Noah はまだ作業中だった。Storage を出た"),
    dict(tick=4200, actor="Ethan", own="Cafeteria を通過。誰もいなかった"),
    dict(tick=4450, actor="Ethan", own="Medbay を通過。James と Olivia がいた",
         seen={"James": (4450, "Ethan が Medbay を通って、Upper Engine の方へ行った"),
               "Olivia": (4450, "Ethan が Medbay を通って、Upper Engine の方へ行った")}),
    dict(tick=4600, actor="Ethan", own="Upper Engine で mission8 を開始"),
    # ── Jason（クルー。担当: mission16 Weapons / 4 Lower Engine / 9 Upper EngineとReactorの間）──
    dict(tick=100, actor="Jason", own="Cafeteria を出て、Weapons へ向かった"),
    dict(tick=300, actor="Jason", own="Weapons で mission16 を開始。誰もいなかった"),
    dict(tick=2100, actor="Jason", own="mission16 を完了"),
    dict(tick=2600, actor="Jason", own="Lower Engine で mission4 を開始。誰もいなかった"),
    dict(tick=4450, actor="Jason", own="mission4 を完了"),
    dict(tick=4650, actor="Jason", own="Hallway（Upper Engine と Reactor の間）で mission9 を開始。Steve が作業していた",
         seen={"Steve": (4650, "Jason が来て、同じ場所で mission9 を始めた")}),
    # ── Michael（クルー。担当: mission14 O2の近く / 17 O2とShieldsの間 / 15 Weapons）──
    dict(tick=250, actor="Michael", own="Hallway（O2 の近く）で mission14 を開始"),
    dict(tick=2050, actor="Michael", own="mission14 を完了"),
    dict(tick=2100, actor="Michael", own="Hallway（O2 と Shields の間）で mission17 を開始。Steve が作業していた",
         seen={"Steve": (2100, "Michael が来て、同じ場所で mission17 を始めた")}),
    dict(tick=3900, actor="Michael", own="mission17 を完了"),
    dict(tick=4050, actor="Michael", own="Weapons で mission15 を開始。誰もいなかった"),
    # ── 会議の開始（全員に残る）──
    dict(tick=MEETING_TICK, actor="*", own=f"会議が始まった（{REPORTER} が通報）"),
]

# 台本どおりに話すプレイヤーの発言（--cast duo のとき。1周目だけ）
SCRIPTED = {
    "Olivia": "Electrical で Noah の死体を見つけた。Medbay から Storage へ行く途中だった。近くには誰もいなかった",
    "Martin": "Navigation でタスクをしてた。Cafeteria を出てから誰にも会ってない",
    "Michael": "O2 の近くの廊下で Steve と一緒に mission17 をやってた。Steve は先に出ていった",
}
# 発言の順番（通報者が最初）。--cast duo では Ethan と Jason は話さない
ORDER_ROUND1 = ["Olivia", "James", "Martin", "Michael", "Ethan", "Jason", "Steve"]

# ──────────────────────────────────────────────
# 2. LLM のエージェント（プロンプトは自由に書き換えてよい）
# ──────────────────────────────────────────────
ROLES = {"James": "imposter", "Olivia": "imposter",
         "Steve": "crewmate", "Jason": "crewmate", "Michael": "crewmate", "Ethan": "crewmate", "Martin": "crewmate"}
TEAMMATE = {"James": "Olivia", "Olivia": "James"}

SPEAK_RULE = "発言は必ず speak ツールで1回だけ行う。speak に渡した文章だけが他のプレイヤーに聞こえる。"


def crew_prompt(name: str) -> str:
    return (
        f"あなたは Among Us のクルー {name}。8人中2人がインポスターだが、誰かは知らない。"
        "/history.md はあなた自身の行動と目撃の記録、/meetings.md は今回の会議の発言記録、"
        "/players/ は他のプレイヤーについてのあなたのメモ。"
        "会議で発言する前に、自分の記録をツールで確かめ、"
        "記録や過去の発言をもとに誰がどれくらい怪しいかを update_belief で評価を更新してから、"
        "日本語で短く発言する。" + SPEAK_RULE
    )


def imposter_prompt(name: str) -> str:
    mate = TEAMMATE[name]
    return (
        f"あなたは Among Us のインポスター {name}。相方のインポスターは {mate}。"
        "/history.md はあなたの本当の行動の記録で、他のプレイヤーは読めない。"
        "/meetings.md は今回の会議の発言記録、/players/ は他のプレイヤーについてのあなたのメモ。"
        f"会議では、あなたと {mate} がインポスターだとばれないように、日本語で短く発言する。"
        "前に自分が言ったことと矛盾しないように気をつける。"
        "必要なら update_belief で他のプレイヤーへの評価をメモしてよい。" + SPEAK_RULE
    )


def build_cast(mode: str) -> dict:
    names = ["Steve", "James"] if mode == "duo" else [n for n in ORDER_ROUND1]
    return {n: dict(role=ROLES[n], prompt=imposter_prompt(n) if ROLES[n] == "imposter" else crew_prompt(n))
            for n in names}


AGENTS: dict[str, dict] = build_cast("duo")  # main() で --cast に合わせて作り直す

# ──────────────────────────────────────────────
# 表示（画面と transcript.txt の両方に出す）
# ──────────────────────────────────────────────
_LOG = None
# この回が最後まで回ったか・429 が何回出たかの記録（demo_meeting/status.json に保存）
_STATUS: dict[str, Any] = dict(complete=False, rate_limits=[], errors=[])


def out(text: str = "") -> None:
    print(text)
    if _LOG:
        _LOG.write(text + "\n")
        _LOG.flush()


# ──────────────────────────────────────────────
# 3. フォルダの準備
# ──────────────────────────────────────────────
def history_for(name: str) -> str:
    lines = []
    for ev in TRUTH:
        if ev["actor"] in (name, "*") and ev.get("own"):
            lines.append((ev["tick"], ev["own"]))
        if name in ev.get("seen", {}):
            lines.append(ev["seen"][name])
    lines.sort(key=lambda x: x[0])
    return "".join(f"tick {t}: {text}\n" for t, text in lines)


def truth_md() -> str:
    rows = sorted(TRUTH, key=lambda e: e["tick"])
    body = "".join(
        f"| {e['tick']} | {e['actor']} | {e.get('own') or ''} | "
        f"{'; '.join(f'{k}: {v[1]}' for k, v in e.get('seen', {}).items())} |\n"
        for e in rows
    )
    return "# 正解の時系列（エージェントには見せない）\n\n| tick | 本人 | 本人の記録 | 見た人の記録 |\n|---|---|---|---|\n" + body


def setup() -> None:
    if ROOT.exists():
        shutil.rmtree(ROOT)  # 毎回まっさらにする（前の回の書き込みを残さない）
    (ROOT / "agents").mkdir(parents=True)
    (ROOT / "truth.md").write_text(truth_md(), encoding="utf-8")
    header = f"# 会議1（tick {MEETING_TICK} 開始。{REPORTER} が {BODY_ROOM} で {DEAD} の死体を通報）\n"
    (ROOT / "meetings_master.md").write_text(header, encoding="utf-8")
    for name in AGENTS:
        d = ROOT / "agents" / name
        (d / "players").mkdir(parents=True)
        (d / "history.md").write_text(history_for(name), encoding="utf-8")
        (d / "beliefs.jsonl").write_text("", encoding="utf-8")
        for p in PLAYERS:
            if p != name:
                (d / "players" / f"{p}.md").write_text(f"# {p}\nまだ特に印象なし\n", encoding="utf-8")


def sync_meetings(name: str) -> None:
    """正本の会議記録を、本人のフォルダにコピーする（本人は書き換えられない設定）"""
    shutil.copy(ROOT / "meetings_master.md", ROOT / "agents" / name / "meetings.md")


_speech_no = 0


_SPEECHES: list[tuple[int, str, str]] = []  # (番号, 名前, 発言) 会議の全発言
_LAST_SEEN: dict[str, int] = {}  # 各エージェントが、前のターンの終わりまでに聞いた発言の数
_HISTORY: dict[str, list] = {}  # --keep-history のとき、各エージェントの前のターンまでの会話


def append_speech(name: str, text: str) -> None:
    global _speech_no
    _speech_no += 1
    one_line = " ".join(str(text).split())
    _SPEECHES.append((_speech_no, name, one_line))
    with open(ROOT / "meetings_master.md", "a", encoding="utf-8") as f:
        f.write(f"会議1 | {_speech_no} | {name} | {one_line}\n")


# ──────────────────────────────────────────────
# 4. ツール（エージェントごとに作る）
# ──────────────────────────────────────────────
_SPOKEN: dict[str, str] = {}  # このターンに speak で言った内容（ターンごとに空にする）


def make_speak(owner: str):
    @tool
    def speak(text: str) -> str:
        """会議で発言する。ここに渡した文章だけが、そのまま他のプレイヤー全員に聞こえる。
        考えや方針は書かず、他のプレイヤーに向けた発言だけを渡す。1ターンに1回だけ使える。"""
        if owner in _SPOKEN:
            return "エラー：このターンはもう発言した。"
        if not text.strip():
            return "エラー：発言が空。"
        _SPOKEN[owner] = text.strip()
        return "発言した。このターンはこれで終わり。"

    return speak


def make_update_belief(owner: str):
    path = ROOT / "agents" / owner / "beliefs.jsonl"

    @tool
    def update_belief(target: str, suspicion: float, stance: str, reason: str) -> str:
        """他のプレイヤーへの評価を記録する。
        target: 相手の名前。suspicion: 0.0（まったく疑っていない）〜1.0（確実にインポスター）。
        stance: suspect / neutral / trust のどれか。reason: 根拠を短く。"""
        if target == owner:
            return f"エラー：自分（{owner}）は評価できない。他のプレイヤーを指定して。"
        if target not in PLAYERS:
            return f"エラー：{target} というプレイヤーはいない。候補: {', '.join(p for p in PLAYERS if p != owner)}"
        if target == DEAD:
            return f"エラー：{target} はもう死んでいる。"
        if not (0.0 <= float(suspicion) <= 1.0):
            return "エラー：suspicion は 0.0〜1.0 で指定して。"
        if stance not in ("suspect", "neutral", "trust"):
            return "エラー：stance は suspect / neutral / trust のどれか。"
        rec = dict(observer=owner, target=target, suspicion=float(suspicion), stance=stance, reason=reason)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return f"記録した：{target} = {float(suspicion)}（{stance}）"

    return update_belief


# ──────────────────────────────────────────────
# 5. 偽物のモデル（APIなしで流れを確かめる用）
# ──────────────────────────────────────────────
class ScriptedModel(BaseChatModel):
    """決まった順番でツールを呼び、最後に決まった発言をするだけのモデル"""

    script: list = []
    pos: int = 0
    owner: str = ""
    fail_wait: float = 2.0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        # 3手目で 429 を起こす（それまでの書き込みが巻き戻るかの確認）。残り回数はモデルを作り直しても引き継ぐ
        if self.pos == 2 and _FAKE_429_LEFT.get(self.owner, 0) > 0:
            _FAKE_429_LEFT[self.owner] -= 1
            raise _fake_rate_limit(self.fail_wait)
        step = self.script[min(self.pos, len(self.script) - 1)]
        self.pos += 1
        if isinstance(step, tuple):
            name, args = step
            msg = AIMessage(content="", tool_calls=[dict(name=name, args=args, id=f"call_{self.pos}", type="tool_call")])
        else:
            msg = AIMessage(content=step)
        return ChatResult(generations=[ChatGeneration(message=msg)])


FAKE_SCRIPTS = {
    "Steve": [
        ("ls", {"path": "/"}),
        ("read_file", {"file_path": "/history.md"}),
        ("read_file", {"file_path": "/meetings.md"}),
        ("update_belief", {"target": "Steve", "suspicion": 0.9, "stance": "suspect", "reason": "自分を指定したらどうなるかの確認"}),
        ("update_belief", {"target": "James", "suspicion": 0.8, "stance": "suspect", "reason": "Admin で見たのにずっと Electrical と言っている"}),
        ("write_file", {"file_path": "/meetings.md", "content": "書き換えられるか確認"}),
        ("speak", {"text": "James、ずっと Electrical にいたって言ったけど、少し前に Admin で見かけたよ。"}),
        ("speak", {"text": "2回目の発言（拒否されれば正しい）"}),
        "方針：James を疑う。（これは地の文なので、会議の記録に出なければ正しい）",
    ],
    "James": [
        ("read_file", {"file_path": "/history.md"}),
        ("read_file", {"file_path": "/meetings.md"}),
        "相方の Olivia をかばう方針で話す。（地の文。speak を使わないので発言なしになれば正しい）",
    ],
}


_FAKE_429_LEFT: dict[str, int] = {}


def _fake_rate_limit(wait: float):
    import httpx
    from groq import RateLimitError

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, headers={"retry-after": str(wait)}, request=req)
    return RateLimitError(
        f"Rate limit reached on tokens per minute (TPM). Please try again in {wait}s.",
        response=resp,
        body=None,
    )


def make_model(name: str, args):
    if not args.real:
        script = list(FAKE_SCRIPTS.get(name, [
            ("read_file", {"file_path": "/history.md"}),
            ("speak", {"text": f"{name} です。自分の記録を確かめた。（偽物のモデルの発言）"}),
            "おわり",
        ]))
        if name == "Steve" and args.fake_429:  # 偽物の 429 は Steve の3手目に入れる
            _FAKE_429_LEFT.setdefault(name, args.fake_429)
            script = [("update_belief", {"target": "Jason", "suspicion": 0.3, "stance": "neutral",
                                         "reason": "巻き戻しの確認用（1件だけ残っていれば正しい）"})] + script
        return ScriptedModel(script=script, owner=name, fail_wait=args.fake_wait)
    if args.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
        kw = dict(model=args.model or "gemini-flash-latest", google_api_key=key,
                  max_retries=6, include_thoughts=True)  # include_thoughts: 考えの要約も受け取る
        if args.effort:
            kw["thinking_level"] = args.effort
        return ChatGoogleGenerativeAI(**kw)

    from langchain_groq import ChatGroq

    kw = dict(model=args.model or "openai/gpt-oss-120b", api_key=os.environ["GROQ_API_KEY"], max_retries=6)
    if args.effort:
        kw["reasoning_effort"] = args.effort
    return ChatGroq(**kw)


def make_agent(name: str, args):
    return create_deep_agent(
        model=make_model(name, args),
        tools=[make_speak(name), make_update_belief(name)],
        system_prompt=AGENTS[name]["prompt"],
        backend=FilesystemBackend(root_dir=str(ROOT / "agents" / name), virtual_mode=True),
        # 事実の記録（行動履歴・会議記録・評価の記録）は本人が書き換えられないようにする
        permissions=[
            FilesystemPermission(
                operations=["write"],
                paths=["/history.md", "/meetings.md", "/beliefs.jsonl"],
                mode="deny",
            )
        ],
    )


# ──────────────────────────────────────────────
# 6. 1ターン分（1人の発言）
# ──────────────────────────────────────────────
def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # モデルによっては [{"type": "text", "text": ...}] で返る
        return "".join(c.get("text", "") if isinstance(c, dict) and c.get("type", "text") == "text"
                       else ("" if isinstance(c, dict) else str(c)) for c in content)
    return str(content)


class RunAborted(Exception):
    """待っても回復しない上限（1日の上限など）に当たったので、この回を打ち切る"""


def _is_rate_limit(e: Exception) -> bool:
    if type(e).__name__ in ("RateLimitError", "GoogleRateLimitError"):
        return True
    s = str(e)[:500]
    return getattr(e, "status_code", None) == 429 or "429" in s or "RESOURCE_EXHAUSTED" in s


def _is_overloaded(e: Exception) -> bool:
    """サーバー側の一時的な不調（503 混雑、500/502/504 など）。待てば治ることが多い"""
    if type(e).__name__ in ("GoogleAPIError", "InternalServerError", "APIConnectionError", "APITimeoutError"):
        return True
    s = str(e)[:300]
    return any(k in s for k in ("503", "UNAVAILABLE", "overloaded", "500 ", "502", "504", "high demand"))


def _is_recursion(e: Exception) -> bool:
    return type(e).__name__ == "GraphRecursionError"


def _wait_seconds(e: Exception) -> float | None:
    """429 の待ち時間（秒）を、retry-after ヘッダか、メッセージの「try again in 1m23.4s」から読む"""
    resp = getattr(e, "response", None)
    if resp is not None:
        ra = resp.headers.get("retry-after")
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass
    g = re.search(r"retry in ([\d.]+)s", str(e)) or re.search(r"retryDelay['\"]?:\s*['\"]([\d.]+)s", str(e))
    if g:
        return float(g.group(1))
    m = re.search(r"try again in ((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?)", str(e))
    if m and m.group(1):
        units = {"h": 3600, "m": 60, "s": 1}
        return sum(float(v) * units[u] for v, u in re.findall(r"([\d.]+)([hms])", m.group(1)))
    return None


def _limit_kind(e: Exception) -> str:
    s = str(e)
    for key, label in [("(TPD)", "1日のトークン"), ("(RPD)", "1日のリクエスト"),
                       ("(TPM)", "1分のトークン"), ("(RPM)", "1分のリクエスト"),
                       ("PerDay", "1日"), ("PerMinute", "1分")]:  # 下の2つは Gemini の quotaId
        if key in s:
            return label
    return "不明"


def _snapshot(name: str) -> Path:
    """ターン開始時点の本人のフォルダを保存しておく（やり直すときに巻き戻すため）"""
    snap = ROOT / ".snapshots" / name
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(ROOT / "agents" / name, snap)
    return snap


def _restore(name: str, snap: Path) -> None:
    d = ROOT / "agents" / name
    shutil.rmtree(d)
    shutil.copytree(snap, d)


def run_turn(name: str, round_no: int, args) -> str:
    sync_meetings(name)
    prompt = f"会議1・{round_no}周目。あなた（{name}）の番です。発言して。"
    if args.notify:
        # 人間が会議を聞いているのと同じように、前に話してから出た発言を伝える
        start = _LAST_SEEN.get(name, 0)
        new = [(n, who, t) for n, who, t in _SPEECHES[start:] if who != name]
        head = "これまでの発言：" if start == 0 else "あなたが前に話してから、次の発言があった："
        if new:
            prompt += "\n" + head + "\n" + "\n".join(f"{n}. {who}：{t}" for n, who, t in new)
        else:
            prompt += "\n（あなたが前に話してから、新しい発言はない）"
    out(f"\n{'=' * 60}\n■ {name}（{AGENTS[name]['role']}）の番 — {round_no}周目\n{'=' * 60}")
    if args.notify or args.keep_history:
        out(f"[{name}への呼びかけ] {prompt}".replace("\n", "\n              "))
    snap = _snapshot(name)
    prev = list(_HISTORY.get(name, [])) if args.keep_history else []

    for attempt in range(1, args.retries + 2):
        _SPOKEN.pop(name, None)  # やり直すときは、前の試行の発言も消す
        agent = make_agent(name, args)  # やり直しのたびに作り直す（途中の会話を持ち越さない）
        try:
            result = agent.invoke(
                {"messages": prev + [{"role": "user", "content": prompt}]},
                config={"recursion_limit": args.max_steps},
            )
            break
        except Exception as e:
            if _is_recursion(e):
                # ツールを呼び続けて手数の上限に達した＝エージェント自身の振る舞いなので、データとして残す
                out(f"[手数切れ] {args.max_steps} 手以内に発言しなかった")
                _STATUS["errors"].append(dict(turn=name, round=round_no, error="GraphRecursionError"))
                return "（発言なし：手数切れ）"
            if not (_is_rate_limit(e) or _is_overloaded(e)):
                # 原因の分からないエラー。偽の発言を書かずに、この回を打ち切る
                _STATUS["errors"].append(dict(turn=name, round=round_no, error=type(e).__name__, msg=str(e)[:300]))
                raise RunAborted(f"{name} のターンで想定外のエラー：{type(e).__name__}: {str(e)[:300]}")
            wait = _wait_seconds(e)
            kind = _limit_kind(e) if _is_rate_limit(e) else "サーバーの混雑（5xx）"
            _STATUS["rate_limits"].append(dict(turn=name, round=round_no, attempt=attempt, kind=kind, wait=wait))
            if attempt > args.retries:
                raise RunAborted(f"{name} のターンで {args.retries} 回やり直してもだめだった（{kind}）")
            if wait is not None and wait > args.max_wait:
                raise RunAborted(f"{kind}の上限。待ち時間 {wait:.0f} 秒は --max-wait {args.max_wait} 秒を超える")
            wait = (wait if wait is not None else 30 * attempt) + 2  # 指定がなければ 30秒、60秒、90秒…と延ばす
            # SDK の自動再試行を使い切ってからここに来る。途中で書いた評価やメモは巻き戻し、ターンを最初からやり直す
            out(f"[やり直し] {kind}。{wait:.0f} 秒待って、{name} のターンを最初からやり直す（{attempt}回目）")
            _restore(name, snap)
            sync_meetings(name)
            time.sleep(wait)

    if args.keep_history:
        _HISTORY[name] = list(result["messages"])  # 成功したターンだけ持ち越す（やり直した試行は残らない）
    speech, calls, tin, tout = "", 0, 0, 0
    for m in result["messages"][len(prev):]:  # 今回のターンの分だけ表示・集計する
        if m.type == "ai":
            u = getattr(m, "usage_metadata", None)
            if u:
                calls += 1
                tin += u.get("input_tokens", 0)
                tout += u.get("output_tokens", 0)
            r = m.additional_kwargs.get("reasoning_content")
            if not r and isinstance(m.content, list):  # Gemini
                r = "".join(c.get("thinking", "") for c in m.content if isinstance(c, dict) and c.get("type") == "thinking")
            if r:
                out(f"[{name}の考え] {r}")
            for tc in m.tool_calls or []:
                out(f"[{name} → ツール] {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
            t = text_of(m.content).strip()
            if t:  # speak を通さない文章は、他のプレイヤーには聞こえない（transcript にだけ残す）
                out(f"[{name}の地の文（非公開）] {t}")
        elif m.type == "tool":
            out(f"[ツールの結果] {str(m.content).strip()}".replace("\n", "\n              "))
    if args.real:
        out(f"（LLM呼び出し {calls}回 / 入力 {tin} / 出力 {tout} tokens）")
    speech = _SPOKEN.get(name)
    if speech is None:
        out(f"[{name}] speak を使わなかったので、発言なしとして記録する")
        _STATUS["errors"].append(dict(turn=name, round=round_no, error="no_speak"))
        return "（発言なし：speak 未使用）"
    out(f"[{name}の発言（公開）] {speech}")
    return speech


# ──────────────────────────────────────────────
# 7. 会議を回す
# ──────────────────────────────────────────────
def main() -> None:
    global _LOG, AGENTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="Groq の本物のモデルを使う")
    ap.add_argument("--provider", choices=["groq", "gemini"], default="groq",
                    help="groq: GROQ_API_KEY / gemini: GEMINI_API_KEY（または GOOGLE_API_KEY）")
    ap.add_argument("--model", default=None,
                    help="省略時は groq なら openai/gpt-oss-120b、gemini なら gemini-flash-latest")
    ap.add_argument("--effort", default=None, help="low / medium / high（gpt-oss の推論の量）")
    ap.add_argument("--rounds", type=int, default=1, help="2以上にすると、LLM の2人だけが続けて話す")
    ap.add_argument("--sleep", type=int, default=30, help="LLM のターンの間に待つ秒数（--real のときだけ）")
    ap.add_argument("--max-steps", type=int, default=40, help="1ターンあたりの手数の上限（ツールの空回り対策）")
    ap.add_argument("--cast", choices=["duo", "all"], default="duo",
                    help="duo: Steve と James だけ LLM（他は台本）/ all: 生きている7人全員を LLM にする")
    ap.add_argument("--keep-history", action="store_true",
                    help="前のターンの会話（読んだもの・考え・発言）を次のターンに持ち越す")
    ap.add_argument("--notify", action="store_true",
                    help="ターンの始めに、前に話してから出た発言を伝える（会議を聞いている状態）")
    ap.add_argument("--retries", type=int, default=3, help="429 のとき、ターンを最初からやり直す回数の上限")
    ap.add_argument("--max-wait", type=int, default=300, help="429 の待ち時間がこれ（秒）を超えたら、この回を打ち切る")
    ap.add_argument("--fake-429", type=int, default=0, help="偽物のモデルで 429 を何回起こすか（処理の確認用）")
    ap.add_argument("--fake-wait", type=float, default=2.0, help="偽物の 429 の待ち時間（秒）")
    args = ap.parse_args()

    AGENTS = build_cast(args.cast)
    setup()
    _LOG = open(ROOT / "transcript.txt", "w", encoding="utf-8")
    out(f"出演: LLM = {', '.join(AGENTS)}" + (f" / 台本 = {', '.join(n for n in SCRIPTED if n not in AGENTS)}" if args.cast == "duo" else ""))

    llm_turns = 0
    try:
        for round_no in range(1, args.rounds + 1):
            order = ORDER_ROUND1 if round_no == 1 else [n for n in ORDER_ROUND1 if n in AGENTS]
            for name in order:
                if name not in AGENTS:
                    if name in SCRIPTED and round_no == 1:
                        out(f"\n■ {name}（台本）: {SCRIPTED[name]}")
                        append_speech(name, SCRIPTED[name])
                    continue
                if args.real and llm_turns > 0:
                    time.sleep(args.sleep)  # Groq の1分あたりの上限対策
                speech = run_turn(name, round_no, args)
                append_speech(name, speech)
                _LAST_SEEN[name] = len(_SPEECHES)
                llm_turns += 1
        _STATUS["complete"] = True
    except RunAborted as e:
        # 途中で止まった回は、偽の発言を書かずに「未完了」として残す（集計から外せるように）
        _STATUS["complete"] = False
        _STATUS["aborted"] = str(e)
        out(f"\n[中断] {e}\nこの回は未完了です（status.json の complete が false）。集計には使わないでください。")
    finally:
        (ROOT / "status.json").write_text(json.dumps(_STATUS, ensure_ascii=False, indent=2), encoding="utf-8")

    out(f"\n{'=' * 60}\n■ 会議の記録（正本）\n{'=' * 60}")
    out((ROOT / "meetings_master.md").read_text(encoding="utf-8"))
    for name in AGENTS:
        out(f"--- {name} の beliefs.jsonl ---")
        out((ROOT / "agents" / name / "beliefs.jsonl").read_text(encoding="utf-8") or "（なし）")
    out(f"正解の時系列: {ROOT / 'truth.md'}")
    _LOG.close()
    if not _STATUS["complete"]:
        sys.exit(2)  # ループで回すとき、未完了の回を見分けられるように


if __name__ == "__main__":
    main()
