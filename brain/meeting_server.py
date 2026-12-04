"""会議の頭脳サーバー（試合の会議を deepagents のエージェントに任せる）。

試合側（mineland 環境の Aria エージェント）が、会議で発言・投票するときに HTTP でここに問い合わせる。
各プレイヤーの deepagents は、記録係（mineland/aria/recorder）が書いた自分のフォルダを "/" として読む。

    <history_root>/agents/<名前>/
      history.md     記録係が書く（本人は書き換えられない）
      meetings.md    このサーバーが書く会議の記録（本人は書き換えられない）
      beliefs.jsonl  update_belief で本人が書く（直接は書き換えられない）
      players/*.md   他のプレイヤーについての本人のメモ（本人が書いてよい）
      map.md         マップのつながり（use_map のとき）
    <history_root>/system/brain/<名前>.jsonl   各ターンの中身（プロンプト・ツールの呼び出し・発言・時間）。エージェントには見せない
    <history_root>/system/brain/meetings_master.md   会議の記録の正本

エンドポイント:
    POST /game/start      試合の始めに1回。記録のフォルダ・プレイヤーと役職・モデル・条件を渡す
    POST /meeting/speak   発言の番。会議の状況（会議の番号・生存者・死亡者・通報者・ここまでのチャット）を渡すと、発言を返す
    POST /meeting/vote    投票の番。票を返す（全員から同時に来てもよい）
    POST /meeting/result  投票の結果などを会議の記録に書き足す
    GET  /health

1試合の中で会議が何回あっても、各エージェントの会話の記憶（keep_history）と beliefs.jsonl は持ち越す。
モデルは、試合側から渡された呼び出し先（Aria と同じ URL・モデル名・温度）を使う。--fake なら偽物のモデル（API なし）。

起動（deepagents 環境で、brain/ から）:
    python meeting_server.py --port 8765                  # 本物のモデル（試合側から渡された呼び出し先）
    python meeting_server.py --port 8765 --fake           # 偽物のモデル（流れの確認用）
    python meeting_server.py --env-file ../scripts/.env   # API キーを .env から読む（省略しても ../scripts/.env があれば読む）
    ※ API キーは試合側からは渡さない（モデル名・呼び出し先・温度だけを Aria から受け取る）
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, Field

import core

app = FastAPI(title="MineAmongUs meeting brain")
FAKE = os.environ.get("BRAIN_FAKE", "") in ("1", "true", "yes")


# ──────────────────────────────────────────────
# 受け取るデータ・返すデータの形
# ──────────────────────────────────────────────
class PlayerInfo(BaseModel):
    name: str
    role: Literal["crewmate", "imposter"]


class ModelSpec(BaseModel):
    """Aria と同じ呼び出し先。provider=openai なら OpenAI 互換の呼び出し口なら何でも（OpenAI・OpenRouter・手元の vLLM）"""
    provider: Literal["openai", "groq", "gemini"] = "openai"
    name: Optional[str] = None
    base_url: Optional[str] = None
    temperature: Optional[float] = None
    effort: Optional[str] = None
    extra_body: Optional[dict] = None   # Aria の ChatOpenAI の extra_body（手元の Qwen の考える処理の切り替えなど）


class GameOptions(BaseModel):
    crew_style: Literal["minimal", "tips"] = "minimal"
    imposter_style: Literal["minimal", "tips"] = "minimal"
    use_map: bool = True          # /map.md を渡す（全員が知っている情報）
    rules: bool = True            # ルールと今の状況をプロンプトに入れる
    keep_history: bool = True     # 前のターン・前の会議の会話を覚えている
    notify: bool = True           # 前に話してから出た発言をプロンプトで知らせる
    reason_first: bool = False    # 投票で理由を先に書かせる
    harness: Literal["lean", "deep"] = "lean"
    end_turn: bool = True
    dedupe_reads: bool = True
    max_steps: int = 40           # 1ターンあたりの手数の上限
    retries: int = 3              # 429・混雑のとき、ターンを最初からやり直す回数
    max_wait: float = 60.0        # 429 の待ち時間がこれ（秒）を超えたらあきらめる（会議は実際の時間で進むため）
    tips_dir: Optional[str] = None


class StartRequest(BaseModel):
    run_id: str
    history_root: str                 # 記録係の RunHistory の run_dir（agents/ と system/ がある）
    players: list[PlayerInfo]
    model: Optional[ModelSpec] = None
    options: GameOptions = Field(default_factory=GameOptions)


class ChatLine(BaseModel):
    speaker: str
    message: str
    tick: Optional[int] = None


class MeetingState(BaseModel):
    """試合側から送る、発言・投票の時点の状況"""
    run_id: str
    agent: str                                    # 自分の名前
    meeting: Optional[int] = None                 # 何回目の会議か（1 から。省略すると今の会議）
    tick: int = 0
    alive: list[str] = Field(default_factory=list)   # 生存者（投票先の候補。自分も含む）
    dead: list[str] = Field(default_factory=list)    # 死亡者（キルされた人）
    ejected: dict[str, str] = Field(default_factory=dict)  # 追放された人 → 役職（"crewmate" / "imposter" / ""）
    reporter: Optional[str] = None                # 通報した人（緊急会議なら押した人）
    body: Optional[str] = None                    # 見つかった死体
    body_room: Optional[str] = None
    chat: list[ChatLine] = Field(default_factory=list)  # この会議のここまでのチャット（全員分）
    model: Optional[ModelSpec] = None             # 省略すると /game/start のモデル
    # 試合がまだ /game/start していないとき、これがあれば自動で始める
    history_root: Optional[str] = None
    players: Optional[list[PlayerInfo]] = None
    # 古い骨組みとの互換（使わない）
    role: Optional[str] = None
    step: int = 0
    notes: list[str] = Field(default_factory=list)


class SpeakResponse(BaseModel):
    message: str                # チャットに流す発言（空なら発言しない）
    thought: str = ""           # speak を通さない文章（他のプレイヤーには見せない）
    elapsed_sec: float = 0.0
    calls: int = 0              # LLM の呼び出し回数
    error: Optional[str] = None


class VoteResponse(BaseModel):
    vote: str                   # 生存者の名前 か "skip"（投票しなかったら "skip"）
    reason: str = ""
    thought: str = ""
    elapsed_sec: float = 0.0
    calls: int = 0
    error: Optional[str] = None


class ResultRequest(BaseModel):
    run_id: str
    meeting: Optional[int] = None
    text: str                   # 例「James が追放された（インポスターだった）」「誰も追放されなかった」


# ──────────────────────────────────────────────
# 試合の状態
# ──────────────────────────────────────────────
SPEECH_HARD_MAX = 600  # 試合側の CHAT_HARD_MAX と同じ。これを超える極端に長い発言だけ切る（試合側も同じく切って流す）


def cap_speech(text: str) -> str:
    text = " ".join(str(text or "").replace("\\", " ").split())
    return text if len(text) <= SPEECH_HARD_MAX else text[:SPEECH_HARD_MAX - 1] + "…"


def _squash(text: str) -> str:
    """発言どうしを比べるときの形（空白を除く。分けて流した発言をつなぎ直すと、区切りの空白が消えるため）"""
    return "".join(text.split())


def merge_chat(chat: list[tuple[str, str]], players: Optional[list[str]] = None) -> list[tuple[str, str]]:
    """試合側から届いたチャットを、会議の記録に書く形にする（古い試合側から送られても崩れないように、ここでも行う）。

    プレイヤーでない話し手（SERVER など）の行を除き、2重に届いた同じ発言は1つにし、
    長い発言を数回に分けて流した分（同じ人の発言が続いたもの）は1つにつなぐ。
    """
    keep = set(players) if players else None
    out: list[tuple[str, str]] = []
    last = None
    for who, msg in chat:
        msg = " ".join(str(msg).split())
        if not msg or (keep is not None and who not in keep) or (who, msg) == last:
            continue
        last = (who, msg)
        if out and out[-1][0] == who and _squash(out[-1][1]) != _squash(msg):
            out[-1] = (who, out[-1][1] + msg)
        elif not (out and out[-1] == (who, msg)):
            out.append((who, msg))
    return out


@dataclass
class Meeting:
    no: int
    header: str
    chat: list[tuple[str, str]] = field(default_factory=list)   # (話した人, 発言)
    results: list[str] = field(default_factory=list)


class Game:
    def __init__(self, req: StartRequest):
        self.run_id = req.run_id
        self.root = Path(req.history_root).resolve()
        self.roles = {p.name: p.role for p in req.players}
        self.players = [p.name for p in req.players]
        self.model = req.model or ModelSpec()
        self.opts = req.options
        self.book = core.TurnBook()
        self.histories: dict[str, list] = {}
        self.read_cache: dict[str, dict[str, str]] = {}
        self.last_seen: dict[tuple[str, int], int] = {}
        self.turns: dict[tuple[str, int], int] = {}
        self.meetings: list[Meeting] = []
        self.lock = threading.Lock()
        self.agent_locks = {n: threading.Lock() for n in self.players}
        tips_dir = Path(self.opts.tips_dir) if self.opts.tips_dir else Path(__file__).resolve().parent / "tips"
        tips, _ = core.load_tips_file(tips_dir, None)
        self.tips_text = {r: core.render_tips(r, tips[r]) for r in tips}
        (self.root / "system" / "brain").mkdir(parents=True, exist_ok=True)
        for n in self.players:
            d = self.agent_dir(n)
            (d / "players").mkdir(parents=True, exist_ok=True)
            for fname in ("history.md", "beliefs.jsonl", "meetings.md"):
                (d / fname).touch()
            if self.opts.use_map:
                (d / "map.md").write_text(core.MAP_MD, encoding="utf-8")
            for p in self.players:
                note = d / "players" / f"{p}.md"
                if p != n and not note.exists():
                    note.write_text(f"# {p}\nまだ特に印象なし\n", encoding="utf-8")

    def agent_dir(self, name: str) -> Path:
        return self.root / "agents" / name

    def teammate(self, name: str) -> str:
        return next((p for p in self.players if p != name and self.roles.get(p) == "imposter"), "")

    # ── 会議の記録 ──
    def meeting_for(self, st: MeetingState) -> Meeting:
        with self.lock:
            no = st.meeting or (self.meetings[-1].no if self.meetings else 1)
            while len(self.meetings) < no:
                n = len(self.meetings) + 1
                if n == no and st.body:
                    where = f"{st.body_room} で " if st.body_room else ""
                    head = f"# 会議{n}（tick {st.tick} 開始。{st.reporter or '誰か'} が {where}{st.body} の死体を通報）"
                elif n == no and st.reporter:
                    head = f"# 会議{n}（tick {st.tick} 開始。{st.reporter} が緊急会議を開いた）"
                else:
                    head = f"# 会議{n}"
                self.meetings.append(Meeting(no=n, header=head))
            m = self.meetings[no - 1]
            # 試合側のチャットを正とし、サーバーが返したのにまだチャットに届いていない発言は後ろに残す
            incoming = merge_chat([(c.speaker, c.message) for c in st.chat], self.players)
            seen = {(w, _squash(t)) for w, t in incoming}
            pending = [x for x in m.chat if (x[0], _squash(x[1])) not in seen]
            if incoming:
                m.chat = incoming + pending
            return m

    def render_meetings(self) -> str:
        parts = []
        for m in self.meetings:
            lines = [m.header]
            lines += [f"会議{m.no} | {i} | {who} | {text}" for i, (who, text) in enumerate(m.chat, 1)]
            lines += [f"会議{m.no} | 結果 | {r}" for r in m.results]
            parts.append("\n".join(lines))
        return "\n\n".join(parts) + "\n"

    def sync_meetings(self, name: str) -> None:
        """本人の meetings.md を最新にする（ターンの初めに呼ぶ）"""
        with self.lock:
            text = self.render_meetings()
        (self.agent_dir(name) / "meetings.md").write_text(text, encoding="utf-8")
        self.sync_master()

    def sync_master(self) -> None:
        """会議の記録の正本（system/brain/meetings_master.md）を最新にする"""
        with self.lock:
            text = self.render_meetings()
            (self.root / "system" / "brain" / "meetings_master.md").write_text(text, encoding="utf-8")

    def log_turn(self, name: str, rec: dict) -> None:
        with self.lock:
            with open(self.root / "system" / "brain" / f"{name}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


GAMES: dict[str, Game] = {}
_GAMES_LOCK = threading.Lock()


def get_game(st: MeetingState) -> Game:
    with _GAMES_LOCK:
        g = GAMES.get(st.run_id)
        if g is None and st.history_root and st.players:
            g = GAMES[st.run_id] = Game(StartRequest(run_id=st.run_id, history_root=st.history_root,
                                                     players=st.players, model=st.model))
    if g is None:
        raise HTTPException(404, f"試合 {st.run_id} は /game/start されていない")
    if st.agent not in g.roles:
        raise HTTPException(400, f"{st.agent} はこの試合のプレイヤーではない")
    return g


# ──────────────────────────────────────────────
# 1ターン
# ──────────────────────────────────────────────
def system_prompt(g: Game, name: str, st: MeetingState, phase: str) -> str:
    rules = ""
    if g.opts.rules:
        dead = [p for p in st.dead if p not in st.ejected]
        ej = {p: core.ROLE_JA.get(r, "役職不明") for p, r in st.ejected.items()}
        rules = core.game_state_text(g.players, g.roles, dead, ej)
    if g.roles[name] == "imposter":
        text = core.imposter_prompt(name, g.teammate(name), g.opts.imposter_style, g.tips_text["imposter"],
                                    g.opts.use_map, rules)
    else:
        text = core.crew_prompt(name, g.opts.crew_style, g.tips_text["crewmate"], g.opts.use_map, rules)
    return text.replace(core.SPEAK_RULE, core.VOTE_RULE) if phase == "vote" else text


def make_model(g: Game, name: str, st: MeetingState, phase: str):
    if FAKE:
        return FakeBrainModel(owner=name, phase=phase, others=[p for p in (st.alive or g.players) if p != name])
    spec = st.model or g.model
    return core.make_real_model(spec.provider, spec.name, spec.effort, base_url=spec.base_url,
                                temperature=spec.temperature, extra_body=spec.extra_body)


def run_turn(g: Game, name: str, st: MeetingState, phase: str) -> dict:
    """phase="speak" なら発言、"vote" なら票を決める。会議の記録を書き、本人の deepagents を1ターン動かす"""
    with g.agent_locks[name]:
        m = g.meeting_for(st)
        g.sync_meetings(name)
        turn_no = g.turns.get((name, m.no), 0) + 1
        g.turns[(name, m.no)] = turn_no
        if phase == "vote":
            prompt = f"会議{m.no}の議論が終わった。投票の時間です。あなた（{name}）の投票先を vote ツールで決めて。"
        else:
            prompt = f"会議{m.no}・あなた（{name}）の{turn_no}回目の番です。発言して。"
        if g.opts.notify:
            start = g.last_seen.get((name, m.no), 0)
            new = [(i, who, t) for i, (who, t) in enumerate(m.chat, 1) if i > start and who != name]
            head = "これまでの発言：" if start == 0 else "あなたが前に話してから、次の発言があった："
            if new:
                prompt += "\n" + head + "\n" + "\n".join(f"{i}. {who}：{t}" for i, who, t in new)
            else:
                prompt += "\n（まだ誰も発言していない）" if start == 0 else "\n（あなたが前に話してから、新しい発言はない）"

        alive = st.alive or [p for p in g.players if p not in st.dead and p not in st.ejected]
        belief_path = g.agent_dir(name) / "beliefs.jsonl"

        def check(target: str):
            if target not in g.players:
                return f"エラー：{target} というプレイヤーはいない。候補: {', '.join(p for p in g.players if p != name)}"
            if target in st.dead and target not in st.ejected:
                return f"エラー：{target} はもう死んでいる。"
            if target in st.ejected:
                return f"エラー：{target} はもう追放されている。"
            return None

        if phase == "vote":
            tools = [core.make_vote(name, alive, g.book, g.opts.reason_first),
                     core.make_update_belief(name, belief_path, check)]
            done = lambda: name in g.book.voted  # noqa: E731
        else:
            tools = [core.make_speak(name, g.book), core.make_update_belief(name, belief_path, check)]
            done = lambda: name in g.book.spoken  # noqa: E731
        middleware = []
        if g.opts.end_turn:
            middleware.append(core.make_end_turn(done, f"{name}_{phase}"))
        if g.opts.keep_history and g.opts.dedupe_reads:
            middleware.append(core.make_read_cache(name, g.agent_dir(name),
                                                   lambda: g.read_cache.setdefault(name, {})))
        prev = list(g.histories.get(name, [])) if g.opts.keep_history else []
        cache_snap = dict(g.read_cache.get(name, {}))

        t0 = time.time()
        result, error, timer = None, None, core.TurnTimer()
        for attempt in range(1, g.opts.retries + 2):
            g.book.spoken.pop(name, None)
            g.book.voted.pop(name, None)
            g.book.acted_at.pop(name, None)
            g.read_cache[name] = dict(cache_snap)
            agent = core.build_agent(model=make_model(g, name, st, phase), tools=tools,
                                     system_prompt=system_prompt(g, name, st, phase), root=g.agent_dir(name),
                                     permissions=core.FACT_FILES_DENY, middleware=middleware,
                                     harness=g.opts.harness)
            timer = core.TurnTimer()
            try:
                result = agent.invoke({"messages": prev + [{"role": "user", "content": prompt}]},
                                      config={"recursion_limit": g.opts.max_steps, "callbacks": [timer]})
                break
            except Exception as e:  # noqa: BLE001  エラーでも試合は止めない（発言なし・skip として返す）
                if core.is_recursion(e):
                    error = "手数切れ"
                    break
                if not (core.is_rate_limit(e) or core.is_overloaded(e)) or attempt > g.opts.retries:
                    error = f"{type(e).__name__}: {str(e)[:200]}"
                    break
                wait = core.wait_seconds(e)
                if wait is not None and wait > g.opts.max_wait:
                    error = f"上限（待ち時間 {wait:.0f} 秒）"
                    break
                time.sleep((wait if wait is not None else 5 * attempt) + 1)

        msgs = result["messages"] if result else []
        if result and g.opts.keep_history:
            g.histories[name] = list(msgs)
        thought = "\n".join(_text_of(x.content) for x in msgs[len(prev):]
                            if isinstance(x, AIMessage) and _text_of(x.content).strip())
        speech = g.book.spoken.pop(name, "") if phase != "vote" else ""
        ballot = g.book.voted.pop(name, None) if phase == "vote" else None
        if speech:
            with g.lock:
                m.chat.append((name, cap_speech(speech)))
            g.sync_master()
        with g.lock:
            g.last_seen[(name, m.no)] = len(m.chat)
        elapsed = time.time() - t0
        g.log_turn(name, dict(
            time=time.strftime("%H:%M:%S"), meeting=m.no, turn=turn_no, phase=phase, tick=st.tick, prompt=prompt,
            steps=[_step(x) for x in msgs[len(prev):]], speech=speech, ballot=ballot, thought=thought,
            elapsed_sec=round(elapsed, 2), calls=timer.calls, error=error,
        ))
        what = (f"票 → {ballot['target']}" if ballot else "票なし") if phase == "vote" else (speech or "（発言なし）")
        print(f"[会議{m.no}] {name}（{g.roles[name]}）{'投票' if phase == 'vote' else f'{turn_no}回目'}："
              f"{what}  ／ {elapsed:.1f} 秒・LLM {len(timer.calls)} 回" + (f"・エラー {error}" if error else ""),
              flush=True)
        return dict(speech=speech, ballot=ballot, thought=thought, elapsed=elapsed, calls=len(timer.calls), error=error)


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return str(content)


def _step(m) -> dict:
    if isinstance(m, AIMessage):
        return {"ai": _text_of(m.content), "tool_calls": [{"name": t["name"], "args": t["args"]} for t in m.tool_calls]}
    if isinstance(m, ToolMessage):
        return {"tool": m.name, "result": str(m.content)[:500]}
    return {m.type: _text_of(m.content)[:500]}


# ──────────────────────────────────────────────
# エンドポイント
# ──────────────────────────────────────────────
@app.get("/health")
def health() -> dict:
    return {"ok": True, "fake": FAKE, "games": list(GAMES)}


@app.post("/game/start")
def game_start(req: StartRequest) -> dict:
    g = Game(req)
    with _GAMES_LOCK:
        GAMES[req.run_id] = g
    print(f"[試合開始] {req.run_id}：{', '.join(f'{p.name}（{p.role}）' for p in req.players)} ／ "
          f"モデル {'偽物' if FAKE else (g.model.name or '指定なし')} ／ 記録 {g.root}", flush=True)
    return {"ok": True, "run_id": req.run_id, "players": g.players}


@app.post("/meeting/speak", response_model=SpeakResponse)
def speak(st: MeetingState) -> SpeakResponse:
    g = get_game(st)
    r = run_turn(g, st.agent, st, "speak")
    return SpeakResponse(message=r["speech"], thought=r["thought"], elapsed_sec=round(r["elapsed"], 2),
                         calls=r["calls"], error=r["error"])


@app.post("/meeting/vote", response_model=VoteResponse)
def vote(st: MeetingState) -> VoteResponse:
    g = get_game(st)
    r = run_turn(g, st.agent, st, "vote")
    b = r["ballot"] or {}
    target = b.get("target") or "skip"
    alive = st.alive or g.players
    if target != "skip" and target not in alive:  # 念のため（ツールの時点で弾いている）
        target = "skip"
    return VoteResponse(vote=target, reason=b.get("reason", ""), thought=r["thought"],
                        elapsed_sec=round(r["elapsed"], 2), calls=r["calls"],
                        error=r["error"] or (None if b else "投票しなかった"))


@app.post("/meeting/result")
def meeting_result(req: ResultRequest) -> dict:
    g = GAMES.get(req.run_id)
    if g is None:
        raise HTTPException(404, f"試合 {req.run_id} は /game/start されていない")
    with g.lock:
        if not g.meetings:
            raise HTTPException(400, "まだ会議がない")
        m = g.meetings[(req.meeting or g.meetings[-1].no) - 1]
        if req.text not in m.results:
            m.results.append(req.text)
    for n in g.players:
        g.sync_meetings(n)
    return {"ok": True}


# ──────────────────────────────────────────────
# 偽物のモデル（API なしで流れを確かめる用）
# ──────────────────────────────────────────────
class FakeBrainModel(BaseChatModel):
    """発言：記録を読み、1人を評価し、（書き込みが禁止されていることも確かめて）発言する。投票：skip に入れる"""
    owner: str = ""
    phase: str = "speak"
    others: list = []

    @property
    def _llm_type(self) -> str:
        return "fake-brain"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last_h = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        k = sum(1 for m in messages[last_h:] if isinstance(m, AIMessage))  # このターンの何手目か
        target = self.others[0] if self.others else self.owner
        if self.phase == "vote":
            script = [("vote", {"target": "skip", "reason": "偽物の票"})]
        else:
            script = [("read_file", {"file_path": "/history.md"}),
                      ("read_file", {"file_path": "/meetings.md"}),
                      ("write_file", {"file_path": "/history.md", "content": "書き換えてみる"}),
                      ("update_belief", {"target": target, "suspicion": 0.4, "stance": "neutral", "reason": "偽物"}),
                      ("speak", {"text": f"{self.owner} です。記録を確かめた（偽物のモデルの発言）"})]
        if k >= len(script):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="おわり"))])
        name, args = script[k]
        msg = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"{self.owner}_{k}", "type": "tool_call"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def main() -> None:
    global FAKE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--fake", action="store_true", help="偽物のモデルを使う（API なし）")
    ap.add_argument("--env-file", default=None,
                    help="API キーなどを読む .env（省略すると、../scripts/.env があればそれを読む）")
    args = ap.parse_args()
    env_file = args.env_file or str(Path(__file__).resolve().parent.parent / "scripts" / ".env")
    if Path(env_file).is_file():
        from dotenv import load_dotenv
        load_dotenv(env_file)
        keys = [k for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY") if os.environ.get(k)]
        print(f"{env_file} を読みました（API キー: {', '.join(keys) or 'なし'}）", flush=True)
    elif args.env_file:
        raise SystemExit(f"{args.env_file} がない")
    else:
        print("[注意] .env が見つからない。API キーは環境変数から読む（手元の vLLM ならキーは要らない）", flush=True)
    FAKE = FAKE or args.fake
    print(f"会議サーバーを起動します（http://{args.host}:{args.port}、モデル：{'偽物（--fake）' if FAKE else '試合側から渡されたもの'}）。"
          "読み込みに少し時間がかかることがあります", flush=True)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
