"""自作エージェントの「頭脳」サーバー（骨組み版）

deepagents 環境で動かす。試合側（mineland 環境）の自作エージェントが、
会議の発言や投票のときだけ HTTP でここに問い合わせる。

今はLLMを使わないダミー応答だけ返す。あとで think_* 関数の中身を
Deep Agents に差し替える。

起動:
    conda activate deepagents
    cd /root/MineLand/brain
    uvicorn meeting_server:app --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import time
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="MineAmongUs brain server")


# ──────────────────────────────────────────────
# 受け取るデータ・返すデータの形
# ──────────────────────────────────────────────

class ChatLine(BaseModel):
    speaker: str
    message: str
    tick: int | None = None


class MeetingState(BaseModel):
    """試合側から送る、会議時点の状況"""
    agent: str                                   # 自分の名前（例: "James"）
    role: Literal["crewmate", "imposter"]
    run_id: str = "debug"                        # 試合ごとのID（記録フォルダ名に使う）
    step: int = 0
    tick: int = 0
    alive: list[str] = Field(default_factory=list)   # 生存者（投票先の候補）
    dead: list[str] = Field(default_factory=list)
    reporter: str | None = None                  # 通報した人（緊急会議なら押した人）
    body: str | None = None                      # 見つかった死体
    chat: list[ChatLine] = Field(default_factory=list)  # ここまでの会議チャット
    notes: list[str] = Field(default_factory=list)      # 自分の観察メモ（今はARIAと同じく直近分）


class SpeakResponse(BaseModel):
    message: str          # チャットに流す発言（空なら発言しない）
    thought: str = ""     # なぜそう言ったか（ログ用。他のプレイヤーには見せない）
    elapsed_sec: float = 0.0


class VoteResponse(BaseModel):
    vote: str             # 生存者の名前 か "skip"
    thought: str = ""
    elapsed_sec: float = 0.0


# ──────────────────────────────────────────────
# 考える部分（ここを後で Deep Agents にする）
# ──────────────────────────────────────────────

def think_speak(s: MeetingState) -> tuple[str, str]:
    """ダミー：役職と状況から決まった文を返す"""
    if s.body:
        msg = f"I didn't see what happened to {s.body}. Where was everyone?"
    else:
        msg = "I haven't seen anything suspicious yet."
    return msg, f"dummy rule (role={s.role}, chat_len={len(s.chat)})"


def think_vote(s: MeetingState) -> tuple[str, str]:
    """ダミー：常にスキップ"""
    return "skip", "dummy rule: always skip"


# ──────────────────────────────────────────────
# エンドポイント
# ──────────────────────────────────────────────

@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/meeting/speak", response_model=SpeakResponse)
def speak(state: MeetingState) -> SpeakResponse:
    t0 = time.time()
    message, thought = think_speak(state)
    return SpeakResponse(message=message, thought=thought, elapsed_sec=round(time.time() - t0, 3))


@app.post("/meeting/vote", response_model=VoteResponse)
def vote(state: MeetingState) -> VoteResponse:
    t0 = time.time()
    choice, thought = think_vote(state)
    # 候補にない名前を返したら skip に直す（LLM化したときの保険）
    if choice != "skip" and choice not in state.alive:
        thought += f" | invalid vote '{choice}' -> skip"
        choice = "skip"
    return VoteResponse(vote=choice, thought=thought, elapsed_sec=round(time.time() - t0, 3))
