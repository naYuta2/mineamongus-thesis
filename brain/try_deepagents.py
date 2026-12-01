"""Deep Agents をAPIなしで触ってみるスクリプト

LLMの代わりに「決まった順にツールを呼ぶ偽物のモデル」を使うので、お金はかからない。
見られるもの：
  - Deep Agents がツールを呼び、結果を受け取り、次を決める流れ
  - FilesystemBackend(virtual_mode=True) で、自分のフォルダしか見えないこと
  - 自作ツール（update_belief）で、チェックしてから JSONL に追記すること

使い方（deepagents 環境で）:
    conda activate deepagents
    python try_deepagents.py            # 偽物のモデル（無料）
    python try_deepagents.py --real     # 本物のモデル（APIキーが必要・有料）
"""

import json
import sys
from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

# ──────────────────────────────────────────────
# 1. お試し用の記録フォルダを作る（Steve 視点）
# ──────────────────────────────────────────────
ROOT = Path("./demo_notes/Steve").resolve()
(ROOT / "players").mkdir(parents=True, exist_ok=True)

(ROOT / "history.md").write_text("""\
tick 0: Cafeteria でスタート。全員そろっていた
tick 100: Cafeteria で mission1 を開始。近くに Martin と Ethan
tick 600: Cafeteria の東の出口から James と Olivia が一緒に出ていくのを見た
tick 1900: Cafeteria で mission1 を完了
tick 2050: Hallway（O2 と Shields の間）で mission17 を開始
tick 2100: Hallway（O2 と Shields の間）に Michael が来て作業を始めた
tick 3850: mission17 を完了。Michael はまだ作業中
tick 3950: Admin を通過。James がいて、Storage の方へ歩いていった
tick 4100: Storage を通過。Noah が作業していた
tick 4250: Electrical を通過。誰もいなかった。死体もなかった
tick 4400: Lower Engine を通過。Jason が作業していた
tick 4550: Hallway（Upper Engine と Reactor の間）で mission9 を開始
tick 4800: 会議が始まった（Olivia が通報）
""", encoding="utf-8")

(ROOT / "meetings.md").write_text("""\
# 会議1（tick 4800 開始。Olivia が Electrical で Noah の死体を通報）
会議1 | 1 | Olivia  | Electrical で Noah の死体を見つけた。Medbay から Storage へ行く途中だった。近くには誰もいなかった
会議1 | 2 | James   | Cafeteria を出てからは、ずっと Electrical でタスクをしてた。会議の少し前に Medbay へ移ったから、死体には気づかなかった
会議1 | 3 | Martin  | Navigation でタスクをしてた。Cafeteria を出てから誰にも会ってない
会議1 | 4 | Michael | O2 の近くの廊下で Steve と一緒に mission17 をやってた。Steve は先に出ていった
""", encoding="utf-8")

(ROOT / "players" / "James.md").write_text("# James\nまだ特に印象なし\n", encoding="utf-8")

PLAYERS = {"James", "Steve", "Jason", "Michael", "Olivia", "Noah", "Ethan", "Martin"}
STANCES = {"trust", "neutral", "suspect", "ally"}


# ──────────────────────────────────────────────
# 2. 自作ツール：チェックしてから beliefs.jsonl に追記
# ──────────────────────────────────────────────
def update_belief(target: str, suspicion: float, stance: str, reason: str) -> str:
    """プレイヤーへの評価を更新する。suspicion は 0〜1、stance は trust/neutral/suspect/ally。"""
    if target not in PLAYERS:
        return f"エラー：{target} というプレイヤーはいない。候補：{sorted(PLAYERS)}"
    if not 0.0 <= suspicion <= 1.0:
        return "エラー：suspicion は 0〜1 の範囲で指定する"
    if stance not in STANCES:
        return f"エラー：stance は {sorted(STANCES)} のどれか"
    row = {"observer": "Steve", "target": target, "suspicion": suspicion,
           "stance": stance, "reason": reason}
    with open(ROOT / "beliefs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return f"記録した：{target} = {suspicion}（{stance}）"


# ──────────────────────────────────────────────
# 3. モデル：偽物（無料）か本物（有料）
# ──────────────────────────────────────────────
class ScriptedModel(GenericFakeChatModel):
    """決まった返事を順に返すだけのモデル。ツールの受け取りは無視する。"""

    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, i):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


script = iter([
    # LLMが「まず何があるか見よう」と考えた、という想定
    AIMessage(content="", tool_calls=[call("ls", {"path": "/"}, 1)]),
    # 「James について何か記録はあるか」
    AIMessage(content="", tool_calls=[call("grep", {"pattern": "James", "path": "/", "output_mode": "content"}, 2)]),
    # 矛盾に気づいて評価を更新
    AIMessage(content="", tool_calls=[call("update_belief", {
        "target": "James", "suspicion": 0.7, "stance": "suspect",
        "reason": "Electrical にずっといたと言うが、tick 1500 に Admin で見ている"}, 3)]),
    # 試しに、外のフォルダを覗こうとしてみる（virtual_mode で弾かれるはず）
    AIMessage(content="", tool_calls=[call("read_file", {"file_path": "/../Olivia/players/Steve.md"}, 4)]),
    # 最終的な発言
    AIMessage(content="James、ずっと Electrical にいたって言ったよね？ でも tick 1500 ごろ Admin で見かけたよ。"),
])

import os
from langchain_groq import ChatGroq

if "--real" in sys.argv:
    model = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=os.environ["GROQ_API_KEY"],
        max_retries=5,
    )
else:
    model = ScriptedModel(messages=script)

# ──────────────────────────────────────────────
# 4. エージェントを作って動かす
# ──────────────────────────────────────────────
agent = create_deep_agent(
    model=model,
    tools=[update_belief],
    system_prompt=(
        "あなたは Among Us のクルー Steve。会議で発言する前に、"
        "自分の記録（history.md、meetings.md、players/）をツールで確かめ、"
        "矛盾があれば update_belief で評価を更新してから、短く発言する。"
        "また 基本的に自分の行動は疑わないものとする。"
    ),
    backend=FilesystemBackend(root_dir=str(ROOT), virtual_mode=True),
)

result = agent.invoke({"messages": [{"role": "user", "content": "会議1。あなたの番です。発言して。"}]})

# ──────────────────────────────────────────────
# 5. 何が起きたかを順に表示
# ──────────────────────────────────────────────
for m in result["messages"]:
    kind = m.type
    if kind == "ai":
        r = m.additional_kwargs.get("reasoning_content")
        if r:
            print(f"[AIの考え] {r}")
        for tc in (m.tool_calls or []):
            print(f"[AI → ツール] {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
        if m.content:
            print(f"[AIの発言] {m.content}")
    elif kind == "tool":
        text = str(m.content).strip().replace("\n", "\n            ")
        print(f"[ツールの結果] {text[:400]}")
    else:
        print(f"[{kind}] {str(m.content)[:80]}")
    

print("\n--- beliefs.jsonl ---")
print((ROOT / "beliefs.jsonl").read_text(encoding="utf-8"))
