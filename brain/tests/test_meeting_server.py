"""会議サーバー（brain/meeting_server.py）のテスト。偽物のモデルで、HTTP 越しに会議を回す（API なし）。

    cd brain && python -m pytest tests/test_meeting_server.py -q      （deepagents 環境で）
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

os.environ["BRAIN_FAKE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

import meeting_server  # noqa: E402

PLAYERS = [("James", "imposter"), ("Steve", "crewmate"), ("Jason", "crewmate"), ("Olivia", "imposter"),
           ("Noah", "crewmate")]
HISTORY = {
    "Steve": "tick 521: ゲームが始まった。Cafeteria にいた\ntick 4000: Storage から Admin に入った。James がいた\n",
    "James": "tick 521: ゲームが始まった。Cafeteria にいた\ntick 4800: Electrical で Noah をキルした。周りに誰もいなかった\n",
}


@pytest.fixture
def game(tmp_path):
    meeting_server.GAMES.clear()
    root = tmp_path / "history"
    for n, _ in PLAYERS:  # 記録係が書いたフォルダのつもり
        d = root / "agents" / n
        d.mkdir(parents=True)
        (d / "history.md").write_text(HISTORY.get(n, "tick 521: ゲームが始まった。Cafeteria にいた\n"), encoding="utf-8")
    client = TestClient(meeting_server.app)
    r = client.post("/game/start", json={
        "run_id": "t1", "history_root": str(root),
        "players": [{"name": n, "role": r} for n, r in PLAYERS],
        "model": {"provider": "openai", "name": "gpt-4.1-mini", "temperature": 0.3},
    })
    assert r.status_code == 200
    return client, root


def state(agent, chat=(), meeting=1, **kw):
    base = {"run_id": "t1", "agent": agent, "meeting": meeting, "tick": 5000,
            "alive": ["James", "Steve", "Jason", "Olivia"], "dead": ["Noah"],
            "reporter": "Steve", "body": "Noah", "body_room": "Electrical",
            "chat": [{"speaker": s, "message": m} for s, m in chat]}
    base.update(kw)
    return base


def turns(root, name):
    p = root / "system" / "brain" / f"{name}.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]


def test_speak_reads_own_folder_and_cannot_rewrite_history(game):
    client, root = game
    r = client.post("/meeting/speak", json=state("Steve"))
    assert r.status_code == 200
    body = r.json()
    assert body["message"] == "Steve です。記録を確かめた（偽物のモデルの発言）"
    assert body["error"] is None
    d = root / "agents" / "Steve"
    # 記録係の history.md は書き換えられていない
    assert (d / "history.md").read_text(encoding="utf-8") == HISTORY["Steve"]
    # 会議の記録はサーバーが書く
    assert (d / "meetings.md").read_text(encoding="utf-8").startswith(
        "# 会議1（tick 5000 開始。Steve が Electrical で Noah の死体を通報）")
    # 評価は update_belief で書かれる
    assert json.loads((d / "beliefs.jsonl").read_text(encoding="utf-8"))["target"] == "James"
    # 各ターンの中身はエージェントに見えない場所に残る
    t = turns(root, "Steve")[0]
    write_try = [s for s in t["steps"] if s.get("tool") == "write_file"][0]
    assert write_try["result"] == "Error: permission denied for write on /history.md"
    assert t["speech"] == body["message"]
    assert "（まだ誰も発言していない）" in t["prompt"]
    assert (d / "players" / "James.md").exists() and (d / "map.md").exists()


def test_chat_is_shared_and_new_speeches_are_notified(game):
    client, root = game
    steve = client.post("/meeting/speak", json=state("Steve")).json()["message"]
    # 試合側のチャットに Steve の発言が届いた状態で James の番
    client.post("/meeting/speak", json=state("James", chat=[("Steve", steve)]))
    mt = (root / "agents" / "James" / "meetings.md").read_text(encoding="utf-8")
    assert f"会議1 | 1 | Steve | {steve}" in mt
    assert "1. Steve：" in turns(root, "James")[0]["prompt"]
    # Steve の2回目の番。前に話してから James が話したことが知らされ、変わっていないファイルは読み直さない
    james = turns(root, "James")[0]["speech"]
    client.post("/meeting/speak", json=state("Steve", chat=[("Steve", steve), ("James", james)]))
    t2 = turns(root, "Steve")[1]
    assert "Steve）の2回目の番" in t2["prompt"] and "2. James：" in t2["prompt"]
    reads = [s["result"] for s in t2["steps"] if s.get("tool") == "read_file"]
    assert any("前に読んだときから変わっていない" in x for x in reads)


def test_speech_not_yet_in_game_chat_is_kept(game):
    client, root = game
    steve = client.post("/meeting/speak", json=state("Steve")).json()["message"]
    # 試合側のチャットにまだ Steve の発言が届いていなくても、会議の記録には残っている
    client.post("/meeting/speak", json=state("Jason", chat=[]))
    assert f"| Steve | {steve}" in (root / "agents" / "Jason" / "meetings.md").read_text(encoding="utf-8")


def test_votes_at_the_same_time(game):
    client, root = game
    voters = ["James", "Steve", "Jason", "Olivia"]
    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(lambda n: client.post("/meeting/vote", json=state(n)).json(), voters))
    assert [r["vote"] for r in res] == ["skip"] * 4
    assert all(r["error"] is None for r in res)


def test_result_and_second_meeting(game):
    client, root = game
    client.post("/meeting/speak", json=state("Steve"))
    assert client.post("/meeting/result", json={"run_id": "t1", "text": "誰も追放されなかった"}).status_code == 200
    client.post("/meeting/speak", json=state("Steve", meeting=2, reporter="Jason", body="Olivia",
                                             body_room="Admin", chat=[]))
    mt = (root / "agents" / "Steve" / "meetings.md").read_text(encoding="utf-8")
    assert "会議1 | 結果 | 誰も追放されなかった" in mt
    assert "# 会議2（tick 5000 開始。Jason が Admin で Olivia の死体を通報）" in mt
    # 前の会議の会話も覚えている（keep_history）
    assert "会議2・あなた（Steve）の1回目の番" in turns(root, "Steve")[1]["prompt"]


def test_unknown_game_and_auto_start(game, tmp_path):
    client, root = game
    assert client.post("/meeting/speak", json=state("Steve", run_id="nope")).status_code == 404
    r = client.post("/meeting/speak", json=state("Steve", run_id="t2", history_root=str(tmp_path / "h2"),
                                                  players=[{"name": n, "role": r} for n, r in PLAYERS]))
    assert r.status_code == 200 and r.json()["message"]
    assert client.post("/meeting/speak", json=state("Nobody")).status_code == 400


def test_meetings_md_has_only_player_speeches_once(game):
    # 5試合目：チャットの知らせが2重に届き、サーバーの文が混ざり、長い発言が分けて流れていた
    client, root = game
    long = "".join(f"tick {4500 + i} に Security で Olivia と Steve を見た。" for i in range(12))
    half = len(long) // 2
    chat = [("Steve", "O2 で死体を見た"), ("Steve", "O2 で死体を見た"), ("SERVER", "[DEAD]: Noah"),
            ("Server", "Set [meeting_timer] to 120"), ("James", long[:half]), ("James", long[:half]),
            ("James", long[half:])]
    client.post("/meeting/speak", json=state("Jason", chat=chat))
    md = (root / "agents" / "Jason" / "meetings.md").read_text(encoding="utf-8")
    assert md.count("O2 で死体を見た") == 1
    assert "SERVER" not in md and "meeting_timer" not in md
    assert f"会議1 | 2 | James | {long}" in md


def test_long_speech_is_recorded_once_after_it_reaches_the_chat(game):
    client, root = game
    steve = client.post("/meeting/speak", json=state("Steve")).json()["message"]
    # 試合側では、分けて流した発言が届く（区切りの空白は消えることがある）
    parts = [steve[: len(steve) // 2].rstrip(), steve[len(steve) // 2:].lstrip()]
    client.post("/meeting/speak", json=state("Jason", chat=[("Steve", p) for p in parts]))
    md = (root / "agents" / "Jason" / "meetings.md").read_text(encoding="utf-8")
    assert md.count("| Steve |") == 1


def test_extremely_long_speech_is_cut():
    assert meeting_server.cap_speech("あ" * 300) == "あ" * 300
    assert len(meeting_server.cap_speech("あ" * 1000)) == meeting_server.SPEECH_HARD_MAX
