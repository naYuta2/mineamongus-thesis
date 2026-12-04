"""--async-steps の部品（mineland/aria/async_steps.py）のテスト"""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mineland.aria.async_steps import AsyncStepper  # noqa: E402


def obs(tick, events=()):
    return NS(tick=tick, event=list(events))


def new(code="go()"):
    return NS(type=1, code=code)


RESUME = NS(type=0, code="")


def test_only_finished_agents_think_and_running_agents_are_still_called():
    st = AsyncStepper(2, min_think_ticks=100)
    o = [obs(100), obs(100)]
    ci = [{"is_running": True}, {"is_running": False}]
    # クルー（0）はタスクの途中：run() は呼ぶが考えない（死体・会議の割り込みのため）。インポスター（1）は考える
    assert st.choose(o, ci, [True, True]) == {0: False, 1: True}


def test_min_think_interval_holds_back_quick_actions():
    st = AsyncStepper(1, min_think_ticks=100)
    st.done(0, new(), 100, True)
    ci = [{"is_running": False}]
    assert st.choose([obs(150)], ci, [True]) == {}          # 尾行が 50 tick で終わっても、まだ考えない
    assert st.choose([obs(200)], ci, [True]) == {0: True}   # 100 tick たったら考える
    assert st.held == [1]


def test_think_without_new_action_also_waits():
    st = AsyncStepper(1, min_think_ticks=100)
    st.done(0, RESUME, 100, True)  # 考えたが行動が出なかった（コードの生成の失敗など）
    assert st.choose([obs(105)], [{"is_running": False}], [True]) == {}


def test_inactive_agents_are_skipped():
    st = AsyncStepper(2)
    assert st.choose([obs(0), obs(0)], [None, None], [True, False]) == {0: True}


def test_events_are_kept_until_the_agent_runs():
    st = AsyncStepper(1, min_think_ticks=100, dedupe=lambda evs: list(dict.fromkeys(evs)))
    st.done(0, new(), 0, True)
    st.collect([obs(5, ["[DEAD]: Noah"])])
    assert st.choose([obs(5)], [{"is_running": False}], [True]) == {}   # まだ考えない
    st.collect([obs(10, ["[DEAD]: Noah", "meeting soon"])])
    o = [obs(100)]
    assert st.choose(o, [{"is_running": False}], [True]) == {0: True}
    st.take_events(0, o)
    assert o[0].event == ["[DEAD]: Noah", "meeting soon"]   # 待っている間のイベントがまとめて届く
    st.take_events(0, o)
    assert o[0].event == []
