"""インポスターのタスクのふり（mineland/aria/fake_task.py）のテスト。

公式の MissionModule は Docker の外では読み込めないので、選び方・座標の差し込み・codegen への指示の
ところだけを公式と同じ形でまねた偽物を使う。"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mineland.aria import fake_task as ft  # noqa: E402

IMPOSTER_PM = """[Fake Mission Locations]
- All mission locations:
  1: (81, 65, 65)    2: (101, 65, 89)   3: (107, 65, 125)  4: (118, 65, 114)
  5: (106, 65, 94)   6: (123, 65, 62)   7: (97, 65, 39)    8: (91, 65, 116)
"""
CREW_PM = """[Assigned Mission]
- Your missions are: 1, 9
- Mission Location:
  1: (81, 65, 65)
  9: (97, 65, 125)
"""


def official_lookup(personal_message, mission_id):
    """公式の _lookup_mission_coords と同じ（行の先頭の番号だけ読む）"""
    if not personal_message or mission_id is None:
        return None
    pattern = rf'^\s+{mission_id}:\s+\((-?\d+),\s*(-?\d+),\s*(-?\d+)\)'
    for line in personal_message.split('\n'):
        m = re.match(pattern, line)
        if m:
            return tuple(int(x) for x in m.groups())
    return None


def make_mod():
    mod = NS()
    mod._lookup_mission_coords = official_lookup

    class MissionModule:
        """公式の MissionModule.run の選び方・座標・codegen の指示だけをまねたもの"""

        def __init__(self, pm, choose):
            self.personal_message, self.choose, self.plans = pm, choose, []
            self._codegen = NS(generate=lambda plan, *a, **k: self.plans.append(plan) or "CODE")

        def run(self, raw_obs, game_state, state_builder, memory, verbose=False, logger=None):
            pending = state_builder.pending_missions()
            key = self.choose(pending)
            if key not in pending and key != "none":
                key = pending[0] if pending else "none"
            objective = "LLM objective"
            mid = int(key.replace("mission", "")) if key.startswith("mission") else None
            coords = mod._lookup_mission_coords(self.personal_message or "", mid)
            if coords:
                objective = f"Proceed to {key} at coordinates ({coords[0]}, {coords[1]}, {coords[2]})"
            plan = (f"Complete {key}. {objective}. Find the mission location and press the button. "
                    f"IMPORTANT: After pressing the button, you MUST remain completely stationary for "
                    f"90 seconds (1800 ticks = 1 minute 30 seconds). Only move if in danger.")
            self._codegen.generate(plan, "")
            return {"code": "CODE", "metadata": {"mission": key}}

    mod.MissionModule = MissionModule
    return mod


class SB:
    """インポスターの state_builder：観測にタスクがないので一覧はいつも空"""
    def pending_missions(self):
        return []

    def done_missions(self):
        return []


@pytest.fixture(autouse=True)
def _reset():
    ft._patched["lookup"] = False
    ft._cfg = ft.FakeTaskConfig()
    yield


def test_parse_locations_reads_every_number_on_a_line():
    locs = ft.parse_locations(IMPOSTER_PM)
    assert len(locs) == 8 and locs[2] == (101, 65, 89) and locs[7] == (97, 65, 39)
    assert ft.parse_locations(CREW_PM) == {1: (81, 65, 65), 9: (97, 65, 125)}
    assert ft.parse_locations("何もない") == {}
    assert official_lookup(IMPOSTER_PM, 2) is None             # 公式は行の途中の番号を読めない
    assert ft.lookup_coords(official_lookup, IMPOSTER_PM, 2) == (101, 65, 89)


def test_official_behaviour_is_broken_for_imposters():
    mod = make_mod()
    mm = mod.MissionModule(IMPOSTER_PM, lambda pending: "mission5")
    res = mm.run(None, None, SB(), None)
    assert res["metadata"]["mission"] == "none" and "90 seconds" in mm.plans[-1]


def test_imposter_picks_from_fake_locations_and_waits_briefly():
    mod = make_mod()
    seen = []
    imp = NS(bot_name="James", role="imposter",
             mission_module=mod.MissionModule(IMPOSTER_PM, lambda p: seen.append(list(p)) or "mission6"))
    crew = NS(bot_name="Steve", role="crewmate", mission_module=mod.MissionModule(CREW_PM, lambda p: "mission1"))
    assert ft.install([imp, crew], ft.FakeTaskConfig(stay_ticks=200), mission_mod=mod) == ["James"]
    sb = SB()
    res = imp.mission_module.run(None, None, sb, None)
    assert res["metadata"]["mission"] == "mission6" and len(seen[0]) == 8
    plan = imp.mission_module.plans[-1]
    assert "(123, 65, 62)" in plan                              # 行の途中の番号の座標も入る
    assert "1800" not in plan and "bot.waitForTicks(200)" in plan and "FAKE" in plan
    assert sb.pending_missions() == []                          # run の後は元に戻る
    assert "pending_missions" not in vars(sb)


def test_recently_used_locations_are_not_offered():
    mod = make_mod()
    picks = iter(["mission1", "mission2", "mission3", "mission4"])
    offered = []
    imp = NS(bot_name="Olivia", role="imposter",
             mission_module=mod.MissionModule(IMPOSTER_PM, lambda p: offered.append(list(p)) or next(picks)))
    ft.install([imp], ft.FakeTaskConfig(avoid_recent=2), mission_mod=mod)
    for _ in range(4):
        imp.mission_module.run(None, None, SB(), None)
    assert "mission1" in offered[0]
    assert "mission1" not in offered[1]
    assert "mission1" not in offered[2] and "mission2" not in offered[2]
    assert "mission1" in offered[3] and "mission2" not in offered[3] and "mission3" not in offered[3]


def test_crewmate_untouched_and_zero_keeps_official_wait():
    mod = make_mod()
    crew = NS(bot_name="Steve", role="crewmate", mission_module=mod.MissionModule(CREW_PM, lambda p: "mission1"))
    imp = NS(bot_name="James", role="imposter", mission_module=mod.MissionModule(IMPOSTER_PM, lambda p: "mission3"))
    crew_run = crew.mission_module.run
    ft.install([crew, imp], ft.FakeTaskConfig(stay_ticks=0), mission_mod=mod)
    assert crew.mission_module.run == crew_run
    imp.mission_module.run(None, None, SB(), None)
    assert "1800 ticks" in imp.mission_module.plans[-1] and "(107, 65, 125)" in imp.mission_module.plans[-1]
    ft.install([imp], mission_mod=mod)                          # 2回呼んでも二重に包まない
    imp.mission_module.run(None, None, SB(), None)
    assert imp.mission_module.plans[-1].count("Proceed to") == 1


def test_fake_plan_replaces_only_the_wait_sentence():
    plan = "Complete mission2. Go. IMPORTANT: After pressing the button, you MUST remain ... 1800 ticks."
    out = ft.fake_plan(plan, 100)
    assert out.startswith("Complete mission2. Go. This is a FAKE task") and "1800" not in out
    assert ft.fake_plan(plan, 0) == plan
    assert ft.fake_plan("no marker", 50).endswith(ft.stay_text(50))
