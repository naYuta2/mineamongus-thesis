"""観測 → 行動履歴の行（P1）。LLM は使わない。

ActionRecorder.observe(state, mode) を、エージェントごとに観測のたびに呼ぶ。
state は公式の AmongUsEnvAdapter.parse_obs() が返す AmongUsGameState
（または同じ名前の属性を持つもの）。使う属性:

    tick, phase(0=探索, 1=会議), is_ghost, own_position, doing_mission,
    visible_players[*].name / .position / .in_sight,
    visible_corpses[*].position,
    events[*].type / .message / .data,
    mission_status {"mission1": 0/1, ...}

mode はプランナーが選んだモード（公式の AriaAgent._last_mode。"KILL"、"MISSION" など）。
LLM を使わないエージェントでは None でよい。

書く行（本人の history.md。"tick N: …" の形）:
    自分の行動 : スタート、部屋の移動、タスクの開始・完了・中断（インポスターは「ふり」）、
                キル、通報、死亡、会議の開始・終了、投票の結果
    目撃       : 人が見えた・見えなくなった（どこからどこへ行ったか）、
                死体を見つけた、人が死体になるのを見た

記録が多くなりすぎないように:
    - 部屋に入ったら、その観測ですぐ確定する（同じ観測で起きた出来事に正しい部屋名を付けるため）
    - Hallway に出たときだけ、room_settle_obs 回続けて観測されてから確定する
      （ドアの境目での「部屋→Hallway→部屋」のちらつきを捨てる）
    - 部屋に入った行は entry_settle_ticks だけ待って、その間に部屋の中に見えた人をまとめて書く
      （待っている間に別の出来事が起きたら、その前に書き出す。そのときは「誰もいなかった」とは言い切らない）
    - 人が見えなくなったと判断するのは lost_after_ticks 見えない状態が続いてから
    - 会議の間（phase=1）は目撃を記録しない（全員 Cafeteria に集められるため）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .rooms import HALLWAY, distance, room_of
from .store import RunHistory, nearest

Pos = Tuple[float, float, float]


@dataclass
class RecorderConfig:
    room_settle_obs: int = 2          # Hallway に出たと確定するまでに、Hallway が続けて観測される回数
    entry_settle_ticks: int = 20      # 部屋に入った行を書くまで待つ時間（中にいる人をまとめるため）
    lost_after_ticks: int = 20        # この時間見えなければ「見えなくなった」とする
    stay_radius: float = 2.0          # この距離しか動いていなければ「とどまっていた」
    stay_ticks: int = 60              # とどまっていたと言うのに必要な時間
    corpse_notice_radius: float = 10.0  # 死体に気づく距離（公式の CORPSE_SEARCH_RADIUS と同じ）
    kill_radius: float = 4.0          # インポスターのすぐそばに出た死体を「自分のキル」とみなす距離
    kill_window_ticks: int = 60       # KILL モードのあと、この時間内に出た死体を自分のキルとみなす
    victim_window_ticks: int = 60     # 死体のそばで、この時間内まで見えていた人を被害者と推定する
    meeting_event_grace_obs: int = 3  # phase=1 なのに会議開始のイベントが来ないとき、何回待ってから書くか


@dataclass
class _Sighting:
    first_tick: int
    first_pos: Pos
    first_room: str
    last_tick: int
    last_pos: Pos
    last_room: str


@dataclass
class _Pending:
    tick: int
    text: str
    room: str
    deadline: int
    kind: str = "move"
    names: List[str] = field(default_factory=list)
    queue: List[tuple] = field(default_factory=list)  # 待っている間に出た軽い行（見た・見えなくなった）


_MISSION_RE = re.compile(r"mission\s*(\d{1,2})", re.I)


def _get(o: Any, key: str, default: Any = None) -> Any:
    if isinstance(o, dict):
        return o.get(key, default)
    return getattr(o, key, default)


def _pos(p: Any) -> Optional[Pos]:
    if p is None:
        return None
    if isinstance(p, dict):
        return (float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("z", 0)))
    return (float(p[0]), float(p[1]), float(p[2]))


def _names(names: List[str]) -> str:
    return " と ".join(names)


class ActionRecorder:
    def __init__(self, name: str, role: str, store: RunHistory, config: Optional[RecorderConfig] = None):
        self.name = name
        self.role = role
        self.store = store
        self.cfg = config or RecorderConfig()

        self._started = False
        self._phase = 0
        self._ghost = False
        self._room: Optional[str] = None          # 確定した今の部屋
        self._hall_from: Optional[str] = None     # Hallway に出る前にいた部屋
        self._cand: Optional[str] = None          # 確定前の部屋の候補
        self._cand_tick = 0
        self._cand_count = 0
        self._pending: Optional[_Pending] = None
        self._seen: Dict[str, _Sighting] = {}
        self._corpses: List[Pos] = []
        self._mode: Optional[str] = None
        self._kill_mode_tick: Optional[int] = None
        self._doing = False
        self._fake = False
        self._task_place: Optional[str] = None  # タスク（またはふり）を始めた場所
        self._missions: Dict[str, Optional[int]] = {}
        self._done_missions: set = set()
        self._dead_known: set = set()
        self._meeting_no = 0
        self._meeting_open = False
        self._meeting_wait = 0
        self._last_tick = 0

    # ── 入口 ────────────────────────────────────────────────
    def observe(self, state: Any, mode: Optional[str] = None) -> None:
        tick = int(_get(state, "tick", 0) or 0)
        phase = int(_get(state, "phase", 0) or 0)
        pos = _pos(_get(state, "own_position"))
        visible = {p_name: p for p in (_get(state, "visible_players") or [])
                   if (p_name := _get(p, "name")) and p_name != self.name and _get(p, "in_sight", True)}
        mode = (mode or "").upper() or None

        self._track(tick, phase, pos, mode, visible, state)
        if mode != self._mode:
            if mode:
                self.store.write_intent(self.name, tick, mode)
            if mode == "KILL":
                self._kill_mode_tick = tick
        if self._mode == "KILL" and mode != "KILL":
            self._kill_mode_tick = tick  # KILL を抜けた直後に死体が出ることもある

        if self._pending and tick >= self._pending.deadline:
            self._flush_pending()

        if not self._started and pos is not None:
            self._start(tick, pos, visible)

        if phase == 0 and self._phase == 1:
            self._meeting_end(tick, pos)
        elif phase == 1 and self._phase == 0:
            self._flush_pending()
            self._seen.clear()  # 会議の間は目撃を数えない

        self._ghost_check(tick, state)

        if phase == 0 and pos is not None and self._started:
            self._update_room(tick, pos)
            self._corpse_check(tick, pos, mode, visible, state)
            self._sightings(tick, visible)
            self._mission_check(tick, state, mode)

        self._events(tick, phase, state)
        if phase == 1 and not self._meeting_open:
            self._meeting_wait += 1
            if self._meeting_wait >= self.cfg.meeting_event_grace_obs:
                self._open_meeting(tick, None, None)

        self._phase = phase
        self._mode = mode
        self._last_tick = tick

    def close(self) -> None:
        """試合の終わり。ためている行を書き出す。"""
        self._flush_pending()

    # ── 書き出し ─────────────────────────────────────────────
    _LIGHT = ("seen", "lost")  # 部屋に入った行を早めに書き出させない、軽い行

    def _emit(self, tick: int, kind: str, text: str, **data: Any) -> None:
        if self._pending:
            if kind in self._LIGHT:
                self._pending.queue.append((tick, kind, text, data))  # 入った行のあとに書く
                return
            self._flush_pending(early=tick < self._pending.deadline)
        self.store.write_line(self.name, tick, kind, text, data)

    def _flush_pending(self, early: bool = False) -> None:
        p, self._pending = self._pending, None
        if p is None:
            return
        if p.names:
            text = f"{p.text}。{_names(p.names)} がいた"
        elif p.room != HALLWAY and not early:
            text = f"{p.text}。誰もいなかった"
        else:
            text = p.text  # 入ってすぐ別の出来事が起きた。中に誰がいるかはまだ確かめきれていない
        self.store.write_line(self.name, p.tick, p.kind, text, {"room": p.room, "present": list(p.names)})
        for tick, kind, qtext, data in p.queue:
            self.store.write_line(self.name, tick, kind, qtext, data)

    def _place(self) -> str:
        if self._room == HALLWAY or self._room is None:
            return f"{self._hall_from} の外の Hallway" if self._hall_from else "Hallway"
        return self._room

    def _track(self, tick, phase, pos, mode, visible, state) -> None:
        self.store.write_track(self.name, {
            "tick": tick, "phase": phase,
            "pos": [round(v, 1) for v in pos] if pos else None,
            "room": room_of(pos), "mode": mode,
            "visible": sorted(visible),
            "corpses": len(_get(state, "visible_corpses") or []),
            "doing_mission": bool(_get(state, "doing_mission", False)),
            "ghost": bool(_get(state, "is_ghost", False)),
        })

    # ── スタート・部屋 ─────────────────────────────────────────
    def _start(self, tick: int, pos: Pos, visible: Dict[str, Any]) -> None:
        self._started = True
        self._room = room_of(pos)
        names = sorted(visible)
        text = f"{self._place()} でスタートした"
        if names:
            text += f"。{_names(names)} がいた"
        self._emit(tick, "start", text, room=self._room, present=names)
        for n, p in visible.items():
            pp = _pos(_get(p, "position")) or pos
            self._seen[n] = _Sighting(tick, pp, room_of(pp), tick, pp, room_of(pp))

    def _update_room(self, tick: int, pos: Pos) -> None:
        raw = room_of(pos)
        if raw == self._room:
            self._cand, self._cand_count = None, 0
            return
        if raw == HALLWAY:
            # Hallway に出たときだけ、続けて観測されるのを待つ
            if raw != self._cand:
                self._cand, self._cand_tick, self._cand_count = raw, tick, 1
            else:
                self._cand_count += 1
            if self._cand_count < self.cfg.room_settle_obs:
                return
            at = self._cand_tick
        else:
            at = tick
        prev, new = self._room, raw
        self._cand, self._cand_count = None, 0
        if self._pending:
            self._flush_pending(early=at < self._pending.deadline)
        self._room = new
        if new == HALLWAY:
            self._hall_from = prev if prev != HALLWAY else self._hall_from
            return
        if prev == HALLWAY:
            src = self._hall_from
            text = f"{src} から Hallway を通って {new} に入った" if src else f"Hallway から {new} に入った"
        else:
            text = f"{prev} から {new} に入った"
        self._hall_from = None
        self._pending = _Pending(tick=at, text=text, room=new, deadline=at + self.cfg.entry_settle_ticks)

    # ── 目撃 ────────────────────────────────────────────────
    def _sightings(self, tick: int, visible: Dict[str, Any]) -> None:
        new_by_room: Dict[str, List[str]] = {}
        for n, p in visible.items():
            pp = _pos(_get(p, "position"))
            if pp is None:
                continue
            r = room_of(pp)
            s = self._seen.get(n)
            if s is not None:
                s.last_tick, s.last_pos, s.last_room = tick, pp, r
                continue
            self._seen[n] = _Sighting(tick, pp, r, tick, pp, r)
            if self._pending and r == self._pending.room and n not in self._pending.names:
                self._pending.names.append(n)
            else:
                new_by_room.setdefault(r, []).append(n)
        for r, names in sorted(new_by_room.items()):
            names.sort()
            if r == self._room and r != HALLWAY:
                text = f"{r} で {_names(names)} を見た"
            else:
                text = f"{r} にいる {_names(names)} を見た"
            self._emit(tick, "seen", text, players=names, room=r)

        plain: Dict[str, List[str]] = {}  # 「見えなくなった」だけの人は、部屋ごとに1行にまとめる
        for n in sorted(n for n, s in self._seen.items()
                        if n not in visible and tick - s.last_tick >= self.cfg.lost_after_ticks):
            s = self._seen.pop(n)
            moved = distance(s.first_pos, s.last_pos)
            info = dict(player=n, first_room=s.first_room, last_room=s.last_room,
                        first_tick=s.first_tick, last_tick=s.last_tick, moved=round(moved, 1))
            if s.last_room != s.first_room:
                self._emit(tick, "lost", f"{n} が {s.first_room} から {s.last_room} の方へ移動していった", **info)
            elif moved < self.cfg.stay_radius and s.last_tick - s.first_tick >= self.cfg.stay_ticks:
                self._emit(tick, "lost", f"{n} は {s.last_room} でしばらくその場にとどまっていた", **info)
            else:
                plain.setdefault(s.last_room, []).append(n)
        for r, names in sorted(plain.items()):
            self._emit(tick, "lost", f"{_names(names)} が見えなくなった（最後に見たのは {r}）",
                       players=names, last_room=r)

    # ── 死体・キル ─────────────────────────────────────────────
    def _corpse_check(self, tick: int, pos: Pos, mode: Optional[str], visible: Dict[str, Any], state: Any) -> None:
        for c in _get(state, "visible_corpses") or []:
            cp = _pos(_get(c, "position"))
            if cp is None or any(distance(cp, k) < 2.0 for k in self._corpses):
                continue
            d = _get(c, "distance")
            d = float(d) if d is not None else distance(cp, pos)
            if d > self.cfg.corpse_notice_radius:
                continue
            self._corpses.append(cp)
            victim = self._guess_victim(tick, cp, visible)
            others = sorted(n for n in visible if n != victim)
            place = self._place()
            recent_kill = (mode == "KILL" or (self._kill_mode_tick is not None
                                              and tick - self._kill_mode_tick <= self.cfg.kill_window_ticks))
            if self.role == "imposter" and recent_kill and d <= self.cfg.kill_radius:
                text = f"{place} で {victim} をキルした" if victim else f"{place} でキルした"
                text += f"。近くに {_names(others)} がいた" if others else "。周りに誰もいなかった"
                self._emit(tick, "kill", text, victim=victim, place=place, witnesses_seen=others,
                           pos=[round(v, 1) for v in cp])
            else:
                if victim:
                    text = f"{place} で、さっきまで見えていた {victim} が死体になっているのを見つけた"
                else:
                    text = f"{place} で死体を見つけた"
                text += f"。近くに {_names(others)} がいた" if others else "。近くに誰もいなかった"
                self._emit(tick, "corpse", text, victim=victim, place=place, nearby=others,
                           pos=[round(v, 1) for v in cp])
            if victim:
                self._seen.pop(victim, None)

    def _guess_victim(self, tick: int, cp: Pos, visible: Dict[str, Any]) -> Optional[str]:
        """死体のすぐそばで、少し前まで見えていて今は見えない人。いなければ None（名前は書かない）。"""
        cands = [(n, s.last_pos) for n, s in self._seen.items()
                 if n not in visible and tick - s.last_tick <= self.cfg.victim_window_ticks
                 and distance(s.last_pos, cp) <= 3.0]
        return nearest(cands, cp)

    # ── タスク ──────────────────────────────────────────────
    def _mission_check(self, tick: int, state: Any, mode: Optional[str]) -> None:
        status = dict(_get(state, "mission_status") or {})
        # 本人のタスクだけが入る。1 が完了、None は担当外（公式 state/base.py と同じ判定）。
        # 最初の観測は基準にするだけで、完了とは数えない。
        newly_done = [k for k, v in status.items()
                      if v == 1 and self._missions and self._missions.get(k) != 1
                      and k not in self._done_missions]
        self._missions = status
        doing = bool(_get(state, "doing_mission", False))
        # 終わりの行は、始めた場所で書く（離れてから「やめた」と分かることがあるため）
        place = self._task_place if (self._doing or self._fake) and self._task_place else self._place()

        if self.role == "imposter":
            fake = doing or mode == "MISSION"
            if fake and not self._fake:
                self._task_place = place = self._place()
                self._emit(tick, "fake_mission_start", f"{place} でタスクをするふりを始めた", place=place)
            elif self._fake and not fake:
                self._emit(tick, "fake_mission_end", f"{place} でタスクのふりをやめた", place=place)
            self._fake = fake
            return

        for k in newly_done:
            self._done_missions.add(k)
            self._emit(tick, "mission_done", f"{place} で {k} を完了した", mission=k, place=place)
        if doing and not self._doing:
            self._task_place = place = self._place()
            self._emit(tick, "mission_start", f"{place} でタスクを始めた", place=place)
        elif self._doing and not doing and not newly_done:
            self._emit(tick, "mission_stop", f"{place} でのタスクを中断した", place=place)
        self._doing = doing

    # ── 死亡・会議・投票 ────────────────────────────────────────
    def _ghost_check(self, tick: int, state: Any) -> None:
        ghost = bool(_get(state, "is_ghost", False))
        if ghost and not self._ghost:
            self._emit(tick, "self_dead", "自分が死亡した（ゴーストになった）", place=self._place())
        self._ghost = ghost

    def _events(self, tick: int, phase: int, state: Any) -> None:
        for e in _get(state, "events") or []:
            etype, data = _get(e, "type"), _get(e, "data") or {}
            if etype == "meeting_start" and not self._meeting_open:
                reporter, victim = data.get("reporter"), data.get("victim")
                if reporter == self.name:
                    self._emit(tick, "report", f"{self._place()} で {victim} の死体を通報した",
                               victim=victim, place=self._place())
                self._open_meeting(tick, data.get("trigger"), (reporter, victim))
            elif etype == "player_died":
                who = data.get("player_name")
                if who and who != self.name and who not in self._dead_known:
                    self._dead_known.add(who)
                    self._emit(tick, "death_notice", f"{who} の死亡が知らされた", player=who)
            elif etype == "vote_result":
                if data.get("skipped") or not data.get("ejected"):
                    text = f"会議{self._meeting_no}の投票の結果、誰も追放されなかった"
                else:
                    ej, role = data["ejected"], data.get("ejected_role")
                    role_ja = {"crewmate": "クルー", "imposter": "インポスター"}.get(role or "", "役職不明")
                    text = f"会議{self._meeting_no}の投票の結果、{ej} が追放された（{role_ja}だった）"
                    self._dead_known.add(ej)
                self._emit(tick, "vote_result", text, ejected=data.get("ejected"),
                           ejected_role=data.get("ejected_role"), meeting=self._meeting_no)
            elif etype == "mission_completed" and self.role != "imposter":
                key = data.get("mission_key")
                if key and key not in self._done_missions:
                    self._done_missions.add(key)
                    self._emit(tick, "mission_done", f"{self._place()} で {key} を完了した",
                               mission=key, place=self._place())

    def _open_meeting(self, tick: int, trigger: Optional[str], who: Optional[tuple]) -> None:
        self._meeting_open = True
        self._meeting_wait = 0
        self._meeting_no += 1
        n = self._meeting_no
        if trigger == "report" and who and who[0]:
            text = f"会議{n}が始まった（{who[0]} が {who[1]} の死体を通報）"
        elif trigger == "emergency":
            text = f"会議{n}が始まった（緊急会議）"
        else:
            text = f"会議{n}が始まった"
        self._emit(tick, "meeting_start", text, meeting=n, trigger=trigger,
                   reporter=who[0] if who else None, victim=who[1] if who else None)

    def _meeting_end(self, tick: int, pos: Optional[Pos]) -> None:
        self._meeting_open = False
        self._meeting_wait = 0
        self._room = room_of(pos) if pos else self._room
        self._hall_from = None
        self._cand, self._cand_count = None, 0
        self._seen.clear()
        self._emit(tick, "meeting_end", f"会議{self._meeting_no}が終わった。{self._place()} から探索を再開した",
                   meeting=self._meeting_no)
