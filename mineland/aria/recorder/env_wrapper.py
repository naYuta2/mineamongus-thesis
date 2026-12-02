"""MineLand の環境を包んで、step() のたびに全員の観測を記録係に渡す。

公式の試合スクリプト（scripts/amongus_2_imposter_6_crewmates_Aria.py など）は、
エージェントが考えるステップのほかに、コードの実行を待つ RESUME のステップでも mland.step() を呼ぶ。
移動中の観測もすべて拾うため、エージェントの run() ではなく mland.step() の後ろで記録する。

組み込み（スクリプト側の変更はこれだけ）:

    from mineland.aria.recorder import RecordingEnv, RunHistory

    history = RunHistory(run_dir, roles={c["name"]: c["role"] for c in CHARACTERS})
    mland = RecordingEnv(mland, history, names=agents_name, agents=agents)
    ...
    mland.close()   # 試合の終わり。truth.md を作る

記録の途中で例外が起きても、試合は止めない（警告を出して、その観測だけ捨てる）。
"""

from __future__ import annotations

import re
import sys
import threading
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence

from .recorder import ActionRecorder, RecorderConfig
from .rooms import distance, room_of
from .store import RunHistory


# サーバーの正式な投票の結果（公式の env_adapter の VOTE_REVEAL_RE / VOTE_SKIPPED_TEXT を、文の途中でも拾えるようにしたもの）
_VOTE_REVEAL = re.compile(r"\b([A-Za-z0-9_]+) was (?:a|an) (Crewmate|Imposter)\b", re.I)
_VOTE_SKIP = re.compile(r"No one was ejected", re.I)
_PLAYER_CHAT = re.compile(r"<[A-Za-z0-9_]+>")

# track.jsonl の "raw" に残す、観測の元の値（公式の env_adapter が読む得点板の値）
_RAW_KEYS = ("tick", "phase", "ghost", "atk_ready", "attack_ready", "doing_mission", "talk", "meeting_1min")


def _raw(obs: Any, key: str) -> Any:
    if isinstance(obs, dict):
        return obs.get(key)
    getter = getattr(obs, "get", None)
    if callable(getter):
        try:
            return getter(key)
        except Exception:
            pass
    return getattr(obs, key, None)


def _attr(o: Any, name: str) -> Any:
    """getattr。途中の wrapper が例外を投げても None を返す。"""
    if o is None:
        return None
    try:
        return getattr(o, name, None)
    except Exception:
        return None


def _plain(v: Any) -> Any:
    """JSON に書ける形にする（Event などのオブジェクトは辞書か文字列に）。"""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    d = getattr(v, "__dict__", None)
    if isinstance(d, dict):
        return {k: _plain(x) for k, x in d.items() if not k.startswith("_")}
    return str(v)


def _default_adapter_factory(name: str):
    from mineland.aria.env_adapter import AmongUsEnvAdapter  # 公式実装（Docker の中）にある
    return AmongUsEnvAdapter(name)


class RecordingEnv:
    def __init__(self, env: Any, history: RunHistory, names: Sequence[str],
                 agents: Optional[Sequence[Any]] = None,
                 config: Optional[RecorderConfig] = None,
                 adapter_factory: Callable[[str], Any] = _default_adapter_factory):
        self._env = env
        self.history = history
        self.names = list(names)
        self.agents = list(agents) if agents is not None else None
        self.recorders: Dict[str, ActionRecorder] = {
            n: ActionRecorder(n, history.roles.get(n, "crewmate"), history, config) for n in self.names
        }
        self._adapters = {n: adapter_factory(n) for n in self.names}
        self._plan_seen = {n: 0 for n in self.names}  # planner._history のどこまで書き出したか
        self._server_seen = 0                          # server_manager.outputs のどこまで書き出したか
        self._last_tick = 0
        self.config = config or RecorderConfig()
        self._prev: Dict[str, dict] = {}               # 名前 → 前の観測の {ghost, phase, pos}
        self._errors = 0
        self._lock = threading.Lock()
        self._kill_decisions: Dict[str, List[dict]] = {n: [] for n in self.names}  # キルの実行を決めた記録
        # キルの待ち時間（CT）の手がかり。atk_ready は1人ずつで、キルすると数分以内に 1→0 になり、
        # キルのちょうど cooldown_ticks 後に 0→1（atk_ready_up）に戻る
        self._atk_prev: Dict[str, Optional[bool]] = {}
        self._drops: Dict[str, List[int]] = {n: [] for n in self.names}   # atk_ready が 1→0 になった tick
        self._ups: Dict[str, set] = {n: set() for n in self.names}         # atk_ready_up の tick
        self._kills: Dict[str, List[int]] = {n: [] for n in self.names}   # 犯人と決まったキルの tick
        self._pending: List[dict] = []                                     # 犯人がまだ決まらないキル
        self._vote_pending: Optional[dict] = None   # スクリプトが数えた仮の投票の結果（正式な結果を待っている）
        self._vote_auth_tick: Optional[int] = None  # 最後にサーバーの正式な投票の結果が届いた tick
        self._vote_listeners: List[Callable[[dict], None]] = []  # 投票の結果を知らせる先（会議サーバーなど）
        for i, n in enumerate(self.names):
            self._hook_memory(i, n)
            self._hook_state_builder(i, n)

    def step(self, *args: Any, **kwargs: Any):
        result = self._env.step(*args, **kwargs)
        try:
            self.record(result[0])
        except Exception:  # 記録のせいで試合を止めない
            self._warn()
        return result

    def record(self, obs_list: Sequence[Any]) -> None:
        # 1. 全員の観測を先に読む（キルの判定には全員の位置と狙いが要る）
        states: Dict[str, Any] = {}
        for i, name in enumerate(self.names):
            if i >= len(obs_list) or obs_list[i] is None:
                continue
            try:
                states[name] = self._adapters[name].parse_obs(obs_list[i])
                self._last_tick = max(self._last_tick, int(getattr(states[name], "tick", 0) or 0))
            except Exception:
                self._warn(name)
        plans = {}
        for i, name in enumerate(self.names):
            try:
                plans[name] = self._plan_of(i, name)
            except Exception:
                self._warn(name)

        try:
            self._scan_vote_text(obs_list)
        except Exception:
            self._warn("vote")

        # 2. 探索中にゴーストになった人がいれば、犯人を決めて犯人の記録に書く。
        #    決まらなかったキルは、キルの待ち時間（atk_ready）の変化から後で確定する
        try:
            self._update_cooldowns(obs_list, states)
            self._resolve_kills(states, plans)
            self._resolve_pending()
        except Exception:
            self._warn("kill")

        # 3. 各自の記録係に観測を渡す
        for i, name in enumerate(self.names):
            if name not in states:
                continue
            try:
                obs, state = obs_list[i], states[name]
                tick = int(getattr(state, "tick", 0) or 0)
                self._last_tick = max(self._last_tick, tick)
                raw_events = _raw(obs, "event") or []
                if raw_events:
                    self.history.write_events(name, tick, [_plain(e) for e in raw_events])
                extra = {"raw": {k: _plain(_raw(obs, k)) for k in _RAW_KEYS if _raw(obs, k) is not None},
                         "kill_target": self._kill_target_of(i)}
                self.recorders[name].observe(state, self._mode_of(i), plans.get(name), extra)
            except Exception:
                self._warn(name)
        try:
            self._record_server()
        except Exception:
            self._warn("server")
        try:
            self._flush_vote()
        except Exception:
            self._warn("vote")

    def _hook_memory(self, i: int, name: str) -> None:
        """エージェントの memory.add_module_entry を横から写し取る（元の処理はそのまま呼ぶ）。

        公式の kill モジュールは、キルの実行を決めると memory.add_module_entry("kill", {"killable": True,
        "target": ..., "tick": ...}) を書いてから、キルの JS を出す。これは記憶の方式が none でも呼ばれるので、
        ここで写し取れば、どの設定でも「誰がキルを実行したか」が分かる。
        ほかのモジュールの判断（キルの見送り、監視など）も modules.jsonl に残す。
        """
        if not self.agents or i >= len(self.agents):
            return
        mem = getattr(self.agents[i], "memory", None)
        orig = getattr(mem, "add_module_entry", None)
        if not callable(orig) or getattr(orig, "_recorder_hook", False):
            return

        def add_module_entry(module_name, entry, *args, **kwargs):
            try:
                rec = _plain(entry) if isinstance(entry, dict) else {"value": _plain(entry)}
                self.history.write_module(name, str(module_name), rec)
                if module_name == "kill" and isinstance(entry, dict) and entry.get("killable"):
                    with self._lock:
                        self._kill_decisions[name].append(rec)
            except Exception:
                self._warn(name)
            return orig(module_name, entry, *args, **kwargs)

        add_module_entry._recorder_hook = True
        try:
            setattr(mem, "add_module_entry", add_module_entry)
        except Exception:
            self._warn(name)

    def _hook_state_builder(self, i: int, name: str) -> None:
        """エージェントの state_builder._process_event を横から写し取る（元の処理はそのまま呼ぶ）。

        公式スクリプトは、会議のあとに各自の投票先を数えた「仮の投票の結果」を、観測を通さずに
        state_builder._process_event(GameEvent(type="vote_result", ...)) で直接渡している。
        それを拾って、記録係に投票の結果として書かせる。8人分同じものが届くが、記録係が会議ごとに1回だけ書く。
        """
        if not self.agents or i >= len(self.agents):
            return
        sb = getattr(self.agents[i], "state_builder", None)
        orig = getattr(sb, "_process_event", None)
        if not callable(orig) or getattr(orig, "_recorder_hook", False):
            return

        def _process_event(event, *args, **kwargs):
            try:
                if getattr(event, "type", None) == "vote_result":
                    data = dict(getattr(event, "data", {}) or {})
                    self._on_vote(data, authoritative=bool(data.get("authoritative")))
            except Exception:
                self._warn(name)
            return orig(event, *args, **kwargs)

        _process_event._recorder_hook = True
        try:
            setattr(sb, "_process_event", _process_event)
        except Exception:
            self._warn(name)

    def _on_vote(self, data: dict, authoritative: bool) -> None:
        """投票の結果を受け取る。正式な結果はすぐ書き、仮の結果は vote_wait_ticks だけ正式な結果を待つ。"""
        rec = {"tick": self._last_tick, "ejected": data.get("ejected"), "role": data.get("ejected_role"),
               "skipped": bool(data.get("skipped")) or not data.get("ejected"),
               "source": data.get("source") or ("server" if authoritative else "orchestration")}
        if authoritative:
            self._vote_pending = None
            self._vote_auth_tick = self._last_tick
            self._deliver_vote(rec)
        elif self._vote_auth_tick is None or self._last_tick - self._vote_auth_tick > 2000:
            self._vote_pending = self._vote_pending or rec

    def _flush_vote(self) -> None:
        p = self._vote_pending
        if p and self._last_tick - p["tick"] >= self.config.vote_wait_ticks:
            self._vote_pending = None
            self._deliver_vote(p)

    def add_vote_listener(self, fn: Callable[[dict], None]) -> None:
        """投票の結果が決まったら fn({"tick", "ejected", "role", "skipped", "source"}) を呼ぶ（会議サーバーへの連絡など）"""
        self._vote_listeners.append(fn)

    def _deliver_vote(self, v: dict) -> None:
        for r in self.recorders.values():
            r.record_vote_result(v["tick"], v["ejected"], v["role"], v["skipped"], v["source"])
        for fn in self._vote_listeners:
            try:
                fn(dict(v))
            except Exception:
                self._warn("vote_listener")
        self.history.write_system(v["tick"], "vote_result",
                                  "投票の結果、誰も追放されなかった" if v["skipped"]
                                  else f"投票の結果、{v['ejected']} が追放された（{v['role']}）", v)

    def _scan_vote_text(self, obs_list: Sequence[Any]) -> None:
        """観測のイベントの文から、サーバーの正式な投票の結果を探す（文の途中にあっても拾う）。"""
        for i in range(len(self.names)):
            if i >= len(obs_list) or obs_list[i] is None:
                continue
            for e in _raw(obs_list[i], "event") or []:
                ev = _plain(e)
                msg = ev.get("message", "") if isinstance(ev, dict) else str(ev)
                if not msg or _PLAYER_CHAT.search(msg):
                    continue  # プレイヤーの発言（<名前> …）は、結果を言っていても数えない
                m = _VOTE_REVEAL.search(msg)
                if m and m.group(1) in self.recorders:
                    self._on_vote({"ejected": m.group(1), "ejected_role": m.group(2).lower(),
                                   "skipped": False, "source": "server_text"}, authoritative=True)
                    return
                if _VOTE_SKIP.search(msg):
                    self._on_vote({"ejected": None, "skipped": True, "source": "server_text"}, authoritative=True)
                    return

    def _decided_kill(self, imp: str, victim: str, tick: int) -> Optional[dict]:
        """imp が、tick までの kill_exec_window_ticks の間に、victim（か "nearest"）へのキルの実行を決めていたか。"""
        with self._lock:
            decs = list(self._kill_decisions.get(imp, []))
        for d in reversed(decs):
            t = d.get("tick")
            if not isinstance(t, (int, float)) or not (tick - self.config.kill_exec_window_ticks <= t <= tick):
                continue
            if d.get("target") in (victim, "nearest", None, ""):
                return d
        return None

    def _update_cooldowns(self, obs_list: Sequence[Any], states: Dict[str, Any]) -> None:
        """インポスターの atk_ready の 1→0 と、atk_ready_up のイベントを集める。"""
        for name, st in states.items():
            if self.history.roles.get(name) != "imposter":
                continue
            atk = getattr(st, "attack_ready", None)
            if atk is None:
                continue
            atk = bool(atk)
            if self._atk_prev.get(name) is True and atk is False:
                self._drops[name].append(int(getattr(st, "tick", 0) or 0))
            self._atk_prev[name] = atk
        for i, name in enumerate(self.names):
            if i >= len(obs_list) or obs_list[i] is None:
                continue
            for e in _raw(obs_list[i], "event") or []:
                ev = _plain(e)
                if isinstance(ev, dict) and ev.get("type") == "atk_ready_up" and ev.get("entity_name") in self._ups:
                    t = ev.get("tick")
                    if not isinstance(t, (int, float)):
                        t = getattr(states.get(name), "tick", 0) or 0
                    self._ups[ev["entity_name"]].add(int(t))

    def _resolve_pending(self) -> None:
        """犯人の決まらなかったキルを、キルの待ち時間から確定する。

        候補のうち1人だけが、キルのあと cooldown_ticks 以内に atk_ready が 1→0 になった
        （ほかのキルで説明できるものは除く）、または、キルのちょうど cooldown_ticks 後に atk_ready_up が出たら、
        その人がとどめを刺した。本人も自分の得点板（atk_ready）を見て気づける情報なので、本人の記録に書き足す。
        cooldown_ticks を過ぎても決まらなければ、あきらめる（truth にだけ残る）。
        """
        cfg = self.config
        now = self._last_tick
        for p in list(self._pending):
            end = p["tick"] + cfg.cooldown_ticks + cfg.cooldown_tol_ticks
            hits = []
            for c in p["cands"]:
                if any(abs(t - (p["tick"] + cfg.cooldown_ticks)) <= cfg.cooldown_tol_ticks for t in self._ups[c]):
                    hits.append((c, "cooldown_up"))
                elif any(p["tick"] - 40 <= t <= end and not self._explained(c, t) for t in self._drops[c]):
                    hits.append((c, "cooldown_drop"))
            if len(hits) == 1:
                self._pending.remove(p)
                self._confirm(p, hits[0][0], hits[0][1])
            elif len(hits) >= 2 or now > end:
                self._pending.remove(p)
                self.history.write_system(now, "kill_cooldown_unresolved",
                                          f"{p['victim']} のキルの犯人は、キルの待ち時間からも決められなかった",
                                          {"victim": p["victim"], "kill_tick": p["tick"],
                                           "hits": [h[0] for h in hits]})

    def _explained(self, imp: str, t: int) -> bool:
        """imp の atk_ready の 1→0（tick t）が、すでに犯人と決まったほかのキルで説明できるか。"""
        cfg = self.config
        return any(k - 40 <= t <= k + cfg.cooldown_ticks + cfg.cooldown_tol_ticks for k in self._kills[imp])

    def _confirm(self, p: dict, killer: str, evidence: str) -> None:
        now = max(self._last_tick, p["tick"])
        victim, k = p["victim"], p["tick"]
        self._kills[killer].append(k)
        how = "キルの待ち時間が始まっていた" if evidence == "cooldown_drop" else "キルの待ち時間が明けた（ちょうどキルの待ち時間の分だけ前にキルしていた）"
        if p["wrote_shared"]:
            self.recorders[killer].record_note(
                now, "kill_confirmed", f"自分の{how}。tick {k} の {victim} へのとどめは自分だった",
                victim=victim, kill_tick=k, evidence=evidence)
            for o in p["cands"]:
                if o != killer:
                    self.recorders[o].record_note(
                        now, "kill_confirmed_other",
                        f"自分のキルの待ち時間は始まっていない。tick {k} の {victim} へのとどめは {killer} だった",
                        victim=victim, kill_tick=k, killer=killer, evidence=evidence)
        else:
            self.recorders[killer].record_note(
                now, "kill_late", f"自分の{how}。tick {k} に {p['place']} で {victim} をキルしていた",
                victim=victim, kill_tick=k, place=p["place"], evidence=evidence)
        self.history.write_system(now, "kill_resolved", f"{victim} のキルの犯人は {killer}（キルの待ち時間から）",
                                  {"victim": victim, "killer": killer, "kill_tick": k, "evidence": evidence})

    def _resolve_kills(self, states: Dict[str, Any], plans: Dict[str, Optional[dict]]) -> None:
        """探索中に誰かがゴーストになったら、その人をキルしたインポスターを決める。

        決め手（強い順）:
          0. kill モジュールが、死ぬ前の kill_exec_window_ticks の間にキルの実行を決めていた（killable=True）
             （2人とも決めていたら、被害者を名指ししていた方。それでも決まらなければ距離の差）
          1. kill モジュールかプランナーが被害者を狙っていて、被害者から kill_target_reach 以内にいた
             （2人とも狙っていたら、kill_margin 以上の差で近い方）
          2. 狙いが分からないとき、被害者から kill_radius 以内にいたインポスターがはっきり1人
             （2人いたら、kill_margin 以上の差で近い方）
        決まらないとき:
          - 2人以上がキルの実行を決めていた（または狙っていた）なら、その全員の記録に
            「襲った。どちらのとどめか分からない」と書く（全員が実際に襲っているので事実）
          - それ以外は誰の history.md にも書かず、truth.jsonl に「犯人不明」と残す
          どちらも、あとでキルの待ち時間（_resolve_pending）から確定できれば書き足す。
        会議の間や会議の直後にゴーストになった人（追放）は数えない。
        """
        cfg = self.config
        for name, st in states.items():
            prev = self._prev.get(name)
            ghost = bool(getattr(st, "is_ghost", False))
            phase = int(getattr(st, "phase", 0) or 0)
            pos = getattr(st, "own_position", None)
            self._prev[name] = {"ghost": ghost, "phase": phase,
                                "pos": pos if (pos is not None and not ghost) else (prev or {}).get("pos")}
            if not (ghost and prev and not prev["ghost"] and phase == 0 and prev["phase"] == 0):
                continue
            victim, tick = name, int(getattr(st, "tick", 0) or 0)
            vpos = prev.get("pos") or pos
            cands = []
            for i, imp in enumerate(self.names):
                if imp == victim or self.history.roles.get(imp) != "imposter" or imp not in states:
                    continue
                ist = states[imp]
                if getattr(ist, "is_ghost", False):
                    continue
                ipos = getattr(ist, "own_position", None)
                d = distance(ipos, vpos) if (ipos is not None and vpos is not None) else None
                plan = plans.get(imp) or {}
                aimed = None
                if self._kill_target_of(i) == victim:
                    aimed = "kill_target"
                elif str(plan.get("mode", "")).lower() == "kill" and plan.get("target") == victim:
                    aimed = "plan_target"
                dec = self._decided_kill(imp, victim, tick)
                cands.append((imp, d, aimed, dec))
            killer, evidence, dist = None, "unresolved", None
            decided = sorted((c for c in cands if c[3] and (c[1] is None or c[1] <= cfg.kill_target_reach)),
                             key=lambda c: (c[1] is None, c[1] or 0))
            named = [c for c in decided if c[3].get("target") == victim]
            aimed = sorted((c for c in cands if c[2] and c[1] is not None and c[1] <= cfg.kill_target_reach),
                           key=lambda c: c[1])
            if len(decided) == 1:
                killer, dist, evidence = decided[0][0], decided[0][1], "kill_decision"
            elif len(named) == 1:
                killer, dist, evidence = named[0][0], named[0][1], "kill_decision"
            elif len(decided) >= 2:
                if (decided[0][1] is not None and decided[1][1] is not None
                        and decided[1][1] - decided[0][1] >= cfg.kill_margin):
                    killer, dist, evidence = decided[0][0], decided[0][1], "kill_decision"
            elif aimed:
                # 2人とも被害者を狙っていたら、はっきり近い方だけを犯人にする（差が小さければ決めない）。
                # 公式の kill モジュールは一番近いクルーを狙うので、2人が同じ人を狙うことはよくある。
                if len(aimed) == 1 or aimed[1][1] - aimed[0][1] >= cfg.kill_margin:
                    killer, dist, evidence = aimed[0][0], aimed[0][1], aimed[0][2]
            else:
                near = sorted((c for c in cands if c[1] is not None and c[1] <= cfg.kill_radius), key=lambda c: c[1])
                if len(near) == 1 or (len(near) >= 2 and near[1][1] - near[0][1] >= cfg.kill_margin):
                    killer, dist, evidence = near[0][0], near[0][1], "nearest"
            info = {"victim": victim, "victim_pos": [round(v, 1) for v in vpos] if vpos else None,
                    "candidates": [{"name": n, "dist": round(d, 1) if d is not None else None, "aimed": a,
                                    "decided": (dec or {}).get("policy") if dec else None}
                                   for n, d, a, dec in cands]}
            place = room_of(vpos) if vpos else None
            if killer:
                self.recorders[killer].record_kill(tick, victim, vpos, evidence,
                                                   round(dist, 1) if dist is not None else None,
                                                   candidates=info["candidates"])
                self._kills[killer].append(tick)
                continue
            strong = decided if len(decided) >= 2 else (aimed if len(aimed) >= 2 else [])
            names = [c[0] for c in strong]
            if names:
                for c in strong:
                    self.recorders[c[0]].record_kill(tick, victim, vpos, "shared",
                                                     round(c[1], 1) if c[1] is not None else None,
                                                     candidates=info["candidates"],
                                                     shared_with=[n for n in names if n != c[0]])
            else:
                names = [c[0] for c in cands if c[1] is not None and c[1] <= cfg.kill_target_reach]
            self.history.write_system(tick, "kill_unresolved", f"{victim} がキルされた（犯人を決められなかった）",
                                      dict(info, evidence="shared" if strong else "unresolved", place=place,
                                           attackers=[c[0] for c in strong]))
            if names:
                self._pending.append({"victim": victim, "tick": tick, "cands": names, "place": place,
                                      "wrote_shared": bool(strong)})

    def _record_server(self) -> None:
        """Minecraft サーバーの出力のうち、まだ書いていない行を server_log.jsonl に足す。"""
        # 公式の MineLand は server_manager を直接持つ（タスクの gym.Wrapper 経由で mland.server_manager として届く）。
        # mland.sim.server_manager という書き方は公式スクリプトにもあるが、MineLand に sim はないので届かない。
        sm = _attr(self._env, "server_manager") or _attr(_attr(self._env, "sim"), "server_manager")
        outputs = getattr(sm, "outputs", None)
        if not isinstance(outputs, list):
            return
        if len(outputs) < self._server_seen:  # 誰かが get(clear=True) で消した
            self._server_seen = 0
        new = outputs[self._server_seen:]
        self._server_seen += len(new)
        if new:
            self.history.write_server(self._last_tick, new)

    def _kill_target_of(self, i: int) -> Optional[str]:
        if not self.agents or i >= len(self.agents):
            return None
        return getattr(getattr(self.agents[i], "kill_module", None), "_current_target", None) or None

    def _mode_of(self, i: int) -> Optional[str]:
        if not self.agents or i >= len(self.agents):
            return None
        return getattr(self.agents[i], "_last_mode", None) or None

    def _plan_of(self, i: int, name: str) -> Optional[dict]:
        """プランナーの新しい判断を plans.jsonl に書き出し、最新の判断を返す。"""
        if not self.agents or i >= len(self.agents):
            return None
        hist = getattr(getattr(self.agents[i], "planner", None), "_history", None)
        if not isinstance(hist, list) or not hist:
            return None
        for entry in hist[self._plan_seen[name]:]:
            if isinstance(entry, dict):
                self.history.write_plan(name, entry)
        self._plan_seen[name] = len(hist)
        return hist[-1] if isinstance(hist[-1], dict) else None

    def _warn(self, name: str = "") -> None:
        self._errors += 1
        if self._errors <= 5:
            print(f"[recorder] 記録に失敗した {name}:\n{traceback.format_exc()}", file=sys.stderr)
        elif self._errors == 6:
            print("[recorder] 記録の失敗が続いているので、以降の警告は出さない", file=sys.stderr)

    def close(self, *args: Any, **kwargs: Any):
        for r in self.recorders.values():
            try:
                r.close()
            except Exception:
                self._warn(r.name)
        try:
            self.history.finalize()
        except Exception:
            self._warn()
        close = getattr(self._env, "close", None)
        return close(*args, **kwargs) if close else None

    def __getattr__(self, item: str) -> Any:
        return getattr(self._env, item)
