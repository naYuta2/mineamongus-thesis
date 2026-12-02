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

import sys
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence

from .recorder import ActionRecorder, RecorderConfig
from .store import RunHistory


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
        self._errors = 0

    def step(self, *args: Any, **kwargs: Any):
        result = self._env.step(*args, **kwargs)
        try:
            self.record(result[0])
        except Exception:  # 記録のせいで試合を止めない
            self._warn()
        return result

    def record(self, obs_list: Sequence[Any]) -> None:
        for i, name in enumerate(self.names):
            if i >= len(obs_list) or obs_list[i] is None:
                continue
            try:
                obs = obs_list[i]
                state = self._adapters[name].parse_obs(obs)
                tick = int(getattr(state, "tick", 0) or 0)
                self._last_tick = max(self._last_tick, tick)
                raw_events = _raw(obs, "event") or []
                if raw_events:
                    self.history.write_events(name, tick, [_plain(e) for e in raw_events])
                extra = {"raw": {k: _plain(_raw(obs, k)) for k in _RAW_KEYS if _raw(obs, k) is not None},
                         "kill_target": self._kill_target_of(i)}
                self.recorders[name].observe(state, self._mode_of(i), self._plan_of(i, name), extra)
            except Exception:
                self._warn(name)
        try:
            self._record_server()
        except Exception:
            self._warn("server")

    def _record_server(self) -> None:
        """Minecraft サーバーの出力のうち、まだ書いていない行を server_log.jsonl に足す。"""
        sm = getattr(getattr(self._env, "sim", None), "server_manager", None)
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
