"""探索の進め方：行動（JS のコード）が終わった人から次を考える。

公式スクリプトの探索は、全員が同時に考えて行動を決め、**全員のコードが終わるまで**次に進まない。
クルーのタスク（歩いて、ボタンを押して、90 秒動かずに待つ）は長く、インポスターの尾行（相手がその時いた
地点まで歩くだけ）は短いので、インポスターは尾行を終えたあと長く待たされ、相手を追えない。

ここでは MineLand の1ステップ（5 tick）ごとに、全員の AriaAgent.run() を呼ぶ。
  - コードが動いている人：run() は LLM を使わずに RESUME を返す（公式の AriaAgent がそう作られている）。
    死体を見つけたときと会議が始まったときの割り込みは、run() の中で先に確かめられる
  - コードが終わった人：run() が考えて、新しい行動を返す
  - ただし、前に新しい行動を始めてから min_think_ticks たっていない人には考えさせない（RESUME）。
    短い行動ばかりが続いて LLM の呼び出しが増えすぎないようにするため
エージェントが考えている間はゲームの時間が止まっている（MineLand は step() でしか tick が進まない）ので、
考えている人だけが得をすることはない。

run() を呼ばなかったステップのイベント（死亡の知らせなど）は1人ずつためておき、次に run() を呼ぶときに
まとめて渡す（公式の進め方が、待っている間のイベントをまとめて渡しているのと同じ）。

会議の間（phase 1）は使わない。公式の進め方のままにする。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence


def is_running(code_info: Any) -> bool:
    if code_info is None:
        return False
    if isinstance(code_info, dict):
        return bool(code_info.get("is_running", False))
    return bool(getattr(code_info, "is_running", False))


def _get(o: Any, key: str) -> Any:
    v = getattr(o, key, None)
    if v is None and isinstance(o, dict):
        v = o.get(key)
    return v


class AsyncStepper:
    """誰に run() を呼ぶか（考えさせるか）を決め、呼ばなかった人のイベントをためておく。"""

    def __init__(self, n_agents: int, min_think_ticks: int = 100,
                 dedupe: Optional[Callable[[List[Any]], List[Any]]] = None):
        self.n = n_agents
        self.min_think_ticks = int(min_think_ticks)
        self.dedupe = dedupe or (lambda evs: evs)
        self._events: List[List[Any]] = [[] for _ in range(n_agents)]
        self._last_new: List[Optional[int]] = [None] * n_agents   # 最後に考えたか、新しい行動を始めた tick
        self.thinks = [0] * n_agents      # 考えた（コードが終わっていて run() を呼んだ）回数
        self.held = [0] * n_agents        # 最短の間隔のために考えさせなかった回数

    def collect(self, obs: Sequence[Any]) -> None:
        """step() のたびに呼ぶ。その観測のイベントを1人ずつためる。"""
        for i in range(min(self.n, len(obs))):
            if obs[i] is None:
                continue
            self._events[i].extend(_get(obs[i], "event") or [])

    def choose(self, obs: Sequence[Any], code_info: Sequence[Any], active: Sequence[bool]) -> Dict[int, bool]:
        """このステップで run() を呼ぶ人 → その人が考えるか（コードが終わっているか。画像を残すかどうかに使う）。

        active[i] が False の人（死んだインポスターなど）は呼ばない。"""
        out: Dict[int, bool] = {}
        for i in range(self.n):
            if i >= len(obs) or obs[i] is None or not active[i]:
                continue
            running = is_running(code_info[i] if i < len(code_info) else None)
            if not running:
                tick = _get(obs[i], "tick")
                last = self._last_new[i]
                if last is not None and tick is not None and int(tick) - last < self.min_think_ticks:
                    self.held[i] += 1
                    continue
            out[i] = not running
        return out

    def take_events(self, i: int, obs: Sequence[Any]) -> None:
        """run() を呼ぶ直前に、ためていたイベントを観測に戻す。"""
        evs = self.dedupe(self._events[i])
        self._events[i] = []
        try:
            setattr(obs[i], "event", evs)
        except Exception:
            if isinstance(obs[i], dict):
                obs[i]["event"] = evs

    def done(self, i: int, action: Any, tick: Any, thought: bool) -> None:
        """run() の結果を受け取る。考えた（コードが終わっていた）か、新しい行動を始めたら、その tick を覚える。
        考えても新しい行動が出なかったとき（コードの生成の失敗など）も、次に考えるまで間隔をあける。"""
        if thought:
            self.thinks[i] += 1
        new = action is not None and int(getattr(action, "type", 0) or 0) == 1 \
            and str(getattr(action, "code", "") or "").strip()
        if (thought or new) and tick is not None:
            self._last_new[i] = int(tick)

    def summary(self, names: Sequence[str]) -> str:
        return "、".join(f"{n} {self.thinks[i]} 回（間隔待ち {self.held[i]}）" for i, n in enumerate(names[:self.n]))
