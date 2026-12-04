"""探索の1ステップの長さと、行動を終えて待たされていた時間を調べる。

公式スクリプトの探索は、全員が同時に考えて行動（JS のコード）を決め、全員のコードが終わるまで
次に進まない。クルーのタスク（歩いて、ボタンを押して、90 秒動かずに待つ）とインポスターの尾行
（相手がその時いた地点まで歩くだけ）では長さが大きく違うので、インポスターが長く待たされている
のではないか、を確かめる。

使い方（コンテナの中でも、ログを持ってきた手元でもよい。標準ライブラリだけで動く）:
    python -m mineland.aria.recorder.step_stats <ログ>/history
    python mineland/aria/recorder/step_stats.py <ログ>/history --steps 20   # ステップごとの表も出す

読むもの:
    system/meta.json               役職
    system/<名前>/track.jsonl      観測ごとの位置・タスク中か・コードが動いているか（running。新しい記録だけ）
    system/<名前>/plans.jsonl      プランナーの判断（tick・モード・狙い）

コードがいつ終わったか:
    track.jsonl に running（MineLand の code_info.is_running）があれば、それで決める。
    古い記録にはないので、そのときは「最後に動いた（0.3 ブロックより大きく動いた）か、タスク中だった観測」
    を行動の終わりとみなす（近い値）。
"""

from __future__ import annotations

import argparse
import bisect
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

Pos = Tuple[float, float, float]
MOVE_EPS = 0.3        # これより大きく動いたら「動いていた」
CLOSE_DIST = 4.0      # 尾行の相手にここまで近づけたら「追いついた」


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _dist(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
    if not a or not b:
        return None
    return sum((float(p) - float(q)) ** 2 for p, q in zip(a, b)) ** 0.5


class Track:
    """1人分の track.jsonl。tick から、その時点の位置を引ける"""

    def __init__(self, recs: List[Dict[str, Any]]):
        self.recs = sorted((r for r in recs if r.get("tick") is not None), key=lambda r: r["tick"])
        self.ticks = [r["tick"] for r in self.recs]

    def at(self, tick: int) -> Optional[Dict[str, Any]]:
        """tick 以前で一番新しい観測"""
        i = bisect.bisect_right(self.ticks, tick) - 1
        return self.recs[i] if i >= 0 else None

    def between(self, t0: int, t1: int) -> List[Dict[str, Any]]:
        return self.recs[bisect.bisect_left(self.ticks, t0):bisect.bisect_right(self.ticks, t1)]

    def has_running(self) -> bool:
        return any("running" in r for r in self.recs)


def load(history_dir: Path):
    sysdir = history_dir / "system"
    roles = {}
    meta = sysdir / "meta.json"
    if meta.exists():
        roles = json.loads(meta.read_text(encoding="utf-8")).get("roles", {}) or {}
    names = sorted(p.name for p in sysdir.iterdir() if p.is_dir() and (p / "track.jsonl").exists())
    tracks = {n: Track(_read_jsonl(sysdir / n / "track.jsonl")) for n in names}
    plans = {n: _read_jsonl(sysdir / n / "plans.jsonl") for n in names}
    return roles, names, tracks, plans


def decision_ticks(name: str, tracks: Dict[str, Track], plans: Dict[str, List[dict]]) -> List[int]:
    """その人が新しい行動を始めた tick（track の action == "new"。なければプランナーの判断の tick）"""
    news = [r["tick"] for r in tracks[name].recs if r.get("action") == "new" and r.get("phase", 0) == 0]
    if news:
        return sorted(set(news))
    return sorted({int(p["tick"]) for p in plans[name] if p.get("tick") is not None})


def step_bounds(names, tracks, plans) -> List[int]:
    """全員の判断の tick をまとめた、ステップの区切り（同期の進め方では、全員がほぼ同じ tick に考える）"""
    ticks = sorted({t for n in names for t in decision_ticks(n, tracks, plans)})
    merged: List[int] = []
    for t in ticks:  # 数 tick しか離れていない判断は同じステップとみなす
        if merged and t - merged[-1] <= 10:
            continue
        merged.append(t)
    return merged


def busy_until(tr: Track, t0: int, t1: int) -> Optional[int]:
    """t0 に始めた行動が終わった tick（t0〜t1 の間）。分からなければ None"""
    obs = tr.between(t0, t1)
    if not obs:
        return None
    if any("running" in r for r in obs):
        for r in obs:
            if r["tick"] > t0 and r.get("running") is False:
                return r["tick"]
        return t1
    # 古い記録：最後に動いたか、タスク中だった観測
    last = t0
    prev = None
    for r in obs:
        moved = prev is not None and (_dist(prev.get("pos"), r.get("pos")) or 0) > MOVE_EPS
        if moved or r.get("doing_mission"):
            last = r["tick"]
        prev = r
    return last


def in_meeting(tr: Track, t0: int, t1: int) -> bool:
    return any(r.get("phase", 0) != 0 for r in tr.between(t0, t1))


def analyze(history_dir: Path, show_steps: int = 0) -> str:
    roles, names, tracks, plans = load(history_dir)
    if not names:
        return f"{history_dir}/system/*/track.jsonl が見つからない"
    bounds = step_bounds(names, tracks, plans)
    exact = all(tracks[n].has_running() for n in names)
    out = [f"# 探索のステップの長さ（{history_dir}）", "",
           "コードの終わりの決め方: " + ("code_info.is_running（正確）" if exact
                                       else "最後に動いた観測（近い値。新しい記録係で回すと正確になる）"), ""]

    steps = []          # (t0, t1)
    for t0, t1 in zip(bounds, bounds[1:]):
        if any(in_meeting(tracks[n], t0, t1) for n in names):
            continue  # 会議をまたぐステップは除く
        steps.append((t0, t1))
    if not steps:
        return "\n".join(out + ["探索のステップが見つからない"])

    lengths = [t1 - t0 for t0, t1 in steps]
    out += [f"## ステップ（{len(steps)} 個、会議をまたぐものは除く）", "",
            f"- 長さ（tick）: 中央値 {statistics.median(lengths):.0f}、平均 {statistics.mean(lengths):.0f}、"
            f"最大 {max(lengths)}（20 tick ＝ 1 秒）", ""]

    # 役職ごとの、行動の長さと待たされた時間
    per: Dict[str, Dict[str, List[float]]] = {}
    rows = []
    for t0, t1 in steps:
        row = {"t0": t0, "len": t1 - t0}
        for n in names:
            tr = tracks[n]
            st = tr.at(t0)
            if st is None or st.get("ghost"):
                continue
            end = busy_until(tr, t0, t1)
            if end is None:
                continue
            busy, idle = end - t0, t1 - end
            role = roles.get(n, "?")
            d = per.setdefault(role, {"busy": [], "idle": [], "share": []})
            d["busy"].append(busy)
            d["idle"].append(idle)
            d["share"].append(idle / (t1 - t0) if t1 > t0 else 0.0)
            row[n] = (busy, idle)
        rows.append(row)

    out += ["## 役職ごとの、自分の行動の長さと、終わってから次に考えるまで待たされた時間（tick）", "",
            "| 役職 | 行動の長さ（中央値） | 待たされた時間（中央値） | 待たされた時間（平均） | ステップに占める待ちの割合（平均） |",
            "|---|---|---|---|---|"]
    for role in sorted(per):
        d = per[role]
        out.append(f"| {role} | {statistics.median(d['busy']):.0f} | {statistics.median(d['idle']):.0f} | "
                   f"{statistics.mean(d['idle']):.0f} | {100 * statistics.mean(d['share']):.0f}% |")
    out.append("")

    # インポスターの尾行：相手との距離が縮まったか
    chase = []
    for n in names:
        if roles.get(n) != "imposter":
            continue
        for p in plans[n]:
            mode, target, t = str(p.get("mode", "")).upper(), p.get("target"), p.get("tick")
            if mode != "KILL" or not target or target not in tracks or t is None:
                continue
            i = bisect.bisect_right(bounds, int(t))
            t_end = bounds[i] if i < len(bounds) else None
            if t_end is None or in_meeting(tracks[n], int(t), t_end):
                continue
            me0, me1 = tracks[n].at(int(t)), tracks[n].at(t_end)
            you0, you1 = tracks[target].at(int(t)), tracks[target].at(t_end)
            if not (me0 and me1 and you0 and you1) or you0.get("ghost"):
                continue
            d0, d1 = _dist(me0.get("pos"), you0.get("pos")), _dist(me1.get("pos"), you1.get("pos"))
            # 自分の行動が終わった時点（尾行の終わり）の距離
            end = busy_until(tracks[n], int(t), t_end) or t_end
            me_e, you_e = tracks[n].at(end), tracks[target].at(end)
            de = _dist(me_e.get("pos") if me_e else None, you_e.get("pos") if you_e else None)
            dmin = min((x for x in (_dist(a.get("pos"), (tracks[target].at(a["tick"]) or {}).get("pos"))
                                    for a in tracks[n].between(int(t), t_end)) if x is not None), default=None)
            if d0 is not None and d1 is not None:
                chase.append((n, int(t), target, d0, de, d1, dmin, t_end - end))
    if chase:
        out += ["## インポスターの尾行（KILL モードの判断ごと）", "",
                f"- 判断の数: {len(chase)}",
                f"- 相手との距離（中央値）: 判断のとき {statistics.median(c[3] for c in chase):.1f} → "
                f"自分の行動が終わったとき {statistics.median(c[4] for c in chase if c[4] is not None):.1f} → "
                f"次に考えるとき {statistics.median(c[5] for c in chase):.1f} ブロック",
                f"- ステップの間に {CLOSE_DIST:.0f} ブロック以内まで近づけた割合: "
                f"{100 * sum(1 for c in chase if c[6] is not None and c[6] <= CLOSE_DIST) / len(chase):.0f}%",
                f"- 尾行を終えてから次に考えるまで待たされた時間（中央値）: {statistics.median(c[7] for c in chase):.0f} tick",
                ""]
        if show_steps:
            out += ["| インポスター | tick | 相手 | 判断のとき | 行動の終わり | 次に考えるとき | 一番近づいた | 待ち |",
                    "|---|---|---|---|---|---|---|---|"]
            for c in chase[:show_steps]:
                f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
                out.append(f"| {c[0]} | {c[1]} | {c[2]} | {f(c[3])} | {f(c[4])} | {f(c[5])} | {f(c[6])} | {c[7]} |")
            out.append("")
    else:
        out += ["## インポスターの尾行", "", "KILL モードで相手のいる判断が見つからない", ""]

    if show_steps:
        out += [f"## ステップごと（最初の {show_steps} 個。各人の 行動の長さ/待ち）", "",
                "| 始まり | 長さ | " + " | ".join(f"{n}（{roles.get(n, '?')[:1]}）" for n in names) + " |",
                "|---|---|" + "---|" * len(names)]
        for row in rows[:show_steps]:
            cells = [f"{row[n][0]}/{row[n][1]}" if n in row else "-" for n in names]
            out.append(f"| {row['t0']} | {row['len']} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="探索の1ステップの長さと、待たされていた時間を調べる")
    ap.add_argument("history_dir", help="<ログ>/history")
    ap.add_argument("--steps", type=int, default=0, help="ステップごと・尾行ごとの表を、この数だけ出す")
    a = ap.parse_args(argv)
    print(analyze(Path(a.history_dir), a.steps))


if __name__ == "__main__":
    main()
