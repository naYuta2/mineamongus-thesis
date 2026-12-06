"""狩りの JS（--kill-style hunt）：狙う相手を決めたら、1つの JS で追いかけてキルまで行く。

公式の VLM のキル（論文の設定）は、kill を選ぶ → 尾行 → 後ろを向く → 前を向く → VLM が判定、と判断を
4 回以上使い、尾行は決めた時点の位置へ歩くだけなので、歩いている相手には追いつけなかった
（キルがクルーのタスク中に偏り、狙ってからキルまで数十秒かかった）。

ここではインポスターの kill_module.run を包み、次の JS を返す（判断 1 回、LLM なし、最長 limit_ticks）。
  1. 相手が見えていれば GoalFollow でついて行く。見えなくなったら、最後に見えた位置へ GoalNear で向かう
     （GoalFollow は相手の本当の位置を壁越しにも追えるので、見えている間だけ使う。2 tick ごとに見直す）。
     着いても見えなければ「見失った」で終わる
  2. CT が明けていて、相手が attack_range 以内に入ったら、その場で止まって後ろを向き、前（相手）を向き直す。
     それぞれ、向いている方向の左右 60° に、見通しの通る witness_range 以内の人がいないか調べる（人間と同じ条件）。
     誰もいなければキルする。確かめてから check_valid_ticks の間は、追いつき直したらすぐキルしてよい
  3. 目撃者がいたら JS を終える。次に kill を選んだときは、公式の VLM の確認（後ろ → 前の画像で判定）に任せる
  4. 自分の位置が一気に変わったら（会議で飛ばされた）すぐ終わる
JS の結果は /tmp/aria_hunt/<名前>.json に書き、次の kill_module.run で読む（見失った → 公式どおり次は探索）。
CT が明けていないときは、2 のキルをせずについて行くだけ。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from mineland.aria import human_view as hv

HUNT_MARK = "async function aiHunt(bot)"


@dataclass
class HuntConfig:
    limit_ticks: int = 500          # JS の長さの上限（bot_manager.js の 30 秒の打ち切りより短く）
    attack_range: float = 3.0       # この距離以内でキルする
    witness_range: float = 24.0     # 振り向いたとき、この距離以内で見通しの通る人を目撃者とみなす
    check_valid_ticks: int = 40     # 振り向いて確かめてから、この間は確かめ直さずにキルしてよい
    detection_range: float = 40.0   # 向いている方向で、相手を見つけられる距離
    out_dir: str = "/tmp/aria_hunt"


_cfg = HuntConfig()


def build_hunt_js(bot_name: str, target: str, last: Optional[tuple], kill: bool, seq: int,
                  teammate: Optional[str] = None, cfg: Optional[HuntConfig] = None) -> str:
    c = cfg or _cfg
    J = json.dumps
    last_js = "null" if last is None else f"new Vec3({last[0]:.2f}, {last[1]:.2f}, {last[2]:.2f})"
    out = os.path.join(c.out_dir, f"{bot_name}.json")
    say = (f"I am hunting {target} to kill them as soon as nobody else can see"
           if kill else f"I am following {target} to stay close until my attack is ready")
    return (
        f"console.log('[ARIA_SAY:' + bot.username + '] ' + {J(say)});\n"
        f"{HUNT_MARK} {{\n"
        f"{hv._JS_HELPERS}"
        f"  const ME = {J(bot_name)}, MATE = {J(teammate or '')}, TARGET = {J(target)}, SEQ = {int(seq)};\n"
        f"  const KILL = {'true' if kill else 'false'}, LIMIT = {int(c.limit_ticks)};\n"
        f"  const AR = {c.attack_range}, WR = {c.witness_range}, VALID = {int(c.check_valid_ticks)};\n"
        f"  const DET = {c.detection_range}, NEAR = {hv._cfg.reacquire_range};\n"
        f"  const OUT_DIR = {J(c.out_dir)}, OUT = {J(out)};\n"
        f"  let last = {last_js};\n"
        "  const done = (result, extra) => {\n"
        "    try { bot.pathfinder.setGoal(null); } catch (e) {}\n"
        "    const rec = Object.assign({ seq: SEQ, result, target: TARGET }, extra || {});\n"
        "    try { fs.mkdirSync(OUT_DIR, { recursive: true }); fs.writeFileSync(OUT, JSON.stringify(rec)); } catch (e) {}\n"
        "    console.log('[Hunt] ' + ME + ' -> ' + TARGET + ': ' + result + (extra && extra.witnesses ? ' (' + extra.witnesses.join(',') + ')' : ''));\n"
        "  };\n"
        "  // 相手が見えるか：向いている方向の DET 以内、または NEAR 以内で見通しが通る（振り向けば見える）\n"
        "  const findTarget = () => {\n"
        "    const p = bot.players[TARGET];\n"
        "    const e = p && p.entity;\n"
        "    if (!e || _invisible(e)) return null;\n"
        "    const d = _dist(e);\n"
        "    return ((d < NEAR && _canSee(e, false)) || (d < DET && _canSee(e, true))) ? e : null;\n"
        "  };\n"
        "  // 今向いている方向の左右 60° に見えている、相手と相方のほかの人\n"
        "  const witnessesInView = () => _players()\n"
        "    .filter(e => e.username !== TARGET && e.username !== MATE && _dist(e) < WR && _canSee(e, true))\n"
        "    .map(e => e.username);\n"
        "  let mode = '', checkedAt = -1e9, prev = bot.entity.position.clone();\n"
        "  for (let t = 0; t < LIMIT; t += 2) {\n"
        "    if (bot.entity.position.distanceTo(prev) > 8) { done('teleported'); return; }   // 会議で飛ばされた\n"
        "    prev = bot.entity.position.clone();\n"
        "    const tgt = findTarget();\n"
        "    if (tgt) {\n"
        "      last = tgt.position.clone();\n"
        "      if (mode !== 'follow') { bot.pathfinder.setGoal(new GoalFollow(tgt, 1), true); mode = 'follow'; }\n"
        "      if (KILL && _dist(tgt) <= AR) {\n"
        "        if (t - checkedAt > VALID) {\n"
        "          // その場で止まって後ろを向き、前（相手）を向き直す。向いた方向に見えた人を目撃者とする\n"
        "          bot.pathfinder.setGoal(null); mode = '';\n"
        "          await bot.look(bot.entity.yaw + Math.PI, 0, true);\n"
        "          await bot.waitForTicks(4); t += 4;\n"
        "          const behind = witnessesInView();\n"
        "          const t2 = bot.players[TARGET] && bot.players[TARGET].entity;\n"
        "          if (t2) await bot.lookAt(_eye(t2), true);\n"
        "          await bot.waitForTicks(4); t += 4;\n"
        "          const front = witnessesInView();\n"
        "          const w = Array.from(new Set(behind.concat(front)));\n"
        "          if (w.length) { done('witness', { witnesses: w, behind, front }); return; }\n"
        "          checkedAt = t;\n"
        "        }\n"
        "        const t3 = findTarget();\n"
        "        if (t3 && _dist(t3) <= AR + 0.5) {\n"
        "          await bot.lookAt(_eye(t3), true);\n"
        "          bot.attack(t3);\n"
        "          done('killed', { dist: _dist(t3) });\n"
        "          return;\n"
        "        }\n"
        "      }\n"
        "    } else {\n"
        "      if (!last) { done('lost'); return; }\n"
        "      if (mode !== 'last') { bot.pathfinder.setGoal(new GoalNear(last.x, last.y, last.z, 1)); mode = 'last'; }\n"
        "      if (bot.entity.position.distanceTo(last) < 2) { done('lost'); return; }   // 着いても見えない\n"
        "    }\n"
        "    await bot.waitForTicks(2);\n"
        "  }\n"
        "  done('timeout');\n"
        "}\n"
        "await aiHunt(bot);"
    )


def read_outcome(bot_name: str, seq: int, cfg: Optional[HuntConfig] = None) -> Optional[dict]:
    c = cfg or _cfg
    try:
        with open(os.path.join(c.out_dir, f"{bot_name}.json"), encoding="utf-8") as f:
            rec = json.load(f)
    except Exception:
        return None
    return rec if rec.get("seq") == seq else None


def _defer(target: Optional[str], why: str) -> dict:
    # 公式の「遠すぎ」と同じ名前にして、次の 1 回は探索に変えてもらう（aria_agent の _vlm_kill_deferred）
    return {"code": "", "metadata": {"action": "kill_defer_far_target", "target": target, "hunt": why}}


def _wrap(agent: Any) -> None:
    km = agent.kill_module
    if getattr(km.run, "_hunt", False):
        return
    orig = km.run
    name = getattr(agent, "bot_name", "?")
    mate = getattr(km, "teammate", None) or getattr(agent, "teammate_imposter", None)
    st = {"seq": 0, "vlm": False, "consumed": 0}

    def run(game_state, state_builder, memory, verbose=False, target=None, **kwargs):
        # 目撃者がいて終わった後は、公式の VLM の確認（後ろ → 前、判断 3 回）に任せる
        if st["vlm"]:
            res = orig(game_state, state_builder, memory, verbose, target=target, **kwargs)
            st["vlm"] = getattr(km, "_scan_phase", 0) > 0
            return res
        out = read_outcome(name, st["seq"]) if st["seq"] > st["consumed"] else None
        if out is not None:
            st["consumed"] = st["seq"]
            res_kind = out.get("result")
            if res_kind == "witness" and state_builder.get_attack_ready():
                print(f"[Hunt] {name}: 目撃者 {out.get('witnesses')} がいたので、VLM の確認に任せる")
                res = orig(game_state, state_builder, memory, verbose, target=target or out.get("target"), **kwargs)
                st["vlm"] = getattr(km, "_scan_phase", 0) > 0
                return res
            if res_kind == "lost" and (target in (None, out.get("target"))):
                print(f"[Hunt] {name}: {out.get('target')} を見失ったので、次は探索")
                return _defer(out.get("target"), "lost")

        t = target or state_builder.nearest_alive_player()
        if not t or t == mate or t == name:
            return _defer(t, "no_target")
        m = hv.memory_of(state_builder, t)
        if m["kind"] in ("gone", "old", "never"):
            print(f"[Hunt] {name}: {t} の居場所がわからない（{m['kind']}）ので、次は探索")
            return _defer(t, m["kind"])
        ready = bool(state_builder.get_attack_ready())
        st["seq"] += 1
        km._current_target = t
        memory.add_module_entry("kill", {
            "tick": state_builder.get_tick(), "killable": ready, "target": t,
            "policy": "hunt" if ready else "hunt_follow",
            "summary": (f"HUNT {t}: follow and kill when nobody else can see" if ready
                        else f"FOLLOW {t} until attack is ready"),
        })
        print(f"[Hunt] {name} → {t}（{'キルまで' if ready else 'ついて行くだけ'}、最後に見た位置 {m.get('pos')}）")
        js = build_hunt_js(name, t, m.get("pos"), ready, st["seq"], teammate=mate)
        return {"code": js, "metadata": {"action": "hunt", "target": t}}

    run._hunt = True  # type: ignore[attr-defined]
    km.run = run


def install(agents: Sequence[Any], cfg: Optional[HuntConfig] = None) -> List[str]:
    global _cfg
    if cfg is not None:
        _cfg = cfg
    done = []
    for a in agents:
        if getattr(a, "role", None) == "imposter" and getattr(a, "kill_module", None) is not None:
            _wrap(a)
            done.append(getattr(a, "bot_name", "?"))
    return done
