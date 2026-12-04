"""人間と同じ見え方（--human-view）。人間のプレイヤーと同じ情報で探索させる。

公式の Aria（state_mode=privileged）は、サーバーの視界（約 96 ブロック）にいる全員の位置を、壁の向こうでも
取り込む。尾行とキルの JS も bot.players[相手].entity で、相手の本当の位置へ歩く。死体にも壁越しに気づき、
誰かがゴーストになるとスクリプトが全員に知らせる。人間はどれもできないので、ここで次のようにそろえる。

  1. 見え方：観測の人と死体のうち、in_sight（左右 60° 以内で、目と目の間をブロックがさえぎらない。
     observation_utils.js が計算する）のものだけを取り込む。見えなくなった人は、最後に見た位置と
     「何 tick 前に見たか」を覚えておく（privileged の state_builder の記憶をそのまま使う。人間も覚えている）
  2. 狙う相手：「一番近い人」は、recent_ticks 以内に見た人の中から選ぶ（古い位置を追い続けない）
  3. 尾行とキルの JS：相手が今見えていればそこへ、見えなければ最後に見た位置へ歩く。着いたら見回して
     （目と目の間をさえぎるものがなければ、向きに関係なく見つけられる）、見えている相手にだけキルする
  4. 目撃者の確認：キルの直前に、相手と相方のほかに、目と目の間をさえぎるものがなく witness_range 以内にいる
     生きた人（透明でない人）がいれば、キルをやめる。公式の steve のルールのキルは、目撃者を確かめない
  5. 死亡の知らせ：スクリプトがゴーストを見つけて全員に配るのをやめ、会議で配る（スクリプトの側。
     自分のキルの相手だけは、その場で知っている）

公式のファイルは書き換えない。install() がエージェントの env_adapter.parse_obs と
state_builder.nearest_alive_player を包み、AmongUsEnvAdapter.build_kill_js を差し替える。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

CORPSE_NAME = "armor_stand"   # 公式の env_adapter.CORPSE_ENTITY_NAME


@dataclass
class HumanViewConfig:
    recent_ticks: int = 600        # 狙う相手は、この tick 以内に見た人から選ぶ（600 tick ＝ 30 秒）
    witness_range: float = 24.0    # キルの直前に、この距離以内で見通しの通る人がいれば目撃者とみなす
    reacquire_range: float = 10.0  # 最後に見た位置に着いたら、この距離以内で見通しの通る相手を見つけ直す
    kill_range: float = 4.5        # この距離以内の相手にだけキルする
    stalk_range: float = 40.0      # キルのモジュールが「遠すぎる」と譲らずに追いかける距離（公式は 10）
    wrap_code: bool = True         # エージェントが送る JS の bot を、見えるものだけを返す bot にすり替える


_cfg = HumanViewConfig()
_builders: Dict[str, Any] = {}   # 名前 → state_builder（尾行の JS に、最後に見た位置を入れるため）
_installed = {"kill_js": False}


def _get(o: Any, key: str, default: Any = None) -> Any:
    if o is None:
        return default
    if isinstance(o, dict):
        return o.get(key, default)
    v = getattr(o, key, None)
    if v is None and hasattr(o, "get"):
        try:
            v = o.get(key, default)
        except Exception:
            v = None
    return default if v is None else v


# ── 1. 見え方 ─────────────────────────────────────────────────────────

def raw_corpse_sight(raw_obs: Any) -> Optional[List[bool]]:
    """観測の target_entities のうち、死体（armor_stand）の in_sight を順番に返す。読めなければ None。

    公式の env_adapter は、target_entities を順に読んで死体を visible_corpses に入れる（in_sight は捨てる）ので、
    同じ順番で対応がつく。"""
    ents = _get(raw_obs, "target_entities")
    if ents is None:
        return None
    out = []
    for e in ents:
        if _get(e, "name") == CORPSE_NAME:
            out.append(bool(_get(e, "in_sight", True)))
    return out


def filter_corpses(state: Any, raw_obs: Any) -> None:
    """state.visible_corpses から、見えていない（in_sight でない）死体を取り除く。"""
    corpses = _get(state, "visible_corpses")
    if not corpses:
        return
    sight = raw_corpse_sight(raw_obs)
    if sight is None or len(sight) != len(corpses):
        return  # 対応がつかなければ触らない
    kept = [c for c, s in zip(corpses, sight) if s]
    try:
        state.visible_corpses = kept
    except Exception:
        pass


def filter_state(state: Any, raw_obs: Any) -> Any:
    """見えている人と死体だけを残す（state をその場で書き換えて返す）。"""
    players = _get(state, "visible_players")
    if players:
        try:
            state.visible_players = [p for p in players if bool(_get(p, "in_sight", True))]
        except Exception:
            pass
    filter_corpses(state, raw_obs)
    return state


# ── 2. 狙う相手 ───────────────────────────────────────────────────────

def recent_players(sb: Any, recent_ticks: int) -> Dict[str, Any]:
    """recent_ticks 以内に見た、生きている人（自分を除く）→ PlayerInfo"""
    tick = int(_get(sb, "tick", 0) or 0)
    me = _get(sb, "bot_name")
    out = {}
    for name, p in (_get(sb, "players", {}) or {}).items():
        if name == me or _get(p, "is_dead", False) or _get(p, "position") is None:
            continue
        seen = int(_get(p, "last_seen_tick", -1))
        if seen >= 0 and tick - seen <= recent_ticks:
            out[name] = p
    return out


def nearest_recent(sb: Any, recent_ticks: int) -> Optional[str]:
    own = _get(sb, "own_position")
    if own is None:
        return None
    mate = _get(sb, "teammate")
    best, best_d = None, float("inf")
    for name, p in recent_players(sb, recent_ticks).items():
        if name == mate:
            continue
        pos = p.position
        d = sum((a - b) ** 2 for a, b in zip(pos, own)) ** 0.5
        if d < best_d:
            best, best_d = name, d
    return best


def last_seen(name: Optional[str], target: Optional[str]) -> Optional[tuple]:
    """name の記憶にある target の最後の位置（recent_ticks 以内に見たときだけ）"""
    if not name or not target:
        return None
    sb = _builders.get(name)
    if sb is None:
        return None
    p = recent_players(sb, _cfg.recent_ticks).get(target)
    return tuple(p.position) if p is not None else None


# ── 3・4. 尾行とキルの JS ──────────────────────────────────────────────

_JS_HELPERS = """
  const _eye = (e) => e.position.offset(0, 1.5, 0);
  const _myEye = () => bot.entity.position.offset(0, 1.62, 0);
  const _invisible = (e) => !!(e.metadata && typeof e.metadata[0] === 'number' && (e.metadata[0] & 0x20));
  // 目と目の間をブロックがさえぎらないか。fov が true なら、向いている方向の左右 60° 以内だけ。
  // 向きは mineflayer の決まり（bot.lookAt と同じ：yaw 0 は北 -z、相手への yaw は atan2(-dx, -dz)）。
  // 公式の observation_utils.js は atan2(-dx, dz) で南北が逆になっているので、それには合わせない
  const _canSee = (e, fov) => {
    if (!e || !e.position || !bot.entity) return false;
    const a = _myEye(), b = _eye(e);
    const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (fov) {
      const ang = Math.atan2(-dx, -dz);
      let diff = (bot.entity.yaw - ang) % (2 * Math.PI);
      if (diff > Math.PI) diff -= 2 * Math.PI;
      if (diff < -Math.PI) diff += 2 * Math.PI;
      if (Math.abs(diff) > Math.PI / 3) return false;
    }
    if (dist <= 0.5 || !bot.world || !bot.world.raycast) return true;
    try {
      return !bot.world.raycast(a, new Vec3(dx / dist, dy / dist, dz / dist), dist - 0.4);
    } catch (err) { return true; }
  };
  const _dist = (e) => e.position.distanceTo(bot.entity.position);
  const _players = () => Object.values(bot.players)
    .map(p => p.entity)
    .filter(e => e && e.username && e.username !== bot.username && !_invisible(e));
"""


def build_kill_js_human(bot_name: str, detection_range: int, kill_on_arrival: bool,
                        teammate: Optional[str] = None, target_name: Optional[str] = None) -> str:
    """公式の AmongUsEnvAdapter.build_kill_js と同じ引数。見えている相手と、最後に見た位置だけを使う。"""
    me, mate = json.dumps(bot_name), json.dumps(teammate or "")
    target = json.dumps(target_name or "")
    last = last_seen(bot_name, target_name)
    last_js = "null" if last is None else f"new Vec3({last[0]:.2f}, {last[1]:.2f}, {last[2]:.2f})"
    c = _cfg
    narration = f"I am approaching {target_name or 'the nearest player I can see'}"
    return (
        f"console.log('[ARIA_SAY:' + bot.username + '] ' + {json.dumps(narration)});\n"
        f"async function humanHunt(bot) {{\n"
        f"{_JS_HELPERS}"
        f"  const ME = {me}, MATE = {mate}, TARGET = {target}, LAST = {last_js};\n"
        f"  const KILL = {'true' if kill_on_arrival else 'false'};\n"
        f"  // 見えている相手（名前があればその人、なければ一番近い人）。near が true なら向きに関係なく見回す\n"
        f"  const findVisible = (near) => {{\n"
        f"    const cands = _players().filter(e => e.username !== MATE\n"
        f"      && (TARGET ? e.username === TARGET : true)\n"
        f"      && (near ? _dist(e) < {c.reacquire_range} && _canSee(e, false)\n"
        f"               : _dist(e) < {int(detection_range)} && _canSee(e, true)));\n"
        f"    cands.sort((a, b) => _dist(a) - _dist(b));\n"
        f"    return cands[0] || null;\n"
        f"  }};\n"
        f"  let target = findVisible(false) || findVisible(true);\n"
        f"  const goal = target ? target.position : LAST;\n"
        f"  if (!goal) {{ console.log('[HumanView] ' + ME + ': ' + (TARGET || 'nobody') + ' is not in sight and was not seen recently'); return; }}\n"
        f"  await bot.pathfinder.goto(new GoalNear(goal.x, goal.y, goal.z, 2));\n"
        f"  target = findVisible(true);\n"
        f"  if (!target) {{ console.log('[HumanView] ' + ME + ': lost ' + (TARGET || 'the target')); return; }}\n"
        f"  await bot.lookAt(_eye(target));\n"
        f"  if (!KILL) return;\n"
        f"  if (_dist(target) > {c.kill_range}) {{\n"
        f"    await bot.pathfinder.goto(new GoalNear(target.position.x, target.position.y, target.position.z, 2));\n"
        f"    target = findVisible(true);\n"
        f"    if (!target || _dist(target) > {c.kill_range}) return;\n"
        f"  }}\n"
        f"  // 目撃者の確認：相手と相方のほかに、見通しの通る {c.witness_range:.0f} ブロック以内の人がいればキルしない\n"
        f"  const witnesses = _players().filter(e => e.username !== target.username && e.username !== MATE\n"
        f"    && _dist(e) < {c.witness_range} && _canSee(e, false)).map(e => e.username);\n"
        f"  if (witnesses.length) {{\n"
        f"    console.log('[HumanView] ' + ME + ': kill on ' + target.username + ' called off, witnesses: ' + witnesses.join(','));\n"
        f"    return;\n"
        f"  }}\n"
        f"  bot.attack(target);\n"
        f"  bot.attack(target);\n"
        f"}}\n"
        f"await humanHunt(bot);"
    )


# ── エージェントが送る JS の bot のすり替え ─────────────────────────────
#
# 探索の動きは LLM が mineflayer の JS を書いて動かすので、そのままだと bot.nearestEntity・bot.players・
# bot.entities から壁の向こうの人の今の位置を読めてしまう（公式の codegen のプロンプトの例もそうしている）。
# そこで JS の先頭で bot を Proxy にすり替え、人と死体は「見通しが通り、向いている方向（左右 60°）にいる」か
# 「見通しが通り、reacquire_range 以内にいる（振り向けば見える）」ものだけを返す。透明（ゴースト）は見えない。
# 移動・攻撃・待つなど、ほかの機能はそのまま本物の bot に渡る。
# 私たちのキルの JS（humanHunt）は自分で見通しを判定する（目撃者は後ろも見回す）ので、すり替えない。

_WRAP_MARK = "// [human_view] bot は見えるものだけを返す"
_OWN_JS_MARK = "async function humanHunt(bot)"


def wrap_agent_js(code: str) -> str:
    if not code or not code.strip() or _WRAP_MARK in code or _OWN_JS_MARK in code:
        return code
    r = _cfg.reacquire_range
    return (
        f"{_WRAP_MARK}\n"
        "const __hvRealBot = bot;\n"
        "const __hvBot = (() => {\n"
        "  const bot = __hvRealBot;\n"
        f"{_JS_HELPERS}"
        "  const _seen = (e) => {\n"
        "    if (!e || !e.position || !bot.entity) return false;\n"
        "    if (e === bot.entity || e.username === bot.username) return true;\n"
        "    if (e.type !== 'player' && e.name !== 'armor_stand') return true;   // 人と死体のほかはそのまま\n"
        "    if (e.type === 'player' && _invisible(e)) return false;\n"
        f"    return _dist(e) < {r} ? _canSee(e, false) : _canSee(e, true);\n"
        "  };\n"
        "  const players = new Proxy(bot.players, { get(t, name) {\n"
        "    const p = t[name];\n"
        "    if (!p || typeof p !== 'object' || name === bot.username) return p;\n"
        "    return _seen(p.entity) ? p : Object.assign({}, p, { entity: null });\n"
        "  } });\n"
        "  return new Proxy(bot, { get(t, k) {\n"
        "    if (k === 'nearestEntity') return (f) => t.nearestEntity(e => _seen(e) && (!f || f(e)));\n"
        "    if (k === 'players') return players;\n"
        "    if (k === 'entities') {\n"
        "      const out = {};\n"
        "      for (const [id, e] of Object.entries(t.entities)) if (_seen(e)) out[id] = e;\n"
        "      return out;\n"
        "    }\n"
        "    return Reflect.get(t, k, t);\n"
        "  } });\n"
        "})();\n"
        "{\n"
        "const bot = __hvBot;\n"
        f"{code}\n"
        "}\n"
    )


def _wrap_run(agent: Any) -> None:
    orig = getattr(agent, "run", None)
    if not callable(orig) or getattr(orig, "_human_view", False):
        return

    def run(*args, **kwargs):
        action = orig(*args, **kwargs)
        code = getattr(action, "code", None)
        if _cfg.wrap_code and isinstance(code, str) and code.strip():
            try:
                action.code = wrap_agent_js(code)
            except Exception:
                pass
        return action

    run._human_view = True  # type: ignore[attr-defined]
    agent.run = run


# ── 取り付け ─────────────────────────────────────────────────────────

def _wrap_parse(adapter: Any) -> None:
    orig = getattr(adapter, "parse_obs", None)
    if not callable(orig) or getattr(orig, "_human_view", False):
        return

    def parse_obs(obs, *args, **kwargs):
        return filter_state(orig(obs, *args, **kwargs), obs)

    parse_obs._human_view = True  # type: ignore[attr-defined]
    adapter.parse_obs = parse_obs


def _wrap_nearest(sb: Any) -> None:
    orig = getattr(sb, "nearest_alive_player", None)
    if not callable(orig) or getattr(orig, "_human_view", False):
        return

    def nearest_alive_player(verbose: bool = False):
        return nearest_recent(sb, _cfg.recent_ticks)

    nearest_alive_player._human_view = True  # type: ignore[attr-defined]
    sb.nearest_alive_player = nearest_alive_player


def install(agents: Sequence[Any], cfg: Optional[HumanViewConfig] = None, adapter_cls: Any = None) -> None:
    """エージェントの見え方を人間とそろえる。adapter_cls は AmongUsEnvAdapter（テストでは偽物を渡す）"""
    global _cfg
    if cfg is not None:
        _cfg = cfg
    for a in agents:
        name = _get(a, "bot_name")
        sb = _get(a, "state_builder")
        if _get(a, "env_adapter") is not None:
            _wrap_parse(a.env_adapter)
        if sb is not None:
            _wrap_nearest(sb)
            if name:
                _builders[name] = sb
        _wrap_run(a)
        km = _get(a, "kill_module")
        if km is not None and hasattr(km, "stalk_giveup_distance"):
            # 狙う相手は最近見た人だけ（nearest_recent）なので、最後に見た位置が 10 ブロックより遠くても追いかけ、
            # その位置で見つけ直す（譲ると、次の判断が探索になり、キルと探索を行き来するだけになっていた）
            km.stalk_giveup_distance = max(float(km.stalk_giveup_distance), _cfg.stalk_range)
    if adapter_cls is None:
        from mineland.aria.env_adapter import AmongUsEnvAdapter as adapter_cls  # 公式実装（Docker の中）
    if not _installed["kill_js"]:
        adapter_cls.build_kill_js = staticmethod(build_kill_js_human)
        _installed["kill_js"] = True


# ── 5. 死亡の知らせ ───────────────────────────────────────────────────

def who_knows_death(agents: Sequence[Any], victim: str) -> List[Any]:
    """victim がゴーストになったとき、その場で知っている人：本人と、victim を狙っていたインポスター（キルした本人）"""
    out = []
    for a in agents:
        if _get(a, "bot_name") == victim:
            out.append(a)
            continue
        km = _get(a, "kill_module")
        if _get(a, "role") == "imposter" and km is not None and _get(km, "_current_target") == victim:
            out.append(a)
    return out


def mark_dead(agents: Iterable[Any], victim: str) -> None:
    for a in agents:
        sb = _get(a, "state_builder")
        dead = _get(sb, "_dead_players")
        if dead is not None and hasattr(dead, "add"):
            dead.add(victim)
