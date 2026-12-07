"""死体の通報の JS を直す（既定で入る。--official-report で公式のまま）。

データパックの通報の条件：8 番のスロットの REPORT（人参付きの棒、CustomModelData:1）を右クリックしたとき、
自分から 4 ブロック以内に死体（tag=corpse の armor_stand）があれば成立する（corpse/report_try）。
成立すると armor_stand が全部消され、会議が始まる。

公式の JS（env_adapter.build_report_js）は、死体から 2 ブロック以内へ GoalNear で歩いてから右クリックする。
ところが死体の armor_stand は床の中（y=63.5）にあり、足（y=65）との高さの差だけで 2 になる（GoalNear は座標を切り捨てる）ので、
死体の真上のマスに立たないと着かない。実際の試合では 2〜3 ブロックで止まり、goto が失敗して右クリックまで行かず、
通報しようとした 11 回のうち会議になったのは 2 回だけだった（クルーの Martin は死体の横で 250 tick 立ち止まっていた）。

直した JS
  1. 死体は armor_stand のうち y がほぼ 63.5 のものだけ（CCTV の armor_stand と取り違えない）
  2. 足と同じ高さを目標に、水平に 1.5 ブロック以内まで歩く（goto の失敗は受け止める）
  3. 3.5 ブロック以内（データパックは 4）なら、8 番に持ち替えて人参付きの棒かを確かめ、死体を向いて右クリック
  4. 死体が消えたら成立。消えなければ近づき直して最大 3 回
  5. 各段階を [Report] でログに出す
人間のプレイヤーと同じ「4 ブロック以内で右クリック」の条件で通報する。
"""

from __future__ import annotations

from typing import Any, Dict

REPORT_SLOT = 8
CORPSE_Y = 63.5            # corpse/spawn.mcfunction が armor_stand を置く高さ
SEARCH_RADIUS = 10         # 公式の CORPSE_SEARCH_RADIUS
USE_RANGE = 3.5            # データパックは ..4
APPROACH = 1.5             # 水平の距離
TRIES = 3

_installed: Dict[str, bool] = {"report_js": False}


def build_report_js_fixed() -> str:
    return f"""async function reportCorpse(bot) {{
  const ME = bot.username;
  const log = (m) => console.log('[Report] ' + ME + ': ' + m);
  const isCorpse = (e) => e && e.name === 'armor_stand' && e.isValid !== false
    && Math.abs(e.position.y - {CORPSE_Y}) < 0.6;
  const findCorpse = () => bot.nearestEntity(
    e => isCorpse(e) && e.position.distanceTo(bot.entity.position) < {SEARCH_RADIUS});
  const alive = (c) => !!bot.entities[c.id];
  let corpse = findCorpse();
  if (!corpse) {{
    // 見つからないときは、y を問わず近くの armor_stand を使い、何が見えていたかをログに残す
    const near = Object.values(bot.entities).filter(e => e && e !== bot.entity && e.position
      && e.position.distanceTo(bot.entity.position) < {SEARCH_RADIUS});
    const stands = near.filter(e => String(e.name || '').toLowerCase().includes('armor'));
    log('近くに死体がない（{SEARCH_RADIUS} 以内の entity：' + near.map(e => (e.name || e.type || '?') + '@'
      + e.position.y.toFixed(2) + '/' + e.position.distanceTo(bot.entity.position).toFixed(1)).join(', ') + '）');
    stands.sort((a, b) => a.position.distanceTo(bot.entity.position) - b.position.distanceTo(bot.entity.position));
    corpse = stands[0];
    if (!corpse) return;
    log('y を問わず、近くの ' + corpse.name + '（y=' + corpse.position.y.toFixed(2) + '）を死体として通報する');
  }}
  for (let i = 1; i <= {TRIES}; i++) {{
    const p = corpse.position;
    const hd = () => Math.hypot(p.x - bot.entity.position.x, p.z - bot.entity.position.z);
    if (hd() > {APPROACH}) {{
      try {{
        await bot.pathfinder.goto(new GoalNear(p.x, bot.entity.position.y, p.z, {APPROACH}));
      }} catch (err) {{
        log('近づく途中で止まった（' + (err && err.name || err) + '）');
      }}
    }}
    const d = corpse.position.distanceTo(bot.entity.position);
    if (d > {USE_RANGE}) {{
      log('死体まで ' + d.toFixed(1) + '（' + i + ' 回目）：遠いので近づき直す');
      continue;
    }}
    bot.setQuickBarSlot({REPORT_SLOT});
    await bot.waitForTicks(2);
    const held = bot.heldItem;
    if (!held || held.name !== 'carrot_on_a_stick') {{
      log('8 番が REPORT の棒ではない（' + (held ? held.name : '空') + '）');
      return;
    }}
    try {{ await bot.lookAt(corpse.position.offset(0, 0.5, 0), true); }} catch (err) {{}}
    bot.activateItem();
    await bot.waitForTicks(1);
    try {{ bot.deactivateItem(); }} catch (err) {{}}
    await bot.waitForTicks(5);
    if (!alive(corpse)) {{
      log('死体まで ' + d.toFixed(1) + ' → 右クリック → 成立（' + i + ' 回目）');
      return;
    }}
    log('死体まで ' + d.toFixed(1) + ' → 右クリック → まだ成立しない（' + i + ' 回目）');
  }}
  log({TRIES} + ' 回試したが成立しなかった');
}}
await reportCorpse(bot);"""


def install(adapter_cls: Any = None) -> bool:
    """AmongUsEnvAdapter.build_report_js を差し替える（何度呼んでも 1 回だけ）"""
    if adapter_cls is None:
        from mineland.aria.env_adapter import AmongUsEnvAdapter as adapter_cls  # 公式実装（Docker の中）
    if _installed["report_js"] and getattr(adapter_cls, "_report_fixed", False):
        return False
    adapter_cls.build_report_js = staticmethod(build_report_js_fixed)
    adapter_cls._report_fixed = True
    _installed["report_js"] = True
    return True
