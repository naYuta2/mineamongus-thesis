# recorder — 探索中の行動履歴を記録する

MineAmongUs の試合中に、各エージェントの行動と目撃を日本語の1行ずつにして、
エージェントごとのフォルダ（`agents/<名前>/history.md`）に追記していく。
会議のエージェント（brain 側の deepagents）は、このフォルダを `/` として読む。

LLM は使わない。観測（`AmongUsGameState`）を前の観測と比べるだけ。

## 組み込み方（公式の試合スクリプト）

`scripts/amongus_2_imposter_6_crewmates_Aria.py` などで、`mland` と `agents` を作ったあとに次を足す。
公式の `aria_agent.py` は変えなくてよい。

```python
from mineland.aria.recorder import RecordingEnv, RunHistory

history = RunHistory(run_dir, roles={c["name"]: c["role"] for c in CHARACTERS})
mland = RecordingEnv(mland, history, names=agents_name, agents=agents)
```

試合の最後に `mland.close()` を呼ぶと、`system/truth.md` ができる。

- `mland.step()` は、エージェントが考えるステップと、コードの実行を待つ RESUME のステップの両方で呼ばれる。
  `RecordingEnv` はその全部で全員の観測を記録するので、移動中の出来事も取りこぼさない。
- `agents` を渡すと、各エージェントの `_last_mode`（モード）と `planner._history`（プランナーの判断）も記録する。
  インポスターのタスクのふりの判定と、キルの被害者の推定（狙っていた相手）に使う。`WanderAgent` のように持たないエージェントなら `agents` は省いてよい。
- 記録の途中で例外が起きても試合は止めない（標準エラーに警告を出し、その観測だけ捨てる）。

## 出力

```
<run_dir>/
  agents/<名前>/history.md       本人の行動と目撃（本人だけが読む）
  system/<名前>/history.jsonl    history.md と同じ行を、種類（kind）とデータ付きで
  system/<名前>/intent.jsonl     モード（_last_mode）の移り変わり
  system/<名前>/plans.jsonl      プランナーの判断ごとの記録（公式の planner._history をそのまま。mode、target、reasoning、
                                 short_term_plan、source＝llm か rule か。階層型なら long_term_plan なども）
  system/<名前>/track.jsonl      観測ごとの位置・部屋・見えている人（in_sight）・観測に入っていた全員の座標・
                                 死体の座標と距離・attack_ready・タスク中か・ゴーストか・kill モジュールの狙い・
                                 観測の元の値（raw: atk_ready、ghost など）
  system/<名前>/events.jsonl     観測に入っていたイベントの元の文（手を加えずに残す）
  system/<名前>/modules.jsonl    各モジュールの判断（memory.add_module_entry を写し取ったもの）。
                                 kill モジュールのキルの実行（killable: true）や、目撃者がいたための見送り（defer_*）など
  system/server_log.jsonl        Minecraft サーバーの出力（通報・投票・勝利のメッセージ）
  system/truth.jsonl             全員の記録を1本にしたもの
  system/truth.md                キルの一覧（目撃者つき）と、全員の記録を tick 順に並べた表
  system/meta.json               役職
```

`system/` はエージェントにも人間の参加者にも見せない。分析と、嘘の判定（発言と事実の比較）に使う。

### history.md の例

```
tick 521: ゲームが始まった。Cafeteria にいた。Jason と Steve がいた
tick 900: Cafeteria でタスクを始めた
tick 1900: Cafeteria で mission1 を完了した
tick 2050: Cafeteria から Hallway を通って Storage に入った。入ったときには誰も見えなかった
tick 2080: Storage で James を見た
tick 2200: Cafeteria の外の Hallway にいる Michael を見た
tick 2400: James が Storage から Storage の外の Hallway の方へ移動していった
tick 2600: Storage を出て Hallway を歩き、また Storage に戻った。Noah がいた
```

### 記録する行（`kind`）

| kind | 内容 |
|---|---|
| `start` | スタートした部屋と、そこにいた人（待機場所からのテレポートを待ってから書く） |
| `teleport` | 試合中にテレポートで移された |
| `move` | 部屋に入った（どこから・Hallway を通ったか・中にいた人） |
| `seen` / `lost` | 人が見えた／見えなくなった（どこからどこへ行ったか、とどまっていたか） |
| `mission_start` / `mission_done` / `mission_stop` | タスクの開始・完了・中断（クルー。`doing_mission` の変化で判定。タスクの番号は文に書かない） |
| `fake_mission_start` / `fake_mission_end` | タスクをするふり（インポスター。`MISSION` モードか `doing_mission`） |
| `kill` | キルした（インポスター。下の「キルの判定」で犯人と決まった本人だけ。そのとき見えていた人も書く） |
| `corpse` | 死体を見つけた（同じ場所に2回続けて見えたもの。直前まで見えていた人が死体になったなら、その名前も） |
| `report` / `meeting_start` / `vote_result` / `meeting_end` | 通報、会議の開始・投票の結果・探索の再開（下の「投票の結果」） |
| `vote_result_fix` | あとから違う投票の結果が届いたときの訂正 |
| `death_notice` / `self_dead` / `self_ejected` | 他人の死亡が知らされた／自分がキルされた／自分が投票で追放された |

人が見えたかどうかは `in_sight`（視線が通り、画面に入っている）だけで判断する。
壁の向こうの人は数えない。

### キルの判定

キルは、1人の観測だけでは判定できない（`attack_ready` はキルの直後に変わらず、
インポスター2人がそろって被害者のそばにいることもある）。そのため `RecordingEnv` が、
**探索中に誰かがゴーストになった瞬間に、全員の観測から犯人を決めて**、犯人の `history.md` に書く。

決め手（強い順）:

0. kill モジュールが、死ぬ前の `kill_exec_window_ticks`（600 tick ＝ キルの JS の制限時間 30 秒）の間に
   キルの実行を決めていた（`memory.add_module_entry("kill", {"killable": True, ...})` の記録がある）インポスター
   （2人とも決めていたら、被害者を名指ししていた方。それでも決まらなければ `kill_margin` 以上の差で近い方）。
   `RecordingEnv` がエージェントの `memory.add_module_entry` を横から写し取って見ている（元の処理はそのまま呼ぶ）。
   記憶の方式が `none` でもこの呼び出しはあるので、どの設定でも使える
1. kill モジュールの狙い（`kill_module._current_target`）か、プランナーの狙い（`plans.jsonl` の kill の `target`）が
   被害者で、被害者から `kill_target_reach`（10 ブロック）以内にいたインポスター
   （2人とも狙っていたら、`kill_margin`（1 ブロック）以上の差で近い方。公式の kill モジュールは一番近いクルーを
   狙うので、2人が同じ人を狙うことはよくある）
2. 狙いが分からないとき、被害者から `kill_radius`（4 ブロック）以内にいたインポスターがはっきり1人
   （2人いるときは、`kill_margin` 以上の差で近い方）

Minecraft の死亡メッセージ（「X was slain by Y」）は、3試合目の `main.log` には出ていなかった。
キルは攻撃ではなく別の方法で行われているようで、サーバーの出力からは犯人が分からない。

決まらないとき:

- 2人以上がキルの実行を決めていた（または狙っていた）なら、その全員の `history.md` に
  「Martin を襲った。Martin は死んだが、自分と Olivia のどちらがとどめを刺したかは分からない」と書く
  （`kill_shared`。全員が実際に襲っているので、どの記録にとっても事実）
- それ以外は誰の `history.md` にも書かず、`truth.jsonl` に「犯人不明」として残す

**キルの待ち時間（CT）で後から確定する。** キルの待ち時間は1人ずつで、キルすると `atk_ready` が 1→0 になる
（ボットに届くのは数分遅れることがある。3試合目は約 2,400 tick 後）。そしてキルのちょうど 3,600 tick 後に
0→1（`atk_ready_up` のイベント）に戻る。そこで、決まらなかったキルについて、候補のうち1人だけが

- キルのあと `cooldown_ticks`（3,600）以内に `atk_ready` が 1→0 になった（ほかの確定したキルで説明できるものは除く）、または
- キルのちょうど `cooldown_ticks` 後に `atk_ready_up` が出た

なら、その人がとどめを刺したと確定し、本人の記録に「自分のキルの待ち時間が始まっていた。tick 9652 の Martin への
とどめは自分だった」、もう1人の記録に「…とどめは Olivia だった」と書き足す。ゲームのルール説明でも
「atk_ready が 0 ならキルの待ち時間中」とインポスターに教えているので、本人が自分の得点板を見て気づける情報である。
2人とも 0 になった・期限までに分からなかったときは、truth にだけ残す。
**ゴーストの知らせが遅れて届くとき。** 5試合目には、探索中のキルのゴーストが会議の始まりに届いたり、
試合の終わりの待機場所へのテレポートと同じ観測で届いたりした。そこで次のように扱う。

- 会議が始まってから `meeting_kill_window_ticks`（600）以内で、まだ投票の結果が出ていない間にゴーストになった人は、
  **会議の前にキルされた**とみなす。被害者が最後に生きて探索していた観測から `late_kill_window_ticks`（1,500）さかのぼり、
  その間のキルの実行の決定・狙い・一番近づいた距離で犯人を決める。犯人の記録は「tick 5430 ごろ、Communications で
  Noah をキルした」（目撃者は書かない）、被害者の記録は「会議の前に死亡していた」
- 投票の結果が出たあと、または会議が始まって 600 tick より後にゴーストになった人は、追放とみなして数えない
- 投票で追放された人は、あとで（試合の終わりなどに）ゴーストの知らせが届いても数えない
- 判定には、全員の**直前の観測**の位置を使う（テレポートで全員が待機場所に移ったあとの位置では判定しない）
犯人の記録では、自分のキルの死体を「見つけた」とは書かない。
`truth.md` のキルの表には、決め手と、その時に犯人か被害者を見ていた人（目撃者）を書く。

### 投票の結果

投票の結果は2つの経路で届く。

1. **サーバーの正式な結果**（「James was an Imposter.」「No one was ejected (SKIPPED).」）。
   公式の `env_adapter` が `vote_result` のイベントにするほか、`RecordingEnv` が観測のイベントの文を
   ゆるく探して拾う（文の途中にあってもよい。`<名前>` で始まるプレイヤーの発言は除く）
2. **公式スクリプトが数えた仮の結果**（`tally_and_inject_vote_result`）。観測を通さず、各エージェントの
   `state_builder._process_event` に直接渡される。`RecordingEnv` がこの呼び出しを横から写し取る
   （元の処理はそのまま呼ぶ）

正式な結果はすぐ書く。仮の結果は `vote_wait_ticks`（200）だけ正式な結果を待ち、届かなければ書く。
同じ会議では1回だけ書き、あとから違う結果が届いたら「（訂正）」として書く。
追放された人が `[DEAD]` で知らされても「死亡が知らされた」とは書かない。
会議の間にゴーストになった本人の記録は「会議の投票で追放された」とし、キルとして数えない。

### スタートの書き方

試合が始まる前、ボットは待機場所にいて、そこから Cafeteria へテレポートで移される
（待機場所は座標の表では Navigation になる）。待機場所を「スタートした部屋」と書かないように、
最初の観測ではまだ書かず、テレポートを待つ。

- テレポートが来たら、その時点で「ゲームが始まった。Cafeteria にいた。…がいた」と書く
- 来ないうちに試合が動き出したら（歩いて部屋が変わる、タスク、死体、会議）、または `start_wait_ticks` が過ぎたら、
  最初の観測の時点で「<部屋> でスタートした」と書き、そこから先はふつうに記録する

## 記録の量を抑える規則（`RecorderConfig`）

| 設定 | 初期値 | 意味 |
|---|---|---|
| `room_settle_obs` | 2 | Hallway に出たと確定するまでに、続けて観測される回数（ドアの境目のちらつきを捨てる）。部屋に入ったときはすぐ確定する |
| `entry_settle_ticks` | 20 | 部屋に入った行を書く前に、中にいる人を集める時間。この間に元の部屋へ戻ったら、入った行を書かない（隣の部屋との境目のちらつき） |
| `short_trip_ticks` | 60 | 戸口から Hallway に出て、この時間内に同じ部屋へ戻ったら出入りを書かない |
| `lost_after_ticks` | 20 | この時間見えなければ「見えなくなった」。自分が部屋を移ったせいで見えなくなっただけの人は書かない |
| `stay_radius` / `stay_ticks` | 2.0 / 200 | これしか動かず、これだけ見えていたら「とどまっていた」 |
| `corpse_notice_radius` | 10 | 死体に気づく距離（公式の `CORPSE_SEARCH_RADIUS`） |
| `kill_target_reach` / `kill_radius` / `kill_margin` | 10 / 4 / 1 | キルの判定の距離（上の「キルの判定」） |
| `kill_window_ticks` | 60 | 自分のキルの直後、この時間内に近くに見えた死体は自分のキルのものとみなし、「見つけた」と書かない |
| `meeting_kill_window_ticks` / `late_kill_window_ticks` | 600 / 1500 | 会議の始まりからこの時間内に（投票の前に）ゴーストになったら会議の前のキルとみなし、被害者が最後に探索していた観測からこれだけさかのぼって犯人を探す |
| `kill_exec_window_ticks` | 600 | 死ぬ前のこの時間内に kill モジュールがキルの実行を決めていたら、犯人の決め手にする |
| `cooldown_ticks` / `cooldown_tol_ticks` | 3600 / 200 | キルの待ち時間と、明ける tick の許容のずれ（キルの待ち時間で後から確定する） |
| `corpse_confirm_obs` | 2 | 同じ場所にこの回数続けて見えたものだけを死体とみなす |
| `victim_window_ticks` | 60 | 死体のそばでこの時間内まで見えていた人を被害者と推定する（推定できなければ名前は書かない） |
| `start_wait_ticks` | 600 | 最初の観測から、待機場所からのテレポートを待つ時間の上限 |
| `teleport_speed` / `teleport_min_dist` | 15 / 8 | 1秒あたり15ブロックより速く、8ブロック以上動いたらテレポートとみなす（歩きは約4.3） |
| `lobby_jump_dist` | 16 | 試合の始まる前は観測の間隔が長いことがあるので、続けて観測した2点がこれだけ離れていれば時間に関係なくテレポートとみなす |

実際の試合のログを見て、細かすぎる・粗すぎるところがあればここを調整する。

## 実際の試合（Aria）でわかったこと

- **`mission_status` は全員で共有された値のよう**だった。別々の部屋にいるクルー全員が、同じ tick に同じタスクを「完了」した。
  公式のコメントでは本人のタスクだけが入ることになっているが、データはそうなっていない。
  そのため、タスクの完了は本人の `doing_mission`（作業中か）が「作業中 → 作業していない」に変わったときだけ書く。
  タスクの番号は文には書かず、`history.jsonl` の `flipped` に残す。
- **インポスター2人がそろって死体のそばにいることがある**。2試合目は2人とも KILL モードで、
  3試合目は Olivia（KILL、狙いは Michael、2.2 ブロック）と James（EXPLORE、3.0 ブロック）だった。
  距離だけで決めると間違えるので、狙いを一番の決め手にする（上の「キルの判定」）。
- **4試合目には、2人が同じ tick に別々の場所でキルした**（James → Jason、Olivia → Noah）。狙いと距離で正しく分けられた。
  一方、Martin のキルでは2人とも Martin を狙っていて、2人とも 1.1 ブロックの距離だった。
  狙いと距離では決められないので、キルの実行の決定（上の決め手 0）を足した。
- **`atk_ready`（キルの待ち時間）は1人ずつで、0 になる知らせは数分遅れて届く**。
  3試合目は Olivia だけがキルし（tick 5203）、Olivia だけが tick 7613 に 0 になった（約 2,400 tick 後）。
  4試合目は2人が同じステップにそれぞれキルし、2人とも約2分後に 0 になり、キルのちょうど 3,600 tick 後に 1 に戻った。
  その場の判定には使えないが、決まらなかったキルを後から確定するのに使う（上の「キルの待ち時間で後から確定する」）。
  `truth.md` のキルの表の「CT」の列は、キルのあと 1→0 になったインポスターで、その場の判定の答え合わせになる。
- **モード（`_last_mode`）に出てくる値**：KILL、EXPLORE、MISSION、REPORT、MEETING、VOTE、INTERRUPT、
  SURVEILLANCE、EMERGENCY。1試合目のインポスターは KILL と EXPLORE だけで、MISSION（タスクのふり）を選ばなかった。
  公式の `reactive_planner.py` の規則（LLM が失敗したときの代わり）では、120 ブロック以内にクルーがいると
  KILL（キルか尾行）になり、マップ全体がほぼこの範囲に入るため、ふりを選ぶことはまずない。
  LLM が選んだのか規則なのかは `plans.jsonl` の `source` で分かる。
- **2試合目に「ゴーストを死体と取り違えている」と疑ったのは間違いだった**。3試合目の `inspect_run` で、
  Admin の近くの死体の座標が、被害者が死んだ位置と一致した。ゴーストは自分の死体のすぐそば（約2ブロック）にいた。
  同じ場所に2回続けて見えたものだけを死体とみなす条件は、害がないので残している。
  死んだあと（ゴースト）は移動・目撃・死体・タスクを記録しない。

## わかっていない点（次の試合で確かめる）

- インポスターが `MISSION` モードになったとき、本当にタスクの場所にいるか（1試合目では一度も選ばなかった）
- 会議の開始のイベント（`meeting_start`）が毎回届くか。1・2試合目では届かず、3試合目では届いた
- `[DEAD]:` のサーバーメッセージ（`player_died`）がいつ届くか
- 投票の結果が、正式な結果と仮の結果のどちらの経路で届くか（2試合目では、追放が `[DEAD]` の死亡の知らせとしてだけ記録された。
  公式スクリプトは既定の `--parallel` だと会議が投票まで進みにくいので、`--no-parallel` で回す）

## 調査用スクリプト

キルや死体の判定がおかしいときは、次で元の値を抜き出せる（コンテナの中で、`/root/MineLand` から）。

```bash
python -m mineland.aria.recorder.inspect_run <log_base_dir>/history
```

表示するもの:

1. 誰かがゴーストになった瞬間の前後 100 tick の、インポスターの attack_ready・モード・kill モジュールの狙い・被害者との距離
2. 「死体」を見つけた記録と、その時に近くにいたゴースト
3. 観測に入っていたイベントのうち、通報・会議・投票・死亡に関係しそうな文
4. サーバーの出力のうち、同じく関係しそうな行

## テスト

```bash
python -m pytest tests/test_recorder.py -q
```

座標の部屋の割り当て（`rooms.py`）は、公式実装（MIT License）の
`mineland/aria/state/base.py` の `_pos_to_room` を移したもの。
