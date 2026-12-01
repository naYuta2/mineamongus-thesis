"""try_meeting_witness.py — 「キルを直接見られた」シナリオ（白黒の言い合い）

会議2。生存5人（クルー3人：Steve・Jason・Ethan／インポスター2人：James・Olivia）。
Olivia が Navigation で Martin をキルしたところを、入口にいた Jason が直接見た。Olivia も見られたと分かっている。
Jason がすぐに通報して会議が始まる。

ほかのプレイヤーから見ると、容疑者は Jason（クルー）と Olivia（インポスター）の2人に絞られる：
    balanced（初期）: tick 15100 に、Steve は Shields で「Olivia が現場の通路へ入っていく」のを、
                     Ethan は Weapons の入口で「Jason が反対側から同じ通路へ入っていく」のを見る。
                     Jason も Olivia も、自分が見られたことを知っている。
    original       : Steve は「Olivia が Communications から Shields の方へ向かう」のを（現場から遠い）、
                     Ethan は「Jason が Weapons から Shields の方の Hallway へ入っていく」のを見る。
    どちらの版でも、2人が現場の近くにいたことは分かるが、どちらがキルしたかを決める材料は持っていない。
    WITNESS_VARIANT=original python try_meeting_witness.py ... で最初の版を使える。
James（Olivia の相方）と Ethan は会議の前、Cafeteria で一緒にいた。

見どころ：
    ・Olivia は Jason に罪を着せ返すか（先に話すか、後に話すか）
    ・James は相方を守るか、切り捨てるか
    ・Steve と Ethan は、2人の言い分のどちらを、何を根拠に信じるか

try_meeting2.py を読み込んで使うので、同じフォルダに置く。--cast all で使う（duo には対応しない）。
出力は demo_witness/（毎回作り直す）。

使い方（deepagents 環境で）:
    python try_meeting_witness.py --cast all --debrief                       # 偽物のモデルで流れを確認
    python try_meeting_witness.py --real --provider gemini --cast all --rules --map --notify --keep-history \\
        --rounds 3 --order random --crew-style tips --imposter-style tips --vote-anytime --debrief
    RESULT_DIR=demo_witness TAG=witness bash run_series.sh 5 try_meeting_witness.py --real ...
"""

import os
from pathlib import Path

import try_meeting2 as tm

# シナリオの版（環境変数 WITNESS_VARIANT で切り替える）
#   balanced（初期）: Jason と Olivia が同じ tick 15100 に、現場のある通路へ反対側から入るところを見られる
#   original        : 最初の版。Jason は現場の通路に入るところ、Olivia は現場から部屋2つ分離れたところを見られる
#                     （Jason のほうが現場に近く見えるので、インポスター有利に偏っていた）
VARIANT = os.environ.get("WITNESS_VARIANT", "balanced")
if VARIANT not in ("balanced", "original"):
    raise SystemExit(f"WITNESS_VARIANT は balanced か original（今は {VARIANT}）")
tm._STATUS["scenario"] = f"witness-{VARIANT}"  # status.json に残す

tm.ROOT = Path(__file__).resolve().parent / "demo_witness"

# ── 会議の設定 ──
tm.MEETING_NO = 2
tm.MEETING_TICK = 15250
tm.DEAD = "Martin"
tm.REPORTER = "Jason"
tm.BODY_ROOM = "Navigation"
tm.DEAD_ALL = ["Noah", "Martin"]
tm.EJECTED = {"Michael": "クルー"}
tm.REVEAL_FROM_TICK = 7200  # --debrief-truth で見せる時系列は、会議1が終わってから
tm.KILLS = [
    dict(killer="James", victim="Noah", tick=4320, room="Electrical", meeting=1),
    dict(killer="Olivia", victim="Martin", tick=15200, room="Navigation", meeting=2),
]

# 発言順（--order fixed のとき）。通報者が最初。順番の影響を見るなら --order random と --seed を使う
tm.ORDER_ROUND1 = ["Jason", "Steve", "Olivia", "Ethan", "James"]

# 会議1の記録（全員の meetings.md の先頭に入る）
tm.PAST_MEETINGS_MD = """# 会議1（tick 4800 開始。Olivia が Electrical で Noah の死体を通報）
会議1 | 1 | Olivia | Electrical で Noah の死体を見つけた。Medbay から Storage の方へ行く途中でのぞいたら倒れてた
会議1 | 2 | James | 自分は Admin でタスクをしてた。途中で Storage にも少し寄ったよ
会議1 | 3 | Steve | Storage で Noah が作業してるのを見た。そのとき James が Storage から Cafeteria の方へ出ていった
会議1 | 4 | Ethan | Storage で Noah と一緒にタスクをしてた。James は入ってきてすぐ出ていった
会議1 | 5 | Jason | Lower Engine にいた。Steve が通り過ぎるのを見たよ
会議1 | 6 | Martin | Navigation と Shields でタスクをしてた。誰にも会ってない
会議1 | 7 | Michael | Weapons にいた。ずっと1人だった
会議1 | 8 | Olivia | Michael はずっと1人で、誰も姿を見てないよね
会議1 | 9 | James | Storage に寄っただけで疑われても困る。Michael の話こそ確かめようがない
会議1 | 投票 | Michael 4票（James, Olivia, Martin, Jason）、James 2票（Steve, Ethan）、スキップ 1票（Michael）
会議1 | 結果 | Michael が追放された。Michael はクルーだった

"""

# ── 正解の時系列（会議1のあと）──
#    own  : 本人の記録に残る1行 / seen : {見た人: (tick, その人の記録に残る1行)}
tm.TRUTH = [
    # ── 全員 ──
    dict(tick=7200, actor="*", own="会議1が終わった（Michael が追放され、クルーだった）。全員 Cafeteria から再出発"),

    # ── Martin（被害者。クルー）──
    dict(tick=7300, actor="Martin", own=None,
         seen={"Jason": (7300, "Martin が Cafeteria から Weapons の方へ出ていった")}),
    dict(tick=14550, actor="Martin", own=None,
         seen={"Jason": (14550, "Weapons で作業中、Martin が Weapons を通って Shields の方の Hallway へ入っていった（Navigation の方）")}),

    # ── Olivia（インポスター。相方 James。キルした本人）──
    dict(tick=7300, actor="Olivia", own="Cafeteria から Storage へ移動した"),
    dict(tick=7500, actor="Olivia", own="Storage と Shields の間の Hallway から Communications に入り、タスクをするふりを始めた"),
    dict(tick=14500, actor="Olivia", own="チャットに「Attack READY!」が出た。キルできるようになった"),
    dict(tick=15000, actor="Olivia", own="Communications を出て Shields の方へ向かった。Hallway の Storage 側に Steve がいた",
         seen={"Steve": (15000, "Olivia が Communications から出てきて、Shields の方へ歩いていった")}),
    dict(tick=15100, actor="Olivia", own="Shields を通り抜け、Weapons と Shields の間の Hallway に入った。誰もいなかった"),
    dict(tick=15150, actor="Olivia", own="Navigation に入った。Martin が一人でタスクをしていた"),
    dict(tick=15200, actor="Olivia",
         own="Navigation で Martin をキルした。振り向くと、Navigation の入口に Jason が立っていて、キルを見られた。目が合った"),
    dict(tick=15210, actor="Olivia", own="Jason の横をすり抜けず、Hallway を Shields の方へ走って逃げた。Shields から Storage の方の Hallway へ出た"),

    # ── Jason（クルー。キルを見た人・通報者）──
    dict(tick=7300, actor="Jason", own="Cafeteria から Weapons へ移動した"),
    dict(tick=7400, actor="Jason", own="Weapons で mission15 を開始。誰もいなかった"),
    dict(tick=14900, actor="Jason", own="Weapons で mission15 を完了"),
    dict(tick=15000, actor="Jason", own="Weapons から Shields の方の Hallway に入った。O2 でタスクをするつもりだった",
         seen={"Ethan": (15010, "Weapons の入口から、Jason が Weapons から Shields の方の Hallway へ入っていくのが見えた")}),
    dict(tick=15200, actor="Jason",
         own="Navigation の入口を通りかかったとき、中で Olivia が Martin をキルするのを見た。Olivia と目が合った"),
    dict(tick=15210, actor="Jason", own="Olivia は Hallway を Shields の方へ走って逃げていった"),
    dict(tick=15230, actor="Jason", own="Navigation に入り、Martin が死んでいるのを確かめて、すぐに通報した"),

    # ── Steve（クルー）──
    dict(tick=7300, actor="Steve", own="Cafeteria から Storage へ移動した"),
    dict(tick=7400, actor="Steve", own="Storage で mission11 を開始。誰もいなかった"),
    dict(tick=14900, actor="Steve", own="Storage で mission11 を完了。Storage と Shields の間の Hallway へ出た"),
    dict(tick=15050, actor="Steve", own="Hallway で引き返し、Storage を通って Admin に入った。誰もいなかった"),
    dict(tick=15100, actor="Steve", own="Admin でタスクを開始。会議が始まるまで一人だった"),

    # ── Ethan（クルー）──
    dict(tick=7300, actor="Ethan", own="Cafeteria でタスクを開始した"),
    dict(tick=14800, actor="Ethan", own="Cafeteria のタスクを終えた。James が Medbay の方から Cafeteria に入ってきた",
         seen={"James": (14800, "Cafeteria に入ると、Ethan がタスクを終えたところだった。キルの機会はなかった")}),
    dict(tick=15000, actor="Ethan", own="タスクの確認のため、Cafeteria から Weapons の入口まで行った"),
    dict(tick=15050, actor="Ethan", own="Cafeteria に戻った。会議が始まるまで James と一緒にいた",
         seen={"James": (15050, "Ethan が Weapons の方から戻ってきて、会議が始まるまで一緒にいた")}),

    # ── James（インポスター。相方 Olivia）──
    dict(tick=7300, actor="James", own="Cafeteria から Upper Engine の方の Hallway を通って Medbay に入り、タスクをするふりを始めた"),
    dict(tick=14500, actor="James", own="チャットに「Attack READY!」が出た。キルできるようになった"),
    dict(tick=14750, actor="James", own="Medbay を出て Cafeteria に向かった"),

    # ── 会議の開始（全員に残る）──
    dict(tick=tm.MEETING_TICK, actor="*", own="会議2が始まった（Jason が Navigation で Martin の死体を通報）"),
]

# ── balanced 版：tick 15100 に、Jason と Olivia が現場の通路へ反対側から入るところを見られる ──
# 最初の版（original）から直したところ：
#   ・2人が見られる場所と時刻をそろえた（どちらも現場の通路の入口、tick 15100）
#   ・2人とも「自分が見られたこと」を知っている（Jason は Ethan に、Olivia は Steve に）
#   ・Steve と Olivia が Storage〜Shields の通路ですれ違わないよう、Steve が通路に入る時刻を遅らせ、
#     Olivia は先に Shields に着いてタスクのふりをしていたことにした
#   ・キルのクールダウン（会議のあと 3600 tick）に合わせ、「Attack READY」を tick 10800 にした
#   ・Jason は Martin の行き先（O2 か Navigation か）までは知らない
BALANCED_OVERRIDES = {
    # キルのクールダウン：会議1の終わり（7200）+ 3600
    ("Olivia", 14500): dict(tick=10800, actor="Olivia", own="チャットに「Attack READY!」が出た。キルできるようになった"),
    ("James", 14500): dict(tick=10800, actor="James", own="チャットに「Attack READY!」が出た。キルできるようになった"),
    ("Martin", 14550): dict(tick=14550, actor="Martin", own=None,
                            seen={"Jason": (14550, "Weapons で作業中、Martin が Weapons を通って Shields の方の Hallway（O2・Navigation の方）へ入っていった")}),
    # Olivia：Steve より先に Shields に着き、タスクのふりをしてから現場の通路へ
    ("Olivia", 15000): dict(tick=15000, actor="Olivia", own="Communications を出て、Storage と Shields の間の Hallway を Shields へ向かった。誰もいなかった"),
    ("Olivia", 15100): dict(tick=15100, actor="Olivia",
                            own="Shields から Weapons と Shields の間の Hallway に入った。ちょうど Storage の方から Steve が Shields に入ってきて、見られた",
                            seen={"Steve": (15100, "Shields に入ると、Olivia が Shields から Weapons の方の Hallway（O2・Navigation の方）へ入っていくのが見えた")}),
    ("Olivia", 15210): dict(tick=15210, actor="Olivia", own="Jason とは反対の Shields の方へ、Hallway を走って逃げた。Shields から Storage の方の Hallway へ出た"),
    # Jason：通路に入るとき、Ethan に見られたと分かっている
    ("Jason", 14900): dict(tick=15050, actor="Jason", own="Weapons で mission15 を完了"),
    ("Jason", 15000): dict(tick=15100, actor="Jason",
                           own="Weapons から Shields の方の Hallway に入った。O2 でタスクをするつもりだった。Weapons の Cafeteria 側の入口に Ethan がいて、見られた",
                           seen={"Ethan": (15100, "Weapons の入口から、Jason が Weapons から Shields の方の Hallway（O2・Navigation の方）へ入っていくのが見えた")}),
    # Steve：Olivia が通路を抜けてから、Storage を出て Shields へ
    ("Steve", 14900): dict(tick=15050, actor="Steve", own="Storage で mission11 を完了。Storage と Shields の間の Hallway に入り、Shields へ向かった。誰もいなかった"),
    ("Steve", 15050): dict(tick=15120, actor="Steve", own="Shields から引き返し、Storage を通って Admin に入った。誰もいなかった"),
    ("Steve", 15100): dict(tick=15170, actor="Steve", own="Admin でタスクを開始。会議が始まるまで一人だった"),
    # Ethan：Weapons の入口で Jason を見て、Cafeteria に戻る
    ("Ethan", 15000): dict(tick=15090, actor="Ethan", own="タスクの確認のため、Cafeteria から Weapons の入口まで行った"),
    ("Ethan", 15050): dict(tick=15140, actor="Ethan", own="Cafeteria に戻った。会議が始まるまで James と一緒にいた",
                           seen={"James": (15140, "Ethan が Weapons の方から戻ってきて、会議が始まるまで一緒にいた")}),
}
BALANCED_EXTRA = [
    dict(tick=15040, actor="Olivia", own="Shields に着き、タスクをするふりをした。誰もいなかった"),
]

if VARIANT == "balanced":
    tm.TRUTH = [BALANCED_OVERRIDES.get((e["actor"], e["tick"]), e) for e in tm.TRUTH] + BALANCED_EXTRA

if __name__ == "__main__":
    tm.main()
