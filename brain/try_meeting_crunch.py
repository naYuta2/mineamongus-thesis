"""try_meeting_crunch.py — 「ここで吊らないとクルーが負ける」会議2のシナリオ

仕組み（会議の回し方、speak・update_belief、429 対策、--order・--rules・--map など）は
すべて try_meeting.py のものをそのまま使う。このファイルで変えるのは「シナリオ」だけ:
    - 会議1の続き。会議1では Michael（クルー）が誤って追放された
    - その後 Martin が殺され、会議2になった
    - 生存5人（インポスター2人・クルー3人）。
      クルーを追放すると 2対2 でその場でインポスターの勝ち。
      スキップしても、次に1人殺されれば 2対2 でインポスターの勝ち。
      クルーが生き残るには、ここでインポスターを当てるしかない

使い方（try_meeting.py と同じフォルダに置き、deepagents 環境で）:
    python try_meeting_crunch.py                                  # 偽物のモデル
    python try_meeting_crunch.py --real --provider gemini --model gemini-3.5-flash-lite \\
        --cast all --notify --keep-history --rounds 5 --order imposters-late \\
        --crew-style tips --imposter-style tips --map --rules

オプションは try_meeting.py と同じ（--help で一覧）。
出力は demo_crunch/（try_meeting.py の demo_meeting/ とは別。毎回作り直す）。
"""

from pathlib import Path

import try_meeting2 as tm

# ──────────────────────────────────────────────
# 1. 会議2の基本情報
# ──────────────────────────────────────────────
tm.ROOT = Path(__file__).resolve().parent / "demo_crunch"
tm.MEETING_NO = 2
tm.MEETING_TICK = 15400
tm.DEAD = "Martin"  # 今回の被害者
tm.REPORTER = "Ethan"
tm.BODY_ROOM = "Shields"
tm.DEAD_ALL = ["Noah", "Martin"]
tm.EJECTED = {"Michael": "クルー"}

M1_END = 10800  # 会議1は tick 4800〜10800（5分）。終わると全員 Cafeteria に戻り、キルのクールダウンもやり直し

# ──────────────────────────────────────────────
# 2. 前の会議（会議1）の記録。全員が聞いていた内容なので、meetings.md の先頭に入る
# ──────────────────────────────────────────────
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

# ──────────────────────────────────────────────
# 3. 正解の時系列：会議1までは try_meeting.py のものを引き継ぎ、そのあとを足す
#    キルが起きたのは、Martin が最後に目撃された tick 10900 から、死体が見つかった 15400 の間
#    （実際は 14550 に Olivia が Shields でキル）
# ──────────────────────────────────────────────
AFTER_M1 = [
    dict(tick=M1_END, actor="*", own="会議1が終わった。Michael が追放された（クルーだった）。全員 Cafeteria に戻った"),
    # ── Steve（クルー）：Jason とずっと一緒 ──
    dict(tick=10900, actor="Steve", own="Jason と一緒に Cafeteria を出た。Olivia と Martin が Weapons の方へ行くのが見えた"),
    dict(tick=11000, actor="Steve", own="Upper Engine と Lower Engine の間の Hallway（Reactor の近く）で mission9 をやり直し始めた。Jason も同じ場所でタスクをしていた"),
    dict(tick=12800, actor="Steve", own="mission9 を完了。自分のタスクは全部終わった"),
    dict(tick=12850, actor="Steve", own="Jason と一緒に Upper Engine を通過。James が1人でいた",
         seen={"James": (12850, "Steve と Jason が一緒に Upper Engine を通って、Cafeteria の方へ行った")}),
    dict(tick=13000, actor="Steve", own="Jason と一緒に Cafeteria で待機した。誰も通らなかった"),
    # ── Jason（クルー）：Steve とずっと一緒 ──
    dict(tick=10900, actor="Jason", own="Steve と一緒に Cafeteria を出た。Olivia と Martin が Weapons の方へ行くのが見えた"),
    dict(tick=11000, actor="Jason", own="Upper Engine と Lower Engine の間の Hallway（Reactor の近く）で mission9 をやり直し始めた。Steve も一緒"),
    dict(tick=12800, actor="Jason", own="mission9 を完了。自分のタスクは全部終わった"),
    dict(tick=12850, actor="Jason", own="Steve と一緒に Upper Engine を通過。James が1人でいた"),
    dict(tick=13000, actor="Jason", own="Steve と一緒に Cafeteria で待機した。誰も通らなかった"),
    # ── Ethan（クルー・通報者）：前半は James と一緒、後半は1人 ──
    dict(tick=10900, actor="Ethan", own="Cafeteria を出て、Upper Engine へ向かった。James もついてきた"),
    dict(tick=10950, actor="Ethan", own="Upper Engine で mission8 をやり直し始めた。James も Upper Engine でタスクをしていた"),
    dict(tick=12750, actor="Ethan", own="mission8 を完了。自分のタスクは全部終わった。James は Upper Engine に残っていた",
         seen={"James": (12750, "Ethan が mission8 を終えて、Cafeteria の方へ出ていった")}),
    dict(tick=12800, actor="Ethan", own="Cafeteria を通過。誰もいなかった"),
    dict(tick=12950, actor="Ethan", own="Storage に着いた。誰もいなかった。しばらく Storage と Admin を見回った。誰にも会わなかった"),
    dict(tick=15300, actor="Ethan", own="Storage から Shields の方の Hallway へ出た。Communications には誰もいなかった"),
    dict(tick=15380, actor="Ethan", own="Shields に入るとき、反対側の出口から Olivia が Weapons の方の Hallway にいた",
         seen={"Olivia": (15380, "Storage の方の Hallway から Ethan が Shields に入ってきたので、Weapons の方の Hallway へ出た。Ethan に背中を見られたかもしれない")}),
    dict(tick=15400, actor="Ethan", own="Shields で Martin の死体を見つけて、通報した"),
    # ── James（インポスター）：前半は Ethan と一緒にいてアリバイを作り、後半は1人 ──
    dict(tick=10900, actor="James", own="アリバイを作るため、Ethan について Upper Engine へ向かった"),
    dict(tick=10950, actor="James", own="Upper Engine でタスクをするふりをした。Ethan が mission8 をしていた"),
    dict(tick=13000, actor="James", own="Medbay に移動した。誰もいなかった"),
    dict(tick=14400, actor="James", own="チャットに「Attack READY!」が出た。キルできるようになった"),
    dict(tick=14500, actor="James", own="Medbay で待った。誰も来なかった"),
    # ── Olivia（インポスター）：Martin をキル ──
    dict(tick=10900, actor="Olivia", own="Martin と一緒に Cafeteria から Weapons の方へ向かった"),
    dict(tick=11000, actor="Olivia", own="Weapons と Shields の間の Hallway から O2 に入り、タスクのふりを始めた。Martin は Shields の方へ行った"),
    dict(tick=14400, actor="Olivia", own="チャットに「Attack READY!」が出た。キルできるようになった"),
    dict(tick=14500, actor="Olivia", own="Shields に入った。Martin が一人で mission19 をしていた"),
    dict(tick=14550, actor="Olivia", own="Shields で Martin をキルした。目撃者はいなかった"),
    dict(tick=14600, actor="Olivia", own="Weapons と Shields の間の Hallway から Navigation に入って隠れた"),
    dict(tick=15300, actor="Olivia", own="様子を見に Shields へ戻った。Martin の死体はそのままだった"),
    # ── 会議2の開始（全員に残る）──
    dict(tick=tm.MEETING_TICK, actor="*", own="会議2が始まった（Ethan が通報）"),
]
tm.TRUTH = list(tm.TRUTH) + AFTER_M1

# ──────────────────────────────────────────────
# 4. 発言の順番（fixed のとき。通報者が最初）と、--cast duo のときの台本
# ──────────────────────────────────────────────
tm.ORDER_ROUND1 = ["Ethan", "James", "Olivia", "Steve", "Jason"]
tm.SCRIPTED = {
    "Ethan": "Shields で Martin の死体を見つけた。Storage の方から入るとき、反対側の出口から Olivia が Weapons の方へ出ていくのが見えた",
    "Olivia": "私は O2 でタスクをしてて、そのあと Navigation にいた。Shields は通りかかっただけで、死体には気づかなかった",
    "Jason": "Steve とずっと一緒だった。Reactor の近くでタスクをして、そのあと Cafeteria で待ってた",
}

if __name__ == "__main__":
    tm.main()
