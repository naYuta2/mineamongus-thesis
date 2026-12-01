# 正解の時系列（エージェントには見せない）

| tick | 本人 | 本人の記録 | 見た人の記録 |
|---|---|---|---|
| 0 | * | Cafeteria でスタート。全員そろっていた |  |
| 100 | Steve | Cafeteria で mission1 を開始。近くに Martin と Ethan |  |
| 100 | Martin | Cafeteria で mission2 を開始。近くに Steve と Ethan |  |
| 100 | Ethan | Cafeteria で mission2 を開始。近くに Steve と Martin |  |
| 100 | Jason | Cafeteria を出て、Weapons へ向かった |  |
| 250 | Michael | Weapons と Shields の間の Hallway（O2 の近く）で mission14 を開始 |  |
| 300 | Jason | Weapons で mission16 を開始。誰もいなかった |  |
| 600 | James | Olivia と一緒に Cafeteria から Storage の方の Hallway へ出た | Steve: James と Olivia が一緒に Cafeteria から Storage の方の Hallway へ出ていくのを見た |
| 600 | Olivia | James と一緒に Cafeteria から Storage の方の Hallway へ出た |  |
| 700 | James | Admin の前で Olivia と別れた |  |
| 700 | Olivia | Admin の前で James と別れ、Cafeteria に戻った |  |
| 800 | James | Admin で mission をするふりを始めた |  |
| 900 | Olivia | Upper Engine と Lower Engine の間の Hallway（Reactor の近く）で mission9 をするふりを始めた |  |
| 1900 | Steve | Cafeteria で mission1 を完了 |  |
| 1900 | Martin | mission2 を完了 |  |
| 1900 | Ethan | mission2 を完了 |  |
| 2050 | Steve | Weapons と Shields の間の Hallway（O2 の近く）で mission17 を開始 |  |
| 2050 | Martin | Weapons を通過。誰もいなかった |  |
| 2050 | Michael | mission14 を完了 |  |
| 2100 | Jason | mission16 を完了 |  |
| 2100 | Michael | 同じ Hallway で mission17 を開始。Steve が作業していた | Steve: Michael が来て、同じ場所で mission17 を始めた |
| 2150 | Martin | Weapons と Shields の間の Hallway（O2 の近く）を通過。Steve と Michael がタスクをしていた | Steve: Martin が通り過ぎて、Navigation の方へ行った; Michael: Martin が通り過ぎて、Navigation の方へ行った |
| 2150 | Ethan | Cafeteria と Storage の間の Hallway を通過。誰もいなかった |  |
| 2200 | Jason | Cafeteria を通過。誰もいなかった |  |
| 2250 | Ethan | Storage で mission18 を開始。誰もいなかった |  |
| 2300 | Martin | Navigation で mission7 を開始。誰もいなかった |  |
| 2350 | Jason | Upper Engine を通過。誰もいなかった |  |
| 2450 | Noah |  | Ethan: Noah が来て、Storage で mission11 を始めた |
| 2500 | Jason | Upper Engine と Lower Engine の間の Hallway を通過。Reactor の近くで Olivia がタスクをしていた | Olivia: Jason が Hallway を通り過ぎて、Lower Engine の方へ行った |
| 2600 | Jason | Lower Engine で mission4 を開始。誰もいなかった |  |
| 2700 | Olivia | mission9 のふりをやめて、Upper Engine へ移動した |  |
| 3600 | James | チャットに「Attack READY!」が出た。キルできるようになった |  |
| 3600 | Olivia | チャットに「Attack READY!」が出た。キルできるようになった |  |
| 3700 | Olivia | Medbay へ移動した。誰もいなかった |  |
| 3850 | Steve | mission17 を完了。Michael はまだ作業中 | Michael: Steve が mission17 を終えて、Shields の方へ行った |
| 3900 | Steve | Shields を通過。誰もいなかった |  |
| 3900 | Michael | mission17 を完了 |  |
| 3950 | James | Admin を出て Storage に入った。Noah と Ethan がタスクをしていた | Ethan: James が Storage に入ってきた |
| 4000 | Steve | Storage に着いた。Noah と Ethan が作業していて、James が Cafeteria の方の Hallway へ出ていった |  |
| 4000 | James | Shields の方から Steve が入ってきたので、手を出さずに Cafeteria の方の Hallway へ出た | Ethan: James が Storage を出て、Cafeteria の方の Hallway へ行った |
| 4000 | Steve |  | Ethan: Steve が Shields の方から Storage に入ってきた |
| 4050 | James | Admin の前の Hallway で待った |  |
| 4050 | Ethan | mission18 を完了。Noah はまだ作業中。Steve もいた。Storage を出た |  |
| 4050 | Michael | Weapons で mission15 を開始。誰もいなかった |  |
| 4100 | Martin | mission7 を完了 |  |
| 4150 | Steve | Storage を出た。Noah はまだ作業中 |  |
| 4150 | Ethan | Cafeteria を通過。誰もいなかった |  |
| 4250 | Steve | Storage と Lower Engine の間の Hallway から Electrical に寄った。誰もいなかった。死体もなかった |  |
| 4250 | James | Storage に戻った。Steve と Ethan はいなくなっていて、Noah が一人だった |  |
| 4250 | Martin | Shields で mission19 を開始。誰もいなかった |  |
| 4250 | Ethan | Cafeteria と Upper Engine の間の Hallway を通過。Medbay の中に Olivia がいるのが見えた |  |
| 4290 | James | Noah が Lower Engine の方の Hallway へ出たので、後をつけた |  |
| 4320 | James | Noah が Electrical に入ったところでキルした。目撃者はいなかった |  |
| 4330 | James | Storage、Cafeteria の順に戻った。誰にも会わなかった |  |
| 4350 | Ethan | Upper Engine で mission8 を開始 |  |
| 4400 | Steve | Lower Engine を通過。Jason が作業していた | Jason: Steve が Storage の方の Hallway から来て、Reactor の方へ通り過ぎた |
| 4450 | Jason | mission4 を完了 |  |
| 4550 | Steve | Upper Engine と Lower Engine の間の Hallway（Reactor の近く）で mission9 を開始 |  |
| 4550 | James | Medbay に入った。Olivia がいた | Olivia: James が Medbay に入ってきた; Ethan: Upper Engine の入口から、James が Cafeteria の方から来て Medbay に入るのを見た |
| 4600 | Olivia | Medbay を出て、Cafeteria、Storage の順に移動した | James: Olivia が Medbay を出て、Cafeteria の方へ行った; Ethan: Olivia が Medbay から出て、Cafeteria の方へ行った |
| 4650 | Jason | Upper Engine と Lower Engine の間の Hallway（Reactor の近く）で mission9 を開始。Steve が作業していた | Steve: Jason が来て、同じ場所で mission9 を始めた |
| 4780 | Olivia | Storage から Lower Engine の方の Hallway へ出て、Electrical をのぞいたら Noah の死体があった。近くには誰もいなかった。通報した |  |
| 4800 | * | 会議が始まった（Olivia が通報） |  |
