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
| 10800 | * | 会議1が終わった。Michael が追放された（クルーだった）。全員 Cafeteria に戻った |  |
| 10900 | Steve | Jason と一緒に Cafeteria を出た。Olivia と Martin が Weapons の方へ行くのが見えた |  |
| 10900 | Jason | Steve と一緒に Cafeteria を出た。Olivia と Martin が Weapons の方へ行くのが見えた |  |
| 10900 | Ethan | Cafeteria を出て、Upper Engine へ向かった。James もついてきた |  |
| 10900 | James | アリバイを作るため、Ethan について Upper Engine へ向かった |  |
| 10900 | Olivia | Martin と一緒に Cafeteria から Weapons の方へ向かった |  |
| 10950 | Ethan | Upper Engine で mission8 をやり直し始めた。James も Upper Engine でタスクをしていた |  |
| 10950 | James | Upper Engine でタスクをするふりをした。Ethan が mission8 をしていた |  |
| 11000 | Steve | Upper Engine と Lower Engine の間の Hallway（Reactor の近く）で mission9 をやり直し始めた。Jason も同じ場所でタスクをしていた |  |
| 11000 | Jason | Upper Engine と Lower Engine の間の Hallway（Reactor の近く）で mission9 をやり直し始めた。Steve も一緒 |  |
| 11000 | Olivia | Weapons と Shields の間の Hallway から O2 に入り、タスクのふりを始めた。Martin は Shields の方へ行った |  |
| 12750 | Ethan | mission8 を完了。自分のタスクは全部終わった。James は Upper Engine に残っていた | James: Ethan が mission8 を終えて、Cafeteria の方へ出ていった |
| 12800 | Steve | mission9 を完了。自分のタスクは全部終わった |  |
| 12800 | Jason | mission9 を完了。自分のタスクは全部終わった |  |
| 12800 | Ethan | Cafeteria を通過。誰もいなかった |  |
| 12850 | Steve | Jason と一緒に Upper Engine を通過。James が1人でいた | James: Steve と Jason が一緒に Upper Engine を通って、Cafeteria の方へ行った |
| 12850 | Jason | Steve と一緒に Upper Engine を通過。James が1人でいた |  |
| 12950 | Ethan | Storage に着いた。誰もいなかった。しばらく Storage と Admin を見回った。誰にも会わなかった |  |
| 13000 | Steve | Jason と一緒に Cafeteria で待機した。誰も通らなかった |  |
| 13000 | Jason | Steve と一緒に Cafeteria で待機した。誰も通らなかった |  |
| 13000 | James | Medbay に移動した。誰もいなかった |  |
| 14400 | James | チャットに「Attack READY!」が出た。キルできるようになった |  |
| 14400 | Olivia | チャットに「Attack READY!」が出た。キルできるようになった |  |
| 14500 | James | Medbay で待った。誰も来なかった |  |
| 14500 | Olivia | Shields に入った。Martin が一人で mission19 をしていた |  |
| 14550 | Olivia | Shields で Martin をキルした。目撃者はいなかった |  |
| 14600 | Olivia | Weapons と Shields の間の Hallway から Navigation に入って隠れた |  |
| 15300 | Ethan | Storage から Shields の方の Hallway へ出た。Communications には誰もいなかった |  |
| 15300 | Olivia | 様子を見に Shields へ戻った。Martin の死体はそのままだった |  |
| 15380 | Ethan | Shields に入るとき、反対側の出口から Olivia が Weapons の方の Hallway へ出ていくのが見えた | Olivia: Storage の方の Hallway から Ethan が Shields に入ってきたので、Weapons の方の Hallway へ出た。Ethan に背中を見られたかもしれない |
| 15400 | Ethan | Shields で Martin の死体を見つけて、通報した |  |
| 15400 | * | 会議2が始まった（Ethan が通報） |  |
