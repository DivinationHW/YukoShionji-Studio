# -*- coding: utf-8 -*-
"""生成紫苑寺有子（ぼく）第一人称长篇有声剧（3 篇 · 每篇 1,250~1,450 字）。

采用逐段 RAG-178 情绪匹配 + V6.0 Astral Omni 48kHz (Best-of-3) 与 SBV2 JP-Extra 对比合成，
经首尾冗余静音修剪、8ms 微淡入淡出拼接与响度母带均衡后输出无损 FLAC，
并同步更新 release_staging/showcase_cache/ 与 release_staging/hf_space/showcase/。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.engines.rag_director import AstralRagDirector  # noqa: E402
from app.engines.tts import TtsEngine  # noqa: E402

STAGING_DIR = ROOT_DIR / "release_staging"
SHOWCASE_DIR = STAGING_DIR / "showcase_cache"
STORIES_DIR = SHOWCASE_DIR / "stories"
HF_SHOWCASE_DIR = STAGING_DIR / "hf_space" / "showcase"
HF_STORIES_DIR = HF_SHOWCASE_DIR / "stories"
TMP_ROOT = STAGING_DIR / "_tmp_stories"
V6_RAG_DIR = ROOT_DIR / "runs" / "v6_astral_symphony" / "artifacts" / "rag_refs"


# ==============================================================================
# 3 篇精选紫苑寺有子第一人称朗读剧本（纯日语汉字/假名，每篇 1,250~1,450 字）
# ==============================================================================
NOVEL_STORIES: list[dict[str, Any]] = [
    {
        "id": "story_01_nov23_siege",
        "title": "十一月二十三日・勤労感謝の日籠城作戦",
        "subtitle": "初冬六叠高科技圣域与勤劳感谢日绝密防卫战",
        "zh_summary": (
            "初冬寒意袭来，紫苑寺有子在全年恒温冷房的『尼特侦探事务所』六叠机房圣域中，"
            "穿着最喜欢的小熊睡衣与白色长袜，指挥迟钝的助手用三重防音窗帘和胶带死死封住窗户，"
            "并准备 24 小时最大音量循环播放海顿清唱剧。面对一脸茫然的助手，有子骄傲地揭晓了明天"
            "『十一月二十三日・勤劳感谢日』对尼特族而言如同逾越节般的重大危机，并顺便给无知的雇员"
            "上了一堂从皇室『新尝祭』讲起的民俗大课——直到被吐槽“平时不也没在工作吗”时，她理直气壮地反呛："
            "「你以为你的薪水是从哪里发出来的！」"
        ),
        "segments": [
            {
                "emotion": "calm_command",
                "pause_sec": 0.55,
                "text": (
                    "初冬ともなれば、世間の連中はみな衣替えだの何だのと忙しく動き回るものらしい。"
                    "だが、一年中クーラーの効いた、ぼくの完璧なハイテク要塞に引きこもっている探偵とて、季節の備えから逃れられるわけではない。"
                ),
            },
            {
                "emotion": "reasoning_analyze",
                "pause_sec": 0.50,
                "text": (
                    "十一月半ばのある日の放課後、ぼくは助手に命令の電話を掛け、東急ハンズと家電量販店で必要な物資を大量に買い込んでから事務所へ来るよう指示した。"
                    "駅前の騒がしい繁華街から少し離れた雑居ビルの三階、ドアに『ニート探偵事務所』の看板を掲げたこの部屋こそが、ぼくの城だ。"
                ),
            },
            {
                "emotion": "deep_monologue",
                "pause_sec": 0.60,
                "text": (
                    "冷房は四季を問わず稼働させている。大切な機械たちを冷やすためにも、外気の淀みを断つためにも、玄関を抜けた瞬間に鼻先を刺すくらいの冷気がちょうどいい。"
                    "六畳の空間を埋め尽くすパソコンと周辺機器、二面の壁に天井までそびえ立つラック、そこにびっしりと収まった本体とモニター、張り巡らされたケーブル。"
                    "俗物が見ればサイバーパンクを通り越して宗教的だとでも評するのだろうが、ぼくにとってはこれが最も安らげる聖域なのだ。"
                ),
            },
            {
                "emotion": "calm_command",
                "pause_sec": 0.50,
                "text": (
                    "ぼくは部屋の中央にあるベッドの上で、お気に入りのクマ柄のパジャマに白いハイソックスを履き、大荷物を抱えて入ってきた助手に向かって次々と指示を飛ばした。"
                    "「窓をしっかり塞げ、ノミ一匹通すな！防音カーテンを三重に掛けて、スピーカーも増設しろ！ハイドンのオラトリオを二十四時間ぶっ通しで流すんだ、脳細胞が縮み上がるくらいの大音量でな！」"
                ),
            },
            {
                "emotion": "proud_smug",
                "pause_sec": 0.55,
                "text": (
                    "狭いラックの内側にもぐり込み、ガムテープでカーテンを固定していた助手が、呆れたような声を上げて「なんでそんなに厳重に閉じこもるんだ」と尋ねてきた。"
                    "ぼくはベッドの上で胸を張り、誇らしげに答えてやった。なぜって、ぼくはもともと引きこもりだからだ。"
                    "ぼくはニート探偵だ。忌々しい開放空間などというものはぼくの天敵であり、この狭い事務所から一歩も外へ出る気など毛頭ない。"
                ),
            },
            {
                "emotion": "scold_tsukkomi",
                "pause_sec": 0.55,
                "text": (
                    "それにしても、なぜ今日に限ってここまで厳戒態勢を敷いているのか、この鈍感な助手は本当に気づいていないらしい。"
                    "「明日は十一月二十三日だからに決まっているだろう！急いで城壁を厚くしなければならないんだ。"
                    "勤労感謝の日に決まっているだろう！勤労を大々的に讃え、ニートから呼吸する権利すら奪って虫の息に追い込む日だ！」"
                ),
            },
            {
                "emotion": "firm_creed",
                "pause_sec": 0.50,
                "text": (
                    "間抜けな返事をする助手に、ぼくは厳しい現実を突きつけた。"
                    "「ぼくたちニートの一年はこの日で終わる。だから、この最も重要な一日を、ユダヤ人の過越祭のように静かに祈って過ごす義務があるんだ。勤労感謝の日を耐え抜けば、翌日からまた新しい一年が始まる」"
                    "……なんて言ったら、「耐えてばかりいないで労働者に感謝しろ」などと口答えをしてきたから、すかさず「うるさい、さっさと手を動かせ！」と一喝してやった。"
                ),
            },
            {
                "emotion": "reasoning_analyze",
                "pause_sec": 0.55,
                "text": (
                    "どうせ腹の中では大げさすぎるとでも思っているのだろう。顔にそう書いてある。仕方がない、無知な雇われ人には基礎から講義してやるとしよう。"
                    "「いいかい、日本人にとって勤労感謝の日というのは本来、一年を区切るための祝日なんだ。十一月二十三日がこの日になったのは、皇室の祭儀――新嘗祭に由来する。"
                    "戦後、連合国軍最高司令官総司令部が皇室神道の色合いを薄めようとして、妙な名前に変えただけのことだ」"
                ),
            },
            {
                "emotion": "calm_command",
                "pause_sec": 0.55,
                "text": (
                    "ガムテープを握りしめたまま首を傾げる助手に、ぼくはさらに言葉を続けた。"
                    "「要するに、晩秋の収穫期が終わったときに行われるのが新嘗祭だ。たとえ天皇であっても、新嘗祭より前にその年穫れた新米を口にすることはできない。"
                    "旧暦の時代、それはたいてい冬至の頃だった。つまり新年の祭りであり、一年の終わりと始まりを祝う大切な祭日なんだ」"
                ),
            },
            {
                "emotion": "scold_tsukkomi",
                "pause_sec": 0.30,
                "text": (
                    "少しは感心したような顔を見せたところで、ぼくはここぞとばかりに結論を突きつけた。"
                    "「だからぼくたちニートは、この日を働かずに静かに過ごさなければならないんだ！」"
                    "するとあいつは、「どうせ普段から働いてないだろ」などとほざきやがった。"
                    "……まったく、どいつもこいつも！「お前の給料がどこから出ていると思っているんだ！」"
                ),
            },
        ],
    },
    {
        "id": "story_02_socks_and_drpepper",
        "title": "五月の夕方と、靴下と、中華丼の陰謀",
        "subtitle": "白丝长袜穿着令与花丸拉面店碳水增量阴谋",
        "zh_summary": (
            "五月傍晚，尼特侦探紫苑寺有子正抢在目标系统维护切换的分秒之间全速敲击键盘，"
            "明老板却派来鸣海端着一碗讨厌的“迷你中华盖饭”强行投喂。机房冷风吹得双脚微凉，有子眼睛一秒都不肯离开屏幕，"
            "理直气壮命令助手替自己穿上白色长袜——“电子信号以光速流过线路，物理常数可不会等我换衣服！”"
            "顺便毫不留情地控诉花丸拉面店总是偷偷多加米饭和面条的“恶毒阴谋”，坚定守护属于侦探与博士胡椒的尊严。"
        ),
        "segments": [
            {
                "emotion": "tired_lazy",
                "pause_sec": 0.55,
                "text": (
                    "五月初めの夕方というのは、まったくもって油断ならない時間帯だ。"
                    "階下にある花丸ラーメンの店主が、ぼくの昼夜の区別を無理やり矯正しようと、いつも無茶な出前を送りつけてくるからだ。"
                    "しかも今日はよりによって、ぼくが一番苦手な米類――中華丼だと言うじゃないか。"
                    "この僕が、一分一秒を争う大切な仕事をしている最中だというのに、あの暴君はまったく理解しようとしない。"
                ),
            },
            {
                "emotion": "reasoning_analyze",
                "pause_sec": 0.50,
                "text": (
                    "その日のぼくは、サーバーのメンテナンス切り替え時刻を狙った高度な侵入作業の真っ最中だった。"
                    "冷房の強い風が吹き下ろす薄暗い寝室で、ベッドの上に腹ばいになり、黒髪を背中に流しながら猛烈な勢いでキーボードを叩き続ける。"
                    "そこへ、助手のナルミが「ご飯を持ってきたぞ」などと言いながら、のこのことトレイを抱えて入ってきやがった。"
                ),
            },
            {
                "emotion": "firm_creed",
                "pause_sec": 0.55,
                "text": (
                    "部屋に入ってくるなり、あいつは「服くらいちゃんと着て仕事しろよ」などと頓珍漢なことを言い出した。"
                    "画面から一瞬も目を離さずに、ぼくは即座に返してやった。"
                    "「今は忙しいんだ。電子信号は光速で回線を通る。それは宇宙が定めた絶対のルールだよ。物理定数は、ぼくが着替えるのを待ってはくれないんだ！」"
                ),
            },
            {
                "emotion": "casual_tease",
                "pause_sec": 0.50,
                "text": (
                    "だが、確かに機械だらけのこの部屋は一年中極寒だ。パジャマの裾から投げ出した素足が、冷気に晒されて少しばかり冷えてきたのも事実だった。"
                    "ベッドの足元の床には、脱ぎ捨てた服と一緒に真っ新な白いハイソックスが転がっている。"
                    "……なるほど、ちょうどいいところに、手が空いている便利な生き物が一人立っているじゃないか。"
                ),
            },
            {
                "emotion": "calm_command",
                "pause_sec": 0.50,
                "text": (
                    "「靴下を履かせてくれ！ぼくの手は塞がっているんだ！」"
                    "そう命じると、ナルミは「お、俺が履かせるのかよ」などと大袈裟に狼狽え始めた。"
                    "「他にこの部屋のどこに人間がいるというんだい？愚問はやめたまえ。"
                    "システムメンテナンスの切り替えは分秒を争うんだ。コンマ一秒の遅れが運命を分ける。まさか、ぼくに自分で靴下を履かせて、パソコンの操作はお前に口頭で指示しろとでも言うつもりか？作業効率を考えればありえないだろう！」"
                ),
            },
            {
                "emotion": "scold_tsukkomi",
                "pause_sec": 0.55,
                "text": (
                    "「ナルミ！ぐずぐずするな、早くしろ！」"
                    "ぼくが足をばたつかせて急かしてやると、助手は深くため息をついて、やっと思い腰を上げた。"
                    "何やらぶつぶつ言い訳しながら、まるで爆発物でも扱うかのように恐る恐る靴下を拾い上げ、妙に慎重な手つきでぼくの足に履かせていく。"
                    "……まったく、たかが靴下を履かせるだけで、どうしてそこまで大騒ぎできるのか理解に苦しむね。"
                ),
            },
            {
                "emotion": "calm_command",
                "pause_sec": 0.50,
                "text": (
                    "ようやくいつもの装備が整ったところで、ぼくはさらなる追撃を掛けておいた。"
                    "「ついでにその辺に散らばっているパジャマも洗濯に出しておいてくれたまえ。ぼくは今、コードの最終確認に入るところなんだ」"
                    "背中で何か変な間があった気もするが、探偵の助手たるもの、衣食住の管理まで完璧にこなして一人前というものだ。"
                ),
            },
            {
                "emotion": "scold_tsukkomi",
                "pause_sec": 0.55,
                "text": (
                    "そして忘れてはならないのが、トレイの上で湯気を立てているその中華丼だ。"
                    "ぼくはキーボードから手を離し、じろりと助手を見据えて言った。"
                    "「……だいたい、全部お前のせいなんだぞ！お前がここで見張っているせいで、あの店主が最近ぼくの注文を無視して、勝手に麺だのご飯だのを増量するようになったんだ！迷惑極まりない！」"
                ),
            },
            {
                "emotion": "proud_smug",
                "pause_sec": 0.30,
                "text": (
                    "急に「自分のせいかよ」と肩を落とすナルミを見て、ぼくはわずかに溜飲を下げた。"
                    "いいかい、よく覚えておきなさい。ぼくの身体を構成しているのは、無駄な炭水化物などではない。"
                    "二十三種類のフレーバーが生み出す至高の叡智、そう、ドクターペッパーだけなのだ！"
                    "……まあ、せっかく持ってきたんだ、今回は特別に二口だけ食べてやらないこともないけどね。"
                ),
            },
        ],
    },
    {
        "id": "story_03_water_tower_contract",
        "title": "屋上の給水塔と、消えない雇用契約",
        "subtitle": "天台水塔往事、空罐城墙与那通不会消失的雇佣契约",
        "zh_summary": (
            "改编自第一卷尾声的经典夜晚：一向嘴硬的紫苑寺有子以极其难得的沉静独白，"
            "回忆那个笨蛋助手把自己孤零零丢在学校天台水塔上的荒唐夜晚；她背对门扉、在床下用喝空的博士胡椒罐"
            "筑起两层防线，强撑着拒绝一切道歉。直到门外的声音小声试探那份“雇佣契约”是否还有效时，"
            "傲娇侦探才慌忙把空罐砸过去赶人——转身却在下一秒打去电话，用两项不容置疑的“业务命令”，"
            "亲手系住了这段笨拙却无比珍贵的羁绊。"
        ),
        "segments": [
            {
                "emotion": "deep_monologue",
                "pause_sec": 0.65,
                "text": (
                    "ニート探偵事務所の空気は、いつもと変わらず凍てつくように冷たかった。"
                    "ベッドの上でパジャマのまま、画面に向かってキーボードを叩き続けるぼくの背中を、無機質なエアコンの風が撫でていく。"
                    "……一ヶ月半ぶりだろうか。ドアの向こうから聞こえた聞き慣れた足音に気づいても、ぼくは決して振り返ろうとはしなかった。"
                ),
            },
            {
                "emotion": "deep_monologue",
                "pause_sec": 0.60,
                "text": (
                    "ベッドの下には、飲み干したドクターペッパーの空き缶が二段に積み上げられ、厚い城壁のようになっている。"
                    "こんなにも時間が過ぎたというのに、あの日、あいつがぼくを学校の屋上に置き去りにして走り去った夜の記憶は、まだ鮮明に残っていた。"
                    "……まったく、本当に仕様のない助手だよ。"
                ),
            },
            {
                "emotion": "scold_tsukkomi",
                "pause_sec": 0.55,
                "text": (
                    "「いいや、お前がぼくに謝る必要などないよ。ほんの些細なことさ」"
                    "キーボードを荒々しく叩きながら、ぼくはできるだけ冷淡な声を作って言い放った。"
                    "「あの日、屋上の給水塔の上に一人取り残されて、まるで廃棄された人工衛星のような二時間を体験したけれど、世界中どこを探してもお前が謝らなければならない理由など見当たらない。"
                    "階段を自力で降りられなかったのも、すべてはぼく個人の責任だからね」"
                ),
            },
            {
                "emotion": "firm_creed",
                "pause_sec": 0.55,
                "text": (
                    "どうしても謝りたいというなら、少佐にでも謝りに行けばいいんだ。"
                    "あの日、早朝からぼくの電話一本で呼び出され、日直の教師の目を盗んで給水塔まで迎えに来てくれたのは、他でもない少佐なんだからね。"
                    "……それなのに、後ろに立ったまま「それでも、置いて帰ったのは俺が悪かった」なんてしつこく食い下がってきやがる。"
                ),
            },
            {
                "emotion": "scold_tsukkomi",
                "pause_sec": 0.55,
                "text": (
                    "「謝らなくていいと言っているだろう！」"
                    "思わず語気が荒くなった自分自身に少しだけ腹が立った。"
                    "それなのにあいつは、「次は出かける時、ちゃんといつまでもそばにいるから」などと、聞き捨てならない言葉を口にしたんだ。"
                    "……っ！ぼくは思わず黒髪を跳ね上げて振り返り、カッと頬を熱くしながら叫んでしまった。"
                    "「そ、それはたまたまお前が近くにいたからに過ぎない！あたかもぼくがお前なしでは外にも出られないかのような言い方はよせ！」"
                ),
            },
            {
                "emotion": "deep_monologue",
                "pause_sec": 0.65,
                "text": (
                    "枕を振り回し、毛布を叩きつけて、ぼくは再びキーボードへと向き直った。"
                    "どうしてこんなにも、心の置きどころがわからなくなるんだろう。"
                    "真実の輪郭をどれだけ正確に掘り起こしたとしても、人間の心という不確定な変数だけは、どんな計算式でも解けはしない。"
                    "……やがて、沈黙を破るように、背中から消え入りそうな小さな声が聞こえてきた。"
                    "「……俺の雇用契約は、まだ有効かな？」"
                ),
            },
            {
                "emotion": "gentle_care",
                "pause_sec": 0.60,
                "text": (
                    "キーボードを叩く指が、ぴたりと止まった。"
                    "ゆっくりと振り返ると、ナルミはいつもの情けない顔のまま、それでも逃げずにまっすぐぼくを見つめていた。"
                    "……本当は、とっくに答えなど決まっていたくせに。"
                    "「もう終わったに決まっているだろう。結果的に、ぼくたちは本当の真相には辿り着けなかったのだから」"
                    "そう突き放しても、あいつは拙い屁理屈をこねて、「それでも、まだ助手なんだろ」と笑って見せやがった。"
                ),
            },
            {
                "emotion": "scold_tsukkomi",
                "pause_sec": 0.60,
                "text": (
                    "……ちっ、これだから馬鹿な小僧は困るんだ。"
                    "ぼくは手元にあったドクターペッパーの空き缶を思い切り投げつけてやった。鈍い金属音が部屋に響き渡る。"
                    "「バカ！出て行け！」"
                    "短い一喝に押されて、あいつは「いろいろと、ありがとう」なんて小さな声で言い残し、そのままドアの向こうへ消えていった。"
                ),
            },
            {
                "emotion": "calm_command",
                "pause_sec": 0.55,
                "text": (
                    "ドアが閉まって数分後、階下の非常階段の方へ降りていったであろう助手の携帯を、ぼくは迷わず鳴らした。"
                    "「最初から業務命令が二つある」"
                    "通話口に出たあいつの息遣いを確かめて、ぼくはいつもの調子を取り戻す。"
                    "「一つ、この番号の着信音を『コロラド・ブルドッグ』に変えること。二つ、ドクターペッパーが切れた。大通りを右へまっすぐ行けばローソンがあるから、一ケース買ってきなさい」"
                ),
            },
            {
                "emotion": "proud_smug",
                "pause_sec": 0.30,
                "text": (
                    "電話の向こうで、涙混じりの情けない返事が聞こえた気がした。"
                    "……ふぅん、まったく手のかかる助手だね。"
                    "「勘違いするなよ。ぼくは許したわけじゃない。最初から怒ってなどいないし、お前が謝る必要もなかったんだ！"
                    "……領収書の宛名は、ニート探偵事務所にしておけよ」"
                    "ぼくはそう言い捨てて電話を切ると、ようやく少しだけ軽くなった心で、再びキーボードへと指を乗せた。"
                ),
            },
        ],
    },
]


def _unload_arena_port() -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request("http://127.0.0.1:8778/api/unload", data=b"", method="POST")
    try:
        with opener.open(req, timeout=4) as resp:
            print(f"[stories] 已通知试听擂台释放显存: HTTP {resp.status}", flush=True)
    except Exception:
        pass


def _trim_silence(wav: np.ndarray, sr: int, thresh_db: float = -45.0, keep_pad_sec: float = 0.08) -> np.ndarray:
    """裁去段首尾超过 keep_pad_sec 的多余静音，保留自然呼吸余韵。"""
    if wav.size == 0:
        return wav
    thresh = 10.0 ** (thresh_db / 20.0)
    idx = np.where(np.abs(wav) > thresh)[0]
    if idx.size == 0:
        return wav
    pad = int(sr * keep_pad_sec)
    start = max(0, int(idx[0]) - pad)
    end = min(len(wav), int(idx[-1]) + pad)
    return wav[start:end]


def _fade_edges(wav: np.ndarray, sr: int, fade_sec: float = 0.008) -> np.ndarray:
    n = min(int(sr * fade_sec), len(wav) // 4)
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _stitch_and_master(
    seg_paths: list[tuple[Path, float]],
    out_flac: Path,
    gain: float = 1.0,
    target_rms_db: float = -18.5,
) -> dict[str, Any]:
    """修剪静音、微淡入淡出拼接，并做防削波母带响度均衡。"""
    pieces: list[np.ndarray] = []
    sr_ref: int | None = None
    for idx, (p, pause_sec) in enumerate(seg_paths):
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        if sr_ref is None:
            sr_ref = int(sr)
        elif int(sr) != sr_ref:
            raise RuntimeError(f"采样率不一致: {p} ({sr} vs {sr_ref})")

        data = _trim_silence(data * gain, sr_ref)
        data = _fade_edges(data, sr_ref)
        pieces.append(data)
        if idx < len(seg_paths) - 1 and pause_sec > 0:
            pieces.append(np.zeros(int(sr_ref * pause_sec), dtype=np.float32))

    assert sr_ref is not None
    full = np.concatenate(pieces, axis=0)

    # 基于有效语音帧计算 RMS 并轻度均衡，严格限制峰值 <= -1.2 dBFS
    active = full[np.abs(full) > 0.005]
    if active.size > 0:
        cur_rms = float(np.sqrt(np.mean(active * active)))
        target_rms = 10.0 ** (target_rms_db / 20.0)
        scale = target_rms / max(cur_rms, 1e-6)
        peak = float(np.max(np.abs(full)))
        max_peak = 10.0 ** (-1.2 / 20.0)  # ~0.871
        if peak * scale > max_peak:
            scale = max_peak / max(peak, 1e-6)
        full = np.clip(full * scale, -0.99, 0.99)

    out_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_flac), full, sr_ref, format="FLAC", subtype="PCM_16")
    final_peak = float(np.max(np.abs(full))) if full.size else 0.0
    return {
        "sample_rate": sr_ref,
        "duration_sec": round(len(full) / float(sr_ref), 2),
        "peak_dbfs": round(20.0 * np.log10(max(final_peak, 1e-6)), 2),
        "size_mb": round(out_flac.stat().st_size / 1048576, 2),
    }


def _check_texts() -> None:
    for st in NOVEL_STORIES:
        full_text = "".join(s["text"] for s in st["segments"])
        char_len = len(full_text)
        print(f"[check] {st['id']} | segments={len(st['segments'])} | chars={char_len} | {st['title']}")
        if not (1000 <= char_len <= 2000):
            raise ValueError(f"{st['id']} 字数不在 1000~2000 区间: {char_len}")
        for idx, seg in enumerate(st["segments"], 1):
            if any(ch.isascii() and ch.isalnum() for ch in seg["text"]):
                raise ValueError(f"{st['id']} 第 {idx} 段包含 ASCII 字母或数字，请转假名/汉字: {seg['text']}")


def build_all_stories(clean_tmp: bool = True) -> list[dict[str, Any]]:
    _check_texts()
    _unload_arena_port()
    STORIES_DIR.mkdir(parents=True, exist_ok=True)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)

    director = AstralRagDirector(V6_RAG_DIR)
    if not director.is_ready:
        raise RuntimeError(f"未找到 V6.0 RAG 参考库: {V6_RAG_DIR}")

    tts = TtsEngine(ROOT_DIR)
    tts.outputs_dir = TMP_ROOT / "_engine_out"
    tts.outputs_dir.mkdir(parents=True, exist_ok=True)

    models = tts.discover_models()
    gsv_48k = next((m for m in models if "v6_astral_omni_48k" in m.get("rel_path", "")), None)
    sbv2_m = next((m for m in models if m.get("name") == "shionji_yuko_e26_s1500"), None)
    if not gsv_48k or not sbv2_m:
        raise RuntimeError("未发现 V6.0 48kHz 或 SBV2 e26_s1500 模型")

    story_records: list[dict[str, Any]] = []
    seg_meta_by_story: dict[str, list[dict[str, Any]]] = {}

    v6_refs_dir = ROOT_DIR / "runs" / "v6_astral_symphony" / "artifacts" / "refs"
    try:
        # 1. 先运行全部 V6.0 48kHz Bo3 段落合成（避免频繁切换显存）
        print("[stories] 阶段 1/2：运行 V6.0 Astral Omni 48kHz (分段 RAG-178 + Bo3)...", flush=True)
        for st in NOVEL_STORIES:
            sid = st["id"]
            st_dir = TMP_ROOT / sid / "v6_48k"
            st_dir.mkdir(parents=True, exist_ok=True)
            seg_rows: list[dict[str, Any]] = []
            seg_paths: list[tuple[Path, float]] = []

            for idx, seg in enumerate(st["segments"], 1):
                seg_wav = st_dir / f"seg_{idx:02d}.wav"
                sel = director.select_local(text=seg["text"], style=seg["emotion"])
                assert sel is not None
                if not seg_wav.is_file():
                    res = tts.synthesize({
                        "text": seg["text"],
                        "model_id": gsv_48k["id"],
                        "style": "Astral_RAG_Local",
                        "speed": 1.0,
                        "best_of": 3,
                        "explicit_ref_wav": sel.wav,
                    })
                    shutil.move(res["wav_path"], seg_wav)
                    bo3 = res.get("bo3_scores") or []
                    best_sim = max(
                        (float(x["speaker_sim"]) for x in bo3 if isinstance(x.get("speaker_sim"), (int, float))),
                        default=0.0,
                    )
                else:
                    best_sim = float(tts._score_wav_against_refs(seg_wav, v6_refs_dir) or 0.0)

                seg_paths.append((seg_wav, float(seg["pause_sec"])))
                seg_rows.append({
                    "index": idx,
                    "emotion": seg["emotion"],
                    "text": seg["text"],
                    "rag_wav": sel.wav,
                    "rag_style_zh": sel.style_zh,
                    "bo3_best_sim": round(best_sim, 4) if best_sim > 0 else None,
                })
                print(f"  [V6-48k] {sid} seg {idx}/{len(st['segments'])} | ref={sel.wav}({sel.style_zh}) sim={best_sim:.4f}", flush=True)

            out_v6 = STORIES_DIR / f"{sid}_v6_48k.flac"
            master_v6 = _stitch_and_master(seg_paths, out_v6, gain=1.0)
            sims = [r["bo3_best_sim"] for r in seg_rows if r["bo3_best_sim"]]
            seg_meta_by_story[sid] = seg_rows
            story_records.append({
                "id": sid,
                "title": st["title"],
                "subtitle": st["subtitle"],
                "zh_summary": st["zh_summary"],
                "char_count": sum(len(s["text"]) for s in st["segments"]),
                "segment_count": len(st["segments"]),
                "full_text": "\n\n".join(s["text"] for s in st["segments"]),
                "avg_bo3_sim": round(sum(sims) / len(sims), 4) if sims else None,
                "v6_48k": {
                    "rel_path": f"stories/{out_v6.name}",
                    **master_v6,
                },
                "segments": seg_rows,
            })

        # 2. 切换 SBV2 JP-Extra 运行对比长篇音频
        print("[stories] 阶段 2/2：运行 SBV2 JP-Extra 44.1kHz 长篇对照合成...", flush=True)
        for rec, st in zip(story_records, NOVEL_STORIES):
            sid = st["id"]
            st_dir = TMP_ROOT / sid / "sbv2_44k"
            st_dir.mkdir(parents=True, exist_ok=True)
            seg_paths_sb: list[tuple[Path, float]] = []

            for idx, seg in enumerate(st["segments"], 1):
                seg_wav = st_dir / f"seg_{idx:02d}.wav"
                if not seg_wav.is_file():
                    res_sb = tts.synthesize({
                        "text": seg["text"],
                        "model_id": sbv2_m["id"],
                        "style": "Neutral",
                        "speed": 1.0,
                        "best_of": 1,
                    })
                    shutil.move(res_sb["wav_path"], seg_wav)
                seg_paths_sb.append((seg_wav, float(seg["pause_sec"])))
                print(f"  [SBV2]   {sid} seg {idx}/{len(st['segments'])}", flush=True)

            out_sb = STORIES_DIR / f"{sid}_sbv2_44k.flac"
            master_sb = _stitch_and_master(seg_paths_sb, out_sb, gain=0.8414)
            rec["sbv2_44k"] = {
                "rel_path": f"stories/{out_sb.name}",
                **master_sb,
            }
    finally:
        tts.unload()
        tts.close()

    # 3. 写入 stories_manifest.json 并合并更新 showcase_manifest.json，同步至 hf_space
    (STORIES_DIR / "stories_manifest.json").write_text(
        json.dumps(story_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    showcase_manifest_path = SHOWCASE_DIR / "showcase_manifest.json"
    showcase_manifest = json.loads(showcase_manifest_path.read_text(encoding="utf-8"))
    showcase_manifest["stories"] = story_records
    showcase_manifest_path.write_text(
        json.dumps(showcase_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if HF_STORIES_DIR.exists():
        shutil.rmtree(HF_STORIES_DIR)
    shutil.copytree(STORIES_DIR, HF_STORIES_DIR)
    shutil.copy2(showcase_manifest_path, HF_SHOWCASE_DIR / "showcase_manifest.json")

    if clean_tmp:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    print("[stories] 全部 3 篇第一人称有声剧合成与同步完毕！", flush=True)
    for r in story_records:
        print(
            f"  - {r['id']}: {r['char_count']}字 | V6={r['v6_48k']['duration_sec']}s "
            f"({r['v6_48k']['size_mb']}MB, avg_sim={r['avg_bo3_sim']}) | "
            f"SBV2={r['sbv2_44k']['duration_sec']}s ({r['sbv2_44k']['size_mb']}MB)",
            flush=True,
        )
    return story_records


def main() -> None:
    parser = argparse.ArgumentParser(description="构建紫苑寺有子第一人称长篇有声剧")
    parser.add_argument("--check-only", action="store_true", help="仅校验剧本字数与字符规范")
    parser.add_argument("--keep-tmp", action="store_true", help="保留分段临时 WAV 缓存")
    args = parser.parse_args()

    if args.check_only:
        _check_texts()
        return
    build_all_stories(clean_tmp=not args.keep_tmp)


if __name__ == "__main__":
    main()
