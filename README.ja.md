<div align="center">

<a href="https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio">
  <img src="docs/assets/hero_banner_studio.png" width="100%" alt="YukoShionji Studio" />
</a>

<br />

<h1>YukoShionji Studio</h1>

<p>
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <strong>日本語</strong>
</p>

<p>
  <strong>話数全体タイムライン EDL 方式 日本語キャラクター音声データセット工房 · V6.0 Astral Symphony 高精細 TTS 統合スイート</strong><br />
  <em>"It's the only NEET thing to do." — 『神様のメモ帳』紫苑寺有子（アリス / CV: 小倉唯）検証プロジェクト</em>
</p>

<p>
  <a href="https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio"><img src="https://img.shields.io/badge/Space-Voice%20Studio-0284c7?style=flat-square&labelColor=0d1117" alt="Voice Studio" /></a>
  <a href="https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb"><img src="https://img.shields.io/badge/Colab-T4%20GPU%20Inference-1e293b?style=flat-square&labelColor=0d1117" alt="Open In Colab" /></a>
  <a href="https://huggingface.co/DivinationHW/YukoShionji-TTS-v6"><img src="https://img.shields.io/badge/Model-V6.0%20Weights-1e293b?style=flat-square&labelColor=0d1117" alt="HF Model" /></a>
  <a href="https://huggingface.co/datasets/DivinationHW/YukoShionji-Dataset-48k"><img src="https://img.shields.io/badge/Dataset-48kHz%20446%20Clips-1e293b?style=flat-square&labelColor=0d1117" alt="HF Dataset" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20(Code)-334155?style=flat-square&labelColor=0d1117" alt="MIT License" /></a>
</p>

<p>
  <a href="#公開リソース一覧">公開リンク</a> ·
  <a href="#4世代の進化と客観評価スコア">進化スコア</a> ·
  <a href="#主要エンジニアリングモジュール">設計概要</a> ·
  <a href="#クイックスタート">使い方</a> ·
  <a href="#リポジトリ構成">構成</a> ·
  <a href="#ライセンスおよび非商用利用規約">利用規約</a>
</p>

</div>

---

**YukoShionji Studio** は、**Timeline-First EDL**（48 kHz 3層サンプル同期マスタースタック + 2段階適応型ロスレス BGM 物理キャンセル）により高純度な単一話者日本語アニメ音声コーパスを構築し、**GPT-SoVITS v2ProPlus / Style-Bert-VITS2 JP-Extra** の学習、**Model Soup**、**ローカル 178発話 RAG ディレクター (`<1 ms`)**、**40候補ブラインド評価アリーナ**、**48 kHz 帯域拡張 (`YukoHiFiBWE`)** までを一貫して提供する Windows / Python 統合ワークステーションです。

---

## 公開リソース一覧

| リソース | URL | 主な内容 | ライセンス |
| :--- | :--- | :--- | :---: |
| **オンライン試聴スタジオ** | [DivinationHW/YukoShionji-Voice-Studio](https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio) | 待機ゼロ即再生：13分超の一人称小説朗読劇、感情別デモ 10種、7世代ブラインド比較 | `CC-BY-NC-4.0` |
| **無料 GPU リアルタイム推論** | [Google Colab T4 Notebook](https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb) | V6.0 48kHz BWE + SBV2 デュアルエンジン Gradio UI（1文 1〜2秒で生成） | `MIT / NC` |
| **モデル重みリポジトリ** | [DivinationHW/YukoShionji-TTS-v6](https://huggingface.co/DivinationHW/YukoShionji-TTS-v6) | S1/S2 Model Soup、0.36 MB 48kHz BWE、RAG-178、SBV2 JP-Extra | `CC-BY-NC-4.0` |
| **48kHz 高純度データセット** | [DivinationHW/YukoShionji-Dataset-48k](https://huggingface.co/datasets/DivinationHW/YukoShionji-Dataset-48k) | Full (446) / Elite (320) / Ultra-Pure (256) 3階層ロスレス FLAC | `CC-BY-NC-4.0` |
| **HuggingFace コレクション** | [HF Voice Studio Collection](https://huggingface.co/collections/DivinationHW/yukoshionji-voice-studio-6b082870fb2a92e3d0e4a0c5) | モデル・データセット・試聴 Space の公式アーカイブ一覧 | `—` |
| **技術解説ドキュメント** | [技術レポート](docs/technical-report.md) · [アーキテクチャ](docs/architecture.md) · [学習メモ](docs/tts-training-memory.md) | EDL 設計、BGM 物理キャンセル、DPO カリキュラム微調整、Model Soup、BWE 仕様 | `MIT` |

---

## 4世代の進化と客観評価スコア

**初期ベースライン (43発話) → V4.0 SBV2 (`e26_s1500`) → V5.0 Crown → V6.0 Astral Symphony** の4世代・**全40候補**に対する標準8文ブラインド評価結果です。

| 評価指標 | 初期版 (43発話) | V4.0 SBV2 (`e26_s1500`) | V5.0 Crown | V6.0 Astral Symphony (最新) |
| :--- | :---: | :---: | :---: | :---: |
| **VoxBlink2 平均話者類似度** | 0.8483 | 0.9042 | 0.9237 / Bo3 0.9295 | **0.9266** / 48k BWE **0.9261** (RAG Bo3: **0.9292**) |
| **最低文の話者類似度 (下限)** | 0.8448 | 0.8359 | 0.9029 / Bo3 0.9121 | **0.9174** |
| **OpenJTalk `Kana CER`** | — | 0.0209 | 0.0161 | **0.0069** *(全40候補中最小)* |
| **出力サンプルレート・空気感** | 44.1 kHz | 44.1 kHz (-34.2 dB) | 32 kHz (16kHz 遮断) | **48 kHz マスター** (-39.1 dB, HF-LSD 53.9% 低減) |
| **クリッピング発生数** | 5 | 8 *(-1.5 dB 調整で 0)* | 0 | **0** |

<div align="center">
  <img src="docs/assets/evolution_chart.png" width="96%" alt="V4.0からV6.0への客観評価推移グラフ" />
  <p><sub>図 1：全40候補のブラインド評価における VoxBlink2 話者類似度と OpenJTalk Kana CER の推移</sub></p>
  <br />
  <img src="docs/assets/bwe_spectrogram_compare.png" width="96%" alt="32kHz遮断と48kHz YukoHiFiBWEのスペクトログラム比較" />
  <p><sub>図 2：32 kHz ブリックウォール遮断（左）と 88K パラメータ YukoHiFiBWE による 48 kHz 拡張（右）</sub></p>
</div>

---

## 主要エンジニアリングモジュール

| モジュール | 技術的特徴 | ソースコード |
| :--- | :--- | :--- |
| **Timeline-First EDL 工房** | 大量の断片 WAV キャッシュを廃し、48 kHz 全話マスタースタックへのサンプル位置区間 `[start_sample, end_sample]` で非破壊管理。`raw` 原音 / `vocal` RoFormer ボーカル / `ost_clean` **2段階適応型 OST 物理キャンセル** の3層を 1:1 同期し、自作 60fps Canvas 波形ビューと 540p 短 GOP プロキシ動画上で `1 / 2 / 3` キーにより瞬時に聴き比べ可能。 | [app/dsp/](app/dsp/) · [frontend/](frontend/) |
| **`YukoHiFiBWE` 48kHz ゼロドリフト拡張** | **88,081 パラメータ**（0.36 MB）の軽量 1D ConvNeXt 残差構造に **385タップ Kaiser 線形位相ハイパス FIR**（`<=14.5 kHz` 阻止帯域減衰 `-99.8 dB`）と無音エンベロープゲートを結合。低域の話者性と明瞭度を物理的に固定したまま、`15.6〜24.0 kHz` の繊細な空気感のみを再生成。 | [app/dsp/hifi_bwe.py](app/dsp/hifi_bwe.py) |
| **`<1 ms` ローカル RAG-178 ディレクター** | 178発話の高純度音声インデックスと 10種の感情プライア、日本語 2-gram 共起、文末記号、最適発話長ウィンドウを組み合わせ、完全オフライン `<1 ms` で最適な参照音声を自動選定。任意で `OPENAI_API_KEY` 互換 API による息継ぎ句読点調整も利用可能。 | [app/engines/rag_director.py](app/engines/rag_director.py) |
| **40候補アリーナ・統合評価系** | VoxBlink2 話者類似度、Faster-Whisper large-v3 日本語認識、OpenJTalk 読みカナ CER、リアルタイム Best-of-3 リランキングを一元実行。 | [scripts/serve_tts_arena.py](scripts/serve_tts_arena.py) · [scripts/eval_tts_candidates.py](scripts/eval_tts_candidates.py) |

---

## クイックスタート

### 方法 1：Google Colab 無料 T4 GPU でオンライン合成

[YukoShionji_V6_Inference_Colab.ipynb](https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb) を開き、先頭 2 つのセルを実行するだけで自動的に重みを取得し、**V6.0 48kHz BWE + SBV2 デュアルエンジン Gradio Web UI** が起動します。

### 方法 2：独立 CLI スクリプトによる 3 行ローカル推論

HuggingFace からモデル重みを取得後、[scripts/infer_standalone.py](scripts/infer_standalone.py) 単体で音声生成を実行できます。

```bash
# モデル重みのダウンロード
hf download DivinationHW/YukoShionji-TTS-v6 --local-dir ./hf_model

# 1) V6.0 Astral Symphony（48kHz YukoHiFiBWE + ローカル RAG-178 自動選定）
python scripts/infer_standalone.py \
  --engine gsv \
  --model-dir ./hf_model/v6_astral_symphony \
  --gsv-repo ./GPT-SoVITS \
  --text "私はアリス。ニート探偵だよ。よろしくね、ナルミ。" \
  --style Astral_RAG_Local \
  --out output_v6_48k.wav

# 2) Style-Bert-VITS2 JP-Extra（CPU 高速動作、-1.5 dB クリッピング防止済み）
python scripts/infer_standalone.py \
  --engine sbv2 \
  --model-dir ./hf_model/v4_sbv2_jp_extra \
  --text "ちょっと！勝手に部屋に入ってこないでって言ってるでしょ！" \
  --out output_sbv2.wav
```

### 方法 3：Windows フル EDL データセット工房の起動

```powershell
# 1. Python / FFmpeg / CUDA / ローカル推論モデルの環境診断
.\studio.bat diag

# 2. 完全分離回帰テストの実行 (本番 data/workspace/studio.db には一切触れません)
$tmp = "$env:TEMP\yuko-v4-pytest"
.\.venv\Scripts\python.exe -m pytest tests -v --basetemp=$tmp
Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue

# 3. 工房本体 (http://127.0.0.1:8770) または試聴アリーナ (http://127.0.0.1:8778) を起動
.\studio.bat
.\audition_web.bat
```

> **クラウド API 環境変数（任意）**: LLM による息継ぎ句読点調整や RAG インデックス再構築を行う場合のみ、標準環境変数 `OPENAI_API_KEY`、`OPENAI_BASE_URL`（既定 `https://api.openai.com/v1`）、`OPENAI_DIRECTOR_MODEL` を設定してください。未設定時は完全オフライン・`<1 ms` の `Astral_RAG_Local` が自動選択されます。

---

## リポジトリ構成

<details>
<summary>ディレクトリ構造と各スクリプトの役割を展開</summary>

```text
YukoShionji-Studio/
├── app/
│   ├── core/            # SQLite WAL Schema v4、ドメイン例外、V3->V4 非破壊マイグレータ
│   ├── store/           # Episodes / Clips (EDL) / References / Jobs リポジトリ
│   ├── media/           # FFmpeg 解析、540p 短 GOP プロキシ動画、波形ピラミッド、PCM ストリーム
│   ├── dsp/             # 2段階適応型 OST 物理キャンセル & YukoHiFiBWE 48kHz 帯域拡張
│   ├── engines/         # Silero VAD / VoxBlink2 / Whisper / RoFormer / GSV・SBV2 / RAG ディレクター
│   ├── services/        # ジョブスケジューラ、EDL スナップショット書き出し、字幕マッチング
│   └── routers/         # FastAPI REST ルートおよび Range ストリーミング API
├── frontend/            # React 19 + TS + Tailwind v4 + 自作 60fps Canvas/WebAudio スタジオ
├── launcher/            # .NET 8 トレイランチャープロジェクト
├── docs/                # アーキテクチャ仕様、技術レポート、学習メモ、ビジュアル素材
├── notebooks/           # Google Colab 無料 T4 GPU 推論ノートブック
├── scripts/
│   ├── infer_standalone.py         # 単体軽量 CLI 推論ツール (GSV V6.0 + BWE & SBV2)
│   ├── serve_tts_arena.py          # 全世代 TTS 比較試聴アリーナサーバー
│   ├── eval_tts_candidates.py      # VoxBlink2 + Whisper + Kana CER 統合ベンチマーク
│   ├── build_v6_model_soup.py      # 同一多様体パラメータ統合 (v2ProPlus ヘッダ保持対応)
│   ├── build_v6_rag_bank.py        # 178発話マルチ感情 RAG 参照バンク構築
│   ├── build_gsv_crown_dataset.py  # 無音谷・単語間ギャップに基づく句読点アラインメント構築
│   ├── colab_train_*.py            # クラウド学習・自動停止スクリプト
│   └── verify_sanitized.py         # 公開前機密情報ゼロリーク監査ゲート
└── tests/               # 完全分離 V4 回帰テストスイート (16/16 Passed)
```

</details>

---

## ライセンスおよび非商用利用規約

> [!IMPORTANT]
> **厳格な非商用・研究利用限定規約 (Strictly Non-Commercial & Research Use Only)**
> 1. 本リポジトリのツールソースコード、フロントエンド UI、DSP モジュール、学習・評価スクリプトは **[MIT License](LICENSE)** にて公開されています；
> 2. 本リポジトリには著作物であるアニメ本編映像、商用サントラ楽曲、元音声ファイルは**一切含まれていません**；
> 3. 関連公開されている学習済みモデル重みおよび音声コーパス（紫苑寺有子 / CV: 小倉唯）は **`CC-BY-NC-4.0`** のもとで提供され、**非商用の学術研究、音声合成技術検証、ファン技術交流のみに厳格に限定**されます；
> 4. いかなる商用利用、有償サービス組み込み、声優本人へのなりすまし、詐欺、法令・公序良俗に反するコンテンツ生成を**固く禁じます**。著作権者または所属事務所より削除要請があった場合は速やかに全関連資産を削除いたします。
