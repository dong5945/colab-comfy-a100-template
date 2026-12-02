# Google Colab A100 ComfyUI & MiniMax-H3 Template

Google Colab 上で **A100 GPU (40GB VRAM)** を利用し、**ComfyUI 最新版** と最新の動画・音声統合生成モデル **MiniMax-H3 (Hailuo)** をワンクリックで動かすための実証・実行用テンプレートです。

Google One AI Premium / Google AI Pro 等のプランで付与される月間 200 Compute Units (CU) のリソース枠を活用し、誰でもコスト効率良く高品質な動画生成を試すことができます。

[![Open In Colab (A100)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dong5945/colab-comfy-a100-template/blob/main/colab_comfy_minimax_h3_a100.ipynb)
[![Open In Colab (T4 16GB)](https://img.shields.io/badge/Colab-T4%2016GB%20Edition-orange?logo=googlecolab)](https://colab.research.google.com/github/dong5945/colab-comfy-a100-template/blob/main/colab_comfy_minimax_h3_t4.ipynb)
[![Zenn Article](https://img.shields.io/badge/Zenn-%E8%A7%A3%E8%AA%AC%E8%A8%98%E4%BA%8B%E3%81%AF%E3%81%93%E3%81%A1%E3%82%89-blue?logo=zenn)](https://zenn.dev/grand2/articles/ddba80ba400f6f)

---

## 🆕 T4 (16GB VRAM / 免费版 Colab) 适配版说明

新增 [`colab_comfy_minimax_h3_t4.ipynb`](colab_comfy_minimax_h3_t4.ipynb)，专为 **NVIDIA T4 (16GB VRAM)** 适配：
- **GGUF 量化小模型**：
  - **视频生成**（`unsloth/MiniMax-H3-GGUF`）：`minimax_h3_fl2va_pruned-Q4_K.gguf`（11.42 GB，可选 `Q3_K` / `Q2_K`）、`qwen3vl_32b_minimax_h3-Q2_K_M.gguf`（13.10 GB）、`minimax_h3_video_vae_int8_convrot.safetensors`（2.81 GB）及 Turbo LoRA（4-step / 8-step）
  - **文生图**（`LSDJesus/MiniMax-H3-Image-GGUF` & `Comfy-Org/MiniMax-H3-Image`）：`minimax_h3_image_pruned_Q4_K_imat.gguf`（12.55 GB，可选 `Q3_K_imat` / `Q2_K_mix_imat`）、轻量 `qwen3.5_9b_w4a8_gptq.safetensors`（7.34 GB）、`minimax_h3_image_vae_fp16.safetensors`（1.17 GB）
- **低显存与架构兼容**：自动安装 `ComfyUI-GGUF`，启动参数改为 `--lowvram --force-fp16`（避开 T4 Turing 架构不支持原生 BF16/FP4 的问题）。
- **API 脚本**：[`client.py`](client.py) 新增 `create_minimax_t2v_gguf_prompt()`（视频）与 `create_minimax_t2i_gguf_prompt()`（文生图）。

> 📖 **詳細な解説・検証記事 (Zenn)**:  
> [Google AI Pro(2,900円)に課金するとA100 40GBがColab経由で毎月37時間分使える話](https://zenn.dev/grand2/articles/ddba80ba400f6f)

<p align="center">
  <img src="kenmou_true.webp" alt="Kenmou-kun celebrating A100 video generation" width="600" />
  <br>
  <em>( ´ん` )「Google AI Proの無料CU枠でA100動いて動画生成できたあああああ！」</em>
</p>

---

## 🌟 主な特徴

- **Colab A100 (40GB VRAM) 最適化**
  - 高精度な動画生成モデル MiniMax-H3（および Qwen3-VL テキストエンコーダー、Audio/Video VAE）をVRAM不足なく安定ロード。
- **最新 ComfyUI ネイティブ対応**
  - ComfyUI v0.3.0+ のネイティブ MiniMax-H3 ノードをサポート。
  - ComfyUI-Manager を同梱。
- **Cloudflare Tunnel による無料・即時 WebUI 接続**
  - ngrok のトークン取得等の煩わしい初期設定が不要。
  - 実行すると `trycloudflare.com` のセキュアな一時 URL が自動発行され、ブラウザからワンクリックで ComfyUI に接続可能。
- **Google Drive 完全永続化 (モデルキャッシュ & 出力動画)**
  - 初回ダウンロードしたモデル（約20GB）を `MyDrive/ComfyUI_Models/` に自動キャッシュ（2回目以降の待ち時間 0 秒）。
  - 生成された動画・画像は **`MyDrive/ComfyUI_Outputs/` にリアルタイムで自動保存**。Colab インスタンスが切断・終了しても成果物が消えません。
- **🚀 Turbo LoRA 最適化スタック（本命・推奨）**
  - **`lightx2v/Minimax-h3-Turbo` (8-Step 蒸留)** を自動ダウンロード。
  - 通常 25 ステップ（約 30 分）かかる動画生成を、**わずか 6〜8 ステップ（約 6〜8 分・所要時間 1/4）** で完了。月間 200 CU 枠での大量検証が可能に。
- **SageAttention & TeaCache 高速化対応**
  - A100 の Tensor Core をフル活用する SageAttention と、反復スキップを行う TeaCache をワンクリック導入。
- **CUDA 12.8 / 13.0 互換対応**
  - Colab の最新ドライバ（CUDA 13.0 表示）と PyTorch cu128 の警告を整理し、Triton / SageAttention カーネルを安定動作。
- **モデル自動ダウンロード**
  - Hugging Face (`Comfy-Org/MiniMax-H3`) から推奨される量子化/高効率モデル (`int8_convrot`) を自動ダウンロード。

---

## 🚀 クイックスタート

1. 上の **[Open In Colab]** バッジをクリックしてノートブックを開きます。
2. Colab の上部メニューから **「ランタイム」 > 「ランタイムのタイプを変更」** を開き、ハードウェア アクセラレータで **「A100 GPU」** を選択します。
3. セルを上から順に実行します (`Shift + Enter` または「すべてのセルを実行」)。
4. Step 4 の出力欄に表示される `https://xxxx.trycloudflare.com` をクリックして ComfyUI を開きます。

---

## 🎨 MiniMax-H3 ワークフローの実行方法

1. ComfyUI 画面内のメニューから **「Templates」** (ワークフロー一覧) を選択。
2. **「Video」** カテゴリ内の **MiniMax H3 Text-to-Video** または **Image-to-Video** を読み込みます。
3. 本ノートブックでダウンロードした以下の各モデルが自動認識されます：
   - **Diffusion Model**: `minimax_h3_fl2va_pruned_int8_convrot.safetensors`
   - **Text Encoder**: `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
   - **Video VAE**: `minimax_h3_video_vae_fp16.safetensors`
   - **Audio VAE**: `minimax_h3_audio_vae_fp32.safetensors`
4. プロンプトを入力して **「Queue Prompt」** を押せば、動画とステレオ音声が同時に生成されます。

---

## ⏱️ Compute Units (CU) 付与と消費のエビデンス

### 1. Google AI Pro プランでの 200 CU 付与について
- **提供開始時期**: 2026年9月下旬より、Google AIプラン（Google AI Pro等、月額約20ドル帯）の有料サブスクライバー向けに、**月間 200 Compute Units (CU)** の Colab 特典が正式にバンドル提供開始されました。
- **適用条件**:
  - 有料の Google AI プラン契約中の Google アカウントに対して自動適用されます。
  - 通常の Google One ストレージ専用プランや、無料トライアル期間中は付与対象外です。
  - Colab 画面右上のリソースパネルや、設定メニュー（`Settings` > `Subscription`）から「200 units」が付与されていることを確認できます。

### 2. A100 GPU インスタンスの CU 消費レート
Google Colab の動的リソース消費レート（実測値・目安）は以下の通りです：
- **A100 標準インスタンス (Standard RAM)**: 約 **5.37 CU / 時間**
- **A100 ハイメモリ (High-RAM)**: 約 **7.52 CU / 時間**
  *(※需給やインスタンス種別により約 5〜13 CU/時 の間で推移します)*

### 3. 月間 200 CU で可能な稼働時間
- **標準 A100 (~5.37 CU/h)**: 月間 **約 37 時間** 稼働可能
- **ハイメモリ A100 (~7.52 CU/h)**: 月間 **約 26 時間** 稼働可能
- MiniMax-H3 での 5秒〜10秒 の動画生成（1回あたり数分）であれば、**月間数百本以上の動画生成検証**が十分カバーできる計算になります。

### 4. Compute Units (CU) の残高確認方法
- **画面上のリソースバー**: ノートブック右上の「RAM / ディスク」表示をクリックすると、現在の「消費レート (CU/時)」と「残りCU残高」がリアルタイム表示されます。
- **アカウント設定画面**: Colab のメニュー `設定` > `サブスクリプション` または [Colab サブスクリプション管理ページ](https://colab.research.google.com/signup) を開くと、「現在、〇〇 ユニット」と有効期限（付与後90日間）が確認できます。

---

## ⚠️ シャットダウンとアイドル切断の仕組み（CUの無駄遣い防止）

Google Colab インスタンス（A100）が切断・停止されるタイミングと条件は以下の通りです。

| 切断トリガー | 停止条件 / 目安時間 | 詳細と対策 |
| :--- | :--- | :--- |
| **① アイドルタイムアウト (Idle Timeout)** | **約 90 分** | ブラウザの Colab タブを閉じた場合や、ブラウザでの操作が完全に途絶えた状態で放置された場合に自動終了します。<br>※注意: Step 4 のようにセルが実行中のままだと、ブラウザを開いている限りアイドル判定にならず CU を消費し続けます。 |
| **② 最長連続実行時間 (Max Lifetime)** | **最長 12 時間**（上位プランで24時間） | 処理が動き続けていても、Colab 側の制約で最長12時間程度で強制リセットされます。 |
| **③ Compute Units の枯渇** | **残高 0 になった瞬間** | CU 残高がゼロになると即座に GPU 割り当てが解除されます。 |
| **④ 手動 / プログラム終了** | **即時** | セッション完了後、以下の方法で明示的に停止するのが最も安全です。 |

### 🛑 【最重要・確実度100%】課金（CU消費）を確実に止める手順
検証や生成が終わったら、セルを実行しようとせず **Colab メニューから直接切断** してください：

1. Colab 画面上部メニューの **「ランタイム」** をクリック
2. **「ランタイムの接続を解除して削除」** を選択（確認で「はい」）

> 💡 **なぜこれが一番確実なのか？**:  
> セルが実行中（Step 4稼働中）であったり、Python カーネルがフリーズしていても、Google Cloud の仮想マシン管理基盤（ハイパーバイザ）が直接 A100 インスタンスを破棄するため、**1秒のタイムラグもなく 100% 確実に課金メーターがストップ** します。成果物（動画）は Google Drive（`MyDrive/ComfyUI_Outputs/`）にリアルタイム保存されているため、切断しても安全です。

---

## 🤖 エージェント統合・API 呼び出し (Headless / API Bridge)

「ユーザーが Colab の画面を手動で操作しなくても、AI エージェントがこのリポジトリを読んで自動で動画生成を行える」構成をサポートしています。

### 1. Python SDK / Client 経由でエージェントから呼ぶ ([`client.py`](file:///C:/lib/github/kjranyone/colab-comfy-a100-template/client.py))
Colab で起動した Cloudflare Tunnel URL を渡すだけで、エージェントがプログラムから MiniMax-H3 を呼び出し、動画の生成待機と URL 取得までを自動化できます。

```python
from client import ComfyUIColabClient, create_minimax_t2v_prompt

# Tunnel URL を指定
client = ComfyUIColabClient(base_url="https://xxxx.trycloudflare.com")

# プロンプト定義
prompt = create_minimax_t2v_prompt(
    positive_prompt="Cyberpunk robot walking in rain, cinematic lighting, 4k",
    frames=121
)

# ジョブの投入と完了待ち
prompt_id = client.queue_prompt(prompt)
outputs = client.wait_for_completion(prompt_id)
print("Generated video:", outputs)
```

### 2. ブラウザ自動化（Browser Agent）による完全自律起動
Playwright などのブラウザエージェントを用いることで、Colab の立ち上げからトンネル URL の抽出までを完全無人化できます：
1. エージェントが Colab URL（[Open In Colab](https://colab.research.google.com/github/kjranyone/colab-comfy-a100-template/blob/main/colab_comfy_minimax_h3_a100.ipynb)）にブラウザでアクセス。
2. ランタイムタイプを「A100 GPU」に切り替えて「すべてのセルを実行」。
3. Step 4 の出力から `trycloudflare.com` URL を抽出し、以降は API で自律制御。

※ 詳細は [skills/colab-comfy-agent/SKILL.md](file:///C:/lib/github/kjranyone/colab-comfy-a100-template/skills/colab-comfy-agent/SKILL.md) を参照してください。

---

## 📜 ライセンス・利用規約
- MiniMax-H3 モデルは [MiniMax H3 Community License](https://huggingface.co/Comfy-Org/MiniMax-H3) に従います。
- ComfyUI は [GPL-3.0 License](https://github.com/comfyanonymous/ComfyUI/blob/master/LICENSE) です。
