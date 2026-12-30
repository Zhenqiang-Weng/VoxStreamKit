# Qwen ASR StreamKit 使用指南

[返回项目首页](README.md) · [安装与权重](#安装与权重) · [流式上下文](#新音频怎样插进解码上下文) · [Python 接入](#接入-python-服务)

## 命令行示例

以下命令从仓库根目录运行。先按下文或首页的说明安装所选后端，下载原生 HF 权重。

~~~bash
# 本地中文录音，按 20 ms 一包回放，文件模式不等待真实时钟
.venv/bin/qwen-asr-streamkit examples/fleurs-cmn.wav

# Apple Silicon，500 ms 刷新，1 秒固化一次音频，解码器 8 位量化
.venv/bin/qwen-asr-streamkit --mic --backend mlx --mlx-bits 8 --chunk-ms 500 --window-chunks 2

# 观察每轮 token 和计算时间
.venv/bin/qwen-asr-streamkit examples/fleurs-cmn.wav --backend mlx --mlx-bits 8 \
  --chunk-ms 500 --window-chunks 2 --warmup --json

# 在同一份权重上切换运行设备
.venv/bin/qwen-asr-streamkit examples/fleurs-cmn.wav --backend torch --device mps
.venv/bin/qwen-asr-streamkit examples/fleurs-cmn.wav --backend torch --device cpu
~~~

麦克风模式会先加载并预热，看到 `Listening` 后开始说话。首次使用可能需要授予终端麦克风权限。按 Ctrl+C 停止采集并处理尾包。输入队列最多缓冲 5 秒，溢出会报错。麦克风音频不会自动保存。

文件输入只接受 16 kHz、16 位、单声道 PCM WAV。标准输入使用 `-`，接收无文件头的同规格小端 PCM。例如安装了 FFmpeg 时可以转换其他音频格式。

~~~bash
ffmpeg -v error -i recording.m4a -ac 1 -ar 16000 -f s16le - | .venv/bin/qwen-asr-streamkit - --json
~~~

## 200 ms 与 500 ms 实时模式

M4 上单路低延迟显示可用 200 ms。需要留出更多算力给其他程序时，将下面的参数换成 `--chunk-ms 500 --window-chunks 8`。两种模式都保持 4 秒编码窗口。正式确认仍会等待后续文字，界面应区分 `text` 和 `stable_text`。

~~~bash
.venv/bin/qwen-asr-streamkit --mic --backend mlx --mlx-bits 8 \
  --chunk-ms 200 --window-chunks 20 --segment-ms 24000 --overlap-ms 8000 \
  --encoder-cache exact --text-kv replay --json
~~~

[实时时钟测评与注意力丢弃实验](benchmarks/REALTIME.md)记录首字显示、首字不再变化、正式确认、字符错误和每次推理的排队时间。测试使用原速 PCM 回放。静音期间模型可能先显示“嗯”，当前没有在线语音活动检测。

在上面的 200 ms 命令中加入 `--commit-ms 1000`，可每秒检查一次能否确认文字，其间只更新预览。M4 上 16 段短句从开口到首字不再变化的中位数为 221 ms，正式确认中位数为 1452 ms。连续语音会出现超过 200 ms 的更新，详见[长语音 CER、句首延迟与逐轮超时分析](benchmarks/PREVIEW200.md)。

若需要更接近 1 秒刷新时的终稿，可以把预览和确认分开。下面的配置每 500 ms 更新 `text`，每 1000 ms 才尝试扩展 `stable_text`。两批连续录音上的归一化终稿都与 1 秒基线相同，但确认会变晚。详见[字错率复核与确认延迟](benchmarks/COMMIT.md)。

~~~bash
.venv/bin/qwen-asr-streamkit --mic --backend mlx --mlx-bits 8 \
  --chunk-ms 500 --window-chunks 8 --commit-ms 1000 \
  --segment-ms 24000 --overlap-ms 8000 --json
~~~

在上述命令后加 `--eviction attention --attention-coverage 0.90` 可试用按注意力选取重叠长度。保留区间以完整编码窗口为单位，以上配置可选 4 或 8 秒。仅在换窗时分析即将退役的解码器缓存，保留最近连续音频和对应文字。可用证据不足时保留整个重叠区间。`handoff` 会报告实际保留的窗口数、各窗口的注意力占比、决策原因和这一步的耗时。默认值 `fixed` 维持以前的固定重叠。

### 对齐音频和文本切点

开启重叠后可加 `--text-alignment attention`，Python 对应 `StreamConfig(text_alignment="attention", ...)`。它只调整下段在模型内隐藏的已确认文字，已显示的定稿不会撤回。默认 `lexical` 沿用临时字数估计。音频长度仍由 `--eviction` 决定。

例如 24 秒满窗、固定保留 8 秒时，6 个编码窗口各有 52 个投影音频 token。模型丢掉前 208 个，保留后 104 个。文本在原字数切点附近取最多 32 个预测位置，按各注意力头在保留区的概率做单调拟合。多数头支持后才移动切点，跨界的多字 token 尽量整体保留。切点证据不足、遇到明显的跨停顿分歧、超出已确认区间或偏移超过 3 个 token 时退回字数估计。两种策略都无法保证逐字时间对齐。

固定音频重叠时，MLX 在满窗预填充时暂存本路两个采样层的查询和键，换窗后释放。缺少可复用的行时重算，PyTorch 走重算路径。与 `--eviction attention` 联用时，两种决策共享一次末尾探测，若覆盖不到切点则退回字数估计。使用 `--json` 可查看 `handoff.alignment`。参见[实测及回退原因](benchmarks/ALIGNMENT.md)。

### 批量验证上一轮的句尾

用 `--draft-tokens 8` 可以在一次前向计算中检查上一轮未确认的最多 8 个 token。Python 使用 `StreamConfig(draft_tokens=8, ...)`。默认值 0 保留逐 token 解码。

~~~bash
.venv/bin/qwen-asr-streamkit --mic --backend mlx --mlx-bits 8 \
  --chunk-ms 200 --window-chunks 20 --commit-ms 1000 \
  --segment-ms 24000 --overlap-ms 8000 --draft-tokens 8 --json
~~~

模型在新音频和已确认文本后接上候选，利用因果注意力同时预测候选各位置和下一项。只接受从头连续匹配的 token。碰到分歧就裁掉未通过验证的 KV，用本轮预测继续生成。换窗清空候选，保留原来的确认周期。没有增加等待音频的时间，也不跳过任何预览。

MLX 和 PyTorch 都支持此模式。热词、末端重打分以及 `--text-kv shift` 使用各自的解码流程，会跳过候选验证。看 JSON 中的 `stats.draft_tokens` 和 `stats.accepted_tokens` 可分别得知送检数与通过数。`generated_tokens` 包含通过数。批量矩阵计算和逐个预测的舍入误差可能使接近并列的候选交换顺序，建议在实际音频上核对终稿。

### 动态回退与局部二次解码

在上面 200 ms 预览、1000 ms 确认的命令里加 `--adaptive-rollback` 可以单独试动态回退。换成 `--beam-size 2`、`3` 或 `4` 会同时开启动态回退和局部搜索。两项均默认关闭。Python 对应 `StreamConfig(adaptive_rollback=True, ...)` 或 `StreamConfig(beam_size=2, ...)`。

~~~bash
.venv/bin/qwen-asr-streamkit examples/fleurs-cmn.wav --backend mlx --mlx-bits 8 \
  --chunk-ms 200 --window-chunks 20 --commit-ms 1000 \
  --segment-ms 24000 --overlap-ms 8000 --draft-tokens 8 \
  --rollback-tokens 4 --beam-size 2 --json
~~~

每次确认时，先保留最后 4 个 token，再检查本次即将锁定的最后 4 个 token。遇到最近三轮中换过的 token，或前两个候选的对数概率差小于 2 的位置，就从最早符合条件的位置开始复核。动态回退单独使用时直接看本轮候选差距。启用 Beam 后，最多展开 3 个 token，再让每条候选路径给相同的后续最多 2 个 token 打分。比较等长路径的累计对数概率，保留原贪心结果作对照。只要该位置在最近三轮中改过，或者复核后的差距小于 1，就把确认点留在该位置之前。默认回退范围因此从 4 扩到最多 8 个 token。

回退只推迟新文字进入 `stable_text`，已经发布的部分保持不变。UTF-8 边界和可选的 `agreement` 策略可能让确认点更靠前。换窗清空预览历史。遇到不足一块的尾包会做最后一次复核并提交全部文字，刚好整块结束时直接提交最后一次输出。达到生成上限时跳过复核。

MLX 和 PyTorch 都按候选批量执行。使用 `--text-kv replay` 并保留至少一个可改 token。热词和 `--rescore` 使用单独的句尾评分流程，与这组实验参数互斥。`stats.extra_rollback` 表示本轮额外暂缓的 token 数，`beam_searched` 与 `beam_changed` 分别记录是否搜索、是否改写，`beam_ms` 只计搜索开销。`accepted_tokens` 在二次解码前统计。详见 [M4 上的长语音实测](benchmarks/BEAM.md)。

### 跨轮候选融合

`--fusion-rounds 3`、`4` 或 `5` 缓存最近 N 次音频更新的候选和原始对数概率，每次更新还包含当前轮的新预测。默认值 0 关闭融合。下面的例子每 200 ms 预览、每 1000 ms 检查确认点。只复核将要确认的文字，固定保留最后 4 个 token。

~~~bash
.venv/bin/qwen-asr-streamkit examples/fleurs-cmn.wav --backend mlx --mlx-bits 8 \
  --chunk-ms 200 --window-chunks 20 --commit-ms 1000 \
  --segment-ms 24000 --overlap-ms 8000 --draft-tokens 8 \
  --rollback-tokens 4 --fusion-rounds 4 --top-k 5 --json
~~~

Python 中使用 `StreamConfig(fusion_rounds=4, top_k=5, ...)`。`stream.tail_probabilities()` 可以查看最近一轮各位置的原始候选概率。每轮只缓存该轮生成的位置，概率按全词表归一化，前 K 项之和可以小于 1。已确认的前缀发生推进后，下一轮仍按段内绝对位置和完整 token 前缀对齐。换窗时清空历史。实时流的 `stream.last_fusion_decision` 提供最近一次更新的候选 ID、位置、融合得分增益及后文分差，未产生提案时返回 `None`。

确认点由 `commit_ms`、`rollback_tokens` 和可选的 `adaptive_rollback` 控制。动态回退若开启，会先用本轮原始结果确定额外保留的长度。融合不会要求多等一轮或改动已发布的 `stable_text`。只修改尚未发布、即将确认的一个位置，使用当前音频复核它和后文是否匹配。开启 `agreement` 时仍需满足两轮一致和 UTF-8 完整性检查。独立的 Beam 搜索、热词加分、末端评分及 `shift` 不与这条解码路径混用。

`stats.fusion` 包含更新前的历史轮数 `rounds`、本轮写入的位置数 `rows`、可比较的位置数 `matched`、是否产生替换建议 `proposed`、是否实际替换 `changed` 及融合阶段耗时 `compute_ms`。读取前 K 个概率的耗时包含在整轮 `stats.compute_ms` 中。[M4 上的四组长语音实测](benchmarks/FUSION.md)

## 长语音、热词和末端重解码

M4 上建议先试 24 秒上下文，保留 8 秒重叠，使用精确的音频前端缓存和文本重放。以下命令还启用了热词和末端评分。默认配置仍是 30 秒硬切段，无热词、无重打分。[长语音实验记录、字错率和延迟图](benchmarks/README.md) 给出了选择依据和数据限制。

~~~bash
.venv/bin/qwen-asr-streamkit --mic --backend mlx --mlx-bits 8 \
  --chunk-ms 1000 --window-chunks 4 --segment-ms 24000 --overlap-ms 8000 \
  --encoder-cache exact --text-kv replay \
  --hotword 林清 --hotword 改乘 --hotword-bonus 3 --history-weight 0 --profile --json

# 可选。自行准备会议发言测试音频后，使用相同滑窗
.venv/bin/qwen-asr-streamkit benchmarks/data/speech.wav --backend mlx --mlx-bits 8 \
  --chunk-ms 1000 --window-chunks 4 --segment-ms 24000 --overlap-ms 8000 \
  --hotword 慕安会 --hotword 多极化 --hotword-bonus 3 --history-weight 0 --profile --json
~~~

连续讲解实验使用另行准备的 `benchmarks/data/lecture.wav`。获取方式、参考稿限制与参数对比见 [B 站真人录音实验](benchmarks/README.md#b-站真人录音)。[逐轮曲线](benchmarks/results/bilibili/rolling.png)标出了每次换窗后首轮的耗时。

| 参数 | 作用 |
| --- | --- |
| `--encoder-cache exact` | 默认。对相同的归一化特征块复用 CNN 结果，保留窗口内双向注意力。MLX 同时缓存稳定的原始 log-Mel 帧，重算右侧反射边界。PyTorch 保留原生特征提取器 |
| `--encoder-cache off` | 每次完整计算当前编码窗口，作为对照。已完成窗口的语言模型 KV 仍然复用 |
| `--encoder-cache block` | 实验选项。缓存编码器各层 K/V，当前块可以看见历史块，历史块不再看未来音频。整秒处或窗口结束时固化。可能改变识别结果 |
| `--text-kv replay` | 默认。重新预填充当前窗口内保留的文本 |
| `--text-kv shift --text-refresh 8` | 实验选项。对相同前缀的旧 Key 统一旋转位置差，保留旧 Value，强制重算最后 8 个已确认 token。深层状态含有旧上下文，结果近似 |
| `--overlap-ms 8000` | 开启滑窗。`segment_ms` 和 `overlap_ms` 必须对齐完整编码窗口，重叠小于容量。设为 0 则不保留交叠 |
| `--rescore` | 开启小规模概率缓存和收尾时的备选路径评分。`--hotword` 也会开启此功能，可重复指定 |
| `--hotword-bonus` | 默认 1.5。完整短语在收尾时获得加分。3.0 是本地同音词样例的试验值。热词必须出现在候选里，过大的加分可能误改其他词 |
| `--top-k 5 --history-weight 0.25` | 每个可回退位置和 EOS 所在行各保留前 5 项。前缀完全相同才使用旧概率作弱偏好。上例显式设为 0，关闭历史加分，仍缓存概率用于末端比较。每轮使用当前音频重新算分 |
| `--mlx-cache-mib 128` | CLI 默认将 MLX 空闲缓冲池限制为 128 MiB。该设置影响整个进程，Python API 需显式传 `mlx_cache_mib=128`。它不限制模型和有效 KV 的总内存 |

**滑窗交接。** 例如输入满 24 秒并收到下一包，先提交当前段的稳定文字。丢弃最早 16 秒，保留最近 8 秒的音频投影向量。下一轮只用保留向量和新音频重建解码器缓存。重叠文字作为前缀送回模型，显示时通过 `context_tokens` 跳过。换窗后不继承旧文本 KV 和候选概率。未确认尾巴随重叠音频重新识别。[文本切点](#对齐音频和文本切点)默认按音频窗口边界的临时字数估计，语速不稳、长停顿和短重叠可能导致漏字或重复。只有一个块的编码窗口没有可复用的窗口内计算。

**末端评分。** 当前候选的对数概率加上 `history_weight × 上轮同 token 的概率`，在线阶段给匹配的热词前缀有限加分。流结束或硬切段时复用原路径的分数，在未确认尾巴中选择一个接近的分叉点，最多再试一条续写。新路径重新计算分叉后的条件概率，两条路径都计入 EOS，完整热词才获得最终奖励。已确认字符保持不变。滑窗交接只发布稳定前缀，尾巴留到下一轮。当前没有自动端点检测。对话服务应在真实端点调用 `finish()`。

~~~python
from qwen_asr_streamkit import Stream, StreamConfig, load_backend

model = load_backend("models/Qwen3-ASR-0.6B-hf", backend="mlx", mlx_bits=8, mlx_cache_mib=128)
stream = Stream(model, StreamConfig(
    segment_ms=24000, overlap_ms=8000, window_chunks=4,
    hotwords=("林清", "改乘"), hotword_bonus=3.0, history_weight=0,
))
# 在 stream.feed(pcm) 之后、finish() 之前可查看当前窗口的候选
# stream.tail_probabilities() 返回 {位置: ((token_id, 原始概率), ...)}
~~~

`--profile` 会同步设备并分别报告 `encoder_ms` 和 `prefill_ms`。`cached_encoder_kv` 统计音频塔复用的位置数，`cached_audio` 是语言模型已保留的音频位置。`evicted_audio` 与 `replayed_audio` 在窗口交接后的首轮有值。`cached_text_kv` 只在位置修正模式下非零。`prior_hits` 是与上轮共享前缀的候选行数。`revision` 记录末端尝试路径数、是否改写、缓存行数和额外耗时。

## 安装与权重

推荐 Python 3.12 和 uv。从下列命令中选择一条。每次 `uv sync` 都要带上想保留的可选依赖。

~~~bash
# Apple Silicon，仅 MLX 和麦克风
uv sync --locked --python 3.12 --extra mlx --extra mic

# Linux、Windows 或 macOS，按本机 PyTorch 构建选择 CPU、CUDA 或 MPS
uv sync --locked --python 3.12 --extra torch --extra mic

# Mac 上开发和比较两套后端
uv sync --locked --python 3.12 --all-extras
~~~

也可以在独立 Python 环境里使用 `python -m pip install -e '.[torch,mic,dev]'`。Linux 麦克风需要系统提供 PortAudio。Windows 将示例的 `.venv/bin/` 换成 `.venv\Scripts\`。

MLX 和 PyTorch 共用通义千问 [Qwen3-ASR-0.6B 的 Transformers 原生权重](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)。下载时请保留模型名末尾的 `-hf`，普通版的权重键和配置结构不同。下面固定到演示和实测使用的版本，下载一次即可，推理期间只读本地文件。

~~~bash
export QWEN_ASR_STREAMKIT_MODEL="models/Qwen3-ASR-0.6B-hf"
.venv/bin/hf download Qwen/Qwen3-ASR-0.6B-hf \
  --revision 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c \
  --include '*.json' --include '*.safetensors' --include '*.jinja' \
  --local-dir "$QWEN_ASR_STREAMKIT_MODEL"
~~~

路径优先级为 `--model`、`QWEN_ASR_STREAMKIT_MODEL`、当前目录下的 `models/Qwen3-ASR-0.6B-hf`。`model.safetensors` 的 SHA-256 为 `d3f212dd20abecd315d830bc54ae3865e56ebfc3276484e57b771288ba27fd35`。

### MLX INT8 预处理

Apple Silicon 可以提前完成音频权重布局转换、解码器 INT8 量化和投影合并。导出目录包含配置、分词器和一个约 960 MiB 的权重文件。源目录保持不变。指定一个尚不存在的输出目录，转换只需执行一次。

~~~bash
.venv/bin/qwen-asr-streamkit pack-mlx \
  --model "$QWEN_ASR_STREAMKIT_MODEL" \
  --output models/Qwen3-ASR-0.6B-mlx-int8
~~~

在 `--model` 中指定新目录即可使用。程序自动识别 INT8，单次转写、服务和 Python 接口共用同一份权重。

~~~bash
.venv/bin/qwen-asr-streamkit examples/fleurs-cmn.wav \
  --backend mlx --model models/Qwen3-ASR-0.6B-mlx-int8

# 需要安装 api 扩展
.venv/bin/qwen-asr-streamkit serve --backend mlx \
  --model models/Qwen3-ASR-0.6B-mlx-int8 \
  --preview-cache --batch-wait-ms 1 --max-batch-size 4
~~~

~~~python
from qwen_asr_streamkit import load_backend

model = load_backend("models/Qwen3-ASR-0.6B-mlx-int8", backend="mlx")
~~~

普通 MLX 和 [M4 算子融合](benchmarks/M4_FUSION.md)可共用这个目录。要使用 M4 融合，在命令末尾加 `--m4-fusion`，或在 Python 中指定 `m4_fusion=True`。PyTorch、MLX FP16 和 INT4 仍使用 HF 原始目录。更换上游权重后，另选新目录重新导出。外盘读取较慢时可直接把整个已导出目录复制到内置盘。详见[启动性能与验证](benchmarks/MLX_LOAD.md)。

## 新音频怎样插进解码上下文

~~~text
第 1 轮   H   A₁                T           →  文本 “大家好。”
缓存      H   A₁
第 2 轮   H   A₁  A₂            T   P₁      →  新后缀 S₂
缓存      H   A₁  A₂
第 3 轮   H   A₁  A₂  A₃        T   P₂      →  新后缀 S₃
          └─ 复用 ─┘  └─ 新一轮的输入 ─┘
~~~

- `H` 是系统上下文、用户提示和 `<|audio_start|>`。`T` 包含 `<|audio_end|>`、助手提示和指定的识别语言。默认固定中文，支持 `--language en`、`yue`、`ja` 或完整英文语言名。`--context` 把背景文字放进系统提示，`--hotword` 在候选解码和末端评分时加分。
- `A` 是音频编码器投影到语言模型空间的连续向量。此权重每整秒产生 13 个 1024 维向量。默认情况下解码器 KV 缓存只保留 `H` 和已固化的 `A`。新音频改变了后续文本的位置和注意力上下文，故每轮重新计算 `T` 和旧文本的 KV。
- `P` 是上一轮确认的文本 token ID。默认保留最后 4 个 token 可改写，切分时避开不完整的 UTF-8 字符。新结果为 `P + S`，不把 EOS 带入下一轮。`--rollback-tokens 0` 取消尾部预留。
- `--commit-ms` 默认跟随刷新周期，指定时须为 `--chunk-ms` 的正整数倍。按累计输入的新音频计时，重叠音频不重复计时。中间轮只更新预览。硬切段和 `finish()` 会直接收尾，滑窗交接仍只移交已确认前缀。
- `--commit-policy rollback` 为默认策略。可选 `agreement` 在预留尾部后，进一步要求同一段相邻两次预测的 token 前缀一致。两项可以叠加，前一轮指最近的预览。热词与历史概率仍可能影响每次解码。
- `--chunk-ms` 默认 1000，`--window-chunks` 默认 1。此时每轮只编码新增音频。设为 `500 / 2` 时，先识别半秒，再用满一秒重新编码本窗口并固化。更早的窗口始终复用，半秒临时结果不会重复拼接。窗口上限为 8 秒。短于半秒的音频在特征提取时会补零。
- 编码器使用双向注意力，独立分块可能改变跨边界的语义。测试对比的是**相同分块向量**下的缓存结果与完整重算结果。整段音频一次编码可能得到其他文字。
- `--segment-ms` 默认 30000，必须是刷新周期的整数倍。默认到达边界就定稿、清空缓存并开始下一段。固定切分可能截断单词。尚未加入 VAD 断句和跨段纠错。`--max-new-tokens` 默认 48，触及上限会标出 `limit_hit`。

## 接入 Python 服务

需要同时服务多个连接时，直接使用 [HTTP / WebSocket 服务](API.md)。以下示例展示进程内的同步接口。

~~~python
from pathlib import Path
from qwen_asr_streamkit import Stream, StreamConfig, load_backend
from qwen_asr_streamkit.inputs import wav_packets

model = load_backend("models/Qwen3-ASR-0.6B-hf", backend="auto", language="zh")
# 每个连接各建一个 Stream，模型只加载一次
stream = Stream(model, StreamConfig(chunk_ms=500, window_chunks=2))
for pcm in wav_packets(Path("examples/fleurs-cmn.wav")):
    for event in stream.feed(pcm):
        print(event.segment, event.stable_text, event.text, event.final)
for event in stream.finish():
    print(event.segment, event.text, event.final)
~~~

`feed` 接受任意长度的一维 16 kHz NumPy 数组，类型为 int16 或归一化浮点数。接口同步执行，需要并发采集时在输入与推理之间使用队列。每个会话按顺序调用。独立调用 `Stream.feed` 逐路执行，`serve` 通过 [DynamicBatcher](src/qwen_asr_streamkit/batching.py) 在每次语言模型前向计算前重新组批。

`--json` 将每个事件作为一行 JSON 写入 stdout，加载时间、警告和实时率写入 stderr。按 `segment` **替换**当前展示的 `text`。`stable_text` 是这一段不再回退的前缀，只有 `final=true` 时才将整段追加到最终稿。`end_ms` 对应已经消耗的真实音频长度。流恰好在块边界结束时，`finish()` 的 `stats` 为空。开启末端评分时仍可修改尚未确认的尾巴，额外耗时单列在 `revision`。重复收尾不产生事件。

可以直接用以下方式检查每轮拼接。

~~~python
if event.stats is not None:
    s = event.stats
    old_text = event.token_ids[:s.prefix_tokens]
    new_text = event.token_ids[s.prefix_tokens:]
    print(s.cached_audio, s.encoded_audio, old_text, new_text, s.compute_ms)
~~~

## 后端与扩展

| 选择 | 行为 |
| --- | --- |
| `--backend auto` | Apple Silicon 安装了 MLX-LM 时优先使用 MLX。显式指定设备会选择 PyTorch |
| `--backend mlx` | 苹果 GPU，文件和麦克风模式默认 FP16，`serve` 默认 INT8。`--mlx-bits 4` 或 `8` 仅在内存里量化语言模型。音频塔保留 FP16 |
| `--backend torch` | 自动依次检查 CUDA、MPS、CPU。可通过 `--device` 指定。CPU 使用 FP32，GPU 使用 FP16 |

- [stream.py](src/qwen_asr_streamkit/stream.py) 管理 PCM 缓冲、可修订文本和分段。
- [encoder.py](src/qwen_asr_streamkit/encoder.py) 管理 Mel、卷积与分块注意力缓存。[handoff.py](src/qwen_asr_streamkit/handoff.py) 将语音窗口边界映射到可保留的文本前缀。[rescore.py](src/qwen_asr_streamkit/rescore.py) 管理 top-k 概率、热词和末端备选路径。
- [decoding.py](src/qwen_asr_streamkit/decoding.py) 定义 `Backend` 协议与统一的解码和缓存裁剪逻辑。新后端提供 `prompt`、`decode`、`new_cache`、`encode_audio`、`forward` 和 `crop` 后就能直接传给 `Stream`。进阶接口见 `IncrementalBackend`。
- [torch_backend.py](src/qwen_asr_streamkit/backends/torch_backend.py) 使用 Transformers 原生模型。[mlx_backend.py](src/qwen_asr_streamkit/backends/mlx_backend.py) 使用 MLX-LM 的 Qwen3 解码器，[mlx_audio.py](src/qwen_asr_streamkit/backends/mlx_audio.py) 实现音频塔和投影层。两条路径读取同一份 safetensors。

## 验证

长音频评估见 [benchmarks/README.md](benchmarks/README.md)。

普通测试使用可记录每次模型输入的后端，无需 GPU 或权重。两套后端的实测需要安装对应可选依赖及 `dev`。

~~~bash
.venv/bin/pytest -q
.venv/bin/ruff check src benchmarks tests
~~~

可用随仓库提供的普通话样本执行真实权重集成测试。只列出本机已安装、可用的设备。测试会逐个加载模型。

~~~bash
QWEN_ASR_STREAMKIT_TEST_DEVICES=cpu,mps,mlx QWEN_ASR_STREAMKIT_TEST_WAV=examples/fleurs-cmn.wav \
  HF_HUB_OFFLINE=1 .venv/bin/pytest -q
~~~

可通过 `QWEN_ASR_STREAMKIT_EXPECTED` 传入自己录音的预期全文，检查逐字转写结果。语音模型输出可能因后端和精度变化。
