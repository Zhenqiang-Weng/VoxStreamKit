# Qwen ASR StreamKit

我们基于通义千问 **Qwen3-ASR-0.6B** 的 Transformers 原生权重 [`Qwen/Qwen3-ASR-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)，在 MLX 和 PyTorch 上实现了本地流式语音识别，无需重新训练或微调。

StreamKit 缓存已处理的音频，在滑动窗口内插入新音频并修订句尾。M4 演示每 **200 ms** 更新一次预览，每 **1 秒** 检查哪些文字可以确认。

An independent streaming inference engine for **Qwen3-ASR-0.6B** (`Qwen/Qwen3-ASR-0.6B-hf`). Run locally with MLX on Apple Silicon or PyTorch on CPU, MPS or CUDA. No fine-tuning required.

[下载有声演示 · MP4 · 2 分 51 秒](https://github.com/Zhenqiang-Weng/qwen-asr-streamkit/releases/download/v0.1.0/qwen-asr-streamkit-m4-zh.mp4) · [使用指南](GUIDE.md) · [延迟和字错率](benchmarks/PREVIEW200.md) · [缓存实验](benchmarks/README.md)

[![M4 原速实测，白色为已确认文字，绿色为预览，蓝色为换窗保留的音频](examples/preview.gif)](https://github.com/Zhenqiang-Weng/qwen-asr-streamkit/releases/download/v0.1.0/qwen-asr-streamkit-m4-zh.mp4)

动图和视频来自同一次原速回放，字幕按实测返回时间更新。白色是已确认文字，绿色是可修改预览。第 24 秒首次换窗，蓝色波形是保留的 8 秒音频。音频选自 [Google FLEURS 普通话测试集](MEDIA.md)，使用 CC BY 4.0 许可。

## 快速试跑

需要 Python 3.11 以上，推荐用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。在项目根目录选择一套后端。

~~~bash
git clone https://github.com/Zhenqiang-Weng/qwen-asr-streamkit.git
cd qwen-asr-streamkit

# Apple Silicon
uv sync --locked --python 3.12 --extra mlx --extra mic

# 用 PyTorch 时改用下面这条
# uv sync --locked --python 3.12 --extra torch --extra mic
~~~

首次下载 [Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) 原生权重，约 1.6 GB。后续推理只读本地文件。已有权重可以直接用 `--model` 指定目录。

~~~bash
.venv/bin/hf download Qwen/Qwen3-ASR-0.6B-hf \
  --revision 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c \
  --include '*.json' --include '*.safetensors' --include '*.jinja' \
  --local-dir models/Qwen3-ASR-0.6B-hf

# 随附的 10.38 秒普通话样本
.venv/bin/qwen-asr-streamkit examples/fleurs-cmn.wav

# M4 上使用演示配置，按 Ctrl+C 收尾
.venv/bin/qwen-asr-streamkit --mic --backend mlx --mlx-bits 8 \
  --chunk-ms 200 --window-chunks 20 --commit-ms 1000 \
  --segment-ms 24000 --overlap-ms 8000 --json
~~~

PyTorch 用户将 `--backend mlx --mlx-bits 8` 换成 `--backend torch --device auto`。Windows 下将 `.venv/bin/` 换成 `.venv\Scripts\`。麦克风输入需要 PortAudio。WAV 和标准输入使用 16 kHz、单声道、16 位 PCM。命令行文件模式尽快处理输入，[计时程序](benchmarks/realtime.py)按每 20 ms 一包原速回放。

## Python 接入

~~~python
from pathlib import Path
from qwen_asr_streamkit import Stream, StreamConfig, load_backend
from qwen_asr_streamkit.inputs import wav_packets

model = load_backend("models/Qwen3-ASR-0.6B-hf", backend="auto")
config = StreamConfig(
    chunk_ms=200, window_chunks=20, commit_ms=1000,
    segment_ms=24_000, overlap_ms=8_000,
)
stream = Stream(model, config)
for packet in wav_packets(Path("examples/fleurs-cmn.wav")):
    for event in stream.feed(packet):
        print(event.segment, event.stable_text, event.text, event.final)
for event in stream.finish():
    print(event.segment, event.stable_text, event.text, event.final)
~~~

每个会话新建一个 `Stream`。按 `segment` 替换当前显示的 `text`，其中 `stable_text` 是已经确认的前缀。只把 `final=True` 的事件追加到终稿。结束时调用 `finish()`，以免漏掉最后一个短包。

## M4 实测

演示和下表均使用 Qwen3-ASR-0.6B-hf。MLX 加载时将文本解码器量化为 INT8，音频编码器保持 FP16。在 16 GB 内存的 M4 上单路运行，用 4 秒编码窗口，保留最近 24 秒上下文，每次重叠 8 秒。结果来自预热后的原速回放，未计入麦克风或界面耗时。

| 测量项 | 200 ms 预览，1000 ms 确认 |
| --- | ---: |
| 两条 FLEURS 连续录音，346.28 秒 | CER 9.607%（105 / 1093） |
| 与每秒刷新一次的终稿差异 | 归一化后 0 字 |
| 16 段独立短句，首字稳定中位数 | 221 ms |
| 连续会话重新开口，首字稳定中位数 | 386 ms（首字匹配的 26 / 30 次） |
| 三条长录音，返回延迟 P95 | 166 ms |
| 超过 200 ms 的完整更新 | 31 / 2630（1.18%） |

平均处理速度跟得上单路输入，短时会有卡顿。需要更多计算余量时试试 `--chunk-ms 500 --window-chunks 8 --commit-ms 1000`。请参阅[完整实验条件与逐轮数据](benchmarks/PREVIEW200.md)和[文本确认策略对比](benchmarks/COMMIT.md)。

## 工作原理与限制

[Qwen3-ASR 官方实现](https://github.com/QwenLM/Qwen3-ASR#streaming-inference)提供基于 vLLM 的流式推理。StreamKit 直接加载上述权重，在 MLX 和 PyTorch 上自行管理[音频分块、KV 缓存和文本确认](GUIDE.md#新音频怎样插进解码上下文)，不依赖 vLLM。

- 复用已固化音频的语言模型 KV，当前编码窗口按需重算。新音频放在已确认文字之前，默认重放文字前缀。
- 滑窗交接时只保留重叠音频投影和对应文字。近似文本 KV、按注意力选择重叠长度和热词重打分均可单独开启，可能改变识别结果。
- 当前范围为单声道转写。没有说话人分离、逐词时间戳或自动端点检测。已在 MLX、PyTorch MPS 和 CPU 上实测，CUDA 尚未实测。
- 旧命令 `asr2stream`、顶层 Python 导入和 `ASR2STREAM_MODEL` 仍可用。新代码推荐使用 `qwen_asr_streamkit` 和 `QWEN_ASR_STREAMKIT_MODEL`。

## 开发与许可

无权重测试可用 `uv sync --locked --extra dev` 后执行 `.venv/bin/pytest -q`。若需要保留 MLX 或 PyTorch，请在同步时一并指定相应的 extra。真实权重测试和缓存接口见[使用指南](GUIDE.md)。

代码使用 [Apache-2.0](LICENSE)。模型权重需单独下载。随附音频、演示和数据来源见[素材与署名](MEDIA.md)。
