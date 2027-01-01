# VoxStreamKit

**个人仅限非商业使用。** 自 v0.9.0 起采用 [PolyForm Noncommercial 1.0.0](LICENSE)。教育机构、慈善组织等享有原文列明的例外。[许可范围与历史版本](#开发与许可) · [违规线索与奖励规则](ENFORCEMENT.md)

Personal use is limited to noncommercial purposes. Source available under [PolyForm Noncommercial 1.0.0](LICENSE), including its listed organizational exceptions. Earlier Apache-2.0 releases retain their original terms.

**专为 Apple M4 设计的本地实时语音工具包。** 用麦克风、音频文件或 WebSocket 输入语音，网页并排显示原文和译文。识别每 **200 ms** 更新预览，每 **1 秒** 确认一次。M4 翻译优先为实时识别让出计算时间，并参考上一句定稿。切换目标语言时先翻译最新句，再补齐历史字幕。

M4 上可以启用 Metal 算子和量化权重。语音识别也支持 PyTorch，可在 CPU、MPS 和 CUDA 上运行。可选的[语音合成](API.md#流式朗读译文)用 CPU 逐帧生成译文语音，识别与翻译继续使用 MLX。

VoxStreamKit provides local streaming speech recognition, translation and optional spoken translations on Apple M4. The ASR backend also runs on CPU, MPS and CUDA through PyTorch.

**v0.9.0** 根据近期语速、译音时长和播放积压调整译文长度。连续两轮预览支持同一分句边界时，可提前提交已确认的正文。播放速度上限保持不变。[M4 真人录音实测](benchmarks/TTS.md#真人录音连续回放实测) · [使用指南](GUIDE.md) · [API](API.md)

[v0.8.0 语言切换演示 · 20 秒](https://github.com/Zhenqiang-Weng/VoxStreamKit/releases/download/v0.8.0/voxstreamkit-v0.8.0-language-switch.mp4) · [v0.8.0 完整同传演示 · 3 分 09 秒](https://github.com/Zhenqiang-Weng/VoxStreamKit/releases/download/v0.8.0/voxstreamkit-v0.8.0-live-interpretation.mp4)

[![点击下载完整同传视频。上方为原文和浅绿色预览，下方为正在播放的译文，右侧为实测耗时。](examples/interpretation-preview.png)](https://github.com/Zhenqiang-Weng/VoxStreamKit/releases/download/v0.8.0/voxstreamkit-v0.8.0-live-interpretation.mp4)

**v0.8.0** 支持边翻译边朗读。短片从完整的中文问答开始，第 8 秒切换目标语言。正在播放的日语会先读完，下一句接着用英语朗读。完整版包含 24 组问答，原声输入结束后，网页等到最后一句译文播完才显示完成。公开版的中文旁白按同一份文稿重新合成，画面、译音和计时保留原实测记录。[音轨与素材说明](MEDIA.md#同传演示)

## 快速试跑

从 v0.7.0 起，安装包、命令行和 Python 导入名统一为 `voxstreamkit`，本地识别权重可通过 `VOXSTREAMKIT_MODEL` 指定。已有的 WebSocket 和 HTTP 语音识别接口保持不变。[下载最新安装包](https://github.com/Zhenqiang-Weng/VoxStreamKit/releases/latest)

需要 Python 3.11 以上，推荐用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。在项目根目录选择一套后端。

~~~bash
git clone https://github.com/Zhenqiang-Weng/VoxStreamKit.git voxstreamkit
cd voxstreamkit

# Apple Silicon
uv sync --locked --python 3.12 --extra mlx --extra mic

# 用 PyTorch 时改用下面这条
# uv sync --locked --python 3.12 --extra torch --extra mic
~~~

语音识别基于 [Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) 原生权重，无需微调。首次下载约 1.6 GB，后续推理只读本地文件。已有权重可以直接用 `--model` 指定目录。

~~~bash
.venv/bin/hf download Qwen/Qwen3-ASR-0.6B-hf \
  --revision 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c \
  --include '*.json' --include '*.safetensors' --include '*.jinja' \
  --local-dir models/Qwen3-ASR-0.6B-hf

# 随附的 10.38 秒普通话样本
.venv/bin/voxstreamkit examples/fleurs-cmn.wav

# M4 上使用演示配置，按 Ctrl+C 收尾
.venv/bin/voxstreamkit --mic --backend mlx --mlx-bits 8 \
  --chunk-ms 200 --window-chunks 20 --commit-ms 1000 \
  --segment-ms 24000 --overlap-ms 8000 --json
~~~

PyTorch 用户将 `--backend mlx --mlx-bits 8` 换成 `--backend torch --device auto`。Windows 下将 `.venv/bin/` 换成 `.venv\Scripts\`。麦克风输入需要 PortAudio。WAV 和标准输入使用 16 kHz、单声道、16 位 PCM。命令行文件模式尽快处理输入，[计时程序](benchmarks/realtime.py)按每 20 ms 一包原速回放。

## C++ 轻量运行时

[原生 SDK 与 M4 快速试跑](native/README.md)提供可单独嵌入的 C++20 音频和会话库。macOS 的 `vox-live` 可连接本地 API，也可以把识别、翻译和语音合成全部放进一个进程，运行时不启动 Python。[原生常驻服务 `vox-serve`](native/README.md#原生常驻服务)提供同一套流式转写接口和网页，多路连接共享一份识别权重。说话人跟随和注意力换窗仍使用 Python 服务。[M4 原生预填充与续写压测](benchmarks/M4_NATIVE_GPU.md) · [C++ 与 Python 四路对照](benchmarks/NATIVE_SERVER.md) · [回声与三分钟同传实测](benchmarks/NATIVE.md)

## 多路实时 API

用下方命令启动服务后，打开 [VoxStreamKit 网页演示](http://127.0.0.1:8000/)。点「播放示例」可直接体验随附的普通话样本，也可以使用麦克风或拖入音频文件。深色文字已确认，紫色文字会继续修订。点击「逐轮明细」查看实际耗时并导出 CSV。[网页使用和计时口径](API.md#网页演示)

从 v0.7.0 起，在 Apple Silicon 上可用 `--translation-model` 启用[本地双语字幕](API.md#本地双语字幕)。网页并排显示原文和译文，录音中也能切换目标语言。切换时最新句优先，回到用过的语言会复用本次会话里已译完的句子。翻译需要独立权重。M4 用户可加 `--m4-translation` 加速暂译。[查看三分钟语言切换实测](benchmarks/TRANSLATION.md)

要听译文，请安装 `tts` 扩展并指定 `--tts-model`，打开网页译文栏的扬声器。默认「原速完整播放」按 1.00× 缓存并顺序播放，播完即释放。也可切换「自适应追赶」，按积压调整译文长度和语速。选择在下一句生效。麦克风停顿约 1 秒自动定稿，继续说话无需重新开始。音频设备面板支持拾音测试、回声消除、译音输出和音量设置。[拾音和回声消除插件](API.md#替换拾音和回声消除) · [配置与调用](API.md#流式朗读译文) · [连续回放实测](benchmarks/TTS.md)

麦克风或实时 PCM 用 WebSocket 边发送边接收字幕。已有 WAV 文件可用 HTTP 上传，设置 `stream=true` 后会逐轮返回 SSE 事件。模型常驻服务端，多个连接共享动态批处理，每路单独维护音频、已确认文字和 KV 缓存。

~~~bash
uv sync --locked --extra mlx --extra api
.venv/bin/voxstreamkit serve --backend mlx

# 另开终端，通过 WebSocket 原速发送示例音频
.venv/bin/python examples/stream_client.py
# 麦克风实时识别，启动前在 uv sync 命令中加 --extra mic
.venv/bin/python examples/stream_client.py --mic
# HTTP 上传后逐轮收取字幕，省略 -F stream=true 则一次返回 JSON
curl -N -F stream=true -F file=@examples/fleurs-cmn.wav http://127.0.0.1:8000/v1/audio/transcriptions
~~~

在自己的应用里，可将异步 PCM 字节流直接交给 [Python 客户端](src/voxstreamkit/client.py)。只需在调用端安装 `client` 依赖，无需模型权重。[完整示例和事件说明](API.md#python-实时客户端)

~~~python
from voxstreamkit.client import stream_pcm

async def captions(packets):
    async for event in stream_pcm(packets):
        if event["type"] in ("partial", "final"):
            print(event["segment"], event["text"], event["final"])
~~~

同一段的 `partial` 会反复更新，应替换上一条预览。只把 `final` 追加到终稿。录音结束后继续读取直到 `done`。服务默认每 200 ms 更新预览，每 1000 ms 检查确认前缀，启用 8 个 token 的句尾批量验证。

MLX 服务默认使用 INT8。其他平台把安装命令中的 `mlx` 换为 `torch`，启动时用 `--backend torch`。详见[接口协议、动态批量解码和 M4 并发实测](API.md)。

在 M4 上优先降低并发延迟时，可在启动命令后加 `--preview-cache --batch-wait-ms 1`。该模式只在可修改的预览轮近似复用音频与文字 KV，每秒确认时完整重算当前窗口。详见[M4 四路实测和预览差异](benchmarks/M4.md)及[10 分钟随机进出压测](benchmarks/SOAK.md)。

M4 使用 MLX INT8 时还可加 `--m4-fusion` 开启[解码器算子融合](benchmarks/M4_FUSION.md)。实验开关 `--m4-int8-tiles` 包含上述融合，另使用[分块交错权重与 Metal 矩阵乘](benchmarks/M4_TILES.md)。其他平台继续使用原有后端。

使用 `--m4-compact` 时，短续写与预填充共享一套交错权重，可省去 446.25 MiB 的副本。`--sentence-guard` 和 `--zh-numbers` 分别控制句首确认和中文数字显示。参见[使用方法](API.md#m4-单份权重与中文识别)和[四路 CER 对照](benchmarks/M4_COMPACT.md)。

v0.6.0 新增可选的 `--m4-ring`，让活动窗口与预建窗口共享环形 KV 存储，跨环尾时用 Metal 分块注意力。配合 `--latency-guard adaptive`，在一次 M4 四路 10 分钟压测中，超过 200 ms 的更新从 22 轮降到 3 轮，超时率从 0.186% 降至 0.025%，终稿 CER 均为 10.214%。换窗首轮 P95 增加 15.16 ms，进程平均内存增加约 100 MiB。参见[服务命令](API.md#m4-环形-kv-与短续写优先级)和[完整实测](benchmarks/M4_RING.md)。

服务端可加 [`--fast-rollover`](API.md#提前重建换窗缓存)，在空闲时为下一窗口预建保留音频的 KV，并在换窗后重新验证未确认的文字。详见[逐次换窗与注意力对齐对照](benchmarks/ROLLOVER.md)。

在此基础上，v0.5.0 新增 [`--latency-guard` 调度与分段计时](API.md#换窗调度与分段计时)。M4 四路并发实测中，`strict` 和 `adaptive` 各运行 10 分钟，换窗后首轮 P99 分别为 122.86 和 128.92 ms，每组 85 次均在 200 ms 内返回，终稿 CER 与基线同为 10.214%。两组的首轮 P95 都比历史基线高。详见[长尾延迟报告与复现方法](benchmarks/TAIL_LATENCY.md)。

经常重启服务时，可用 [`pack-mlx` 一次性导出 INT8 权重](GUIDE.md#mlx-int8-预处理)。本机 M4 使用内置盘副本时，5 次新进程加载和预热的中位数为 1.31 秒。[启动实测与内存](benchmarks/MLX_LOAD.md)

## Python 接入

~~~python
from pathlib import Path
from voxstreamkit import Stream, StreamConfig, load_backend
from voxstreamkit.inputs import wav_packets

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

在 16 GB 内存的 M4 上连续回放同一批 24 组普通话合成问答，固定英语和英日英切换各做 3 次。300 段译音全部播完，294 段有独立的原文确认时间，其中 291 段在 2 秒内起播。合并最近秩 P95 为 **1.531 秒**。识别每轮返回 P95 为 **88.3 ms**，超过 200 ms 的有 3/5,400 轮。起播计到 Web Audio 首帧，未计扬声器硬件延迟。[逐次数据和慢例](benchmarks/TTS.md#长开场限速后的结果)

### 语音识别

[FLEURS 普通话识别演示 · 2 分 51 秒](https://github.com/Zhenqiang-Weng/VoxStreamKit/releases/download/v0.1.0/qwen-asr-streamkit-m4-zh.mp4) · [换窗动图](examples/preview.gif) · [延迟和字错率](benchmarks/PREVIEW200.md) · [缓存实验](benchmarks/README.md)

识别演示和下表均使用 Qwen3-ASR-0.6B-hf。MLX 加载时将文本解码器量化为 INT8，音频编码器保持 FP16。在 16 GB 内存的 M4 上单路运行，用 4 秒编码窗口，保留最近 24 秒上下文，每次重叠 8 秒。结果来自预热后的原速回放，未计入麦克风或界面耗时。

| 测量项 | 200 ms 预览，1000 ms 确认 |
| --- | ---: |
| 两条 FLEURS 连续录音，346.28 秒 | CER 9.607%（105 / 1093） |
| 与每秒刷新一次的终稿差异 | 归一化后 0 字 |
| 16 段独立短句，首字稳定中位数 | 221 ms |
| 连续会话重新开口，首字稳定中位数 | 386 ms（首字匹配的 26 / 30 次） |
| 三条长录音，返回延迟 P95 | 166 ms |
| 超过 200 ms 的完整更新 | 31 / 2630（1.18%） |

平均处理速度跟得上单路输入，短时会有卡顿。需要更多计算余量时试试 `--chunk-ms 500 --window-chunks 8 --commit-ms 1000`。请参阅[完整实验条件与逐轮数据](benchmarks/PREVIEW200.md)和[文本确认策略对比](benchmarks/COMMIT.md)。

在 200 ms 模式下，建议加上 [`--draft-tokens 8`](GUIDE.md#批量验证上一轮的句尾)。在[新一轮 M4 对照实验](benchmarks/STRATEGY.md#批量验证句尾)中，逐个解码与批量验证的超时次数分别为 45 和 1，三条录音终稿完全一致。该选项默认关闭。

[动态回退与局部 Beam 2、3、4 实测](benchmarks/BEAM.md)增加了 16 句未用过的普通话录音。五组均保持 200 ms 预览、1000 ms 确认。固定回退、仅动态回退、三个 Beam 宽度的合计 CER 分别为 10.42%、9.83%、10.60%。仅动态回退的优势主要来自数字写法，三个 Beam 宽度均未改善新录音的 CER。实时字幕建议继续使用固定回退 4 个 token 与批量验证 8 个 token。

[跨轮候选融合实验](benchmarks/FUSION.md)保持固定回退，单独比较前 3、4、5 轮的候选概率。5 轮融合在一次 M4 原速测试中的 3487 轮完整更新均按时返回，CER 为 10.48%，比不融合多错 1 字。可用 [`--fusion-rounds`](GUIDE.md#跨轮候选融合) 试验，默认关闭。

## 工作原理与限制

[Qwen3-ASR 官方实现](https://github.com/QwenLM/Qwen3-ASR#streaming-inference)提供基于 vLLM 的流式推理。VoxStreamKit 直接加载上述权重，在 MLX 和 PyTorch 上自行管理[音频分块、KV 缓存和文本确认](GUIDE.md#新音频怎样插进解码上下文)，不依赖 vLLM。

- 复用已固化音频的语言模型 KV，当前编码窗口按需重算。新音频放在已确认文字之前，默认重放文字前缀。
- 滑窗交接时保留重叠音频投影，用已确认文字重建上下文。默认按临时字数估计文本切点，可用 `--text-alignment attention` 结合音频注意力修正。详见[换窗对齐实测](benchmarks/ALIGNMENT.md)。近似文本 KV、按注意力选择重叠长度和热词重打分可单独开启，可能改变识别结果。
- 当前范围为单声道转写。没有说话人分离、逐词时间戳或自动端点检测。已在 MLX、PyTorch MPS 和 CPU 上实测，CUDA 尚未实测。

## 开发与许可

无权重测试可用 `uv sync --locked --extra dev --extra api` 后执行 `.venv/bin/pytest -q`。若需要保留 MLX 或 PyTorch，请在同步时一并指定相应的 extra。真实权重测试和缓存接口见[使用指南](GUIDE.md)。

自 v0.9.0 起，项目自有软件使用 [PolyForm Noncommercial 1.0.0 原文](LICENSE)，属于源码可见的非商用许可。

- 个人可以用于没有预期商业应用的学习、实验、研究、私人娱乐和兴趣项目。以个人名义接收费外包、经营付费 API 或将软件集成到收费产品中，通常属于商业用途。
- 一般企业的商业使用，包括用于营利性业务的内部部署，不在本许可范围内。是否对最终用户单独收费不是唯一判断依据。
- 原文允许慈善组织、教育机构、公共研究机构、公共安全或卫生组织、环保组织和政府机构使用，不因经费来源或资助义务额外限制其项目。机构例外不自动延伸给合作企业或成员的个人商业项目。
- 复制、分发和修改须遵循原文，包括传递许可条款或其网址及适用的通知。以上是便于阅读的说明，具体范围以英文许可证原文为准。

[v0.8.0](https://github.com/Zhenqiang-Weng/VoxStreamKit/releases/tag/v0.8.0) 及此前按 [Apache-2.0](LICENSES/Apache-2.0.txt) 授权的内容仍适用原许可。历史许可不自动覆盖后续新增代码。模型权重、依赖和第三方素材沿用各自许可，详见[素材与署名](MEDIA.md)。

任何人都可提交合法取得的违规线索。满足[独立奖励规则](ENFORCEMENT.md)的报告人可获得对应实收民事赔偿及和解款的 100%。报告行为本身不授予代理、诉讼、和解或收款权限。
