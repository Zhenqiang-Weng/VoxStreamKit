# VoxStreamKit 原生运行时

这是一套可独立嵌入的 C++20 音频和会话库。单路同传有两种运行方式。已有本地服务时，`vox-live` 只负责采集、播放和调度。Apple Silicon 上也可直接加载三套本地权重，在同一进程完成推理，无需启动 Python、浏览器或 HTTP 服务。

| 组件 | 接口 | 依赖 |
| --- | --- | --- |
| 音频队列、重采样、端点、软件回声消除 | [audio.hpp](include/voxstreamkit/audio.hpp) | C++20 标准库 |
| 双工设备 | [device.hpp](include/voxstreamkit/device.hpp) | 自定义驱动，macOS 自带 VoiceProcessingIO 适配器 |
| 流式会话、识别、翻译、合成 | [session.hpp](include/voxstreamkit/session.hpp) | C++20 线程 |
| 常驻推理调度和动态批处理 | [batching.hpp](include/voxstreamkit/batching.hpp) | C++20 线程，后端可替换 |
| HTTP 和 WebSocket 服务 | [vox-serve](tools/vox_serve.mm) | macOS、CivetWeb、Foundation |
| 本地 API 客户端 | [apple.hpp](include/voxstreamkit/apple.hpp) | macOS Foundation |
| 可选的进程内识别与翻译 | [mlx.hpp](include/voxstreamkit/mlx.hpp) | Apple Silicon、MLX C++、Accelerate、Metal |
| 可选的流式合成 | [moss.hpp](include/voxstreamkit/moss.hpp) | macOS、ONNX Runtime、SentencePiece |

设备、信号处理、会话和模型计算由 C++ 实现。访问 Apple 系统框架、解析 JSON、正则表达式和分词时使用少量 Objective-C++。多路常驻服务由 `vox-serve` 提供。跟随说话人音色和注意力换窗仍使用 [Python 服务](../API.md)。

## 编译和接入

以下命令在仓库根目录执行。只编译音频及会话核心需要 CMake 3.20 以上和 C++20 编译器。macOS 还会编译系统音频和本地服务客户端。

~~~sh
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 4
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix "$PWD/build/native-sdk"

# 独立程序只链接音频核心。输入、输出都是单声道有符号 PCM16LE 裸流。
cmake -S native/examples/pcm -B build/pcm -DCMAKE_PREFIX_PATH="$PWD/build/native-sdk"
cmake --build build/pcm
build/pcm/vox-pcm < capture-48k.pcm > asr-16k.pcm
~~~

已有应用可用 `find_package(VoxStreamKit CONFIG REQUIRED)` 加载 SDK，再把需要的接口链接到自己的目标。

~~~cmake
target_link_libraries(my_app PRIVATE VoxStreamKit::session)
# 只处理音频时，链接 VoxStreamKit::audio 即可。
# macOS 设备和本地服务适配器由 VoxStreamKit::apple 提供。
~~~

[最小示例](examples/pcm/main.cpp)演示分块输入和短尾包处理。也可以直接用 `add_subdirectory(path/to/native vox-native EXCLUDE_FROM_ALL)` 引入源码。可选模型适配器只通过源码构建暴露 `VoxStreamKit::mlx` 和 `VoxStreamKit::moss`，避免把本机第三方库路径写进通用 SDK。

### 先用文件试跑

~~~sh
# 不需要模型，转换为 16 kHz PCM16 WAV，报告每包处理耗时和端点数。
build/native/vox-audio examples/fleurs-cmn.wav build/clean.wav

# 参考轨是同一时钟上的远端播放信号。可另设固定延时与滤波长度，单位为 ms。
build/native/vox-audio mic.wav build/cancelled.wav reference.wav 0 160

# macOS 查询默认路由，不申请录音权限。
build/native/vox-live --probe

# 已按 API.md 启动服务时，用文件按原速回放，每 20 ms 输入一包。
build/native/vox-live --input examples/fleurs-cmn.wav --port 8000
~~~

文件工具接受单声道或双声道 PCM16 WAV，采样率为 16 或 48 kHz。双声道先取均值。参考轨必须与输入等长、同采样率、起点一致。WAV 输出必须使用新路径。`--output` 保存按顺序拼接的译音，**不包含**输入静音或等候间隔，不能用这个文件反推实际起播时刻。

### Apple Silicon 进程内推理

使用 [MLX INT8 预处理](../GUIDE.md#mlx-int8-预处理)导出识别权重，按[双语字幕](../API.md#本地双语字幕)准备翻译权重，按[流式朗读](../API.md#流式朗读译文)准备两个 MOSS 模型。路径都可指向外盘。

~~~sh
uv sync --locked --python 3.12 --extra mlx --extra tts --extra api --extra dev

# 使用现有 ASR 原始权重，一次性导出到新目录。
.venv/bin/voxstreamkit pack-mlx --model models/Qwen3-ASR-0.6B-hf \
  --output models/Qwen3-ASR-0.6B-mlx-int8

# 从原始 ONNX 权重生成共享权重目录，保留原始文件。
uv run --no-project --python 3.12 --with onnx==1.18.0 \
  python benchmarks/prepare_moss_resident.py models build/nano-resident

# 首次下载固定版本的 ORT 头文件和 SentencePiece 源码并校验 SHA-256。
sh native/build_macos.sh --fetch
# 再次编译可直接执行 sh native/build_macos.sh
~~~

[构建脚本](build_macos.sh)从锁定的本地 wheel 获取 MLX 0.33.0 和 ONNX Runtime 1.32.0 的原生库，编译 SentencePiece 0.2.1 和 CivetWeb 1.16。构建脚本会校验下载文件的 SHA-256，首次构建服务时需加 `--fetch`。构建和权重转换可以用 Python，推理进程不链接解释器。原生动态库及 MLX 的 Metal 资源仍须可用，不能只复制 `vox-live` 文件。已有对应 C++ SDK 时也可直接用 CMake。

~~~sh
cmake -S native -B build/native-full -DCMAKE_BUILD_TYPE=Release \
  -DVOX_MLX=ON -DCMAKE_PREFIX_PATH="$MLX_SDK" -DVOX_MOSS=ON \
  -DVOX_SERVER=ON -DCIVETWEB_ROOT="$PWD/build/native-deps/civetweb-1.16" \
  -DORT_INCLUDE="$ORT_INCLUDE" -DORT_LIBRARY="$ORT_DYLIB" \
  -DSPM_INCLUDE="$SPM_INCLUDE" -DSPM_LIBRARY="$SPM_STATIC"
cmake --build build/native-full --parallel 4
~~~


### 独立运行目录

用仓库脚本完成编译后，下面的命令把原生工具、动态库、Metal 资源和依赖的许可文件放到一个新目录，在本机做临时签名。目标目录必须还不存在。

~~~sh
sh native/stage_macos.sh build/native-arm64
build/native-arm64/bin/vox-live --help
~~~

可以把这个目录整体移动，在使用时另外指定权重目录。其中带有网页和已署名的 FLEURS 示例，不包含解释器、模型、用户录音或运行日志。这个打包步骤用于本机测试，未做 Apple 开发者签名或公证。

只需要识别和翻译时，可以省略 `--extra tts`。在编译和打包时都加上 `--no-tts`，输出到单独目录，跳过 ONNX Runtime 和 SentencePiece。

~~~sh
sh native/build_macos.sh --no-tts --fetch
sh native/stage_macos.sh --no-tts build/recognition-arm64
build/recognition-arm64/bin/vox-serve --model models/Qwen3-ASR-0.6B-mlx-int8 --m4
~~~

## 原生常驻服务

在仓库根目录运行构建脚本后启动下列进程。权重和分词器在接收连接之前加载一次。服务用 C++ 调度推理，CivetWeb 处理本机 HTTP 和 WebSocket，运行时不启动 Python。

~~~sh
build/native-full/vox-serve --model models/Qwen3-ASR-0.6B-mlx-int8 \
  --m4 --mlx-wired-mib 1536 --port 8000 \
  --max-sessions 8 --max-batch-size 4 --batch-wait-ms 1
~~~

打开 [网页](http://127.0.0.1:8000/) 或在另一个终端使用原来的客户端。按 Ctrl+C 结束服务。它只监听 `127.0.0.1`，没有鉴权和 TLS。与 Python 服务同时启动时请分开端口。其他 Apple Silicon 上省略 `--m4`，使用通用 MLX 投影。识别权重可用环境变量 `VOXSTREAMKIT_MODEL` 指定。

~~~sh
curl -fsS http://127.0.0.1:8000/health
curl -N -F file=@examples/fleurs-cmn.wav -F stream=true \
  http://127.0.0.1:8000/v1/audio/transcriptions
build/native-full/vox-live --input examples/fleurs-cmn.wav --port 8000 --silence-ms 0
.venv/bin/python examples/stream_client.py examples/fleurs-cmn.wav
~~~

使用独立运行包时，在解压目录的另一个终端运行 `bin/vox-live --input share/voxstreamkit/fleurs-cmn.wav --port 8000 --silence-ms 0`。客户端不传 `--model`，使用常驻服务的权重。结束时应收到 `done`，此后在 `/health` 中可以检查 `active_sessions` 是否回落。

| 接口 | 原生服务的行为 |
| --- | --- |
| `/v1/audio/stream` | 16 kHz 单声道 PCM16LE。每个二进制消息 1–32000 字节，允许样本跨消息。发送 `{"type":"finish"}` 排空，或 `{"type":"cancel"}` 立即放弃。支持 `silence_ms`、`silence_db` 和 `fusion_rounds`。 |
| `/v1/audio/transcriptions` | 表单上传同规格 WAV。缺省返回 JSON，`stream=true` 返回 SSE。默认文件上限 32 MiB。 |
| `/v1/text/translations` | 可选 `--translation-model` 加载本地翻译权重。支持上下文和可选长度提示，常规解码忽略 `draft`。 |
| `/v1/audio/speech` | 可选 `--tts-model` 加载转换后的 Nano 目录。返回单声道 48 kHz PCM16LE，使用内置音色。 |
| `/health` | 可用模型、活跃会话、实际批大小直方图、混合前向次数、槽位复用和 MLX 内存。 |

沿用 [流式事件约定](../API.md#websocket-流式转写)。识别固定使用 200 ms 预览和 1000 ms 确认，每次保留 8 秒音频，在 24 秒换窗。已确认的文字只追加。一次换窗的 `final` 带有 `handoff`，只有 `done` 表示全部结束。静音定稿默认关闭，查询参数 `?silence_ms=1000` 可以开启。候选融合支持 0、3、4、5，开启后该路改为完整重放。原生版暂不提供动态跟随说话人、注意力对齐、数字后处理和句首保护。参数 `follow_voice=true` 会返回明确的禁用错误。

### 调度和内存

- 监听端口前先缓存与音频无关的固定提示词 KV，预热 1 到 `min(4, max_batch_size)` 路的前向计算。M4 还会预热环形缓存跨界和预览缓存插入。预热使用空白音频，测试状态在接收第一路请求前清空。可在 `/health` 查看初始化和预热合计的 `startup_ms` 及预热槽数 `prewarmed_slots`。预热不计入客户连接和组批直方图。
- 连接线程只处理传输和排队。每路最多积压 8 个输入块和 8 条结果，输入或输出满时施加背压。超过容量时，WebSocket 返回错误并以 1013 关闭，文件请求返回 503。
- 调度线程独占识别模型。每次前向后重新选择就绪流。下一块常规输入的行数由音频帧数、可复用的编码与文本前缀、提示词尾部和待校验草稿共同决定。首次请求、换窗和结束包可能没有估计。合计至少 48 行视作长预填充。新输入与在途续写仍可合批。
- 若较老的续写遇到长预填充，调度器根据近期长批次的实测每行耗时估计剩余预算，给新输入留出预填充时间和 50 ms 余量。到达等待阈值或连续优先执行步数上限就恢复轮转，最大阈值为 80 ms、7 步。这些阈值约束每次选批的决定。已经提交的 GPU 工作仍要完成，等待时间可能超过阈值。
- 各路分别更新梅尔谱，只合并变化的 100 帧卷积块。各路的双向注意力、KV 和转写状态独立。M4 把同一份 INT8 权重用于 1 至 4 行的向量乘，以及按行数选择的 16×16、8×32、16×32 分块矩阵乘。分段提交计算图，使 GPU 运行前几层时 CPU 可以继续构图。
- M4 贪心续写可把上一轮的句末标点作为一个附加候选，同时验证它和后一个预测。候选不匹配时立即裁掉对应 KV，保留当前模型预测。只有实际预测到终止符或达到既有长度上限才结束解码。候选融合模式不走这条路径。
- 槽位各自持有 PCM、Mel 工作区和各层 KV。预热范围外的槽位按需分配。归还时清空有效长度、历史和候选，保留标准容量供下一条连接复用。断连后仍在设备上运行的旧批次不能写入新会话。大于标准容量的 KV 会在归还时释放。空闲时预建下一窗的重叠音频，未完成的部分在首个新输入一起重放。
- `--cache-mib` 控制 MLX 进程级空闲分配缓存，默认 128 MiB。`--mlx-wired-mib` 用于 MLX 驻留设置。整个服务还会占用连接缓冲、音频、模型等内存。调试时可用 `--trace-latency` 打开排队、预填充、续写、等待下一步和回传前的计时。同批工作共用一次前向的时间。前台重放的音频计入预填充，`replayed_audio` 为词元数。流式转写的 `compute_ms` 不含全部排队和传输，端到端延迟以客户端接收时钟为准。
- 调试事件的 `timing.estimated_rows` 和 `timing.prefill_rows` 分别是首步整批新输入的预计与实际投影行数，预计为 0 表示信息不全。`largest_mixed_rows` 是该请求续写期间同批新输入最多的一次投影行数。同一前向可能影响多路，统计批次数请使用 `/health` 的 `long_mixed_batches`。

不启用翻译和合成时，服务只加载识别权重。开启后，翻译和合成各常驻一个实例，请求按模型串行使用。识别与翻译在 GPU 上按步交替。动态批处理的范围为 ASR，[M4 预填充与续写压测](../benchmarks/M4_NATIVE_GPU.md)以及[原生版与 Python 四路对照](../benchmarks/NATIVE_SERVER.md)均未启用翻译和合成。

## 原生同传

~~~sh
LIVE=build/native-full/vox-live
ASR=models/Qwen3-ASR-0.6B-mlx-int8
MT=models/HY-MT1.5-1.8B-4bit
TTS=build/nano-resident

# 在 M4 上用随附样本验证完整链路。模拟播放使用真实时钟，不访问设备。
VOX_NATIVE_PROFILE=1 "$LIVE" --model "$ASR" --m4 --wired-mib 1536 \
  --language zh --translation-model "$MT" --target en --tts-model "$TTS" \
  --input examples/fleurs-cmn.wav --simulate-playback \
  --output build/english.wav > build/replay.jsonl

.venv/bin/python -m benchmarks.native_report build/replay.jsonl
~~~

三套模型都指定时完全在进程内推理。只传 `--model` 就只做识别。需要翻译时加 `--target`，需要合成时再加 `--output`、`--speak` 或 `--simulate-playback`。启用的步骤若缺少对应权重参数，会走本机 `127.0.0.1` 的 API，端口默认 8000。传入无效权重路径直接报错。`--translation-model` 要求同时使用 `--model`。

- 进程内 ASR 接受 `zh`、`yue`、`en`、`ja`，默认 `zh`。译文目标支持 `zh`、`en`、`ja`、`ko`、`fr`、`es`、`de`。本轮主要验证中译英。TTS 使用预设音色，中文 Junhao、日文 Mei，其余 Ava。
- `--m4` 只适用于 M4 系列，使用和 Python 共用的 INT8 交错布局及 Metal 算子。其他 Apple Silicon 请省略该选项。`--wired-mib` 是本进程的 MLX 内存驻留上限，需要 macOS 15 以上，省略时沿用 MLX 默认值。
- `--silence-ms` 默认 1000，可设 400–10000 或 0。0 保持连续识别，直到文件结束才收尾。识别仍然每 200 ms 预览、1000 ms 确认。
- `--forecast-ms` 默认 300。暂停期间两次相同且有句末标点的预览可提前翻译，确认完全匹配才交给 TTS。设 0 关闭。
- 默认提前提交已稳定的整句。`--final-only` 等到静音定稿或窗口边界才提交。发生换窗时两种模式均跨窗拼接未完尾句。可选 `--clause-chars 16` 允许在足够长的中文逗号和分号处更早提交，避开部分条件句和成对否定。分句可能改变译法，默认关闭，不能和 `--final-only` 同用。
- 英文日期、时刻、数值和否定关系有启发式校验。歧义很小的日期错误可直接修正。其余有疑点的结果会完整重译一次。仍存疑时保留首译，标记 `needs_review`，不带入下一句的上下文。该标记不会阻止朗读，也无法验证所有人名、地名、行业术语或语义。

单独测翻译与朗读时，可以逐行从标准输入提供文字。`vox-translate` 的 `--context` 启用上一句参考，空行清空上下文。`vox-speak` 把各行以原速合成到一个新文件中。

~~~sh
printf '明天上午九点在二楼开会。\n' | build/native-full/vox-translate "$MT" zh en
printf 'Good morning.\n' | build/native-full/vox-speak "$TTS" en build/greeting.wav
~~~

### 连续处理多段独立录音

同一个进程可以重复传入 `--input`，每个文件建立一条新的会话。三套原生权重和不可变的预设音色前缀只加载一次，转录、翻译上下文、回声路径和播放队列逐文件清空。每个文件的事件带有从 0 开始的 `input_index`，各自从零开始计时并输出 `done`。若指定 `--output` 或 `--reference`，需按输入顺序每段各传一个。

~~~sh
"$LIVE" --model "$ASR" --m4 --translation-model "$MT" --target en --tts-model "$TTS" \
  --input examples/fleurs-cmn.wav --input examples/fleurs-cmn.wav \
  --output build/one.wav --output build/two.wav > build/two.jsonl
cmp build/one.wav build/two.wav
.venv/bin/python -m benchmarks.native_report build/two.jsonl
~~~

在 C++ 宿主内，先调用 `Session::finish()` 并销毁当前会话，再用相同的进程内适配器创建下一条会话。此接口只支持串行复用。取消或异常退出后重建适配器，API 客户端也需每条会话创建一个。

### 实体麦克风和扬声器

先用 `--probe` 确认默认输入和输出。`virtual_input: true` 代表虚拟输入，无法验证实际房间回声。下面的命令会申请麦克风权限并通过默认扬声器播放译音。

~~~sh
"$LIVE" --mic --seconds 30 --model "$ASR" --m4 \
  --translation-model "$MT" --target en --tts-model "$TTS" --speak
~~~

设备适配器将远端播放信号直接交给 VoiceProcessingIO，开启系统语音处理。`--no-agc` 可关闭自动增益。麦克风不会直通扬声器。采集结束后停止向识别器追加音频，保留输出回调，译音全部播完后才退出。只有文件回放使用 `--reference` 和软件消回声，避免叠加两次处理。

## 接入约定

1. `AudioPorts` 的输入和输出各使用一个单生产者、单消费者队列。设备回调只传递 48 kHz 单声道浮点样本，空位不足或饥饿都有计数。不要在音频线程调用模型、分配内存、写文件或等锁。
2. 工作线程每 20 ms 调用一次 `Capture::process`，末尾可短于一包。48 kHz 输入先经 97 抽头抗混叠滤波，再降采样到 16 kHz。自定义 `EchoCanceller` 收到同一时钟下的 16 kHz 麦克风和播放参考。默认线性 NLMS 估计 0–160 ms 的路径，双讲冻结更新，路径改变时复核候选。需要处理非线性失真或时钟漂移时请替换此模块。
3. 把每个 `Packet` 按顺序交给 `Session::send`，包括静音包。`endpoint` 是提示，`end_sample` 维护连续时钟。`Recognizer::receive` 由另一线程调用，`cancel` 必须能唤醒它。事件观察器由工作线程串行调用，长任务应自行排队。
4. `Recognizer`、`Translator` 和 `Synthesizer` 由宿主持有，寿命必须超过 `Session`。可将翻译和合成器指针设为空来禁用相应阶段。翻译和合成各有一个工作线程，每级默认最多等候 32 条任务。超限会显式报错。双工设备的输入队列默认 1 秒，输出队列 4 秒，预缓冲 240 ms。
5. 合成器按原速提交 48 kHz 单声道浮点块。块仅在回调内有效，回调接到空块时调用 `AudioPorts::finish_phrase`。只在工作线程等待播放空间。`Session::finish` 等待所有已定稿的翻译和合成完成，宿主还要继续驱动 `render`，直到 `queued() == 0` 才关闭设备。`cancel` 用于主动放弃，不保证排空。
6. 进程内识别保留 4 秒声学块，24 秒换窗时复用最近 8 秒已编码特征并重建对应缓存。换窗裁剪根据已确认词元的文本长度估算。追加音频后旧文本处于不同的注意力上下文，重新计算文本前缀，用一次前向验证最多 8 个候选词元。翻译预填充每 8 层、解码每个词元让出 GPU 给等待中的 ASR。

## 输出与计时

每行一个 JSON 对象。`partial`、`final` 中 `text` 是当前窗口完整可见文字，`stable` 是已确认的前缀。`handoff: true` 表示技术换窗，不能当成句末。`translation` 和 `first_audio` 附带原文 `source`。相同窗口可有多条译文，按到达顺序消费。`simulated_playback` 仅在文件静默回放时出现。`done` 报告启动、运行时长及合成、渲染、丢帧、欠载计数。

`end_ms` 使用输入音频时钟，`at_ms` 是就绪后经过的墙钟时间。`round_ms` 从送入本轮最后一包到收到结果，包含排队。`compute_ms` 包含原生识别计算和 `schedule_ms` 所记录的 GPU 调度等待。`since_final_ms` 从对应原文完整提交翻译开始计时。静默回放每 10 ms 调用一次真实队列的 `render`。测量的是交给回调的时刻，系统混音和扬声器声学延迟不在其中。

`VOX_NATIVE_PROFILE=1` 在标准错误输出模型加载阶段耗时，在原生识别事件中记录内存和累计缺页计数。`python -m benchmarks.native_report` 检查转录拼接、译文及合成顺序、模拟播放帧数，并按最近秩计算分位数。详见[实测记录与复现步骤](../benchmarks/NATIVE.md)。

本目录沿用仓库的 [PolyForm Noncommercial 1.0.0](../LICENSE)。模型、SDK 和测试素材各有独立条款。
