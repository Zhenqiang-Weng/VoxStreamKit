# VoxStreamKit 多路实时 API

一个服务进程共享本地识别权重，同时处理多路录音。每条连接独立开始、确认文字和结束。

| 使用场景 | 输入 | 输出 |
| --- | --- | --- |
| 麦克风、通话、实时字幕 | [WebSocket](#websocket-流式转写) 持续发送 PCM | 边录边返回 JSON 事件 |
| 已有录音，想先看到部分结果 | [HTTP](#http-文件转写) 上传 WAV，表单传 `stream=true` | 上传完成后逐轮返回 SSE 事件 |
| 只需要全文 | HTTP 上传 WAV，省略 `stream` | 完成后一次返回 JSON |
| [双语字幕](#本地双语字幕) | `POST /v1/text/translations` 提交一段已确认文字和目标语言 | 单段译文与服务端耗时 |
| [朗读译文](#流式朗读译文) | `POST /v1/audio/speech` 提交一段定稿文字和语言代码 | 流式 PCM16LE |

## 启动与试跑

在项目根目录运行，权重准备见[首页](README.md#快速试跑)。已下载到外盘的权重可以通过 `--model` 或环境变量 `VOXSTREAMKIT_MODEL` 指定。

使用 MLX INT8 时，可以[预先转换权重](GUIDE.md#mlx-int8-预处理)，再用 `--model models/Qwen3-ASR-0.6B-mlx-int8` 指向导出目录。服务就绪后，`/health` 中的 `mlx_prepacked` 为 `true` 表示已加载预处理权重。该选项与 M4 算子融合相互独立。

~~~bash
# Apple Silicon
uv sync --locked --python 3.12 --extra api --extra mlx
.venv/bin/voxstreamkit serve --backend mlx --mlx-bits 8

# PyTorch 用户改用以下两条
# uv sync --locked --python 3.12 --extra api --extra torch
# .venv/bin/voxstreamkit serve --backend torch --device auto
~~~

服务加载并预热后，在另一个终端访问 [HTTP 接口文档](http://127.0.0.1:8000/docs)。默认只监听本机，未提供身份认证和 TLS。需要远程接入时请配置带访问控制的反向代理，支持 WebSocket 升级并限制上传大小。一个设备上先使用单进程，多个 worker 会各自加载权重并划分队列。

~~~bash
curl -fsS http://127.0.0.1:8000/health
.venv/bin/python examples/stream_client.py examples/fleurs-cmn.wav
curl -fsSN -F stream=true -F file=@examples/fleurs-cmn.wav http://127.0.0.1:8000/v1/audio/transcriptions
curl -fsS -F file=@examples/fleurs-cmn.wav http://127.0.0.1:8000/v1/audio/transcriptions
~~~

## 网页演示

`serve` 同时提供 [网页工作台](http://127.0.0.1:8000/) 和 API。页面、音频处理脚本和[普通话样本](MEDIA.md#google-fleurs)随安装包提供，无需额外的前端服务。指定了 `--port` 时请把地址中的 8000 替换为实际端口。

- **播放示例** 会按原速播放 10.38 秒的 FLEURS 录音，并将音频逐包送入 WebSocket。无需麦克风权限。
- **开始录音** 会请求浏览器麦克风权限。请使用本机回环地址或 HTTPS。音频在浏览器中转为 16 kHz 单声道 PCM16，每 20 ms 发送一次。停止时会送出尾包并等待终稿，取消则只保留已确认文字。
- **上传音频** 支持选择或拖放一个浏览器能解码的文件，例如 WAV、MP3 或 M4A。页面在本机解码、混合声道并重采样，再上传 WAV，通过 SSE 接收结果。原文件上限为 128 MiB，转换后的文件受服务端 `--max-upload-mib` 限制，默认 32 MiB。

深色文字包括已定稿的段落和当前段的稳定前缀。紫色虚线标出的预览会随新结果更新。复制和下载只取已确认文字。开始新任务会清空上次结果，需留存时请先下载。

### 本地双语字幕

此功能需要 VoxStreamKit v0.7.0 或更高版本、Apple Silicon 和 `api`、`mlx` 两组依赖。语音仍由 Qwen3-ASR-0.6B 识别。翻译使用独立的 [HY-MT1.5-1.8B](https://huggingface.co/tencent/HY-MT1.5-1.8B) [MLX 4 位权重](https://huggingface.co/mlx-community/HY-MT1.5-1.8B-4bit)，下载约 961 MiB 的模型文件及配套配置。权重目录可以改成外盘路径。服务运行时只读取本地模型。

~~~bash
uv sync --locked --python 3.12 --extra api --extra mlx
MT_MODEL=models/HY-MT1.5-1.8B-4bit
.venv/bin/hf download mlx-community/HY-MT1.5-1.8B-4bit \
  --revision f6911967a04cfbeb2246a164fe1af5da2cc093ad \
  --include '*.json' --include '*.safetensors' --include '*.jinja' \
  --local-dir "$MT_MODEL"
.venv/bin/voxstreamkit serve --backend mlx --m4-ring \
  --preview-cache --fast-rollover --batch-wait-ms 1 --latency-guard adaptive \
  --translation-model "$MT_MODEL" --m4-translation
~~~

打开[演示页](http://127.0.0.1:8000/)，点击「播放示例」或使用麦克风、上传文件。中文原文默认译成英语，也可选日语、韩语、法语、德语或西班牙语。选择「仅原文」会停止发起翻译请求。省略两个翻译参数即可只加载识别模型。

- 网页以已定稿的文字和当前段的 `stable_text` 更新译文。短于 4 个字符的未完句会等待下文，遇到句末标点或收到 `done` 时立即处理。默认从第 48 个字符开始寻找长句分隔符，最迟在第 96 个字符处切开。开启朗读会提前按分句提交，详见下节。
- 切换语言时，先译最新的可用句子。网页优先处理新增原文，空闲时从近到远补齐历史。朗读时新分句定稿可以中断正在进行的回补，缺少的字幕稍后会重试。「历史待补」显示缺少的段数。缺口用省略号隔开，补齐后才允许复制或下载整篇译文。
- 切回同一语言时，网页只恢复本次会话内原文范围和文字都匹配的译文。清空或开始新任务会丢弃缓存。切换时取消旧请求，翻译进程检测到断开后会在解码步骤之间停止，迟到的结果不会覆盖新语言。失败的段落可以单独重试。
- `--m4-translation` 仅用于 M4 上的 4 位仿射量化翻译权重（每组 64 个值），其他 Apple Silicon 可省略此参数并改用对应的识别配置。翻译端合并 Q/K/V 和门控、上投影。网页为增长中的未完句提供同语言暂译作为候选，后端根据新原文每组最多核对 6 个 token，遇到分歧就裁掉未接受的 KV 并续写。每个请求都重新编码原文。批量计算的舍入可能改变暂译，网页定稿时不带候选重新解码。
- 启用 `--m4-translation` 后，识别调度器向翻译进程标记 GPU 忙闲。实时识别过程中，翻译预填充仍一次使用完整上下文，每 8 层完成一次计算，检查是否要让识别先运行。翻译在预填充前预留 70 ms，组间预留 35 ms，单次最多等约 165 ms。解码步预留 12 ms，单次最多等约 105 ms，避免连续多路识别让翻译一直停住。已发出的 GPU 计算会正常完成。`GET /health` 的 `translation_priority` 包含本次启动以来的避让次数 `yields` 和累计等待 `wait_ms`。
- 「本次翻译」显示网页为本次字幕更新等待译文的耗时。普通翻译从发起请求计到收到译文，复用预译时只计确认后剩余的等待。它不包含等待原文确认的时间。下方的首字、每轮耗时和 CSV 只统计语音识别。翻译进程与识别进程共享 GPU 和统一内存，开启双语时请单独评估系统负载。

#### 文本翻译接口

用 `GET /health` 中的 `translation_targets` 获取可用目标语言代码和显示名。未启用时返回空对象。源语言跟随 `serve --language`，不会出现在目标列表中。

~~~bash
curl -fsS http://127.0.0.1:8000/v1/text/translations \
  -H 'Content-Type: application/json' \
  -d '{"text":"这并不是告别，我们明天还会再见。","target_language":"en"}'
~~~

当 `GET /health` 返回 `m4_translation: true` 时，可以为未完句额外传入 `draft`，内容是上一次暂译，最多 768 个字符。切换目标语言和定稿时请省略该字段。普通翻译路径会忽略候选。

可选的 `speech_budget` 用于控制当前分句的口语译文长度，取 4 至 96 的整数。目标为中、日、韩语时按字符数提示，其他支持的语言按词数提示。客户端根据待播时间给出目标，服务端不持久化队列状态。省略时保持普通译法。

~~~bash
curl -fsS http://127.0.0.1:8000/v1/text/translations \
  -H 'Content-Type: application/json' \
  -d '{"target_language":"en","text":"因为天气的原因，我们今天下午三点的会议改到明天。","speech_budget":10}'
~~~

长度目标允许超出。解码仍然生成完整译文，不按字数截尾。服务端在精简时检查数字、大写标识符和部分否定表达。校验支持全角数字、部分中文序数、小于 100 的整数百分比，以及日英百分号写法。检测到数值不一致、明显漏译否定或中译英问句丢失问号时，去掉长度目标重译一次。规则只能识别部分风险，不能验证整句语义。英文和日文超过预算时还可缩短部分固定表达，例如去掉日语同一句里的重复推测语气。

可选的 `context` 传入上一段已定稿的原文和相同目标语言的译文，两者必须各占一行，长度上限分别为 120 和 384 个字符。通常后端会把上一段译文放入已完成的前缀，只生成当前段。中译英时，如果每两个汉字的预算至多为一个英文词，且判为独立分句，后端会改用两条短字幕示例作为前缀，减少上一句长译文的影响。有明显指代、数字或条件词时优先保留上下文。发现输出误带示例、重复上文或出现额外编号时会重试。以下请求返回第二句的译文。

~~~bash
curl -fsS http://127.0.0.1:8000/v1/text/translations \
  -H 'Content-Type: application/json' \
  -d '{"target_language":"en","text":"它在桌上。","context":{"text":"我买了一个红杯子。","translation":"I bought a red cup."}}'
~~~

网页在启用 M4 翻译或朗读时自动带上紧邻前一句的定稿。暂译、翻译失败的句子和切换语言前的历史字幕不会用作上下文。切换语言、清空或修正原文后会从新确认的句子重新建立上下文。已有定稿不会因后文到达而回改。

同时启用 M4 翻译和朗读时，网页可以提前翻译包含未确认尾部的分句。通常要求连续两轮出现相同的完整分句，前面没有待提交译文，翻译器空闲。发送时，候选至少 18 个字符，若只差一个标点或「啊，」这样的语气词加标点则放宽到 12 个字符。通常已有至少 10 个位置确认，预览补充部分不能长于已确认部分。如果连续两轮连下句开头的两个位置也相同，允许 9 个位置已确认，预览部分最多多 1 个位置。连接词后暂时出现的逗号可能在下一轮消失，可先尝试连读的预译。最终保留逗号时，连读候选会被撤销。

长句后紧跟短问句时，网页优先准备前面的长句。连续两轮正文相同，但预览把句号改成逗号时，若后面紧跟不超过 12 个字符的问句，可以按上一轮的句号做预译。此时可以中止当前分句的暂译或过时的预译。如果连续两轮出现相同的句号结尾，句长至少 20 个位置，尚有 4 个以上位置待确认且已确认至少 60%，允许提前计算简洁译法。若先前的句号出现过早，可以用更长的同前缀候选替换一次。只有后续预览出现短问句才会采用这次精简，否则回到正常翻译流程。

使用预译前，网页会核对确认的正文、分句边界、目标语言和上一句双语上下文。普通分句还要求标点一致。关闭朗读、清空或切换语言会撤销预译。

短问句前有一种提前断句的情况。同时开启 M4 翻译和朗读时，如果连续两轮预览都在已确认正文末尾显示逗号或句号，后接相同的 2–12 字中文短问句且带有疑问词或语气词，网页可以先提交这段正文。正文通常需要至少 16 个位置。若长句已在逗号处断开，末段至少含 10 个汉字且与前段合计至少 20 个位置，也可以提前提交。句末连接词未说完时继续等待。

提前断句允许沿用已核验正文的预测标点作停顿提示。日语目标统一用句号翻译这段完整陈述。问句本身仍须等到原文确认才播放。后续确认的分隔标点计入下一段原文范围，不单独朗读。若此时切换目标语言，前句和问句可能用不同语言播放。若预览随后改口，已经播出的断句无法撤回。

一次请求返回一个 JSON 对象，`text` 是译文，`target_language` 是目标语言代码，`elapsed_ms` 包含服务端排队和生成时间。接口不保存会话，客户端需自行合并或替换未完句。WebSocket 和 SSE 的识别事件格式不变。

请求体上限为 4096 字节。空白、超过 120 个字符的文字或不支持的目标语言会返回 422。服务未启用、推理失败或翻译队列已满时返回 503。队列容量与 `--max-sessions` 取值相同，独立于音频会话名额。排满时响应带 `Retry-After: 1`。

### 流式朗读译文

TTS 从 VoxStreamKit v0.8.0 起提供，默认关闭。下例在 Apple Silicon 运行识别和翻译，另用 ONNX Runtime CPU 合成译文。权重根目录可以放在外盘。两个子目录分别来自 [Nano 100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX) 和 [音频编解码器](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX)。翻译权重准备见上节。

~~~bash
uv sync --locked --python 3.12 --extra api --extra mlx --extra tts
TTS_ROOT=models
.venv/bin/hf download OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX \
  --revision 1a901c370ea95b087bb36ed0b6e227c51c9801ef \
  --local-dir "$TTS_ROOT/MOSS-TTS-Nano-100M-ONNX"
.venv/bin/hf download OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX \
  --revision ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae \
  --local-dir "$TTS_ROOT/MOSS-Audio-Tokenizer-Nano-ONNX"
.venv/bin/voxstreamkit serve --backend mlx --m4-ring --preview-cache --fast-rollover \
  --latency-guard adaptive --batch-wait-ms 1 \
  --translation-model models/HY-MT1.5-1.8B-4bit --m4-translation \
  --tts-model "$TTS_ROOT" --tts-threads 2
~~~

在「实时译文」右上角点扬声器后再开始输入。使用麦克风时建议戴耳机。字幕和语音使用同一份定稿译文。字幕不会等待朗读完成。启用 M4 翻译和语音合成的服务会在其他模型加载后执行识别预热，关闭预热时跳过此步骤。

WebSocket 和 SSE 的 `done` 事件表示识别输入已经处理完。网页此时释放识别连接，继续完成末句翻译和历史补译。启用朗读后还会等合成队列清空，直到 Web Audio 最后一个播放节点触发 `ended`。这期间网页显示「正在完成翻译」或「正在播完译文」，保留最后的字幕，完成后才重新开放录音和上传。关闭朗读可立即停止声音并继续翻译。点「取消」会立即终止整个任务。翻译或朗读失败时网页会显示提示。

- **提前提交语义完整的分句**。朗读模式下，首段累计 6 个中日韩文字、后续段累计 10 个后，逗号等停顿可以触发定稿。完整的时间状语可在已确认的逗号处提前切开。其他文字分别按 22 和 38 个字符寻找停顿。连续 40 个中日韩文字仍没有停顿时强制切分。
- **提前释放正文**。在支持预译的 M4 朗读模式下，如果正文已确认，连续两轮又在同一位置预测相同的句号或逗号和后续两个汉字，网页可以先提交正文。通常至少需要 10 个已确认汉字，逗号处另有长度和句尾检查。长句在已确认的逗号之后可以提前提交不少于 5 个字的收尾部分，此时需要连续两次预测句号。预览中的后续字不会送去播放。实际分隔符确认后由下一段接收，保留原文索引。这是启发式断句，后续修正标点不能撤销已播的语气。
- **按预计播放时长翻译**。网页最近 4.5 秒的原文确认速度用于估计下一分句何时到达。播放器分目标语言记录每个字或词的实际播放时间，扣除已排程、等待合成的前文及首包预留，换算出当前句的 `speech_budget`。早期样本不足时沿用排队时长和下一句是否即将到来的判断。短问句和含数字、缩写、书名号或常见否定词的短句优先保留普通译法。模型可以超过目标，不按字数截断。暂译和历史补译不带长度目标，命中预译时沿用该次的长度选择。时长目标不修改播放倍率。
- **长句预合成**。网页在合成队列空闲时，可以把译好的单个候选提前交给同一个语音接口。短问句前的长句和只剩很短尾部待确认的长句优先。候选 PCM 暂存在播放器之外，不写入播放时钟，最多保留 3 秒。原文核验完成后，还会比对起止位置、语言、译文和标点处理模式。失配、取消、失败或超限时丢弃，按正常流程处理定稿。播放顺序始终按照原文位置，短问句不会盖住上一句。
- **合成与排队**。译文按原文顺序入队。网页仅为朗读规范引号和句末省略号等标点。最多同时请求两段，预取还受可用合成名额和缓冲时长限制。只有队首可以进入播放时钟。若预合成已备好至少 560 ms 原速音频且当前没有其他排程，核验通过后只留 20 ms 启动时间。队首已起播但还在合成且缓冲不足时，暂停发起下一段合成。
- **首段缓冲**。估计首句原速时长至少 4.5 秒时，播放器优先攒足 960 ms 原速音频。若合成提前结束或提交后已过 600 ms，就用已有音频启动。若还未收到首包，仍需等待。长开场的目标语速最高为 1.60 倍，按约 720 ms 的窗口排程，缓冲偏低时减速。首段正在合成和播放时，若缓冲不足 640 ms，就暂缓下一句预取。短开场沿用原来的启动方式。
- **切换目标语言**。字幕立即切换。已起播的分句会继续合成并播完，尚未起播的预取和排程会被撤销，随后从最早未播的原文位置用新语言继续。若首句尚未出声，新语言会重新判断是否需要首段缓冲。重复选择当前语言不会清空待播队列。旧句收尾期间可准备新译音，两句不会重叠。首条新译音的等待取决于旧句剩余时长、新原文何时确认和合成耗时。关闭朗读、选择「仅原文」、取消或清空仍然立即停止。
- **动态语速**。网页以 80 ms 为一组整理 PCM，向 Web Audio 提前安排约半秒声音。根据译文长度、相邻提交间隔、排队时间和已有音频缓冲，在 1.00 到 1.90 倍之间逐步调节目标语速。对齐相似波形再交叠淡化，两个声道同步处理。积压时可压缩持续低能量停顿，变速前通常保留前 180 ms，追赶时保留前 120 ms。缓冲不足时自动减速。连续快语速仍可能积压，正常播放不会为了追赶而跳过整句。

朗读时会对送入翻译模型的中文做少量口语清理，例如去掉停顿前的「啊」和句首独立的「就是说，」。原文显示和位置索引仍使用完整识别文本。日语默认音色的短问句单独使用另一组固定采样随机数，以减少重复拖音。

日语 Mei 音色遇到 1–16 个日文字符、末尾带句号、叹号或问号的单句时，合成端会检查句尾。累计有声帧时长至少达到 480 ms 和每字 75 ms 两者中的较大值，并检测到至少 80 ms 的低能量尾音后，提高下一步采到结束标记的概率。模型仍须给出结束信号。语音码本采样和已生成的 PCM 不变。包含内部标点、数字、混合拉丁字母及较长的句子沿用原逻辑。该规则无法保证所有读音都在正确位置结束。

默认中文音色 Junhao 在短句说完后偶尔会接着说无关内容。对以句号、叹号或问号结尾的 1–8 个汉字单句，累计有声时长达到 320 ms 和每字 100 ms 中的较大值，并出现至少 160 ms 连续低能量尾音后，合成器会提高结束标记的采样概率。其他中文音色及句中带标点的长句不受此规则影响。

朗读期间，已显示的暂译可以合并不足 5 个字符的追加更新。M4 翻译与合成队列同时活跃时，新句不足 12 个字符或已有暂译增加不足 10 个字符，可以等下一次更新再翻译。分句定稿、短问句定稿和结束事件仍立即处理。切换语言时，网页优先翻译当前句，历史回补等合成队列空闲再发起，请求之间至少间隔 1.2 秒。连续朗读时，历史字幕可能等到流结束后才补齐。结束时取消限速，历史补译仍然只更新字幕。分句和变速都在网页客户端执行。直接请求语音接口会收到原速 PCM。[三分钟回放结果与计时口径](benchmarks/TTS.md)

单独调用 TTS 只需启用 `--tts-model`。例如已安装 ffplay 时可直接试听。

~~~bash
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  --data '{"language":"en","text":"The next sentence is ready."}' \
  | ffplay -nodisp -autoexit -f s16le -ar 48000 -ch_layout stereo -i -
~~~

- 请求包含 `text`、`language` 和可选的内置音色名 `voice`。支持 `zh/en/ja/ko/fr/de/es`。语言用于选择默认音色，输入应为目标语言的文字。当前默认中文 Junhao、日语 Mei，其余 Ava。每次请求传一段完整文字，模型逐帧返回音频。Nano 每帧约 80 ms，长段按 48 个 token 的预算优先在标点处分句。
- 可选的 `playback_id` 是 1–64 个字符的播放队列标识。同一队列发起下一句请求时，服务端先让它返回首包，再等当前句合成结束或断开后继续生成。这样预取不会一直分走当前句的计算时间。请为不同播放器和每次切换目标语言生成独立标识，及时读取响应或取消请求。不同标识及省略标识的请求仍可交错生成。播放顺序由客户端维护。
- 成功时响应类型为 `application/octet-stream`，不包含 WAV 头。读取 `X-Sample-Rate`、`X-Channels`、`X-Audio-Encoding`。当前为 48000 Hz、双声道交错、`pcm_s16le`。网络分包可能拆开单个采样点，需要保留余数字节。断开 HTTP 连接可取消后续生成。
- 请求上限 4096 字节、768 个字符。未启用或合成名额已满返回 503，满载时有 `Retry-After: 1`。空白、未知音色或不支持的语言返回 422。流开始后发生推理故障时连接会提前结束。
- `/health.tts` 关闭时为 `null`，开启后报告后端名、音频格式、音色、合成并发数和上限。每个请求独立维护状态，合成名额上限等于 `--max-sessions`，不占用 ASR 名额。`--tts-threads` 控制单个 CPU 算子可用的线程数。一个常驻工作线程按 PCM 块轮转，避免整句占住执行器。
- 自定义合成器可实现 [SpeechBackend](src/voxstreamkit/tts.py)，通过 `create_app(tts_loader=工厂函数)` 注入。工厂函数无参数，返回常驻实例。`stream(text, language, voice)` 逐块产出交错 PCM16LE 字节，单声道和双声道均可。可变状态应归每个迭代器独立所有。无需更改 ASR 事件、翻译模型或播放器。

### 延迟与每轮耗时

| 页面指标 | 计时方法 |
| --- | --- |
| 实时输入的首字延迟 | 从连续两个 20 ms 帧超过能量阈值的首帧起点，到浏览器收到覆盖开口后音频的首个含文字或数字的结果。使用 `performance.now()`，排除设备授权和建连。 |
| 文件的请求首字 | 从浏览器发起 POST 到首个含文字或数字的结果，包含上传与服务端处理，排除浏览器解码时间。 |
| 首次确认 | 从对应起点到首条含确认文字的结果，见「逐轮明细」。 |
| 语音首包 | 从新译文定稿到浏览器读到第一份完整的 PCM 采样帧，包含排队时间。声音实际播放还受播放缓冲和前一句剩余时长影响。 |
| 本轮和平均耗时 | 服务端 `compute_ms` 和本次全部有效计算轮次的均值。没有重算的定稿事件不会重复计数。曲线展示最近 30 轮，CSV 包含全部计算轮次。 |
| 收发耗时或返回间隔 | WebSocket 从该轮最后一包发出计到收到结果。SSE 取相邻计算结果的到达间隔，第一轮从 `ready` 开始。 |

开口检测默认阈值为 −48 dBFS，可在「识别设置」调整。检测仅用于计时，噪声和轻声可能影响估计，未检测到开口时显示横线。预览首字可能被修订。文件按请求计时，静音时产生的预测也可能是首条结果。浏览器计时不包括绘制到屏幕的时间。

## Python 实时客户端

服务端安装的 `api` 依赖已经包含 WebSocket 客户端。只运行客户端的机器可在项目根目录安装 `python -m pip install '.[client]'`，需要麦克风时改用 `'.[client,mic]'`。客户端无需下载模型，也无需安装 MLX 或 PyTorch。

~~~bash
# 原速回放，每 20 ms 发送一包。将地址换成自己的服务即可
python examples/stream_client.py examples/fleurs-cmn.wav --url ws://127.0.0.1:8000/v1/audio/stream
# 实时录音，按 Ctrl+C 停止采集并等待终稿
python examples/stream_client.py --mic
~~~

[示例](examples/stream_client.py)中 `〔〕` 内是可修改的预览，外面是已经确认的文字。每行开头的时间表示服务端收到的累计音频位置。首条预览可能为空或后续被修改。

将自己的异步音频源传给 [`stream_pcm`](src/voxstreamkit/client.py) 即可双向收发。每次产出一包 16 kHz 单声道 PCM16LE 字节，推荐每 20 ms 产生 640 字节。无需 WAV 头。客户端会拆分超过 32000 字节的包，结束时自动发送 `finish`。

~~~python
import asyncio
from contextlib import aclosing

from examples.stream_client import playback
from voxstreamkit.client import stream_pcm

async def recognize(packets):
    url = "ws://127.0.0.1:8000/v1/audio/stream"
    async with aclosing(stream_pcm(packets, url=url)) as events:
        async for event in events:
            if event["type"] == "partial":
                print("预览", event["segment"], event["text"], flush=True)
            elif event["type"] == "final":
                print("定稿", event["segment"], event["text"], flush=True)
            elif event["type"] == "done":
                print("总时长", event["duration_ms"], "ms")

asyncio.run(recognize(playback("examples/fleurs-cmn.wav")))
~~~

这里的 `playback` 仅用于复现一次原速输入。接入实时设备时，将它换成自己的异步字节流。正常结束时让音频源自然结束并读到 `done`。如果提前退出，`aclosing` 会关闭连接并取消发送任务，剩余音频会被放弃。服务器的 `error` 事件会转成 `RuntimeError`。多路识别为每个音频源分别调用一次 `stream_pcm`。

## M4 低延迟设置

需要同时接入多路时，可以启用只用于预览的音频及文本 KV 缓存。下面的命令与[优化后的并发实测](benchmarks/M4.md)和[四路 10 分钟随机进出压测](benchmarks/SOAK.md)配置一致。

~~~bash
.venv/bin/voxstreamkit serve --backend mlx --mlx-bits 8 \
  --preview-cache --batch-wait-ms 1 --max-batch-size 4
~~~

每个 1 秒确认点都重新编码当前 4 秒窗口的有效音频，并重放完整的已确认文字。中间四个预览点只为新帧计算编码器注意力，已确认文字中最近 8 个 token 仍重新计算。更早文字的 KV 来自上一次完整确认，键的位置按本次音频长度旋转校正。近似预览不会覆盖这份缓存。若录音恰好在近似预览时结束，服务会按同一音频时间再返回一次完整解码的 `final`。

该选项默认关闭，适用于 MLX 贪心解码。预览内容和修改次数会有变化。连接开启 `fusion_rounds` 后自动切回完整重放，实际配置见 `ready.preview_cache`。PyTorch 保留完整重放路径。

### 提前重建换窗缓存

M4 上的四路实时服务可在启动时开启 `--fast-rollover`，默认关闭。下面的配置与[十分钟实测](benchmarks/ROLLOVER.md)一致。

~~~bash
voxstreamkit serve --model models/Qwen3-ASR-0.6B-mlx-int8 --backend mlx \
  --m4-compact --preview-cache --fast-rollover --batch-wait-ms 1 --max-batch-size 4
~~~

在默认的 24 秒上下文中，MLX 工作线程会在第 20 秒和第 24 秒各得到一块已定稿的 4 秒音频。队列空闲时，它从新提示头开始，按顺序为这两块音频独立建立 KV。每次只处理一条流，之后重新检查前台请求。若时间不足，下一轮只重放尚未预建的音频。原窗口中受更早音频影响的 KV 会被丢弃。

换窗前未确认的文本仅用作候选，首轮会在新上下文里重新验证。模型拒绝某个候选时，服务丢弃该位置及后续候选的 KV 并继续解码。默认调度器允许换窗后的续写优先执行至多两个解码步骤，其他已就绪的续写可一起合批。自适应模式另有等待上限，见下文。预览和确认节奏保持 200 ms 和 1000 ms。

`/health` 和 WebSocket 的 `ready` 返回 `fast_rollover`。换窗时，`final` 事件中的 `handoff.prepared_audio` 表示实际采用的预建音频 token 数，默认模型完整预建为 104。`/health` 中的 `prepared_audio_tokens` 累计所有预建工作，包括随后断开的流。`preparation_failures` 记录预建失败次数。失败后服务从保留的音频投影重新计算。

仅固定长度音频重叠支持此选项，可以搭配下文任一种文本对齐方式。缺少音频 KV 预建接口的后端仍会在换窗时重放保留音频。

### 换窗调度与分段计时

下面的开关用于排查多路实时输入的长尾延迟，默认全部关闭。M4 上可用[四路回放报告](benchmarks/TAIL_LATENCY.md)里的配置复测。

~~~bash
voxstreamkit serve --model models/Qwen3-ASR-0.6B-mlx-int8 --backend mlx \
  --m4-compact --preview-cache --fast-rollover --batch-wait-ms 1 --max-batch-size 4 \
  --latency-guard adaptive --mlx-wired-mib 1536 --trace-latency
~~~

- `--latency-guard strict` 从服务收到整块音频时计算等待时间，已积压的输入可以立即参与合批。下一块预计会在一次 KV 预建结束前到达时，调度器先等这块输入。没能提前完成的保留音频 KV 在换窗前单独补建。
- `--latency-guard adaptive` 估算推迟一次的代价，按下一次换窗的先后顺序利用空闲时间。若让出当前空档可能赶不上换窗，就先完成紧迫的预建。已经排队的前台请求始终优先。省略模式名时使用 `adaptive`。音频 KV 预建需要 `--fast-rollover`。
- `--m4-experimental` 启用 M4 INT8 双缓冲、短续写异步提交和贪心草稿重验，包含 `--m4-compact`。同时开启 `--latency-guard adaptive` 时会调整续写优先级，空档不足以完成预建时让行，来不及预建的部分随新音频合并重放，耗时计入预填充。单独使用 `adaptive` 仍在换窗前单独补建。实验配置在[两次四路压测](benchmarks/ADAPTIVE.md)中未稳定降低超时率，默认关闭。可通过 `/health` 的 `m4_experimental` 核对。
- `--m4-ring` 在 M4 INT8 后端启用[环形 KV 和分块注意力](benchmarks/M4_RING.md)，同时启用 compact、短续写异步提交和贪心草稿重验。它与 `--m4-experimental` 互斥。两者都默认关闭。
- `--mlx-wired-mib 1536` 在支持的 macOS 15 及以上版本给当前进程中的 MLX 设置 1536 MiB 内存驻留预算。该值不限制服务总内存，也无法保证全部权重驻留。服务退出时恢复原值。默认值 0 保持原有设置。
- `--trace-latency` 在 WebSocket 常规音频更新中增加 `timing`、`replayed_audio` 和二次草稿验证的提议数 `retry_tokens`、接受数 `retry_accepted`。不需要排查延迟时可以关闭，原有 `compute_ms` 字段保留。文件上传接口不发送这些分段计时。

| `timing` 字段 | 计时范围 |
| --- | --- |
| `received_s`、`sending_s` | 服务端收到当前块末包、准备发送当前更新时的 Python `perf_counter()` 秒数。只在同一主机、同一时钟基准下与客户端时间戳相减 |
| `backlog_ms` | 从收到末包到本路提交推理，包括等待上一轮完成 |
| `dispatch_ms`、`requeue_ms` | 首次进入工作线程前的等待、后续解码步骤之间的等待 |
| `peer_kv_ms`、`kv_ms` | 当前请求等待同批其他流补建 KV 的时间、本路现场补建时间 |
| `handoff_ms` | 本路切换上下文的时间，与上一段 `final.handoff.compute_ms` 相同，只算一次 |
| `prefill_ms` | 本批首步，包含编码、新音频和文字预填充、草稿验证及首个预测。若 `replayed_audio` 大于零，还包含合并重放的保留音频 |
| `decode_ms`、`continuations` | 后续自回归批次总耗时及步数。首步即可结束时均为 0 |
| `mixed_steps`、`mixed_decode_ms` | 本路续写与其他流新音频合批的步数和耗时。已经包含在 `continuations` 和 `decode_ms` 内 |
| `long_mixed_steps`、`long_mixed_decode_ms` | 上一项中，新输入合计至少 48 个待投影位置的批次。含提示头、音频、新算的文字和草稿，排除直接插入的预览 KV。耗时含同批编码与当前流的计算，不能与 `mixed_decode_ms` 相加 |
| `worker_cpu_ms` | 模型线程参与本轮所有批次的线程 CPU 时间。包含 Python 和本机库执行，不能用作 Python 独占耗时，也不加到墙钟时间中 |
| `publish_ms` | 工作线程完成到服务准备发送，包含交接时先发送上一段定稿的时间 |
| `background_kv_ms`、`dispatch_in_kv_ms` | 辅助统计。前者是提前进行的 KV 工作，后者是调度等待与后台预建的重叠部分，均不再加到本轮总耗时 |
| `rebuilt_tokens` | 本路现场单独补建的音频 token 数。从 `handoff.prepared_audio` 减去此数可得到实际采用的后台预建量 |

以上时间按请求实际经历的批次墙钟时间统计。共用同一批的不同流会看到重叠时间，不能跨流相加。服务端 `/health` 中的 `deferred_preparations`、`deadline_preparations` 和 `foreground_audio_tokens` 分别累计推迟预建、为临近换窗保留空档的次数和现场补建的 token 总数。开启分段计时后，`max_loop_lag_ms` 记录服务启动后每 20 ms 定时回调相对计划时刻的最大迟到量，`max_ws_send_ms` 记录计时更新调用 `send_json` 的最长时间。客户端收到结果的时刻仍需在客户端记录。

### M4 环形 KV 与短续写优先级

~~~bash
voxstreamkit serve --model models/Qwen3-ASR-0.6B-mlx-int8 --backend mlx \
  --m4-ring --preview-cache --fast-rollover --batch-wait-ms 1 --max-batch-size 4 \
  --latency-guard adaptive --mlx-wired-mib 1536 --trace-latency
~~~

服务默认每 200 ms 预览，每 1000 ms 确认。Python 用 `load_backend(..., backend="mlx", mlx_bits=8, m4_ring=True)`，文件转写也能加 `--m4-ring`。每路每层常规分配 544 个 KV 位置，预建时划出 128 个位置，用于从新提示头重建保留音频。任一侧超长会先独立扩容。确认轮仍按当前音频重新计算文字。

只有服务端同时开启 `--latency-guard adaptive` 时才改变调度。预期要确认、换窗、结束或同时收到多路新输入时，调度器会优先处理比新输入更早到达的续写。普通续写最多连续优先 4 步，新输入等待满 50 ms 即重新参与合批。确认轮已耗时至少 100 ms，且比最早等待的新输入早到至少 30 ms 时，上限变为 6 步和 80 ms。阈值按块时长等比缩放。调度器只在两次前向之间检查，无法中断已提交的 Metal 工作。缺少的重叠音频随换窗首轮新输入一起计算。

可用 `/health` 检查 `m4_ring`。计数器从服务启动时累计，比较一段时间时取前后差值。

| 字段 | 含义 |
| --- | --- |
| `m4_ring_tiled`、`m4_ring_wrapped` | 使用分块或向量内核的请求数，其中跨环尾的请求数。按每次语言模型前向中的每路请求统计 |
| `m4_ring_grows` | 原有空间不足、需要另行分配的请求数 |
| `protected_decode_steps` | 遇到预计较重的新输入时选择单独续写的批次，包含在 `priority_steps` 中 |
| `long_mixed_batches` | 实际有至少 48 个新预填充位置且含续写的批次。同一批可影响多条流 |

### 换窗时对齐文本

在服务启动命令中追加 `--text-alignment attention`，可在 24 秒上下文中按实际保留的 8 秒音频校正文本切点。默认 `lexical` 只用临时字数估计。`/health` 和流式连接的 `ready` 均报告 `text_alignment`。

两种策略的 WebSocket 和 SSE 都在发生换窗的 `final` 事件中返回 `handoff`。普通结束事件不带这个字段。`handoff.compute_ms` 是服务内部交接耗时。它不包含随后第一轮预览的推理、排队和网络耗时。`handoff.alignment` 在字数法下为 `null`，注意力模式下提供以下信息。

| 字段 | 含义 |
| --- | --- |
| `audio_cut` | 从旧上下文起点丢掉的投影音频 token 数，不含提示词 |
| `lexical_cut`、`cut` | 字数法估计和实际丢掉的文本 token 数，都从旧段隐藏前缀起点计算 |
| `reason` | `attention` 表示采用注意力结果，其余值说明回退原因 |
| `cached` | 本次是否复用了满窗预填充的注意力查询和键，和是否采纳切点是两个独立判断 |

这些数字只描述模型内部上下文。客户端仍按段拼接 `final.text`，无需再次裁字。详细结果见[换窗对齐测试](benchmarks/ALIGNMENT.md)。

### M4 算子融合

在 Apple M4 系列上使用 Qwen3-ASR-0.6B-hf 和 MLX INT8 时，可以追加 `--m4-fusion`。它合并解码器的 QKV 和前馈投影，用自定义 Metal 内核处理归一化、位置旋转和预览 KV 插入。该选项与 `--preview-cache` 分开控制，保持原有的预览与确认间隔。

~~~bash
.venv/bin/voxstreamkit serve --backend mlx --mlx-bits 8 \
  --m4-fusion --preview-cache --batch-wait-ms 1 --max-batch-size 4
~~~

`/health` 的 `backend` 显示 `mlx/metal/int8+m4-fused` 时表示已启用。Python 调用使用 `load_backend(path, backend="mlx", mlx_bits=8, m4_fusion=True)`。此选项默认关闭，显式启用时会校验芯片、模型布局和量化精度。其他设备或精度请省略该参数。详见[算子与四路实时对照](benchmarks/M4_FUSION.md)。

### M4 INT8 分块交错实验

使用 `--m4-int8-tiles` 可同时开启上述融合和分块矩阵乘。服务启动时在内存中重排权重，原始模型文件保持不变。Python 调用使用 `load_backend(path, backend="mlx", mlx_bits=8, m4_int8_tiles=True)`。

~~~bash
voxstreamkit serve --model models/Qwen3-ASR-0.6B-mlx-int8 --backend mlx \
  --m4-int8-tiles --preview-cache --batch-wait-ms 1 --max-batch-size 4
~~~

启用后 `/health` 中的 `backend` 为 `mlx/metal/int8+m4-fused+tiles`。`m4_tiled_batches` 统计走分块投影的语言模型前向批次，含预热，每次前向只计一次。短输入和词表投影仍走 MLX，因此这个数会小于总前向次数。该实验默认关闭，详见[内存开销、四路延迟与 CER](benchmarks/M4_TILES.md)。

### M4 单份权重与中文识别

下列三个开关相互独立，默认关闭。只需降低内存时可以单独使用 `--m4-compact`。普通话字幕如果需要显示阿拉伯数字，可用以下组合。

~~~bash
voxstreamkit serve --model models/Qwen3-ASR-0.6B-mlx-int8 --backend mlx \
  --m4-compact --sentence-guard --zh-numbers \
  --preview-cache --batch-wait-ms 1 --max-batch-size 4
~~~

| 参数 | 作用 |
| --- | --- |
| `--m4-compact` | 包含 M4 融合和分块，短续写与长预填充共享同一份交错 INT8 权重。只计算末层用于预测的查询和前馈行，多路共用一次卷积调用。 |
| `--sentence-guard` | 如果确认点落在句末标点后的前两个 token 内，将这部分留给后续确认轮。预览照常返回，首词正式确认可能变晚。 |
| `--zh-numbers` | 在每个分段内将中文日期和部分带单位的整数转换为阿拉伯数字。未完成的数字串暂不放进稳定前缀。模型上下文和 token 不变。 |

`/health` 的 `backend` 显示 `mlx/metal/int8+m4-fused+tiles+compact`。按每次语言模型前向的输入行数，1 至 4 行计入 `m4_vector_batches`，更多行计入 `m4_tiled_batches`，计数含预热。WebSocket 的 `ready` 和 `/health` 均返回 `sentence_guard` 与 `zh_numbers`。Python 通过 `load_backend(..., m4_compact=True)` 和 `StreamConfig(..., sentence_guard=True, zh_numbers=True)` 控制。

通过 `--m4-experimental` 或 `load_backend(..., m4_experimental=True)` 启用的实验路径以 512 个位置为一档分配每层的 KV。快速换窗时，本路交替使用活动缓存和预建缓存。先取完旧窗的对齐信息，再清空旧缓存的逻辑长度供下次重建使用。注意力只读取有效区间，超出容量时继续扩容，换窗后释放过大的缓存。MLX 根据数据依赖决定能否复用底层存储。每个 512 位置的缓存跨 28 层合计约占 56 MiB，每路最多常驻两份常规长度的缓存。

实验路径的贪心解码在首次草稿出现分歧后，如果接下来一两个预测重新对上旧后缀，就额外验证一次 2 至 3 个候选 token。模型逐位置核对，遇到不匹配或 EOS 就截断该处及其后的候选 KV。开启候选融合、局部复核或重打分时跳过这一步。

数字显示只改变文本输出，无法修复听错的数字，也不保证跨分段合并数字。需要逐字原始转写时省略 `--zh-numbers`。详见[原始转写和数字显示的分项评分](benchmarks/M4_COMPACT.md)。

## WebSocket 流式转写

连接 `ws://127.0.0.1:8000/v1/audio/stream`，可选查询参数 `?fusion_rounds=5`。控制消息和服务端事件使用 JSON 文本帧，音频使用二进制帧。发送和接收应并行进行。

| 方向 | 消息 | 处理方法 |
| --- | --- | --- |
| 服务端 → 客户端 | `ready` | 已分配会话，返回采样率、通道数、编码、预览与确认间隔、回退及融合设置 |
| 客户端 → 服务端 | PCM 二进制 | 16 kHz、单声道、有符号 16 位小端，去掉 WAV 头。每帧 1 到 32000 字节，建议每 20 ms 发 640 字节 |
| 服务端 → 客户端 | `partial` | 用 `text` **替换**该 `segment` 的显示。前缀 `stable_text` 已确认，后半段仍可修订 |
| 服务端 → 客户端 | `final` | 该段定稿。用完整 `text` 替换该段并追加到终稿一次，长录音可能有多个段 |
| 客户端 → 服务端 | `{"type":"finish"}` | 音频发送完毕，等待收尾结果。最后一个短包也会解码，总字节数必须为偶数 |
| 服务端 → 客户端 | `done` | 全流结束，返回 `duration_ms`、`segments`、`limit_hit`。空录音没有 `final` |
| 客户端 → 服务端 | `{"type":"cancel"}` | 放弃剩余音频，返回 `cancelled` 并关闭。断开连接也会释放会话 |
| 服务端 → 客户端 | `error` | 检查 `detail`。容量已满关闭码为 1013，输入错误或空闲超时为 1008，推理异常为 1011。超大帧可由传输层直接关闭 |

下面是一条预览事件的格式示例。

~~~json
{"type":"partial","segment":0,"end_ms":2000,"text":"这并不是告别","stable_text":"这并","final":false,"compute_ms":62.3,"limit_hit":false}
~~~

`segment` 从 0 开始，`end_ms` 是从该连接起点累计的音频时长。`compute_ms` 是该流从开始推理到生成这次结果的墙钟时间，包含解码过程中等待其他流的时间。直接将已有预览转为定稿时该值为 `null`。客户端实际感受到的延迟还包括发包、初始排队和网络传输。`limit_hit` 表示某轮达到了生成上限，建议记录并检查对应音频。

同一路在任一时刻只有一个推理任务。服务端重组不规则包，应用层额外缓存至多 8 个完整块，再通过阻塞读取向客户端施加背压。避免一次性把整段录音发到 WebSocket。需要连续识别时保持连接并继续发送 PCM，`finish` 或 `cancel` 后下一段录音使用新连接。

## HTTP 文件转写

`POST /v1/audio/transcriptions` 接受 `multipart/form-data`，必填字段 `file` 为单声道 16 kHz PCM16 WAV，可选表单字段 `fusion_rounds` 为 0、3、4 或 5。请求需包含 `Content-Length`。默认文件上限 32 MiB，整个请求另预留 64 KiB 表单开销。缺少长度、超出限制、音频或参数非法分别返回 411、413、422。会话已满返回 503 和 `Retry-After: 1`。

默认或表单指定 `stream=false` 时返回 `text`、`duration_ms`、`elapsed_ms`、`segments` 和 `limit_hit`。文件按同一流式策略逐块尽快处理，`text` 只拼接定稿段。`elapsed_ms` 包含调度和推理，不含上传与 WAV 解析。文件和 WebSocket 共享容量，压测时应计入文件请求占用的算力。

### SSE 逐轮返回

把 `stream=true` 放入表单，使用 `curl -N` 关闭客户端输出缓冲。服务收到并校验完整 WAV 后立即发出 `ready`，随后尽快解码。每 200 ms 输入音频对应一次预览机会，实际发送速度取决于推理耗时。

~~~bash
curl -fsSN -F file=@examples/fleurs-cmn.wav -F stream=true \
  http://127.0.0.1:8000/v1/audio/transcriptions
~~~

响应类型为 `text/event-stream`。每个事件以空行分隔，`event` 是事件名，`data` 是与 WebSocket 同结构的单行 JSON。使用 POST 时可通过流式 HTTP 客户端逐行解析。

~~~text
event: partial
data: {"type":"partial","segment":0,"end_ms":2000,"text":"这。","stable_text":"","final":false,"compute_ms":38.4,"limit_hit":false}

~~~

同一个 `segment` 只保留最新预览，按顺序拼接所有 `final.text` 得到全文。`done` 表示完整结束。音频格式或容量错误在开始流式响应前返回对应的 HTTP 状态码。开始后如果推理失败，最后一条事件为 `error`。连接提前断开时会释放会话，未收到 `done` 的结果应视为不完整。

## 动态批量解码

[调度器](src/voxstreamkit/batching.py)在每次语言模型前向计算前重新选取已就绪的流。比如 A 正在续写，B 刚到一块音频，两者可以进入同一次前向。若 B 先生成结束符，它会立即返回该块结果并等待下一包，A 继续生成。此时新到的 C 可以加入下一批。尚未完成的流通常排回队尾。默认和 `strict` 模式下，若续写已耗去本轮 65% 的时间预算，且有新音频准备加入，调度器允许最多连续两步优先处理快超时的续写，随后恢复轮转。取消后移除排队任务，已经提交给设备的计算允许结束，丢弃该路结果。

- 仅当 `--m4-experimental` 与 `--latency-guard adaptive` 同时启用时，在本轮已耗时达到块间隔的 35% 或到达换窗前后两轮时，允许优先续写至多 5 步。若有新音频已经等待了块间隔的 40%，或新输入是换窗首轮，就恢复普通合批。200 ms 的块对应 70 ms 和 80 ms 两个阈值，正在执行的批次不会被中断。
- 模型由一个专用线程加载和调用。每路独立持有编码器状态、语言模型 KV、草稿、已确认文字和候选历史。MLX 会合并不同长度音频的编码器矩阵计算，注意力仍按录音隔离。语言模型批量执行预填充、草稿验证和逐 token 续写。
- [MLX](src/voxstreamkit/backends/mlx_backend.py) 把本次各路有效 token 拼在一起做线性投影和前馈计算。每层按流分开应用旋转位置编码与因果注意力，直接写入各自缓存，避免把单个续写 token 补到最长输入长度。
- [PyTorch](src/voxstreamkit/backends/torch_backend.py) 对历史左补齐、输入右补齐，通过独立的位置索引和掩码隔离各路，只写回有效 KV。MLX、MPS、CPU 有真实权重测试，CUDA 尚未实测。
- 服务默认每 200 ms 预览，每 1000 ms 检查能否确认，保留 4 个可回退 token，批量验证最多 8 个草稿 token。编码窗口 4 秒，上下文 24 秒，换窗保留最近 8 秒。候选融合默认关闭，可用 `--fusion-rounds` 或每路参数单独设置。

| 启动参数 | 默认 | 用途 |
| --- | ---: | --- |
| `--max-batch-size` | 4 | 每次语言模型计算最多合并的路数。设为 1 可对照逐路执行 |
| `--max-sessions` | 8 | 同时准入的会话上限，包括空闲连接。它不代表可实时运行的路数 |
| `--batch-wait-ms` | 3 | 多路在线时新音频最多等待的毫秒数。从入队时计时，凑齐即发。单路及连续续写无需等待 |
| `--idle-timeout` | 30 | 等待下一条 WebSocket 消息或一次结果写出的秒数 |
| `--max-upload-mib` | 32 | 单个 WAV 文件上限 |
| `--language` | zh | 本进程识别语言，另可用 en、yue、ja 或英文语言名 |

`GET /health` 返回运行后端、识别参数、`active_sessions`、容量和累计批次统计。`forward_batches` 的键为实际前向路数，值为执行次数。`mixed_prefill_decode_batches` 单独统计同时含新音频预填充和其他流续写的批次。`encoder_batches` 统计 MLX 编码器批次，`priority_steps` 统计为临近超时的续写优先执行的步数。观察压测前后的计数差即可确认是否真正合批。

## M4 并发实测

下表保留首次实现动态解码的基线。新版本另有[音频合批、预览缓存和调度优化实测](benchmarks/M4.md)，其中包含四路长录音和预览修订统计。

Apple M4，16 GB 统一内存，MLX Metal，音频编码器 FP16，语言模型 INT8，单进程。预览 200 ms，确认 1000 ms，等待合批 3 ms，最多每批 4 路，关闭候选融合。每轮延迟从对应音频块的**计划采集结束时刻**算到本机 WebSocket 客户端收到结果，含发包偏差、等待、计算与回传。统计所有流完整 200 ms 块的分位数，未计入启动、建连和最后不足 200 ms 的尾包。该指标与从开口算起的首字延迟不同。

**长录音**使用三条 FLEURS 普通话连续录音，依次相隔 1333 ms 开始，每 20 ms 送一包。三路总时长 517.70 秒，各输出 11 段。2588 次完整更新 P50 为 60.24 ms，P95 为 129.80 ms，最慢 207.62 ms。其中 7 轮超过 200 ms，占 0.27%。实际执行双路前向 485 次、三路前向 8 次，含预填充与续写的混合批共 393 次。全部结束后会话数为 0。

| [原始结果](benchmarks/results/api/long-3.json) | 音频秒数 | 超过 200 ms | 错字 / 参考字 | CER | 相对单路的归一化编辑数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLEURS 1 | 168.84 | 6 / 844 | 57 / 543 | 10.50% | 0 |
| FLEURS 2 | 177.44 | 0 / 887 | 48 / 550 | 8.73% | 0 |
| FLEURS 3 | 171.42 | 1 / 857 | 70 / 586 | 11.95% | 0 |
| 合计 | 517.70 | 7 / 2588 | 175 / 1679 | 10.42% | 0 |

单路对照取[候选融合实验](benchmarks/FUSION.md)中关闭融合的 `draft200`。比较前校验每条录音的 PCM 摘要。CER 采用相同的 NFKC、大小写和字母数字归一化，忽略标点与空格。浮点精度和批次形状可能改变接近并列的候选排序，这次结果相同不能保证其他录音也逐字相同。

**短时并发**按顺序取三条 FLEURS 和一条课程录音，各截取开头 27.15 秒，覆盖首次换窗。1333 ms 使音频块错开，1000 ms 使各路更新落在同一时刻。每项为一次实测。

| 连接数 | 相邻启动间隔 | P50 ms | P95 ms | 超过 200 ms | 混合批次 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1 路](benchmarks/results/api/1.json) | — | 55.32 | 87.90 | 0 / 135 | 0 |
| [2 路](benchmarks/results/api/2.json) | 1333 ms | 56.25 | 117.34 | 0 / 270 | 22 |
| [3 路](benchmarks/results/api/3.json) | 1333 ms | 55.23 | 126.38 | 1 / 405 | 49 |
| [3 路](benchmarks/results/api/3-aligned.json) | 1000 ms | 123.04 | 168.60 | 1 / 405 | 20 |
| [4 路](benchmarks/results/api/4.json) | 1333 ms | 72.27 | 244.19 | 57 / 540 | 160 |
| [4 路](benchmarks/results/api/4-aligned.json) | 1000 ms | 147.84 | 242.44 | 56 / 540 | 83 |

**同一服务关闭合批**。只把 `--max-batch-size` 设为 1，各流仍按前向计算轮转。对照使用相同音频、预览设置和相邻启动间隔。

| 3 路客户端 | 前向次数，逐路 → 动态 | P95 ms，逐路 → 动态 | 超过 200 ms，逐路 → 动态 |
| --- | ---: | ---: | ---: |
| [1000 ms 对照](benchmarks/results/api/3-serial-aligned.json) | 870 → 460 | 205.06 → 168.60 | 28 → 1 |
| [1333 ms 对照](benchmarks/results/api/3-serial.json) | 870 → 797 | 136.04 → 126.38 | 4 → 1 |

同一时刻到达的音频更容易合批。错开接入时，逐路和动态的 P50 分别为 51.13 和 55.23 ms，动态合批降低了这次测试中的高分位延迟。若优先考虑 200 ms 预览，可在这台 M4 上先用 `--max-sessions 3`。四路短测中约一成更新跨过下一次预览时刻。负载、音频内容和设备温度都会影响结果。

### 复现

启动服务后，在没有其他连接时运行[并发测试客户端](benchmarks/api_streams.py)。脚本验证每次更新的音频位置、已确认前缀、段号、生成上限和收尾时长。默认只输出数值，加入 `--show-text` 可在本地查看转写。

~~~bash
# 用随附样例验证多路接入
.venv/bin/python benchmarks/api_streams.py examples/fleurs-cmn.wav --streams 3 --stagger-ms 1000

# 用各自不同的录音跑短测，改变 --streams 和 --stagger-ms 可复测表中各组
.venv/bin/python benchmarks/api_streams.py benchmarks/data/fleurs.wav benchmarks/data/fleurs2.wav \
  benchmarks/data/fleurs3.wav benchmarks/data/lecture.wav --streams 4 --stagger-ms 1333 --seconds 27.15

# 三条完整录音，读取同名 .txt 参考稿并核对单路基线
.venv/bin/python benchmarks/api_streams.py benchmarks/data/fleurs.wav benchmarks/data/fleurs2.wav \
  benchmarks/data/fleurs3.wav --streams 3 --stagger-ms 1333 --score \
  --baseline-dir benchmarks/data/timing/fusion
~~~

完整数据见[录音准备步骤](benchmarks/BEAM.md#复现)和[单路基线](benchmarks/FUSION.md#复现)。没有本机历史结果时可去掉 `--baseline-dir`，没有参考稿时再去掉 `--score`。

### 自动测试

~~~bash
uv sync --locked --extra api --extra dev --extra mlx --extra torch
.venv/bin/python -m pytest -q
# 网页计时、事件处理和音频转换测试，使用 Node.js 20 或更高版本
node --test tests/web.test.mjs
VOXSTREAMKIT_TEST_DEVICES=mlx,mps,cpu \
VOXSTREAMKIT_TEST_WAV=examples/fleurs-cmn.wav \
  .venv/bin/python -m pytest tests/test_model.py -q -k real_continuous_batch
~~~

真实模型测试对照逐路解码，包含不同长度的新音频、续写和草稿，随后移除中间一行、重排保留的流并继续解码。按本机可用后端调整设备列表。
