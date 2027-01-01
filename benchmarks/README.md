# VoxStreamKit 流式推理实测

[M4 原生服务预填充与续写](M4_NATIVE_GPU.md)对比 C++ 服务优化前后的四路 10 分钟回放，跟踪同批新输入、在途续写、正确首字和物理内存。[上一轮测试](NATIVE_SERVER.md)对比 Python 与 C++ 常驻服务。

[M4 译文朗读](TTS.md)用 24 组问句对照固定英语和英日英切换，验证日语短句终止、长句断句和预译复用。[连续回放](TTS.md#连续回放与切换收尾)从原文确认计时到译音起播，逐段核对首句空档、切换时的语音完整性、实际语速和 ASR 逐轮耗时。另用三分钟课程原声评估播放调度、感知积压的长度控制、翻译让行和跨分句上下文。

[实时双语字幕](TRANSLATION.md)对比切换语言后从头重译和最新句优先两种策略，记录字幕恢复、历史补齐、每轮延迟和翻译解码耗时。

[M4 环形 KV 与分块注意力](M4_RING.md)对照相同进出计划的四路 10 分钟压测，单独统计长预填充与短续写合批的耗时。

[M4 自适应调度与 KV 存储复用](ADAPTIVE.md)逐轮核对历史 22 次超时和新出现的慢轮，测量草稿重验、换窗首轮 P95、内存和 CER。

[M4 换窗后首轮 P99](TAIL_LATENCY.md)回查此前三次超时，按收包、排队、KV 补建、解码和回传拆分延迟，对比两种调度及逐会话 CER。

[M4 换窗缓存与调度](ROLLOVER.md)在同一份四路进出计划下逐次比较换窗后首轮预览延迟、前后确认延迟、音频 KV 预建覆盖和终稿 CER。

[M4 四路换窗对照](ALIGNMENT_SOAK.md)用同一份随机进出计划，分别运行 10 分钟字数法和注意力对齐，记录换窗计算、首轮预览、每轮返回延迟、内存和 CER。

[MLX INT8 启动实测](MLX_LOAD.md)比较原始权重和预处理权重在外盘及内置盘上的加载、预热、内存峰值与转写一致性。

[M4 单份权重与中文识别](M4_COMPACT.md)对比统一交错布局、句首延迟确认和数字显示，拆分原始 CER 与显示 CER，并用另外 36 段录音复核。

[M4 INT8 分块交错](M4_TILES.md)在融合版基础上比较自定义 Metal 矩阵乘，单独报告四路错峰和对齐时的确认轮 P95、超时率与 CER。

[M4 算子融合](M4_FUSION.md)比较同一份 INT8 权重下的解码器投影耗时、四路 WebSocket 延迟与配对转写。

[四路 10 分钟压测](SOAK.md)记录 M4 上随机接入、取消和关闭连接时的逐轮延迟、服务内存与配对终稿 CER。

[M4 低延迟测试](M4.md)比较音频合批、预览 KV 缓存和调度优化，并检查长录音的预览、确认与终稿差异。

[多路 WebSocket 基线](../API.md#m4-并发实测)使用原速客户端，记录新流加入和退出时的实际批量大小、客户端返回延迟和长语音终稿。

[跨轮候选融合](FUSION.md)固定回退 4 个 token，分别融合 3、4、5 轮预测，复测同一批长语音和不融合的基线。

[动态回退和局部 Beam 搜索](BEAM.md)在 200 ms 预览、1000 ms 确认下，对比贪心、只延后确认和 Beam 2、3、4。新增一批此前未使用的普通话录音。

[M4 上复现官方流式策略](STRATEGY.md)使用同一套 0.6B 权重，比较累计音频与滑动窗口的 CER、实际首字延迟、逐轮耗时和内存。

另见[原速回放与注意力丢弃实验](REALTIME.md)，比较 200、500 和 1000 ms 的实际首字延迟、确认时间、排队和识别效果。下文的吞吐测试按文件尽快喂入，两种测试的时钟不同。

[字错率复核](COMMIT.md)比较两批 FLEURS 连续录音，并单独测了 500 ms 预览、1000 ms 确认时的原速短句延迟。

建议从 `exact + replay`、24 秒窗口、8 秒重叠开始。按 1 秒刷新，4 秒固化编码窗口，每滑动一次丢弃 16 秒旧语音。用户界面只追加已确认的文本，窗口里保留少量对应的文本前缀。需要专名纠错时再加领域词表，建议先设 `--history-weight 0`，保留候选缓存和末端重解码。

- [B 站真人录音](#b-站真人录音)用于验证连续语音、话题术语和缓存上限。
- [有逐字参考的样本](#有逐字参考的样本)用于比较识别错误、滑窗交接和前端缓存。
- [旧文本的 KV](#旧文本的-kv)记录插入音频后的数值误差和输出变化。
- [末端重解码](#末端重解码)比较概率缓存、词表和不同加分。
- [复现](#复现)列出数据来源、准备与跑分命令。所有中间文件均在本机生成。

## 测量口径

Apple M4、16 GB，Python 3.12，MLX 0.33.0，MLX-LM 0.32.2，[Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) 的语言模型在加载后做 INT8 量化，音频塔保持 FP16。每个配置先用前 10 秒预热，随后完整回放一次。以 20 ms 为单位喂入单声道 16 kHz PCM，不等待真实时钟。默认回退 4 个文本 token，每轮最多生成 48 个。长音频运行没有触及生成上限。

- **P95** 指每次推理计算耗时的第 95 百分位，单位为 ms。包括本次编码、预填充、逐 token 解码、文本整理等。设备在分阶段计时时同步。文件读取、等待收音、加载权重和预热另计。用户看到第一条结果还要等首个音频块，稳定文字还要等可回退尾部得到确认。
- **RTF** 为总计算时间除以音频时长。刚好落在完整块边界时，独立 `finish()` 的重打分也计入新的跑分脚本。`wall_s` 是回放墙钟时间，包含 Python 分包等工作。单次结果会受热状态、其他进程和内存压力影响。不同批次的绝对时间请分开解读。
- **CER** 为归一化后字符编辑距离除以参考长度。先做 NFKC 和 casefold，再保留字母、汉字和数字，忽略标点及空白。常规统计不转换数字读法。`han` 另取 U+3400 到 U+9FFF。无逐字参考时单列稿件差异或相对输出差异。
- **内存** 使用 `mx.get_peak_memory()` 记录 MLX 活跃分配峰值，不含全部进程开销。CLI 限制空闲缓冲池为 128 MiB。早期[未限制缓冲池的运行](results/unlimited/fleurs-reference.json)遇到了系统内存压力，未并入主表，无法单独归因于缓冲池。

## B 站真人录音

两条公开中文视频合计 650.19 秒。均只使用音频，保留停顿和现场环境声，不把讲稿或识别结果作为提示词。热词组单独提供固定词表。

### 会议发言，470.19 秒

选自外交部发言人办公室发布的[慕尼黑安全会议主旨讲话](https://www.bilibili.com/video/BV1LcA3eXE3b/)，以[公开讲稿正文](https://www.mfa.gov.cn/web/ziliao_674904/zyjh_674906/202502/t20250215_11555652.shtml)为对照。讲稿从称呼到致谢，共 1,402 个计分字符。口头表达有增删，**这里测的是与稿件的差异，不能当作逐字标注的 CER**。另用[数字转换脚本](score_manuscript.py)对两侧的一至三位整数和百分数按中文读法归一，得到 1,413 字参考。没有根据模型输出改写参考文本。

| 方案 | RTF | P95 ms | 原稿差异 | 数字统一后的差异 | 相对 24 / 8 终稿的编辑数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 秒硬切 | 0.1141 | 158.88 | 110，7.846% | 78，5.520% | 14 |
| **24 / 8，重放文本** | **0.1210** | **161.02** | **102，7.275%** | **70，4.954%** | — |
| 24 / 8，旋转文本 KV | 0.1306 | 181.41 | 101，7.204% | 69，4.883% | 1 |
| 24 / 8，分块编码器 KV | 0.1087 | 138.48 | 123，8.773% | 91，6.440% | 26 |

[逐轮数据](results/bilibili/speech-rolling24.csv)中，24 / 8 共推理 471 轮、换窗 28 次。保留 8 秒音频的 104 个投影向量，每次丢弃 208 个旧位置。音频最多 312 个 token，文本前缀最多 56 个，MLX 活跃峰值约 1287 MiB。换窗后首轮耗时中位数为 135.85 ms，普通更新为 116.51 ms。前后各 30 秒中位数为 109.06 和 117.77 ms。

![会议讲话单轮耗时和滑窗内音频、文本长度](results/bilibili/rolling.png)

旋转文本 KV 累计复用 9,744 个文本位置，28 轮累计序列不同。编码器分块 KV 累计复用 9,165 个位置，308 轮不同，省下的计算伴随更多稿件差异。[原稿和归一化结果](results/bilibili/manuscript.csv)还给出插入、删除、替换计数。重放文本组的 70 处差异中有 43 处插入，需逐字复听才能区分现场增词与误识别。

### 自然讲解，180 秒

选自跟李沐学 AI 的[《注意力机制》第一部分](https://www.bilibili.com/video/BV1264y1i7R1?p=1)开头 3 分钟。公开接口未提供可核验字幕，`--unlabeled` 将 CER 置空。最后一列为相对于滑窗重放的归一化文本编辑距离，只说明结果发生了多少变化。

| 方案 | RTF | P95 ms | 前 30 秒中位数 ms | 后 30 秒中位数 ms | 最长文本前缀 | 终稿相差字符数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 保留全上下文 | 0.2861 | 483.99 | 127.81 | 460.98 | 592 | 5 |
| 24 秒硬切 | 0.1275 | 167.23 | 121.43 | 120.30 | 81 | 8 |
| **24 / 8，重放文本** | **0.1351** | **171.24** | **126.06** | **129.56** | **87** | — |
| 24 / 8，旋转文本 KV | 0.1388 | 185.35 | 126.32 | 133.72 | 87 | 3 |
| 24 / 8，分块编码器 KV | 0.1275 | 166.24 | 116.69 | 121.70 | 86 | 19 |
| 24 / 8，概率缓存 | 0.1430 | 177.91 | 133.76 | 143.10 | 87 | 0 |
| 24 / 8，概率缓存和热词 | 0.1410 | 179.13 | 131.62 | 146.59 | 87 | 0 |

[全上下文](results/bilibili/lecture-exact.json)和[滑窗](results/bilibili/lecture-rolling24.json)的活跃内存峰值分别为 1837.3 和 1290.2 MiB。两组归一化终稿均为 824 字。概率缓存与热词分别影响了 25 和 26 轮中间结果，均未改变归一化终稿。所有组都输出了 3 次“注意力机制”，其他词表项未在前 3 分钟的结果中出现。此例不能用于估计术语召回率。

### 会议术语和概率缓存

词表包括稿件内的 6 个术语和稿件外的“北约”“人工智能”两个对照词。稿件内 6 个词合计出现 18 次。按归一化字面匹配，连续滑窗贪心组的各词计数已经与稿件相同，两个对照词均为 0。词频相同仍有可能出现错位，无法证明每次出现都对齐。

另一批独立的连续回放使用同样的 24 / 8 和文本重放策略。[贪心](results/bilibili/tail/speech-rolling24.json)、[仅概率缓存和重解码](results/bilibili/tail/speech-posterior24.json)、[再加热词 3.0](results/bilibili/tail/speech-hotwords24.json)的 P95 分别为 149.61、151.86 和 156.19 ms。后两组都有 1,718 行历史概率可用。归一化数字后，相对讲稿的差异数依次为 70、71、71。唯一新增的终稿差异是将“断链”识别成“断裂”。这发生在在线阶段，两组都没有在流结束时尝试第二条路径。

[关闭历史加分](results/bilibili/tail/speech-hotwords24-history0.json)后，仍缓存 top-5 候选，保留热词和结束时的分支比较。归一化终稿和贪心组完全相同。“断链”恢复正确。[短句复测](results/tail/no-history/sweep/terms.csv)中，加分 3.0 仍由末端分支纠正了两处同音词。建议先用 `--history-weight 0 --hotword-bonus 3` 验证新词表，再单独比较历史偏好。历史权重的接口默认值仍为 0.25，需开启重打分才生效。

### 40 个停顿端点

整条录音只调用一次 `finish()`。为检查末端重解码，另按 20 ms 帧扫描，在连续 500 ms 的 RMS 低于 −40 dBFS 时切一次，要求前后片段至少 3 秒，所有采样均保留。每段新建一个流，末尾调用 `finish()`，合并全部终稿后与同一讲稿对照。得到 40 段，中位长度 8.16 秒，最长 101.52 秒。阈值用于本条录音的离线实测，在线服务没有自动断句。

| 配置 | 端点数 | 尝试第二条路径 | 末端实际改写 | 与贪心不同的片段 | 统一数字后的稿件差异 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 贪心 | 40 | 0 | 0 | — | 70 |
| 缓存概率，历史权重 0.25 | 40 | 6 | 0 | 2 | 69 |
| 同上，热词加分 3.0 | 40 | 6 | 0 | 3 | 70 |

[分段结果](results/bilibili/pauses.csv)和[统计汇总](results/bilibili/pause-summary.csv)显示，变化都来自在线候选排序。本组没有观察到真人录音的末端分支改进。试验期间，停顿测试和历史权重为 0 的补充验证与其他本机测试有重叠，只比较输出，不采用这些补充运行的耗时作速度对照。

## 有逐字参考的样本

- [Google FLEURS](https://huggingface.co/datasets/google/fleurs) 普通话 `cmn_hans_cn` 测试集，冻结版本 `70bb2e84b976b7e960aa89f1c648e09c59f894dd`。取压缩包中前 16 段，和 TSV 核对采样数，转换成 PCM16 后按原顺序拼接，未额外补静音。共 168.84 秒、543 个计分字符，其中汉字 493 个。[样本清单](fleurs-clips.tsv) · [Conneau 等人的论文](https://arxiv.org/abs/2205.12446) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- [自编旁白](data/narration.txt)由 macOS Tingting 连续合成，141.83 秒、569 个计分字符。合成声音较清晰，不能代表现场识别难度。

### 音频编码缓存

此表保留整段音频上下文。所有组均复用已固化音频的语言模型 KV，`off` 每次重新计算当前 4 秒编码窗口。`exact` 重算右侧需要未来采样的边界帧，根据当前窗口最大值重新裁剪 log-Mel，只有归一化特征完全一致的 CNN 块才复用。注意力仍在当前窗口内双向计算。`block` 固化历史编码层 K/V，改变了注意力可见性。若编码窗口只有一个刷新块，前端没有可复用的历史。

| 录音 | 前端 | 编码均值 ms | RTF | P95 ms | CER | 与 off 的不同轮数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FLEURS | off | 18.17 | 0.2418 | 409.45 | 56 / 543，10.313% | — |
| FLEURS | exact | 16.28 | 0.2315 | 382.09 | 56 / 543，10.313% | 0 / 169 |
| FLEURS | block | 10.94 | 0.2193 | 397.65 | 61 / 543，11.234% | 158 / 169 |
| 旁白 | off | 18.46 | 0.2609 | 463.14 | 2 / 569，0.351% | — |
| 旁白 | exact | 18.02 | 0.2762 | 458.77 | 2 / 569，0.351% | 0 / 142 |
| 旁白 | block | 11.45 | 0.2425 | 415.37 | 1 / 569，0.176% | 87 / 142 |

`exact` 分别复用了 25,074 和 20,994 个稳定 Mel 帧、95 和 69 个 CNN 块。两段的逐轮 token 都与对照一致，整条链路的速度收益不稳定。`block` 的编码时间较低，在 FLEURS 上多出 5 个字符错误，保留为实验选项。

### 语音丢弃和文本交接

均使用 `exact + replay`。全上下文一项使用 600 秒上限，此处音频都短于这个上限。

| 窗口 / 重叠 | FLEURS 错误 | RTF | P95 ms | 旁白错误 | RTF | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全上下文 | 56 | 0.2315 | 382.09 | 2 | 0.2762 | 458.77 |
| 30 秒 / 0 | 55 | 0.1283 | 204.48 | 5 | 0.1577 | 231.47 |
| 24 秒 / 0 | 60 | 0.1282 | 192.99 | 4 | 0.1253 | 160.33 |
| 16 秒 / 4 秒 | 71 | 0.1146 | 151.80 | 2 | 0.1439 | 207.95 |
| **24 秒 / 8 秒** | **57** | **0.1419** | **226.51** | **2** | **0.1606** | **223.39** |
| 32 秒 / 8 秒 | 58 | 0.1197 | 162.32 | 2 | 0.1790 | 252.76 |

24 / 8 的 CER 为 10.497% 和 0.351%。FLEURS 的汉字单独计分为 39 / 493，全上下文为 38 / 493。两段分别换窗 10 和 8 次。FLEURS 上限从 368 个文本前缀 token 降至 62 个，MLX 活跃内存峰值从 1734.2 降至 1288.4 MiB。前后各 30 秒的更新耗时中位数，全上下文为 133.95 → 322.62 ms，24 / 8 为 108.21 → 126.81 ms。旁白对应为 162.32 → 347.16 ms 和 137.96 → 155.33 ms。

![长语音按十轮分组的延迟对比](results/latency.png)

[交接区域统计](results/windowed/boundary-errors.csv)用编辑距离把实际输出接缝投到参考文本，在每处取前后各 6 个字符，并合并重叠区域。24 / 8 的 FLEURS 覆盖 118 字，共 10 处差异，全上下文在相同位置也有 10 处。旁白覆盖 96 字，两组均无差异。16 / 4 的 FLEURS 接缝区域出现 34 处错误，其中 16 处为删除，全上下文在对应区域为 20 处。接缝位置来自字符对齐，缺少逐字时间戳，不能用于计算精确的词延迟。

## 旧文本的 KV

插入新音频时，旧文本的位置整体后移，旧文本能看到的音频也变多。第一层 Key 可以通过 RoPE 旋转基本修正位置。从第二层开始，旧文本隐藏状态已经受注意力上下文影响，Value 也会改变。因此 `replay` 是默认策略。`shift` 只在 token 前缀匹配时复用，旋转旧 Key，沿用旧 Value，最近 8 个已确认 token 重新计算。换窗时丢弃快照。

[探针代码](probe.py)在录音前 80 秒每 4 秒固定原有音频向量和文本前缀，向文本前插入 1 秒音频，即 13 个位置。排除可复用前缀太短的点。FLEURS 共 19 个点，旁白共 20 个点。下表是 [FLEURS 逐层数据](results/windowed/fleurs-probe-layers.csv)的中位数，误差为与完整重放的差值 L2 范数除以完整重放的 L2 范数。

| 层号，从 0 开始 | 原 Key | 旋转后 Key | 原 Value |
| ---: | ---: | ---: | ---: |
| 0 | 0.08206 | 0.00005 | 0 |
| 1 | 0.09620 | 0.00276 | 0.01405 |
| 14 | 0.30155 | 0.01777 | 0.04399 |
| 27 | 0.43646 | 0.00870 | 0.02380 |

39 个单步探针中，两种复用方式与重放预测的下一个 token 全部相同。连续滚动时，FLEURS 下 `shift` 相对全重算有 99 / 169 轮累计 token 序列不同，终稿相差 2 字，参考错误数 55。旁白有 104 / 142 轮不同，终稿一致。累计序列差异可能由早期的同一个改动持续引起。

全上下文的平均预填充时间在 FLEURS 上由 127.07 降到 65.43 ms，在旁白上由 152.26 降到 67.93 ms。24 / 8 下，`shift` 的 P95 在 FLEURS 上为 151.18 ms，在旁白上为 253.48 ms，两段错误数均与滑窗重放一致。缩短上下文后，复用收益不稳定。[CacheBlend](https://arxiv.org/abs/2405.16444) 可作为非连续上下文缓存的延伸阅读，本节数字均来自本地模型。

## 末端重解码

在线阶段只为可回退位置和停止行保留 top-5 原始概率，默认最多 5 行。前缀未变时把上轮同一 token 的概率乘 0.25 作为弱加分。所有新分数均由当前音频计算。遇到真实结束点，最多另试一条有竞争力的路径，分叉后重新解码，计入停止概率和完整热词奖励。滑窗交接保留尾部，只有 `finish()` 或硬切段执行收尾评分。没有自动 VAD。

[短句](hotwords.tsv)由 Tingting 合成。对全部 10 句使用同一套 8 个词，2 个阴性对照不含词表项。

| 方案 | 目标词命中 | 阴性对照误插 | FLEURS 错误 | 旁白错误 |
| --- | ---: | ---: | ---: | ---: |
| 贪心 | 6 / 8 | 0 / 2 | 57 | 2 |
| 仅概率缓存及重打分 | 6 / 8 | 0 / 2 | 57 | 2 |
| 热词加分 1.5 | 6 / 8 | 0 / 2 | 57 | 2 |
| 热词加分 3.0 | 8 / 8 | 0 / 2 | 57 | 2 |
| 热词加分 4.5 | 8 / 8 | 0 / 2 | 57 | 2 |

加分 3.0 时，末端重解码把“林青”改为“林清”，把“改成”改为“改乘”。这是在同一组短句上选出的参数，不能外推到其他词表。FLEURS 和旁白分别有 652 和 498 行候选满足历史前缀条件，归一化终稿均未变化。概率命中次数只代表可用历史，未必带来纠错。[默认参数逐句结果](results/tail/terms.csv) · [加分实验](results/tail/sweep/terms.csv) · [长句结果](results/tail/sweep/long.csv)。

## 复现

从项目根目录执行。模型位置与安装步骤见[主 README](../README.md)。权重在外盘，基准测试默认读取 `models/Qwen3-ASR-0.6B-hf`。下列命令使用 MLX，`compare.py` 也支持 `--backend torch --device cpu`、`mps` 或 `cuda`，运行 PyTorch 时去掉 `--bits 8`。逐层探针仅支持 MLX。`score_tail.py` 和 `score_pauses.py` 使用本次实验的 MLX 配置。

### B 站

仅获取上述两条公开视频的指定音轨范围。没有登录、导出账号数据或下载画面。压缩音频用完即清理，WAV、讲话稿和假设文本仅保存在被忽略的 `benchmarks/data/` 下。报告只保留指标和复现信息。已取得的本机样本可用离线检查命令直接校验。

~~~bash
# 首次获取需联网、curl 和 FFmpeg。已有 ffmpeg 时可直接用 .venv/bin/python
uv run --no-project --with imageio-ffmpeg==0.8.2 python benchmarks/prepare_bilibili.py
.venv/bin/python benchmarks/prepare_bilibili.py --check

.venv/bin/python benchmarks/compare.py --bits 8 --inputs speech \
  --profiles rolling24 hard24 shift24 block24 --out benchmarks/results/bilibili

.venv/bin/python benchmarks/compare.py --bits 8 --inputs lecture --unlabeled \
  --profiles rolling24 hard24 shift24 block24 posterior24 hotwords24 exact \
  --hotword 注意力机制 --hotword 神经网络 --hotword 非自主性 --hotword 自主性提示 \
  --hotword 查询 --hotword 键值对 --hotword Transformer --hotword 慕安会 \
  --out benchmarks/results/bilibili

.venv/bin/python benchmarks/compare.py --bits 8 --inputs speech \
  --profiles rolling24 posterior24 hotwords24 \
  --hotword 霍伊斯根 --hotword 慕安会 --hotword 多极化 --hotword 联合国 \
  --hotword 多边主义 --hotword 全球南方 --hotword 北约 --hotword 人工智能 \
  --out benchmarks/results/bilibili/tail

# 只关闭旧概率的加分，保留 top-k、热词和末端重解码
.venv/bin/python benchmarks/compare.py --bits 8 --inputs speech \
  --profiles hotwords24 --history-weight 0 \
  --hotword 霍伊斯根 --hotword 慕安会 --hotword 多极化 --hotword 联合国 \
  --hotword 多边主义 --hotword 全球南方 --hotword 北约 --hotword 人工智能 \
  --out benchmarks/results/bilibili/tail
.venv/bin/python benchmarks/score_manuscript.py
.venv/bin/python benchmarks/score_pauses.py
uv run --no-project --with matplotlib python benchmarks/plot_bilibili.py
~~~

[准备脚本](prepare_bilibili.py)限定 BV、分 P 的 CID、音轨编号、下载范围以及转换后 PCM 的 SHA-256。播放器公开地址、编码器版本或讲稿页面变化时校验可能失败。本次使用 imageio-ffmpeg 0.8.2 中的 FFmpeg 9.0。`compare.py` 的 `--hotword` 只对 `hotwords24` 生效，其他组只统计相同词表的出现次数，实验加分默认为 3.0。运行时 CLI 的 `--hotword-bonus` 仍默认 1.5。

### FLEURS 和合成语音

~~~bash
.venv/bin/python benchmarks/prepare_fleurs.py
say -v Tingting --file-format=WAVE --data-format=LEI16@16000 \
  -f benchmarks/data/narration.txt -o benchmarks/data/narration.wav
.venv/bin/python benchmarks/make_hotwords.py

.venv/bin/python benchmarks/compare.py --bits 8 \
  --profiles reference exact shift block segments single
.venv/bin/python benchmarks/compare.py --bits 8 --probe \
  --profiles hard24 rolling24 rolling16 rolling32 shift24 block24 \
  --out benchmarks/results/windowed
.venv/bin/python benchmarks/edges.py
.venv/bin/python benchmarks/score_tail.py
.venv/bin/python benchmarks/score_tail.py --sweep
.venv/bin/python benchmarks/score_tail.py --sweep --no-history --terms-only
uv run --no-project --with matplotlib python benchmarks/plot_latency.py
~~~

[逐轮记录和摘要](results/)按录音和配置命名。CSV 每行对应一次推理，JSON 含配置、参考分数和时延，`.cuts` 按提交顺序记录归一化文本长度。`changed_steps` 只适合相同分段策略，`final_edits` 相对该次命令的第一组终稿计算。部分早期运行没有后续增加的热词统计字段。所有对比都是小样本单机测试，未覆盖多人重叠、真实麦克风调度、弱网或大规模噪声环境。
