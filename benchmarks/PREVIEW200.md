# M4 上的 200 ms 预览与 1000 ms 确认

[下载 FLEURS A 原声转写演示](https://github.com/Zhenqiang-Weng/qwen-asr-streamkit/releases/download/v0.1.0/qwen-asr-streamkit-m4-zh.mp4) · [逐轮时间图](results/realtime/preview200/continuous.png) · [数据汇总](results/realtime/preview200/summary.json)

**单路平均吞吐能跟上语速，无法保证每 200 ms 更新一次。** 三条连续录音共 526.28 秒，2630 次完整更新中 31 次超过 200 ms，约占 1.18%。三条都能追上音频时钟。若界面允许偶发延迟，200 ms 可以更早展示首字。对更新间隔敏感时，可优先用[500 ms 预览、1 秒确认](COMMIT.md)留出算力余量。

在一台 16 GB Apple M4 上运行本地 Qwen3-ASR-0.6B-hf，单路 MLX INT8 解码器、FP16 音频塔。每 200 ms 生成临时文字，每 1000 ms 检查能否扩展 `stable_text`，仍允许改写尾部 4 个 token。固定 4 秒编码窗口、24 秒上下文、8 秒重叠，使用精确前端缓存和文本重放。关闭注意力丢弃、热词和历史加分。

~~~bash
.venv/bin/qwen-asr-streamkit --mic --backend mlx --mlx-bits 8 \
  --chunk-ms 200 --window-chunks 20 --commit-ms 1000 \
  --segment-ms 24000 --overlap-ms 8000 --json
~~~

## 原速回放

[回放脚本](realtime.py)按单调时钟每 20 ms 送入一包 16 kHz PCM，迟到的包按原时间表排队。计时从音频应到齐时刻到 `feed()` 返回，包含排队和计算。模型加载耗时 50.46 秒，另取 5 秒旁白预热。下文为热启动，未包括声卡、网络或界面耗时。

- [FLEURS 普通话](README.md#有逐字参考的样本)按[前 16 段](fleurs-clips.tsv)和[随后 16 段](fleurs2-clips.tsv)分成两条长录音。每条内部连续送入，不在句间清缓存。两条分别和[上一轮 1 秒预览、1 秒确认](COMMIT.md)的 24 / 8 秒滑窗结果配对。按归一化后的终稿计算编辑距离，合并时先累加错误数，再除以参考字符总数。保留数字写法的差异。
- [李沐的自然讲解](README.md#自然讲解180-秒)取开头约 180 秒，用于观察密集连续说话时的处理速度。没有可核验逐字稿，不计 CER。
- 另外用 A 的 16 段分别重开会话测首字。独立短句与 A 的音频重复，不加入长语音的错误数和时延总数。

## 长语音字错率

**两条长录音的归一化终稿都和 1 秒基线逐字相同。** 这次换成 200 ms 预览没有新增错字，也保留了原有的错误。仅凭这两条录音，不能保证不同语料、后端或量化配置有相同表现。

| 录音 | 时长 | 编辑距离 / 参考字数 | CER | 与 1 秒终稿的编辑距离 |
| --- | ---: | ---: | ---: | ---: |
| A | 168.84 秒 | 57 / 543 | 10.497% | 0 |
| B | 177.44 秒 | 48 / 550 | 8.727% | 0 |
| 合计 | 346.28 秒 | 105 / 1093 | **9.607%** | 0 |

## 首字延迟

以 [Silero VAD 估计的人声起点](REALTIME.md#开口到首字)为零点，单位为毫秒，列出 P50 / P95。首次显示取开口后第一份非空文字。首字稳定取事后回看不再改变的时刻。正式确认取不可撤销的 `stable_text` 首次含字。每秒允许确认一次，实际还需等待可回退尾部积累，故确认可能超过 1 秒。

| 独立短句，预览 / 确认 | 首次显示 | 首字稳定 | 正式确认 | 首次显示就正确 | CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 / 1000 ms | 185 / 262 | 221 / 540 | 1452 / 2556 | 10 / 16 | 55 / 543，10.129% |
| 500 / 1000 ms | 302 / 527 | 391 / 740 | 1425 / 2475 | 12 / 16 | 55 / 543，10.129% |
| 1000 / 1000 ms | 407 / 1080 | 466 / 1123 | 1456 / 2501 | 13 / 16 | 55 / 543，10.129% |

200 ms 组的 16 条归一化终稿都和 1000 ms 组相同。终稿首字正确的 14 段中，正确首字稳定时间为 196 / 575 ms。另两段是“1963”与“一九六三”、“它”与“他”的差异。16 段都曾在检测到开口前出现临时文字，所以不以文件开头到首次非空返回计算首字延迟。

200 ms 组短句 RTF 为 0.568，837 次完整更新有 17 次超时，另外 16 个短尾包有 5 次超时。534 个计分位置中有 59 个在显示后改过前缀，500 ms 组为 39 个。500 和 1000 ms 是早前在同机上测得的配对录音，比较时需考虑运行负载变化。

[逐句首字时间](results/realtime/preview200/clips-sources.csv) · [首次显示与终稿对照](results/realtime/preview200/initials.csv) · [200 ms 汇总](results/realtime/preview200/clips.json) · [500 ms 汇总](results/realtime/cadence/clips.json) · [1000 ms 汇总](results/realtime/fixed/clips.json)

### 连续录音内的句首

保留原音频中的停顿。用[最小编辑距离对齐](edges.py)将每句的参考首字定位到连续终稿，首字不匹配时不拿后一个字代替。对匹配的字，回看从哪个返回时刻起到该位置的完整前缀一直与终稿一致，再比较前缀进入已确认文字的时刻。与终稿一致的首字若在人声起点之前已经稳定，也不纳入时间统计。开口由 32 ms 帧的离线检测估算，存在帧级和检测误差。

| 取样范围 | 首字匹配 / 总数 | 稳定 P50 / P95 | 正式确认 P50 / P95 |
| --- | ---: | ---: | ---: |
| A、B 的全部句首 | 28 / 32 | 375 / 1080 ms | 1522 / 2291 ms |
| 仅会话内重新开口 | 26 / 30 | 386 / 1128 ms | 1522 / 2052 ms |

两条长录音各自第一次开口的正确首字分别在 118、192 ms 后稳定。看同一批短句，在 A 中排除第一段、只取独立和连续都识对首字的 11 段，独立识别的首字稳定中位数为 201 ms，连续识别为 435 ms。逐条相减再取中位数，连续识别多等 194 ms。两种回放的历史上下文和人声起点相对 200 ms 刷新时刻的偏移都不同。

例如 A 的第三段在约 21.476 秒开口，曾依次显示“巧”“敲下”，到 22.722 秒稳定成“桥下垂直净空”，首字稳定耗时 1246 ms。独立开流时同一句只需 284 ms。[逐句对齐结果](results/realtime/preview200/onsets.csv)

## 处理速度和超时

RTF 按推理及交接耗时之和除以音频时长，低于 1 表示平均吞吐跟得上。下表的返回延迟包含计算与排队。只对满 200 ms 的更新判断是否超时，最后不足一块的音频单独收尾。每条最后一次返回的时间减去整段音频时长，得到末包到终稿的延迟。

| 音频 | RTF | 返回 P95 / P99 | 最大返回 | 超时 / 完整更新 | 最多连续超时 | 最大排队 | 末包到终稿 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通话 A | 0.590 | 174 / 215 ms | 308 ms | 16 / 844 | 4 | 108 ms | 138 ms |
| 普通话 B | 0.538 | 147 / 160 ms | 177 ms | 0 / 887 | 0 | 5 ms | 149 ms |
| 课程 | 0.633 | 175 / 211 ms | 292 ms | 15 / 899 | 5 | 93 ms | 113 ms |

三条录音合计返回延迟 P95 为 166 ms。每条换窗 10 次，30 次换窗首轮中有 1 次超时。所有计划更新均有返回，没有触及生成上限。连续课程在音频位置 110.2 至 111.0 秒有 5 次连着超时，第 110.6 秒附近返回延迟最高。普通话 A 两次相邻完整更新的实际返回间隔最长为 391 ms，所以听感上的字幕停顿可能长于单轮计算时间。测试只覆盖单路短时回放，无法外推多路并发或持续数小时的负载。

![逐轮返回延迟和换窗](results/realtime/preview200/continuous.png)

[逐条实测](results/realtime/preview200/continuous.csv) · [每一轮的排队、计算、返回和重放量](results/realtime/preview200/continuous-updates.csv)

沿用相同的前 90 秒课程，和[旧的 200 ms 确认](REALTIME.md#连续讲解能否实时)比较，两组都预览 450 次，都有 3 次超时。每秒确认时，更多尾部文本需要重解码，累计新生成 token 从 2059 增至 2679，RTF 从 0.574 增至 0.622。两次回放发生在不同时间，设备负载也会影响差异。[同一段录音对照](results/realtime/preview200/lecture-90s.csv)

## 视频演示

公开演示使用 A 的全部 16 段普通话录音和实测识别事件。原声长 168.84 秒，播放音量逐段调平，识别输入未做这项处理。视频在每次返回后的第一帧更新字幕，帧率 50 fps。最后保留约两秒的终稿画面。白色表示已确认文字，绿色表示可修改预览，蓝色波形为滑窗保留的旧音频。可在 00:24 看第一次换窗，02:36 附近看连续超时。课程只用于独立的压力测试，不随仓库分发。[音频来源与署名](../MEDIA.md)

## 复现

先按[上一轮的说明](COMMIT.md#复现)准备两批录音、课程、模型和 1 秒基线，保留 `fixed`、`cadence`、`commit` 的原始事件。两份人声起点表已随结果保存。如果重新生成 B 的[人声表](results/realtime/speech-fleurs2.csv)，使用[相同的依赖](REALTIME.md#复现)，执行 `PYTHONPATH=benchmarks/data/.venv .venv/bin/python benchmarks/mark_speech.py --source fleurs2`。

~~~bash
.venv/bin/python -u benchmarks/realtime.py --tag preview200 --chunks 200 \
  --commit-ms 1000 --inputs clips fleurs fleurs2 lecture --lecture-seconds 180
.venv/bin/python benchmarks/score_realtime.py --tag preview200 --inputs clips --chunks 200
.venv/bin/python benchmarks/score_preview.py
uv run --no-project --with matplotlib python benchmarks/plot_realtime.py --preview-tag preview200
uv run --no-project --with pillow --with numpy --with imageio-ffmpeg python benchmarks/render_demo.py --source fleurs
~~~

[评分脚本](score_preview.py)检查原速回放、音频时长、连续更新、确认周期、解码上限和基线配置。原始转写只保存在本机 `benchmarks/data/timing/preview200`，汇总和逐轮 CSV 不含转写。[视频脚本](render_demo.py)使用 macOS 系统字体，绘图和视频依赖不参与推理。
