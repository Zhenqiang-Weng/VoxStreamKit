# VoxStreamKit · Apple Silicon 本地运行包

在终端进入本目录。保留 `bin`、`lib` 和 `share` 的相对位置。此目录不包含模型和用户数据。首次加载时间受存储设备影响。运行时不需要启动 Python 服务。只有包含 `bin/vox-speak` 的完整包支持本地 TTS，精简包可直接进行识别和翻译。

~~~sh
bin/vox-live --help
bin/vox-live --probe
~~~

`--probe` 只查看默认设备，不打开麦克风。用本地文件测试时，将下例的路径替换为自己的权重和录音。识别使用 VoxStreamKit `pack-mlx` 导出的 INT8 目录，翻译使用 MLX 4 位权重，语音合成使用转换后的 Nano 共享图目录。请参阅源码仓库中 `native/README.md` 的转换说明。

~~~sh
ASR=/path/to/Qwen3-ASR-0.6B-mlx-int8
MT=/path/to/HY-MT1.5-1.8B-4bit
TTS=/path/to/nano-resident

# 只做识别
bin/vox-live --model "$ASR" --input input.wav

# 同传。原速回放，静默模拟播放，译音写入新文件。
bin/vox-live --model "$ASR" --translation-model "$MT" --tts-model "$TTS" \
  --input input.wav --target en --simulate-playback --output translated.wav > events.jsonl
~~~

音频输入为 16 或 48 kHz 的 PCM16 WAV。可重复传入 `--input`，每段单独提供 `--output`。M4 系列可加 `--m4`。设备录音用 `--mic --seconds 30` 替换文件输入，开扬声器要将 `--simulate-playback` 替换为 `--speak`。这两个设备选项会分别启用真实麦克风与外放。只在有权处理这些音频时使用。

缺少某一步的模型参数时，启用的步骤会请求本机 `127.0.0.1:8000` 服务。使用全本地进程模式时请提供该步骤的模型目录。`done` 表示该条会话完成。`needs_review` 表示事实校验有疑点，仍会按原速朗读。

## 常驻识别服务

~~~sh
bin/vox-serve --model /path/to/Qwen3-ASR-0.6B-mlx-int8 --m4 --mlx-wired-mib 1536
~~~

用浏览器打开 [本机网页](http://127.0.0.1:8000/)，或将原有客户端指向 `ws://127.0.0.1:8000/v1/audio/stream`。进程持续运行，按 Ctrl+C 停止。非 M4 的 Apple Silicon 请省略 `--m4`。可选 `--translation-model` 和 `--tts-model` 分别加载上文的翻译和合成目录。合成使用内置音色。网页示例音频的来源和授权在 `licenses/MEDIA.md`。

本机测试构建，使用临时签名，未经 Apple 公证。项目采用 PolyForm Noncommercial 1.0.0，附带组件的许可文件见 `licenses`。模型权重需另行取得。
