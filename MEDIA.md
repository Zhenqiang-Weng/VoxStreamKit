# 素材与署名

自 v0.9.0 起，本项目自有软件采用 [PolyForm Noncommercial 1.0.0](LICENSE)，包括原文列明的机构例外。v0.8.0 及以前按 Apache-2.0 授权的内容保留原许可。以下素材、第三方模型、数据及依赖沿用各自的许可，不因本次变更而改授。

## 同传演示

[v0.8.0 的两段演示](https://github.com/Zhenqiang-Weng/VoxStreamKit/releases/tag/v0.8.0)使用本项目编写的 [24 组问答](benchmarks/tts_questions.txt)。短片单独回放第 16、17 组，完整版回放全部 24 组。[首页截图](examples/interpretation-preview.png)来自完整版。

字幕、波形和延迟来自 M4 上的浏览器实测。公开版保留实测画面和译音，中文旁白按相同文稿重新合成并对齐各组起止时间，未分发本机测试用的系统朗读录音。默认音轨混合中文旁白和译音，另附独立的译音和中文旁白音轨。计时方法和原始输入准备见[同传测试说明](benchmarks/TTS.md)。

普通话旁白及英语、日语译音使用 [OpenMOSS 的语音合成器](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX)和[音频编解码器](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX)的内置音色生成，两份模型的许可均为 Apache 2.0。发布附件不含模型权重。

## Google FLEURS

[Google FLEURS](https://huggingface.co/datasets/google/fleurs) 的普通话测试录音和随附的公开演示采用 [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)。作者及项目说明见 [Conneau 等，FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech](https://arxiv.org/abs/2205.12446)。

- 数据版本为 [70bb2e84b976b7e960aa89f1c648e09c59f894dd](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn)，语言 `cmn_hans_cn`，测试集。
- [短样本](examples/fleurs-cmn.wav)来自 `10026684690566417990.wav`，16 kHz 单声道，从浮点 WAV 转为 PCM16，保留全部 166080 个采样。
- [演示视频](https://github.com/Zhenqiang-Weng/VoxStreamKit/releases/download/v0.1.0/qwen-asr-streamkit-m4-zh.mp4)依次拼接[前 16 段](benchmarks/fleurs-clips.tsv)。我们对播放音量做了逐段调整，编码为 AAC，并叠加流式识别输出、波形和计时。识别和计分在播放增益调整前完成。[换窗动图](examples/preview.gif)为演示视频的无声节选。
- [第 17 到 32 段](benchmarks/fleurs2-clips.tsv)和[继续按文本去重选出的 16 段](benchmarks/fleurs3-clips.tsv)只用于补充评测。数据准备见[处理脚本](benchmarks/prepare_fleurs.py)。

## 权重和其他实验材料

- [Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) 由 Qwen 发布，权重由使用者自行获取。仓库不含权重。
- 公开课程、会议录音和讲话稿只用于另外的[本地实验](benchmarks/README.md#b-站真人录音)。仓库与 Release 不含这些音视频或全文。
