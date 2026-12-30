# 素材与署名

本仓库的源代码采用 [Apache License 2.0](LICENSE)。以下材料适用各自的许可。

## Google FLEURS

[Google FLEURS](https://huggingface.co/datasets/google/fleurs) 的普通话测试录音和随附的公开演示采用 [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)。作者及项目说明见 [Conneau 等，FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech](https://arxiv.org/abs/2205.12446)。

- 数据版本为 [70bb2e84b976b7e960aa89f1c648e09c59f894dd](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn)，语言 `cmn_hans_cn`，测试集。
- [短样本](examples/fleurs-cmn.wav)来自 `10026684690566417990.wav`，16 kHz 单声道，从浮点 WAV 转为 PCM16，保留全部 166080 个采样。
- [演示视频](https://github.com/Zhenqiang-Weng/qwen-asr-streamkit/releases/download/v0.1.0/qwen-asr-streamkit-m4-zh.mp4)依次拼接[前 16 段](benchmarks/fleurs-clips.tsv)。我们对播放音量做了逐段调整，编码为 AAC，并叠加流式识别输出、波形和计时。识别和计分在播放增益调整前完成。[首页动图](examples/preview.gif)为演示视频的无声节选。
- [第 17 到 32 段](benchmarks/fleurs2-clips.tsv)和[继续按文本去重选出的 16 段](benchmarks/fleurs3-clips.tsv)只用于补充评测。数据准备见[处理脚本](benchmarks/prepare_fleurs.py)。

## 权重和其他实验材料

- [Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) 由 Qwen 发布，权重由使用者自行获取。仓库不含权重。
- 公开课程、会议录音和讲话稿只用于另外的[本地实验](benchmarks/README.md#b-站真人录音)。仓库与 Release 不含这些音视频或全文。
