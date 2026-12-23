# Depth model

`depth-small-q8.bin` holds the weights of **Depth Anything V2 Small** by Lihe Yang, Bingyi Kang, Zilong Huang,
Zhen Zhao, Xiaogang Xu, Jiashi Feng and Hengshuang Zhao
([project](https://github.com/DepthAnything/Depth-Anything-V2)), under the Apache License 2.0 (see `LICENSE`).

Changed from the original: the weights were taken from the ONNX export at
[fabio-sim/Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX) v2.0.0, rounded to 8 bits per
number with one scale per row, and packed into a single file by `tools/pack_weights.py`.
Only the Small model is Apache licensed. The larger ones are not, so don't swap them in for commercial use.
