# 数字图像处理课程作业

本实验使用 VAE 重建一张小狗照片，并用 PixArt-α 对比提示词对文生图结果的影响。

## 文件

| 文件 | 用途 |
| --- | --- |
| `run_experiment.py` | 小狗图像重建、提示词编码和三组图像生成 |
| `requirements.txt` | 实验使用的 Python 依赖版本 |

## 复现步骤

使用 Python 3.12。在本目录创建 `inputs/`，将本次作业随附的小狗照片保存为 `inputs/puppy.jpg`。也可以放入同名 JPEG 测试重建流程，重建指标会随输入而变化。首次运行会下载模型权重。

```bash
python -m pip install -r requirements.txt
python run_experiment.py vae
python run_experiment.py encode
python run_experiment.py generate
```

脚本自动选择 MPS、CUDA 或 CPU。也可在每条运行命令后添加 `--device cpu`。生成的图片、潜变量和运行记录保存在 `results/`。

## 对照设置

| 组别 | 提示词 |
| --- | --- |
| A | An expanse of blue ocean, a golden sandy beach, and a sunset with orange hues. |
| B | 空字符串 |
| C | An expanse of blue ocean, a golden sandy beach, and a sunset with purple hues. |

三组共用一次采样得到的初始噪声，统一使用随机种子 42、256 × 256 分辨率、20 步、CFG 4.5 和 DPM-Solver Multistep 调度器。运行记录保存每组初始噪声的 SHA-256，可用来核对三组输入噪声是否一致。

## 代码和模型来源

- PixArt-α 论文作者维护的[项目源码](https://github.com/PixArt-alpha/PixArt-alpha)。
- Hugging Face Diffusers 实现的 [VAE](https://huggingface.co/docs/diffusers/v0.36.0/en/api/models/autoencoderkl)、[PixArt 推理流程](https://huggingface.co/docs/diffusers/v0.36.0/en/api/pipelines/pixart)和[调度器](https://huggingface.co/docs/diffusers/v0.36.0/en/api/schedulers/multistep_dpm_solver)。
- 实际用到的 [PixArt 256×256 模型权重](https://huggingface.co/PixArt-alpha/PixArt-XL-2-256x256/tree/5943a94f78ebef0bcd04b6ea85d888220d696836)与 [1024-MS 模型包](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS/tree/b89adadeccd9ead2adcb9fa2825d3fabec48d404)。
- [Transformers 的 T5 实现](https://huggingface.co/docs/transformers/en/model_doc/t5#t5encodermodel)和 city96 发布的 [T5 GGUF 量化权重](https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf/blob/005a6ea51a7d0b84d677b3e633bb52a8c85a83d9/t5-v1_1-xxl-encoder-Q5_K_M.gguf)。
