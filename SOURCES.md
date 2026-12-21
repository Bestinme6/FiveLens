# 资料与实现说明

## 数据、模型和依赖

- [CIFAR-10 官方数据说明](https://www.cs.toronto.edu/~kriz/cifar.html) 与 [二进制文件](https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz)。来源为 Alex Krizhevsky、Vinod Nair、Geoffrey Hinton。官方训练集 50,000 张，测试集 10,000 张。脚本只读取指定的二进制成员，按官方 MD5 校验。项目的样本和缩略图来自该数据集，课程外分发与使用前请核对原始数据的使用条件。
- [OpenAI CLIP 代码](https://github.com/openai/CLIP)、[论文](https://proceedings.mlr.press/v139/radford21a.html) 与 [ViT-B/32 权重](https://openaipublic.blob.core.windows.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt)。模型与文本分词使用 openai-clip 1.0.1 的 model.py、simple_tokenizer.py 和 BPE 词表，保存在 vendor 下，附 OpenAI MIT 许可。fetch.py 固定官方模型散列做 SHA-256 校验。预处理用 PyTorch 双三次插值及 CLIP 的通道均值、标准差，与 PIL 重采样可能有细微差别。
- 第三方模块按各自许可使用。项目的实验管线、缓存与划分、训练循环、统计评估、分支合并和本地工具均可在项目目录查阅。没有依赖在线推理服务。

## 各模块参考

| 方向 | 论文及公开实现 | 本项目实现与区别 |
|---|---|---|
| 组长 | [Learning to Prompt for Vision-Language Models](https://arxiv.org/abs/2109.01134)，[CoOp 和 CoCoOp](https://github.com/KaiyangZhou/CoOp) | 实际训练共享连续上下文。另做 4 个自然语言模板和 1 个模板集成。未训练图像条件提示或多模态深层提示。 |
| A | [CLIP-Adapter](https://arxiv.org/abs/2110.04544)，[参考实现](https://github.com/gaopengcuhk/CLIP-Adapter) | 在归一化视觉特征后接瓶颈残差分支，尺寸、损失和训练步数采用本实验设置。 |
| A | [LoRA](https://arxiv.org/abs/2106.09685)，[CLIP-LoRA](https://github.com/MaxZanella/CLIP-LoRA) | 为复用 CLIP 缓存，选择视觉末端投影矩阵进行低秩更新，附合并前后数值测试。没有在每层注意力的 Q/V 上训练。 |
| A | [Tip-Adapter](https://arxiv.org/abs/2207.09519)，[参考实现](https://github.com/gaopengcuhk/Tip-Adapter) | 冻结样本键与类别标签，验证集搜索超参数。未微调缓存键。 |
| B | [知识蒸馏](https://arxiv.org/abs/1503.02531)，[TinyCLIP](https://github.com/wkcn/TinyCLIP)，[CLIP-KD](https://openaccess.thecvf.com/content/CVPR2024/papers/Yang_CLIP-KD_An_Empirical_Study_of_CLIP_Model_Distillation_CVPR_2024_paper.pdf) | 采用温度 KL、特征与样本相似关系损失。学生是固定六类原型的小型 CNN，未执行权重继承、双塔联合预训练或新类零样本验证。 |
| C | [Madry 等的对抗训练](https://openreview.net/pdf?id=rJzIBfZAb)，[Mao 等的 TeCoA 工作](https://arxiv.org/abs/2212.07016) | 学生局部扰动评估、混合对抗微调、图像自然退化。未对整个 CLIP 进行对抗训练，也未开展文本攻击。 |
| D | [MCM 公开实现](https://github.com/deeplearning-wisc/MCM)，[NegLabel 论文](https://arxiv.org/abs/2403.20078)，[NegLabel 实现](https://github.com/XueJiang16/NegLabel) | 使用最大概念匹配、最大分类概率、自定义 32 词负证据分数。负词不直接含四个留出类名，但存在语义关联，未做大词库挖掘与论文全流程复现。 |

上述论文用于确定研究问题和算法。实验数据请引用本组运行目录中的配置、日志和结果文件，不要当作文献复现分数。
