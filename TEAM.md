# 五人并行实验与集成手册

每人先拿到同一份包，在项目根目录用项目的 Python 工作。Windows 可在 cmd 中运行 .venv\Scripts\activate.bat，或将下列 python 替换为 .venv\Scripts\python.exe。基准目录为 runs/classroom。fork.py 复制必要上游文件，保留配置、特征与索引，拒绝覆盖已有同名目录。每条示例都可以单独开始，不用等前一位同学训练。

## 第一次迭代

### 组长　提示学习和实验协议

**问题**　训练连续上下文能否稳定超过手写模板？不同输入质量下是否仍能保持优势？

- 阅读 lab/data.py 的 TEMPLATES 和 lab/prompt.py 的 SoftPrompt。检查 4×512 共享上下文、EOT 位置和因果注意力截断。初始输出必须能还原单模板。
- 比较 4、16、32 步。保留验证曲线、选中步和至少三个由对变错的样本。和 A 共同维护相同的类别顺序。
- 在 shift.csv 比较单模板、模板集成、CoOp 的灰度、模糊、变暗表现。若改变模板词数，请同时调整初始化切片，保持类别 token 和句尾完整。

```bash
python fork.py lead runs/lead32 prompt_steps=32
python run.py lead --config runs/lead32/config.json --out runs/lead32
```

验收文件为 prompt.pt、config.json、manifest.json 和验证集选步记录。组长需要 assets 下的 CLIP 权重。

### A　内部适配和检索

**问题**　增加可训练参数是否会稳定提高准确率？冻结模型并缓存样本能否达到相同水平？

- 阅读 lab/adapt.py。推导当前 LoRA 参数量 r(768+512)，以及无偏置两层 Adapter 的 2×512×h。比较参数和实际缓存字节，避免把 Tip 的零训练参数解释为零开销。
- 做两组实验。令 r 取 2、4、8，保持 alpha/r 为 2。再令 h 取 16、32、64 并控制 blend。固定其他变量。可选近似同预算组为 r=8、h=10，各 10,240 参数。
- 分析 Tip 的 30 组验证集结果和 sweep.csv。检查低秩矩阵合并误差，解释单次排序是否在重复抽样后仍成立。

```bash
python fork.py A runs/a8 rank=8 alpha=16 bottleneck=10
python run.py A --config runs/a8/config.json --out runs/a8
```

验收文件为 adapt.pt、每个分支的训练参数量、验证成绩、缓存大小与合并误差。修改后的 rank、alpha、bottleneck、blend 应与 config.json 一致。

### B　教师蒸馏与端侧推理

**问题**　学生的收益来自更多输入、软标签、特征方向还是样本间关系？

- 阅读 lab/ensemble.py 和 lab/distill.py。用 CE、Hard、KL、KD 四种对照拆解效果。CE 不看蒸馏池，另外三组用同一池。Hard 和 KD 的差别同时涉及损失和权重，不能单独归因。
- 对温度 1、3、5 做实验并查看验证集最优轮。进一步单独关闭 cosine 或 relation 项，测试特征项与关系项各自的贡献。
- 在相同线程数与批大小下测量推理时间，报告设备、预处理范围和样本数。保留学生分类原型。用 predict.py 验证一个本地样本。

```bash
python fork.py B runs/b5 temperature=5
python run.py B --out runs/b5 --config runs/b5/config.json
```

验收文件为 student.pt、pocket.pt、训练曲线、参数量和宏 F1。新一轮对照需要保持教师和数据版本相同。

### C　对抗鲁棒性与自然退化

**问题**　干净准确率相同的两个学生，对弱扰动与强扰动是否同样敏感？

- 阅读 lab/robust.py，验证原始像素在 [0,1]，先加扰动再执行归一化。用 tests/test_lab.py 检查预算、输入合法性和零预算行为。
- 固定学生权重和随机种子，比较 FGSM、PGD 在多个预算下的曲线。追加 12 或 20 步，分析当前 7 步是否已足够。训练的最大扰动固定为 4/255。推理时每个受测学生独立产生扰动。
- 用 shift.py 分开考察自然退化。把同一行号的原图、扰动、预测和 D 的拒识结果放在一起。可添加同轮数的纯干净继续训练控制组，隔离额外训练轮数的影响。

```bash
python fork.py C runs/c12 pgd=12 "eps=[1,2,4,8]"
python run.py C --out runs/c12 --config runs/c12/config.json
```

验收文件为 robust.pt、hardened.pt、最大像素偏差、分预算鲁棒准确率与自然退化对照。范围仅限于本项目本地模型与数据。

### D　开放集检测与复核决策

**问题**　学生模型高置信度的答案中有多少是未知类？节省教师调用的代价是什么？

- 阅读 lab/reject.py、lab/routing.py。对比 MSP、MCM、负标签证据。记录三者分数方向、ROC、FPR95、误收和误拒。
- 使用 ID 校准集将目标接收率预设为 90%、95%、99%。不能选择让未知测试集最好看的阈值。若要扩展负词表，在评测前冻结词表，禁止直接填入四个留出类名。
- 统计四种未知类各自的误收率。用 cascade.csv 分析端侧直答目标从 0 提高到 75% 的代价，再用 stress_gate.csv 研究能否靠未知类拒识挡下扰动错误。

```bash
python fork.py D runs/d90 retain=0.90
python run.py all --resume --config runs/d90/config.json --out runs/d90
```

验收文件为 reject.pt、gate.pt、ROC、错误样本和两类业务代价下的决策建议。阈值改变不应改变同一分数的 AUROC。

## 合并过程

上游各自做对照时只用验证结果选版本。合并前统一 Python 环境、模型源码、随机种子和 features.pt。修改算法的同学同时交付代码和配置。combine.py 比较输入图像、特征、类别、投影参数和所有划分，防止不同顺序的数据直接相加。请保留每个候选的代码副本。

```bash
python combine.py runs/lead32 runs/a8 runs/team
python run.py merge --out runs/team --config runs/team/config.json
python run.py all --resume --out runs/team --config runs/team/config.json
python sweep.py --out runs/team
python shift.py --out runs/team
python run.py report --out runs/team --config runs/team/config.json
```

合并示例继承组长配置中的 B、C、D 默认值。若各组员已选定新配置，请按依赖顺序从 runs/team 开始新建分支。后续步骤必须使用刚产生的上游。下列参数仅演示接口，不能当成调参结论。

```bash
python fork.py B runs/teamB --source runs/team temperature=5
python run.py B --config runs/teamB/config.json --out runs/teamB
python fork.py C runs/teamC --source runs/teamB pgd=12
python run.py C --config runs/teamC/config.json --out runs/teamC
python fork.py D runs/final --source runs/teamC retain=0.90
python run.py all --resume --config runs/final/config.json --out runs/final
```

最后在 runs/final 重新执行 sweep.py、shift.py 及 report，保证补充实验与最终配置相符。只有分支结构兼容时才能复用权重。改变类别、特征维度、图像预处理或网络结构时，应从 prepare 开始新实验。不同成员不要同时写入同一个输出目录。

## 共同记录模板

每人提交至少一个对照、一个失败例、一个可复现命令和一份机器可读结果。以下为建议分工，不代表成员已完成这些拓展。

| 作者 | 假设 | 唯一改动 | 固定变量 | 选择规则 | 验证结果 | 锁定后测试结果 | 反例行号 | 代码版本 |
|---|---|---|---|---|---|---|---|---|
| 待填写 | | | | | | | | |

每次实验先说明分母和范围。保留种子、环境、耗时、曲线与样本编号。共享基准结果可以帮助调试，但正式比较应预留新的未查看测试子集。
