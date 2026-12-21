# 从空目录检验结果

基准记录在 runs/classroom。需要验证自己的复现版本时先在单独目录执行 README 的全部 replay 命令，再在 PowerShell 运行以下命令。

```powershell
$env:FIVELENS_RUN="runs/replay"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Remove-Item Env:FIVELENS_RUN
```

如果权重位于其他目录，可设置 FIVELENS_ASSETS 指向该目录。没有 CLIP 权重时教师端到端测试会标为跳过。所有测试都不联网。主流程各阶段只在成功结束后更新 manifest.json，模型训练中断时按阶段重算。

### 已在本机实测

- 完整主实验按 prepare、lead、A、merge、B、C、D、report 依次执行，完成 2,280 张图的特征提取与所有训练。
- sweep.py 使用另外 3 组种子和 4 种标注量。shift.py 计算干净图与 3 种自然退化，随后重新生成报告。
- 小规模 smoke 从空目录执行一遍，并在重跑上游 lead 后以 --resume 恢复下游环节。
- 11 项单元与集成测试包含缓存自匹配、低秩合并、蒸馏损失、像素约束、ROC 同分、阈值、划分、特征一致性、学生载入、教师重算和最终指标。
- 两个基准支路用 combine.py 重新合并后，主教师的全部 logits 与交付缓存完全相同。
- A 的 r=8、alpha=16、瓶颈宽度 10 分支训练通过。D 的 retain=0.90 分支从现成检查点重建评估。它们是功能测试，未用于主实验选择。
- 本地浏览器检查了 6 个交互视图及主要控件。Tk 窗口通过初始化测试。命令行已实测学生推理与强制教师复核。

### 复现实验的边界

硬件、库版本和随机算法可能引起数值差异，尤其是验证准确率并列或相差一个样本时。先比较 rows 与各 split，再比较主要指标。CPU 主实验的线程数为 4，耗时以 manifest.json 中各阶段分别记录的秒数为准。公开参考实现没有提供本项目自定义划分的基准分数。
