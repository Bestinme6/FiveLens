# 五人协作与提交

先在 [分工手册](TEAM.md) 找到自己的模块。现有基准提供统一的训练输入与对照。每个成员需要独立提出假设、实现改动、分析数据并记录失败样本。

## 开始开发

1. 登录 GitHub，在 [FiveLens](https://github.com/enshuoZhang66/FiveLens) 右上角点击 **Fork**，把仓库复制到自己的账号下。公开仓库允许大家查看和复刻，直接推送到主仓库另需写入权限。
2. 在自己的 Fork 里用 **Code** 复制 HTTPS 地址。以下示例以 A 为例，把 YOUR_NAME 换成自己的 GitHub 用户名，其他成员相应修改分支名。

```bash
git clone https://github.com/YOUR_NAME/FiveLens.git
cd FiveLens
git remote add upstream https://github.com/enshuoZhang66/FiveLens.git
git switch -c a/equal-budget
```

3. 按 [README](README.md) 配置 Python 3.10 环境。用 fork.py 从已有结果复制实验输入。该脚本只在本地新建实验目录，和 GitHub 的 Fork 功能独立。

```bash
python fork.py A runs/a8 rank=8 alpha=16 bottleneck=10
python run.py A --out runs/a8 --config runs/a8/config.json
python run.py all --resume --out runs/a8 --config runs/a8/config.json
python -m unittest discover -s tests -v
```

4. 在自己的分支修改代码。记录所用数据、随机种子、参数、运行命令、验证选择规则和失败样本。将需要评审的少量结果和配置放在 experiments/成员名/ 下，例如 experiments/A/README.md。完整训练输出只留在本地。不要覆盖已跟踪的 runs/classroom 基线。

## 提交与合并

以下命令假定你已在 experiments/A 写好实验记录并修改了 lab/adapt.py。提交前检查暂存区，避免上传密钥、私人图片、原始数据、模型权重和本地环境。

```bash
git status --short
git add lab/adapt.py experiments/A
git diff --cached --stat
git commit -m "比较相同参数预算下的视觉适配方法"
git push -u origin a/equal-budget
```

回到自己的 Fork，点击 **Compare & pull request**，目标选择 enshuoZhang66/FiveLens 的 main。请另一位成员复核结论。组长依据 TEAM.md 合并可兼容的实验分支，在新目录重算下游结果。

同步主仓库时先保存本地改动，在工作分支运行 git fetch upstream 和 git merge upstream/main。如果有冲突，请核对接口和数据版本后解决。

## 建议评审分工

| 模块 | 建议分支 | 重点复核人 | 需要检查 |
|---|---|---|---|
| 组长 | lead/context | A | 模板、类别顺序和验证集选步 |
| A | a/equal-budget | B | 参数统计、特征维度、权重合并 |
| B | b/distillation | C | 监督信号、训练预算和原型 |
| C | c/robustness | D | 像素范围、扰动预算与错误率分母 |
| D | d/calibration | 组长 | 独立校准、误收率与复核策略 |
