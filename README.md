# RouteLab · 低成本 AI 工具路由实验室

**给定 100 到 1000 个工具，什么时候值得让大模型再选一次？**

RouteLab is an offline Python sandbox for tool retrieval and budgeted model routing. It combines TF-IDF, BM25 and a trainable escalation classifier with two rule-based model simulators.

用中文任务测试九种选工具策略，逐条检查候选排序、模型选择、估算费用和本机耗时。安装依赖后可离线运行，无需 API Key。

> **实验边界**　内置工具与请求为合成或单独编写的样例。大小模型由规则模拟，逻辑回归分类器在本地训练。项目只推荐工具，不会执行操作或发出付费请求。它是独立的研究原型，与 RAGFlow 没有代码依赖。

## 从一个容易选错的请求开始

默认配置下输入 **“把订单存到本地”**。切到原版学习门控，小模型初选“归档订单”，升级后才改为“导出订单”，估算共用 314 Token。切回自适应门控，检索器从工具目录补上“导出”，把候选缩减到两个。小模型直接选对，估算用量降至 76 Token。

```mermaid
flowchart LR
    A[用户请求] --> X[按目录补充操作词] --> B[TF-IDF + BM25]
    B -->|前 20| C[规则精排]
    C -->|前 2 或前 5| D[小模型初选]
    D --> E{升级能纠错吗?}
    E -->|评分低于阈值| F[保留初选]
    E -->|达到阈值| G[大模型重选]
    F --> H[推荐工具]
    G --> H
```

## 快速运行

使用 Python 3.14。Windows 用户克隆或解压后可双击 `start.bat`。首次运行会在项目内创建虚拟环境并安装依赖。

```bash
git clone https://github.com/eggcake452/RouteLab.git
cd RouteLab
python -m venv .venv
```

在 Windows PowerShell 中运行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

在 macOS 或 Linux 中运行：

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

打开 [本地实验室](http://127.0.0.1:8517)，在 **单次路由** 中试试“帮我查询订单”，再到 **对照实验** 运行同一批测试题。**工具库** 支持搜索和 JSON 导入导出。

## 1000 个工具下的配对实验

下表取 5 个随机种子的均值。每个种子有 400 道合成测试题，另外复用同一份 [30 道独立改写题](docs/challenge.csv)。验证集升级比例上限设为 25%。

| 策略 | 合成题准确率 | 改写题答对数 | 合成题平均候选数 | 合成题平均估算 Token | 合成题本机均耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版学习门控 | 90.00% | 15 / 30 | 5.00 | 194.60 | 1.313 ms |
| 短语门控 | 99.35% | 22 / 30 | 5.00 | 173.99 | 0.531 ms |
| 自适应门控 | 99.35% | 22 / 30 | 2.61 | 109.91 | 0.521 ms |

**如何理解提升？** 短语扩展改善了候选召回。再按分差减少候选，平均估算用量进一步下降。合成题和短语索引共用词典，容易高估实际效果。独立改写题中仍有 8 题选错，平均升级率达 35.33%，超过验证预算。计时不含真实模型和网络。

网页中选择 1000 个工具，打开 **对照实验**，勾选 **改用 30 道独立改写题**，可直接检查错题和候选列表。

[各个种子的结果](docs/paired.csv) · [实验设计与局限](docs/experiments.md) · [九种策略对比](docs/benchmarks.csv)

## 原版基线

500 个工具，200 条测试请求，随机种子 42。预算要求验证集上最多 25% 的请求升级。下表只列出使用相同前五候选的四种策略。

| 策略 | 选对工具 | 大模型调用次数 | 每条估算 Token | 每条模拟费用（元） |
| --- | ---: | ---: | ---: | ---: |
| 仅小模型 | 163 / 200 | 0 | 156.65 | 0.000157 |
| 固定分差阈值 | 179 / 200 | 51 | 196.50 | 0.000954 |
| **学习门控** | **186 / 200** | **42** | **189.98** | **0.000823** |
| 仅大模型 | 190 / 200 | 200 | 156.65 | 0.003133 |

学习门控比每次直接使用大模型少调用 158 次，少答对 4 题。升级时会重复发送候选，因此平均 Token 增加约 21%。模拟费用下降依赖于小模型单价较低的假设。

在种子 42、1000 个工具的原版学习门控实验中，39 道错题里有 36 道的正确工具没进入前五。这是引入短语扩展的主要原因。

## 复现实验

以下命令使用已激活虚拟环境中的 Python，或将 `python` 换成上面对应平台的解释器路径。

```bash
python -m unittest -v
python experiment.py --size 500 --seed 42 --budget 0.25
python study.py
```

单次实验输出位于 `results/500-42-0.25/`，包含汇总、逐条预测、验证曲线、错题分类及工具定义。五种子实验输出到 `results/study/`。重复运行相同配置会覆盖该目录中的同名文件。

| 从哪里读代码 | 关注的问题 |
| --- | --- |
| [catalog.py](catalog.py) | 如何构造样本并隔离不同集合的目标工具？ |
| [retrieval.py](retrieval.py) | 如何用目录补充操作词并通过倒排索引加速？ |
| [router.py](router.py) | 怎么融合两类检索分数，如何训练升级分类器？ |
| [experiment.py](experiment.py) | 如何按验证预算选阈值，划分错误阶段？ |
| [study.py](study.py) | 如何在多个种子上进行同题对比？ |
| [app.py](app.py) | 如何查看候选、比较策略和下载结果？ |
