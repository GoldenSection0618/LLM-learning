# 9B Base：batch 1 与 4 的小规模对比

## 范围与结果

2026-08-30 按用户要求中止完整评估，保留原目录和日志；未自动恢复完整评估。
本次仅比较同一组 GSM8K development 前 8 条，不使用 test 成绩选择参数。

模型仍为本地固定 revision 的 Qwen3.5-9B-Base 文本模型，NF4 4-bit、BF16 compute、SDPA，
linear attention 使用当前 PyTorch 实现。复用 `evaluate.load_model` 和 LightEval 原生生成入口，
不改 prompt、停止字符串或每题 512 个新 token 的预算。比较过程中使用 inference mode。

一次加载模型，顺序为 batch 1、4、4、1；每轮先预热 8 token，再正式测量。
计时前后同步 CUDA，模型加载、预热和结果写盘均不计时。显存统计每轮重置。

| batch | 两轮耗时（8 题） | 中位耗时 | 每秒完成题数 | PyTorch 峰值已分配显存 | 峰值预留显存 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 55.25 / 55.00 秒 | 55.13 秒 | 0.145 | 7.287 GiB | 7.340 GiB |
| 4 | 25.68 / 25.66 秒 | 25.67 秒 | 0.312 | 7.459 GiB | 7.590 GiB |

本组题目的完成速度约提高 **2.15 倍**。显存只小幅增加，因为四道题共用基础权重。
表中是 PyTorch 分配器统计，未包含所有 CUDA 上下文及外部分配，因此通常小于 nvidia-smi 的进程显存。

## 输出与边界检查

- 四轮全部 8 条输入，在去除左侧 padding 后均与原题 prompt 的 token 一致，无题目错配或输入截断。
- 同一 batch 的两次输出逐字一致。
- batch 1 与 4 之间，5/8 条逐字一致，development 索引 2、5、6 的文字有差异。
- 索引 2 的结尾均给出 18；索引 5 的结尾均给出 1350。这里不把文字相近当成全部样本的数学等价证明。
- 索引 6 在 batch 1 下达到 512-token 上限，没有 EOS；batch 4 下在第 456 个零基索引位置出现 EOS，已输出最终回答。
- batch 4 的原始返回 token 数包含批内补齐，不能直接作为有效生成 token 数。记录同时保存原始 token、EOS 位置、padding 和最终可见文本。

改变 batch 即使使用 greedy，也可能因浮点计算路径差异改变输出；本次只观察到了输出差异，未单独证明根因。
速度比表示在相同生成预算下完成这组题的实际耗时比，不是严格相同 token 工作量的算力比。
这组结果支持把 batch 4 作为后续 GSM8K 生成的候选配置，不证明其余任务、所有长输入或 MATH 抽样生成已验证。

小规模对比完成时配置仍为 batch=1；随后使用 batch=4 启动过 v2。目前按用户新要求固定全程 batch=8，Base 与后续 SFT 共同使用新配置。

## 保存缺口与后续限制

原 `evaluate.py` 在每项 benchmark 的 `pipeline.evaluate()` 返回后才调用保存。
因此中止前观察到的约 193 条 GSM8K 回答没有落盘，进程退出后无法恢复；原运行不构成正式基线。
这是长任务入口的保存缺口，不是已经完成了断点续跑。

以上为小规模对比完成时的历史状态。后续更新：逐批保存与断点续跑已实现，真实 9B 的四类请求中断恢复检查通过（/root/autodl-tmp/stage10-runs/diagnostics/resume-check-v1/verified.json）。batch=4 运行已按用户要求中断，保存了 GSM8K 的 123 批、492 条回答，未形成完整评估成绩。原目录 base-9b-v2 和日志保留，另归档为 base-9b-batch4-partial.tar.gz。v3 的 batch=8 运行随后按用户要求中止，保留 122 批、976 条 GSM8K 回答；没有完整成绩。v4 启用线性注意力融合加速和张量停止检查，保持 batch=8，不混入旧回答。小样本验证未显示明确提速，正式运行继续暂停；v4 仍是候选配置。详细结果见 ACCELERATION.md。
若涉及抽样任务，还需要明确随机状态的恢复方式。该修复尚未实施，本轮未重启完整评估。
本次小规模比较则在每轮 8 题完成后立即写入独立文件；四轮原始结果均已保存。

## 产物与复现

- 入口：`src/llm_learning/qwen/compare_batch.py`
- 对比目录：`/root/autodl-tmp/stage10-runs/diagnostics/batch-comparison-v1/`
- `run.json`：原始 row ID、模型配置、软件版本、顺序和预算。
- `run-1-batch-1.json` 至 `run-4-batch-1.json`：各轮时间、显存、回答与 token。
- `summary.json`：汇总及逐字比较。
- 日志：`/root/autodl-tmp/stage10-runs/diagnostics/batch-comparison-v1.log`
- 原评估中止记录：`/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v1/interrupted.json`

```bash
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 conda run -n llm \
  python -m llm_learning.qwen.compare_batch \
  --output-dir /root/autodl-tmp/stage10-runs/diagnostics/batch-comparison-new --dry-run
```

实际执行需移除 `--dry-run`；入口拒绝覆盖已有目录。本轮相关测试 6 项通过。
