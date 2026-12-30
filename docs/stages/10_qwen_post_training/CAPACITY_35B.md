# 35B-A3B MoE QLoRA容量实验

## 目的

本实验回答35B-A3B在单卡上的QLoRA容量边界，以及成功运行时的实际占用和速度。先在RTX 5090 32GB上测试原生全GPU加载，容量不足后在RTX 6000D 84GB上沿用同一训练配置完成4次真实更新。记录模型总参数、active参数口径、LoRA可训练参数、峰值显存和有效答案token/s；不运行LightEval，不比较模型质量。

## 已有条件

- 模型：`Qwen/Qwen3.5-35B-A3B-Base@0f0813072d2358973511097385626f21fcb6d422`。
- 本地目录：`/root/autodl-tmp/stage10-models/Qwen3.5-35B-A3B-Base/`。
- 14个索引分片全部存在，索引包含1,811个Tensor名称，没有残片。
- 静态结构口径：完整结构35,107,181,936参数；active文本参数3,454,988,928。该值用于解释MoE，不替代实际显存测量。

## 固定运行

复用现有`train.py`、TRL、PEFT、bitsandbytes和训练审计，不另建训练循环。配置为：

- NF4 4-bit Base、BF16计算、gradient checkpointing；
- 只对MoE routed experts的`gate_up_proj`与`down_proj`注入LoRA；rank 4、alpha 8；
- 固定4条GSM8K训练样本、4次更新、batch 1、序列上限512；
- 不做development评估；末步保存一份完整checkpoint；
- 训练吞吐使用实际参与loss的答案token数除以参数更新耗时，并单列首次编译影响。

只训练expert参数能直接验证MoE特有的三维参数LoRA路径，并控制adapter与optimizer占用。attention、shared expert、router和视觉模块在本次容量实验中冻结。

配置解析和数据dry-run已通过：两个后缀匹配静态清单中的全部80个expert参数Tensor；固定4条训练样本最长230 token，没有512-token截断或空答案标签。该dry-run没有加载模型权重。

## 实际执行结果

### RTX 5090 32GB：模型加载容量不足

两次尝试均在LoRA注入和训练之前退出：

| 显存分配方式 | 权重加载进度 | 失败时进程显存 | 下一次申请 |
| --- | ---: | ---: | ---: |
| PyTorch默认 | 325/693 | 30.79 GiB | 1,024 MiB |
| `expandable_segments` | 333/693 | 31.33 GiB | 512 MiB |

可扩展分配只减少碎片，不能弥补总容量差距。由于失败发生在LoRA建立之前，降低训练batch或LoRA rank不能解决这次加载问题。这两次结果给出5090的明确容量边界，不是训练代码或审计机制拦截。

### RTX 6000D 84GB：四步完成

第一次在6000D上已完成693/693权重加载和LoRA注入，随后项目审计函数因只支持普通`target_modules`命名、未接收MoE的`target_parameters`而主动退出。修复这一个记录接口并通过定向CPU测试与数据dry-run后，同一配置完整完成。

| 项目 | 实测结果 |
| --- | ---: |
| GPU | NVIDIA RTX 6000D，83.049 GiB |
| 训练步数 | 4/4 |
| 可训练LoRA参数 | 230,686,720 |
| 有效答案token | 421 |
| 四步loss | 0.646248、0.439821、0.954871、0.643556 |
| 平均训练loss | 0.671124 |
| 更新累计耗时 | 8.376962秒 |
| 总有效答案吞吐 | 50.2569 token/s |
| 排除首步后的稳态吞吐 | 49.4323 token/s |
| 更新阶段峰值已分配显存 | 67.3989 GiB |
| full attention backend | SDPA |
| linear attention backend | FLA `chunk_gated_delta_rule` |

训练审计确认四步loss均有限、梯度非零且有限、adapter相对初始化发生改变。根目录与`checkpoint-4`的adapter SHA-256均为`a64262e089cb0226ddeb2b871e90408fe0462667dff7dd619875b12c9150096b`。

这些结果证明当前MoE三维expert参数的QLoRA加载、注入、前向、反向、优化器更新和保存链路可用。四条短数据不构成能力训练或质量评估；67.3989 GiB是本次最长230-token实际样本下的峰值，不外推到其他batch或更长输入。

## 执行与结果位置

配置：`configs/capacity_35b.yaml`。产物：`/root/autodl-tmp/stage10-runs/capacity-35b-a3b-v1/`。

```bash
cd /root/projects/LLM-learning/milestone__core-5-qwen-post-training
export PYTHONPATH="$PWD/src"
conda run --no-capture-output -n llm python -m llm_learning.qwen.train \
  --config docs/stages/10_qwen_post_training/configs/capacity_35b.yaml --dry_run

conda run --no-capture-output -n llm accelerate launch \
  --config_file docs/stages/10_qwen_post_training/configs/accelerate.yaml \
  -m llm_learning.qwen.train \
  --config docs/stages/10_qwen_post_training/configs/capacity_35b.yaml
```

正式产物：`/root/autodl-tmp/stage10-runs/capacity-35b-a3b-v1/`。便携摘要：`results/35b_capacity_summary.json`。已有9B评估没有重跑。
