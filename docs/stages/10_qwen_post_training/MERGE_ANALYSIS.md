# 2B adapter合并误差分析

## 当前结论

32+4步QLoRA训练已完成，checkpoint-32/36、参数更新、原生状态恢复及两次adapter重载均通过。
原BF16合并检查仍未通过2%阈值，不能创建整个实验的completed.json。本次只分析误差，没有重训、
改变阈值、覆盖旧结果或保存完整合并权重。

证据更支持：BF16存储舍入及不同计算路径带来的数值差异，是本次合并偏差的重要原因。
三个代表层的FP32原生合并近似一致；不能据此声称已经证明全模型每一处实现都无bug，
也没有测量完整模型在FP32下的逐层误差传播。

最经济的使用方式仍是已验证的4-bit Base + 未合并adapter。此结论不要求重新训练或重新跑五项评估。
若未来确实需要独立的合并模型，应另行确定导出精度及验收要求；本次不扩展为导出系统开发。

## 实验范围与对照

只使用现有sft-2b-experiment-v1/resume中的最终adapter及原4条固定development输入。
只增加前向计算；已有64-token生成文本直接读取，不重新生成长答案。

| 对照 | 控制条件 | 回答的问题 |
| --- | --- | --- |
| 原BF16未合并/合并 | 同模型、adapter、输入、长度、dtype、PEFT原生合并 | 原偏差能否复现 |
| 未合并首条重复前向 | 同一模型与输入 | 本次噪声是否足以解释偏差 |
| 三个局部层BF16/FP32对照 | 真实同一输入的最后8个位置，同一权重值升精度，PEFT原生forward/merge | 合并公式是否一致，权重舍入是否显著 |
| FP32合并后写回BF16 | 只提升LoRA目标层的合并精度；其余层不改变dtype | 只提高合并计算精度是否足够 |

局部层：第0块linear_attn.in_proj_qkv、第3块self_attn.q_proj、第23块mlp.down_proj。
局部FP32参考禁用TF32，避免把降低的乘法精度当作FP32参考。
没有把整个模型转为FP32，也没有改写attention或LoRA算法。

新增analyze_merge.py复用check_adapter.py的模型加载和固定输入前向；
合并使用PEFT的merge/merge_and_unload，诊断只计算差异指标。
safe_merge检查非有限权重，并不承诺合并结果满足某个误差阈值。
CPU诊断测试2项通过，实际GPU调用前dry-run通过，GPU诊断正常结束。

## 1. 原误差完全复现，重复前向一致

| 原row ID | 原BF16合并相对L2 | 去掉分数整体平移后的相对L2 | 概率总变差 |
| --- | ---: | ---: | ---: |
| 1458 | 5.5478% | 4.9344% | 0.04466 |
| 3620 | 5.3050% | 4.9305% | 0.03288 |
| 6312 | 5.3159% | 4.2258% | 0.04015 |
| 4833 | 7.9461% | 5.5763% | 0.07536 |

原始4个误差值与原merge.json完全一致；首条输入未合并重复前向的差异为0。
去均值比较用于排除“所有词表分数整体加了同一常数”的影响，因为这不改变softmax概率。
去均值后仍有差异，说明并非只有不影响概率的共同偏移。

概率总变差为0.5×sum(abs(p-q))，p和q是分别对两个分数向量做softmax得到的概率；
它不是准确率下降。四条输入的下一token第一名均未改变，前10名重合9、9、9、10个。

已有64-token生成中，两条完全一致，两条在共同前缀18和45个token之后开始不同。
这些都是短生成且达到64-token预算，不能据此判定数学任务能力是否下降。
“第一步最可能token一致”也不保证后续生成始终一致。

## 2. 局部FP32合并一致，但写回BF16会丢失不少微小调整

| 代表层 | BF16局部输出相对L2 | FP32局部输出相对L2 | 非零增量写回BF16后权重未变的位置比例 |
| --- | ---: | ---: | ---: |
| linear_attn.in_proj_qkv | 0.1302% | 1.04e-7 | 69.89% |
| self_attn.q_proj | 0.1513% | 1.20e-7 | 70.00% |
| mlp.down_proj | 0.2180% | 1.69e-7 | 66.26% |

三个局部FP32参考中，PEFT合并后的权重均与W+delta逐值相等。
这里的FP32输入/权重是同一批BF16数值升精度，用来隔离计算顺序与合并精度，不是重新训练的模型。

delta的范数仅约为基础权重W范数的0.125%～0.148%。
上述比例的意思是：这些位置虽然有非零增量，但W+delta写回BF16后，存储的数仍等于原W。
不是“70%的模型权重丢失”，也不是“70%的训练无效”；未合并adapter仍保留自己的参数与独立计算路径。
只在抽查的3层上得到这些比例，不能直接推广到全部目标层。

BF16写回误差相对delta自身的范数约68%～71%，相对完整基础权重却小得多。
局部输出误差与完整模型词表分数误差不是同一指标；多层运算可能放大或改变差异，
本次未用昂贵的逐层消融去量化每一层的贡献。

## 3. 仅提高合并计算精度没有解决问题

| row ID | 原生BF16合并 | FP32合并后仍存BF16 |
| --- | ---: | ---: |
| 1458 | 5.5478% | 5.4299% |
| 3620 | 5.3050% | 4.9860% |
| 6312 | 5.3159% | 5.0356% |
| 4833 | 7.9461% | 8.0447% |

四条都仍超过原2%阈值，因此不采用“仅在合并时转FP32”作为已经解决问题的修复。
这一对照说明最终BF16权重表示是重要限制，不能只归因于计算delta的精度。
它不证明舍入是全模型偏差的唯一来源，但已经足够决定：不扩大为重训或全套评估。

## 产物与后续处理

诊断目录：
[merge-analysis-v1](/root/autodl-tmp/stage10-runs/diagnostics/merge-analysis-v1/)

- run.json：adapter/输入/源码摘要和数值设置；
- native_bf16.json：重复前向、原始/去均值误差、概率和排名；
- layers.json：3层真实输入shape、FP32对照和写回误差；
- fp32_merge_then_bf16.json：单次高精度合并对照；
- summary.json：汇总及已有生成文本差异。

入口：
```bash
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
conda run --no-capture-output -n llm python -m llm_learning.qwen.analyze_merge \
  --run-dir /root/autodl-tmp/stage10-runs/sft-2b-experiment-v1 \
  --output-dir /root/autodl-tmp/stage10-runs/diagnostics/merge-analysis-v1 --dry-run
```
该目录现已存在，入口会拒绝覆盖；上面记录的是本次执行方式，不应无目的重跑。

本次保留原merge.json的passed=false和诊断摘要；整理后完整checkpoint与optimizer已清理，32/36步adapter仍保留。
没有创建sft-2b-experiment-v1/completed.json。
建议以未合并adapter继续后续工作，把“BF16合并精度未满足当前阈值”作为明确记录的限制，
而不是通过放宽阈值或修改完成标记掩盖它。

参考：[PyTorch数值精度说明](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html)。
具体合并逻辑已核对本机PEFT 0.20.0的tuners/lora/layer.py；浮点运算的次序可以影响结果，
但本次判断依赖上述实测，而不是仅凭通用说明推断。
