# 2B QLoRA完整运行入口

当前9B主线已完成训练、独立验收和五项评估，采用未合并adapter，见[CLOSEOUT.md](./CLOSEOUT.md)。本页记录2B的历史执行方式：早期2+2步合并最小实践通过，正式32+4步adapter的BF16合并未通过原阈值，两者分别保留。

训练恢复的dtype兼容处理、分层验证及合并未达标的诊断思路，见 [调试复盘第6～7节](./DEBUG_NOTES.md#6-恢复训练需要恢复怎么继续更新不只是权重)。

## 正式32+4运行结果及误差分析（2026-08-31）

正式目录已迁至 `/root/autodl-tmp/stage10-runs/sft-2b-experiment-v1/`；用户已执行，不要为分析合并误差重新启动训练。

- 第1～32步与恢复后的第33～36步均完成，LoRA可训练参数16,819,200；两段都记录到有限非零梯度及实际参数更新。
- 两段分别处理512和64条训练样本，有效答案token分别为63,153和8,112；并非完成整个6,973条训练区的一轮训练。
- 运行时曾保存checkpoint-32/36，恢复审计全部通过；整理后保留32/36步adapter与摘要，完整checkpoint和optimizer已删除。
- 第16/32/36步固定16条development的loss依次为0.64308、0.55371、0.55150；这不等于数学任务准确率提升。
- 第32/36步的4-bit Base + adapter独立重载均通过参数与固定输入生成一致性检查。
- 最终BF16合并检查未通过：四条固定输入的相对L2差为5.5478%、5.3050%、5.3159%、7.9461%，阈值仍为2%。没有根目录completed.json，不能把整个实验记为全部通过。

经济诊断复用现有adapter、4条输入及PEFT接口，不重训、不重新生成长答案。三个代表层的FP32合并输出误差约1e-7；仅用FP32合并再存为BF16，整模型误差仍为4.99%～8.04%，不是有效修复。建议继续使用已验证的未合并adapter，保留BF16合并限制。原始证据和解释见 [MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)。

## 历史：实现兼容性验收（正式运行前）

- CPU测试7项通过：极小模型原生2+2恢复与连续4步的adapter参数逐位一致；PEFT合并、36步学习率/32步停止、RNG隔离、覆盖保护、命令组合、原生TensorBoard写入及现有数据薄适配。
- 独立真实2B兼容性实验完成，保留记录迁至 `/root/autodl-tmp/stage10-runs/qlora-2b-compatibility-v1/`。
- 首段2步和恢复后的2步均观察到有限非零梯度、adapter实际更新；可训练LoRA参数16,819,200。
- 恢复审计中global_step、optimizer（372项参数状态）、scheduler、Python/NumPy/CPU/CUDA RNG比较全部通过。
- 第2步与第4步adapter在新进程重新加载后，Tensor及固定输入生成结果均一致。
- BF16合并后不再有LoRA参数；两条测试输入的相对L2差为0.0157794、0.0158676，低于事先固定的0.02阈值。
- 此GPU测试仅使用4条train、2条development、2+2更新、512长度上限、每次生成8token，不替代6,973条训练区上的正式32+4配置。
- 当时正式配置的预处理dry-run读取6,973条train及16条development，未发生2048预算截断，也没有全屏蔽答案；正式目录当时尚未创建，现已运行，见文首。
- 没有安装或升级依赖，没有覆盖已有评估结果。兼容实验的轻量检查记录保留，大型adapter与checkpoint后来已清理。

这些证据说明当前接口在所测条件下通过，不能保证未来任意输入或长运行绝无bug。
本节只记录此前兼容性测试，不能替代文首正式32+4的实际结果；正式实验的BF16合并检查目前未通过。

## 执行范围

入口复用原生SFTTrainer、PEFT及Accelerate，串行执行：
32步训练并保存 → 第32步adapter独立重载 → 从checkpoint恢复4步 → 最终adapter重载与BF16合并。

学习率从开始固定为36步。每段实际执行前自动dry-run；任一步失败则停止，保留全部已写产物。
不重新运行9B评估，不修改数据标签，不自动降低训练batch或更改精度，不覆盖既有目录。
合并只在内存中完成，不保存完整BF16基础权重副本。

## 完整命令（已执行记录）

以下是原完整实验命令；默认目录现已存在，程序会拒绝覆盖。此次误差分析不需要再次执行训练。
首次在未存在的实验目录运行时，在bash中执行：

```bash
cd /root/projects/LLM-learning/milestone__core-5-qwen-post-training
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

conda run --no-capture-output -n llm python -m llm_learning.qwen.run_2b_development --dry-run

conda run --no-capture-output -n llm python -m llm_learning.qwen.run_2b_development
```

第一条Python命令只验证首段配置、真实数据和命令计划，不加载模型训练。
恢复和重载需要前段产物，故在相应阶段开始前再自动dry-run。
第二条Python命令才正式执行完整实验。不要给正式命令加 --smoke。

默认产物目录：
/root/autodl-tmp/stage10-runs/sft-2b-experiment-v1/

如该目录已经存在，程序拒绝覆盖；不要删除旧实验来绕过保护。
确实需要一次新实验时，显式指定另一个未存在的 --run-dir，先对该路径dry-run，再实际运行。

## 产物和观察方式

| 路径（相对产物根目录） | 内容 |
| --- | --- |
| plan.json | 实际子命令与运行用途 |
| train.log | 第1～32步训练日志 |
| train/ | 当前保留32步adapter、训练指标和生成参照；checkpoint-16/32已清理 |
| reload32.log / checks/first/ | 第32步adapter独立重载结果 |
| resume.log / resume/ | 第33～36步、36步adapter及原生状态恢复审计；完整checkpoint-36已清理 |
| reload_and_merge.log / checks/final/ | 最终重载及BF16合并检查 |
| train/tensorboard、resume/tensorboard | Trainer的loss/lr曲线 |
| train/accelerate-tracker、resume/accelerate-tracker | 原生Accelerate首末步执行指标 |
| REPORT.md、completed.json | 所有步骤通过后才创建的总报告与完成标记 |

train/和resume/中还有：
run.json（配置/代码/数据/版本身份）、model.json（实际LoRA名称/shape/dtype/backend）、
steps.jsonl（每步及时flush/fsync的指标）、first_training_batch.json（真实输入与标签）、
training_audit.json（参数更新、有效token、耗时与峰值显存）、
generation_before/after.json（按阶段存在）、training_completed.json。

新进程恢复前严格比较原run.json的身份，只有输出/日志目录和停止/恢复控制允许改变。
若实现代码在实验中途修改，程序会拒绝混用；先定位原因再制定明确兼容方案，不跳过校验。

训练完成标记不等于整个实验完成。只有根目录completed.json同时确认最终步数36、
恢复审计通过、重载与合并通过，才能把32+4开发流程记为完成。
程序不会自行声称9B训练或阶段10全部完成。

## 实现中的最小兼容处理

- 原生Trainer负责保存与恢复，不另写optimizer、scheduler、数据迭代循环。
- 当前PEFT默认重载可能将BF16 adapter升为FP32。入口调用原生加载后恢复加载前的adapter dtype，
  再让原生Trainer加载optimizer状态，避免不知情地改变恢复后的训练精度。
- RNG审计采用当前单进程Trainer的原生字段形式；观察生成用隔离的随机状态。
- adapter重载使用PEFT的autocast_adapter_dtype=false，按保存的dtype比较Tensor。
- 同精度合并检查使用各固定输入最多128token前缀的最后位置logits。
  相对L2容差事先固定为0.02；报告原始差异，不事后放宽。
- 当前版本的logging_dir虽有弃用提示，仍可用。此次不为提示升级库或扩大改动。

## 测试与正式实验的区别

实现使用独立的 --smoke 模式做2+2步兼容性测试：
只取4条train、2条development、梯度累积1、最长512、每题生成8token。
它验证实际GPU反向、保存、重载、恢复、合并接口，不代替正式32+4，也不形成能力成绩。
CPU测试使用极小模型验证原生2+2恢复与连续4步参数一致，并覆盖合并、停止日程、RNG、覆盖保护和tracker。
实际测试结果另在方案和阶段结果中同步；测试输出不混入默认正式目录。
