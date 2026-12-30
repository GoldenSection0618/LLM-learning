# 9B正式QLoRA：方案、入口与开跑条件

## 当前范围

历史v1记录：用户启动的sft-9b-v1已按要求中断，最后完整更新为62，未到原保存点，没有可恢复checkpoint。旧日志与中断记录保留，不形成正式SFT成绩。
本轮已完成真实9B的batch=1/2/4/8/16短训练比较，选定4/梯度累积4，CUDA OOM时减为2/8、1/16；26项CPU测试及完整数据dry-run通过。v2随后已完成436次更新、6,973条训练数据，所选checkpoint为436；独立重载和400→404短恢复GPU验收均已通过，SFT五项评估也已完成；最终对照与交接见[CLOSEOUT.md](./CLOSEOUT.md)。实际loss、token、速度、显存及第二步入口检查见[SFT_9B_RESULTS.md](./SFT_9B_RESULTS.md)。Base五项评估不重跑。设计、结果与限制见[TRAINING_BATCH.md](./TRAINING_BATCH.md)。
此前3步加独立恢复1步兼容实验仍作为历史证据，详见文末；小规模通过不保证完整运行绝无问题。

2B的32+4训练、恢复、adapter重载已通过。BF16合并检查保留未通过状态，详见[MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)。
本次明确使用“4-bit基础模型＋未合并adapter”继续9B主线；不要求先导出合并模型，不改变2B的阈值或完成标记。
这不是宣称2B所有检查已通过，也不代表阶段10或35B capacity run已完成。

## 冻结的一轮训练

| 项目 | 本次设置 |
| --- | --- |
| 基础模型 | Qwen3.5-9B-Base，revision 68c46c4b3498877f3ef123c856ecfde50c39f404 |
| 数据 | 沿用已有划分；train 6,973条，development 500条 |
| 输入与标签 | 官方chat template，关闭thinking；仅答案参与loss，不修改公开答案 |
| 精度 | NF4 4-bit，double quantization，BF16计算 |
| 注意力路径 | full attention用SDPA；线性注意力使用已安装FLA/causal-conv1d |
| LoRA | r=16，alpha=32，dropout=0.05；目标模块见sft_9b.yaml |
| 序列长度 | 上限2,048，不packing，不丢尾批 |
| 每个计算小批 | 4条；梯度累积4个小批后更新一次；OOM减半且累积翻倍 |
| 训练预算 | 完整一轮，共436次更新，末次13条；不是补造到16条 |
| 优化器/学习率 | AdamW，2e-5，线性日程，前14步warmup |
| 验证与保存 | 每25步保存恢复状态；第100、200、300、400、436步验证和选择，末步完整保存 |
| 选择规则 | 原生Trainer按完整500条development的最低eval_loss选checkpoint |
| 日志 | 每10步；TensorBoard、原生Accelerate tracker及逐步审计记录 |
| 正式输出 | /root/autodl-tmp/stage10-runs/sft-9b-v2 |

配置：[sft_9b.yaml](./configs/sft_9b.yaml)、[accelerate.yaml](./configs/accelerate.yaml)。
选择使用答案loss，不是额外跑500道长生成来选模型；test、MATH-500、IFEval、MMLU、TruthfulQA均不参与选择。
前14步warmup对应一轮436步预算的3%向上取整。完整数据dry-run已通过：train最长550token，development最长428token，两者都没有2,048token截断或全屏蔽答案。

原运行每25步保存且未设置数量上限，因此训练结束时保存18份；整理后只保留完整checkpoint-436。当前可重跑YAML关闭25步额外保存并设`save_total_limit: 2`，一轮结束保留400和436，仍能完成既定恢复验收。实际运行身份另存于`results/executed_training_configs.json`。
小规模兼容测试的实际参数量和checkpoint大小只用于观察资源，不把它当作完整运行的显存保证。

## 三类产物必须区分

1. checkpoint目录：训练时保存adapter、优化器、学习率日程、随机状态和Trainer状态；当前只保留checkpoint-436。
2. 成功attempt目录的adapter：训练结束后由Trainer重新加载最佳checkpoint再导出，专门用于固定生成和五项评估。
3. 独立恢复检查目录：曾从checkpoint-400恢复4步至404；当前保留400/404步adapter及验收记录，不保留两份完整恢复状态。

执行根目录的completed.json指向成功的training_dir（例如attempt-01），后续入口据此定位adapter和跨尝试保存的checkpoint。下文训练产物的“根目录”均指该training_dir，不是外层执行根目录。
该目录的selection.json记录所选checkpoint路径、步数、分数、adapter摘要，以及最终checkpoint-436路径。
保存的adapter必须与所选checkpoint逐值一致。根目录的trainer_state记录训练历程，根目录本身不是完整恢复checkpoint。
末步436有资格参与选择；不能因为它不是100的整数倍就漏掉。

本次仍复用SFTTrainer的训练、选择、保存和加载能力。入口补预算核对、callback和产物记录；OOM控制器复用原生完整checkpoint恢复，不另造训练循环。
最佳checkpoint的PEFT重载与普通恢复一样保持既定adapter dtype，避免默认精度转换改变实验条件。

## 固定生成和重载

训练前与选中模型分别保存同样4条development输入的逐条生成，以及真正batch=4的生成，每条最多64个新token。
两种分批方式分开记录，不要求batch=1和batch=4文字相同。训练前LoRA尚未更新，作为当前加载路径下的Base生成参照。
它不是重新执行Base五项评估，也不是扩展500题的生成实验。

训练后新进程加载正式根目录adapter，检查：

- adapter参数摘要与保存记录一致；
- 相同分批方式下的固定生成与保存参照一致；
- 使用原生TRL重算500条development loss，与选中adapter导出时的loss比较，事先固定绝对容差1e-5。

该检查不再调用BF16合并。development loss不是数学题准确率。

## 独立恢复检查

从checkpoint-400恢复，保持原一轮436步学习率日程，只运行到404步。
不从已结束的436步checkpoint追加预算，以免日程被改变或继续使用已降到零的学习率。
源checkpoint无需恰好是最佳checkpoint；本项验证状态恢复，所选模型的重载由上一项单独验证。

恢复前保持代码、模型、数据和训练条件身份一致；允许输出目录、恢复路径、停止位置不同。若400步之后发生过OOM，独立检查沿用最终可用小批，只允许batch减小和累积同比增加、有效batch仍为16；其余身份不放宽。
第一步更新前核对global_step、optimizer、scheduler和RNG；保留原生数据接续。
记录4步参数更新、loss、实际token和资源；输出到sft-9b-v2-resume-check，不覆盖正式模型。
不宣称GPU恢复与另一次完整不间断运行逐位一致，不为验证恢复再跑第二轮9B训练。

## 五项评估接入

既有evaluate入口新增--adapter-dir，直接用PEFT将未合并adapter挂在同一4-bit基础模型上。
LightEval只接受原生模型类；通过PEFT的get_base_model()取得内部模型，已注入的LoRA层仍在。没有调用merge_and_unload，也没有把adapter移除。
不更改benchmark提示、tokenizer、量化、停止规则、生成预算、评分和OOM拆批规则；评估继续使用冻结的v5条件。
基础模型路径和revision必须与adapter记录匹配。

adapter配置、权重文件、训练和选择记录的内容摘要进入运行身份，并验证实际加载的参数摘要。
Base与SFT分别使用独立输出目录；修改adapter也会改变身份，不能复用另一个模型的回答。
新源码身份会与旧Base运行不同，属于明确新增adapter加载的实现变化，不改写旧Base记录。
旧完成的Base结果仍保留；本轮没有为旧结果放宽续跑身份校验。

完整任务仍是GSM8K test、MATH-500、IFEval、MMLU、TruthfulQA。
少量development入口测试不代替任何一项正式评估。

## 历史执行命令与当前重跑入口

先在项目根目录设置：

```bash
cd /root/projects/LLM-learning/milestone__core-5-qwen-post-training
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

第一段，v2正式训练已完成；以下仅保留原命令，不要再次执行（v1中断记录保留）：

```bash
conda run --no-capture-output -n llm python -m llm_learning.qwen.run_9b_formal --phase train --dry-run
conda run --no-capture-output -n llm python -m llm_learning.qwen.run_9b_formal --phase train
```

第二段，所选adapter独立重载、固定生成和development检查已通过；以下命令保留复现，不要再次执行到已有目录：

```bash
conda run --no-capture-output -n llm python -m llm_learning.qwen.run_9b_formal --phase reload --dry-run
conda run --no-capture-output -n llm python -m llm_learning.qwen.run_9b_formal --phase reload
```

第三段，独立恢复4步已通过，planned_stop于404是预期状态。当前服务器的原checkpoint-400已清理；只有从当前模板重新完成一轮训练后，才会重新产生可供本段使用的checkpoint-400。

```bash
conda run --no-capture-output -n llm python -m llm_learning.qwen.run_9b_formal --phase resume --dry-run
conda run --no-capture-output -n llm python -m llm_learning.qwen.run_9b_formal --phase resume
```

第四段，正式所选436步adapter五项评估已全部完成。以下保留原命令，不要重复启动；最终对照见CLOSEOUT.md：

```bash
conda run --no-capture-output -n llm python -m llm_learning.qwen.run_9b_formal --phase evaluate --dry-run
conda run --no-capture-output -n llm python -m llm_learning.qwen.run_9b_formal --phase evaluate
```

每段只执行指定工作；正式命令内部也先dry-run。后续段需要已产生的正式产物，不能在训练前声称其产物检查已通过。
训练日志为执行根目录下attempt-01.log等；后续日志为数据盘stage10-runs下的sft-9b-v2-reload.log、-resume.log、-evaluate.log，独占创建，不覆盖。
任一段失败应先定位、复用已有产物；不要通过换空目录重新跑完整训练。五项评估中断后的续跑使用底层evaluate的同一adapter、输出目录及--resume --adaptive-scoring，先dry-run。
训练主动中断后，使用train段的--continue-training续跑，先加--dry-run；控制器选择最新完整checkpoint，新建attempt目录。OOM会自动降档并重试，其他异常不会自动重试。没有通用忽略身份或跳过检查的开关。
只对训练进程在训练循环内收到的SIGINT实现更新边界保存；不能把强制杀进程、断电或所有上层启动器的中断都当作安全保存。没有完整checkpoint只能从Base重新开始。

## 前置兼容测试（历史；新增batch测试见TRAINING_BATCH.md）

CPU测试使用极小模型和合成元数据，覆盖：

- 一轮尾批实际处理、末步保存和验证；
- 人为让较早checkpoint分数更优，确认最终导出与末步训练状态分离；
- 436步预算和保护条件；
- adapter权重变化导致缓存身份变化，错误基础模型revision被拒绝；
- 正式命令不会把恢复检查结果送进评估。

真实9B兼容实验使用33条train、2条development，共3次更新，再从第2步恢复1次。
保持4-bit、LoRA范围、每批1、累积16、长度2,048及正式训练后端；缩小验证间隔、warmup和生成预算。
同一次测试验证最佳模型导出、逐条及batch=2生成重载、development loss重算，以及LightEval的development生成/候选评分入口。
不合并、不做超参数搜索、不执行任何完整benchmark。

兼容测试命令：

```bash
conda run --no-capture-output -n llm python -m llm_learning.qwen.check_9b_compatibility --dry-run
conda run --no-capture-output -n llm python -m llm_learning.qwen.check_9b_compatibility
```

默认目录为/root/autodl-tmp/stage10-runs/qlora-9b-compatibility-v1，存在即拒绝覆盖。
该目录现已完成，不应无目的重跑；不能把兼容adapter混入正式输出或成绩。

## 前置兼容实测结果（2026-08-31，早于本轮batch比较）

20项CPU回归测试通过；完整数据dry-run及正式分段入口的train dry-run通过。未安装或升级依赖。
兼容目录：[qlora-9b-compatibility-v1](/root/autodl-tmp/stage10-runs/qlora-9b-compatibility-v1/)。
根目录completed.json只标记本次兼容实验完成，不是9B正式训练完成。

| 项目 | 实际结果 |
| --- | --- |
| 3次更新 | 33条样本，4,379个有效答案token；有有限非零梯度和实际参数更新 |
| LoRA可训练参数 | 43,278,336；其余参数冻结 |
| 实际后端 | SDPA；FLA chunk_gated_delta_rule训练路径 |
| 选择 | 第3步被选中；两条development loss为0.8932795525 |
| 新进程重载 | 参数、逐条生成、batch=2生成均一致 |
| development重算 | loss差异0，未修改1e-5绝对容差 |
| 独立恢复 | checkpoint-2→3；global_step、496项优化器参数状态、scheduler和RNG审计全部通过 |
| 恢复实际工作 | 1条尾部样本、56个有效答案token；再次观察到参数更新 |
| 训练峰值已分配显存 | 首段8.78GiB；恢复7.97GiB，仅代表所测样本 |
| 更新区间耗时 | 首段合计36.88秒；恢复1.85秒。包括首次编译，不含评估、保存、生成和加载 |
| 单个完整checkpoint大小 | 约267MiB；实测280,185,986字节 |
| LightEval接入 | 两条development的16-token生成及候选评分完成；不形成准确率或完整benchmark结果 |

首段数据预算33条只跑了一遍。由于检查入口兼容问题，后续检查在新目录重试：
原reload与reload-retry1保留失败证据，成功结果位于reload-retry2；独立恢复位于resume；
原evaluation保留类型检查失败记录，成功入口结果位于evaluation-retry1。
checks-retry1-plan.json、checks-retry2-plan.json、evaluation-retry1-plan.json保留重试命令和原因。
GPU恢复检查沿用首段训练的源码身份，未绕过恢复身份校验，未重复训练。
GPU检查结束后的最终审查补了一处更新审计边界：在重新加载最佳模型前记录参数是否实际更新，避免最佳checkpoint仍是恢复起点时误报训练无更新。该边界用原生CPU的完整训练与恢复测试验证，并纳入20项测试；未为这项审计调整重跑9B。原GPU源码身份记录保持原样。

本次修复并记录三项接口问题：
配置to_dict的特殊token脱敏占位、TRL评估构造器需要train_dataset、LightEval拒绝PEFT外层类型。
CPU测试与实际GPU调用都已验证对应修复；细节及最终审计修正见[DEBUG_NOTES.md](./DEBUG_NOTES.md)第8～10节。

当前交付边界：v2的完整436步训练和500条development模型选择已完成；独立重载及400→404恢复GPU验收也已通过，正式五项SFT评估也已完成，收尾汇总与资产索引见[CLOSEOUT.md](./CLOSEOUT.md)。重载参数与生成一致、development loss差异0；恢复四项状态核对与实际参数更新通过；详见[SFT_9B_RESULTS.md](./SFT_9B_RESULTS.md)。
本节完成时35B capacity run仍待运行；它随后已独立完成，结果见CAPACITY_35B.md，不改写本次9B训练结果。
