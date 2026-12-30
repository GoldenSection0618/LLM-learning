# 阶段 10 结果

调试过程与负面结果见 [DEBUG_NOTES.md](./DEBUG_NOTES.md)；本页继续保存实验状态和数值结果。

## 当前结论

阶段10计划内GPU实验已完成：9B主线与Base/SFT五项评估已有完整记录；35B-A3B在RTX 5090 32GB上两次于4-bit加载阶段OOM，在RTX 6000D 84GB上完成固定4步QLoRA容量实验。35B可训练参数230,686,720，更新阶段峰值67.3989 GiB，总有效答案吞吐50.2569 token/s。最终结果和验收清单见[CLOSEOUT.md](./CLOSEOUT.md)，35B细节见[CAPACITY_35B.md](./CAPACITY_35B.md)。2B正式BF16合并未通过原2%阈值，是保留的负面结果；PEFT合并最小实践已完成。

五项9B Base训练前评估已全部完成，结果口径见 [BASELINE_RESULTS.md](./BASELINE_RESULTS.md)。2B正式32+4步QLoRA训练、停止/恢复审计和两次adapter独立重载已通过；最终BF16合并的4条输入相对L2差为5.31%～7.95%，未满足原2%阈值，整个开发实验尚未通过全部验收。小规模诊断支持BF16舍入是重要原因；仅提高合并计算精度仍未达标，不重训、不放宽阈值。详见 [MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)，运行记录见 [QLORA_2B_RUN.md](./QLORA_2B_RUN.md)。下方暂停、待实现等段落属于历史记录。

## 正式32+4运行结果及误差分析（2026-08-31）

正式目录已迁至 `/root/autodl-tmp/stage10-runs/sft-2b-experiment-v1/`；用户已执行，不要为分析合并误差重新启动训练。

- 第1～32步与恢复后的第33～36步均完成，LoRA可训练参数16,819,200；两段都记录到有限非零梯度及实际参数更新。
- 两段分别处理512和64条训练样本，有效答案token分别为63,153和8,112；并非完成整个6,973条训练区的一轮训练。
- 运行时曾保存checkpoint-32/36；恢复审计的global_step、optimizer、scheduler、RNG全部通过。整理后保留32/36步adapter与摘要，完整checkpoint和optimizer已删除。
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
- 没有安装或升级依赖，没有覆盖已有评估结果。测试adapter与checkpoint单独保留，不混入正式目录。

这些证据说明当前接口在所测条件下通过，不能保证未来任意输入或长运行绝无bug。
本节只记录此前兼容性测试，不能替代文首正式32+4的实际结果；正式实验的BF16合并检查目前未通过。

## 历史运行设置

本次修复模型记录的枚举/字符串比较问题后，按用户要求观察约113秒：真实 CUDA OOM 触发96→48降档并恢复计算，MMLU保存分组由49增至57，累计5,472/56,168个候选评分请求（新增768个）；采样时GPU利用率73%、显存23,883MiB。确认有新结果落盘后停止轮询，进程继续运行；此处是观察时快照，不代表全部评估完成。修复、10项测试及追加代码身份记录详见SCORING_OOM.md。

配置 v5 的 batch=96 运行在 MMLU 评分时因显存不足退出。GSM8K（1,319题，80.36%）、MATH-500（500题，57.60%）、IFEval（541题，严格整题通过率42.70%）已完成；MMLU 已保存49批、4,704/56,168个候选评分请求，TruthfulQA尚未开始。这是续跑前状态，不是整个集合已完成。

按用户批准启用 `--adaptive-scoring`：保存分组仍为96；只对选择题评分在 CUDA OOM 后减半计算小批，最低1，在同一任务内沿用降低后的上限。保留原结果和请求分组，模型、题目、评分、精度和生成预算不变。通过一次明确迁移记录新旧代码身份，不绕过其余续跑校验。后续 SFT 评估同样启用此规则并记录实际分批；不保证不同分批的浮点结果逐位一致。详见 [评分显存不足与续跑](./SCORING_OOM.md)。启动后不轮询，完成与否仍以各任务及根目录的 `completed.json` 为准。

以下保留此前实验过程和当时状态。


后续192道不同development题对比已完成：batch=48/64/96分别耗时86.58/66.12/58.21秒，96为本轮最快，吞吐比48约高49%、比64约高14%。三档未发生OOM，正式评估未启动、正式batch未修改。48档汇总检查错误已修正，回答和耗时复用，缺失的显存峰值如实注明。详见LARGE_BATCH_COMPARISON.md。

48道不同development题的大batch对比已完成：batch=8/12/16/24/48耗时分别为90.86/72.53/60.34/42.50/21.75秒。48在本组最快，吞吐约为8的4.18倍；但峰值预留显存30.59GiB，不能外推更长输入。没有启动正式评估或修改正式batch，详见LARGE_BATCH_COMPARISON.md。

## 历史状态（以文首当前结论为准）

阶段 10.2 架构审计已完成：2B 实际短运行、2B/9B Dense 对照及固定 35B-A3B 静态结构审计。
9B 四个分片通过官方 SHA-256 校验由用户确认，本轮未重复校验。当时35B只保存了三个上游小文件，
因此当时的结构对照没有读取权重或执行数值前向；完整35B权重后来落盘，并由独立capacity run补充了数值训练证据。
本段其余9B运行状态是历史快照，当前完成状态以文首结论为准。

## 2026-08-30 batch 小规模对比

固定 development 前 8 条，batch 顺序 1、4、4、1，均使用 512-token 上限，预热和加载不计时。
Batch 1 两轮为 55.25 / 55.00 秒；batch 4 为 25.68 / 25.66 秒，完成题目速度约提高 2.15 倍。
PyTorch 峰值已分配显存分别为 7.287 / 7.459 GiB。
同一 batch 两次文字完全一致，跨 batch 有 3/8 条文字差异；其中一条从 batch 1 达到生成上限变成 batch 4 正常结束。
因此该速度比不是严格相同 token 工作量的对比，不能保证逐字一致或推广到全部任务。

原 batch=1 入口每项 benchmark 完成才保存，中止前约 193 条回答无法恢复。

## 逐批保存与 batch=8 完整重跑

逐批保存与断点续跑已实现，真实 9B 的四类请求中断恢复检查通过（/root/autodl-tmp/stage10-runs/diagnostics/resume-check-v1/verified.json）。batch=4 运行已按用户要求中断，保存了 GSM8K 的 123 批、492 条回答，未形成完整评估成绩。原目录 base-9b-v2 和日志保留，另归档为 base-9b-batch4-partial.tar.gz。v3 的 batch=8 运行随后按用户要求中止，保留 122 批、976 条 GSM8K 回答；没有完整成绩。v4 启用线性注意力融合加速和张量停止检查，保持 batch=8，不混入旧回答。小样本验证未显示明确提速，正式运行继续暂停；v4 仍是候选配置。详细结果见 ACCELERATION.md。
完整证据与边界见 [`BATCH_COMPARISON.md`](./BATCH_COMPARISON.md)。

## 2026-08-30 数据与 Base 评估准备

- 取得固定版本的五项评估数据并核对文件摘要；完整 revision、校验方式见 `data/qwen/stage10/sources.json`。
- GSM8K fingerprint 为 `c6f812ae33c9159d`，与阶段 8 一致；直接复用 6,973 / 500 / 1,319 的划分。
- 实际任务加载核对：GSM8K 1,319、MATH-500 500、IFEval 541、MMLU 57 学科共 14,042、TruthfulQA MC 817 条。详情见 `data/qwen/stage10/evaluation_tasks.json`。
- conda-forge 仅新增 `langdetect=1.0.9`，先 dry-run 后安装；官方 IFEval 已可加载。
- `sft_2b.yaml`、`sft_9b.yaml`、`accelerate.yaml` 已建立；两份训练 YAML 已通过实际数据 dry-run，不代表训练已跑通。
- 真实模板与标签检查覆盖两种模型各自 train/development 前 3 条。直接调用 TRL 0.29.1 预处理和原生 collator，确认题目及 padding 标签为 `-100`、答案标签保留原 token、公开答案及 `####` 未修改。
- 9B 默认思考前缀在 prompt 与完整对话末端的换行分词不同；采用官方 `enable_thinking=false` 后边界一致。选项由训练入口交给 TRL，不重写模板；证据见 `data/qwen/stage10/training_labels_check.json`。
- 9B 以 NF4 4-bit / BF16 compute 加载 `Qwen3_5ForCausalLM`，实际 full-attention backend 为 SDPA；两条 development 样本通过 LightEval 生成和候选文本打分检查。未设置 `CUDA_LAUNCH_BLOCKING`，本次入口检查正常完成；不据此推断全部输入或训练都稳定。
- GPU 正式评估入口为 `llm_learning.qwen.evaluate`；当前运行目录 `/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v1`，日志 `/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v1-run.log`。生成中的进度不属于最终成绩；各任务完成后才保存原生详情与汇总。

配置含义、运行命令和完成判据见 [`BASELINE.md`](./BASELINE.md)。

## 初始化产物

- 三个 Qwen3.5 Base 模型的职责与 revision 配置；
- GSM8K、MATH-500 和三项通用回归数据的用途与 revision 配置；
- GSM8K 到 TRL conversational prompt-completion 格式的字段映射；
- 使用离线合成样本完成的确定性 `Dataset.map`；
- 字段映射的核心测试；
- Base、adapter、training checkpoint、生成与评估的产物流转记录；
- 阶段 10 Notebook 的本地初始化部分。

## Qwen3.5-2B-Base 第一次架构短运行

运行条件：模型 revision `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`、seed 42、RTX 5090、
PyTorch 2.9.1、CUDA 12.9、Transformers 5.14.1、BF16、固定输入 `The capital of France is`、
greedy generation、`max_new_tokens=8`。模型从本地目录读取，运行时不访问模型仓库。

### 模型主体与层类型

- 加载类是 `Qwen3_5ForConditionalGeneration`，实际加载参数量为 2,213,241,664；
- 文本模型主体有 24 个顺序计算块；
- 其中 18 个块使用 linear attention，6 个块使用 full attention；
- 排列方式是连续 3 个 linear attention 块后接 1 个 full attention 块，共重复 6 次。

这里的 24 个块不是 24 个完全相同的 attention 层。每个块还包含归一化、前馈网络等计算，
区别在于块内负责混合 token 信息的部分使用 linear attention 或 full attention。

### 前向与缓存观察

| 观察项 | prefill 后 | 再 decode 1 个 token 后 |
| --- | --- | --- |
| 输入或输出 logits shape | `(1, 5, 248320)` | `(1, 1, 248320)` |
| 缓存记录的序列长度 | 5 | 6 |
| 第 0 个 linear attention 块的卷积状态 | `(1, 6144, 4)` | `(1, 6144, 4)` |
| 第 0 个 linear attention 块的递归状态 | `(1, 16, 128, 128)` | `(1, 16, 128, 128)` |
| 第 3 个 full attention 块的 K/V | `(1, 2, 5, 256)` | `(1, 2, 6, 256)` |
| 18 个 linear attention 块的状态 Tensor | 18.844 MiB | 18.844 MiB |
| 6 个 full attention 块的 K/V Tensor | 0.059 MiB | 0.070 MiB |
| 全部 cache/state Tensor | 18.902 MiB | 18.914 MiB |

这组结果展示了两种缓存方式的直接区别：full attention 的 K/V 会随序列由 5 个 token 增至
6 个 token；linear attention 保存固定 shape 的状态。逐元素比较确认，第 0 个 linear attention
块的卷积状态与递归状态在 decode 新 token 后都更新了数值。footprint 只统计 cache/state Tensor
的 `numel × element_size`，不包含 Python 对象和 CUDA allocator 的预留空间。一次短输入只能证明
当前模型、当前实现和当前运行条件下的行为。

full attention 的实际 backend 是 PyTorch SDPA。linear attention 的可选 FLA 与
causal-conv1d 加速库未安装，因此 Transformers 明确回退到 PyTorch 实现。这里记录的是当前软件
环境选择的计算路径，不代表模型结构发生变化。

### 生成与 MTP 边界

固定输入生成 8 个新 token，文本为 `The capital of France is Paris.\nA. True\nB`。该样例只验证
生成链路可运行，不用于判断模型质量。

配置声明 1 个 MTP 层，checkpoint 索引包含 15 个名称带 `mtp` 的 Tensor。Transformers 5.14.1
标准加载后，`named_parameters()` 中没有暴露名称带 `mtp` 的参数；传入 labels 的普通前向输出为
`loss`、`logits` 和 `rope_deltas`，没有单独暴露 MTP loss。这个结论只描述当前 Transformers
加载与 forward 接口，不能据此判断其他训练实现是否使用 checkpoint 中的 MTP 权重。

上轮 2B 观察记录的模型加载、prefill、单-token decode 时间分别为 1.804 秒、0.6794 秒、0.0527 秒；
CUDA 峰值 allocated/reserved 显存分别为 4.180/4.195 GiB。运行启用了同步 CUDA 错误定位，且只
执行一次极短输入，因此这些数字是环境核对记录，不是吞吐或延迟 benchmark。
本轮为完整执行 Notebook 重放了该单元；上述数字保留为上轮记录，本轮耗时与峰值见 Notebook 当前输出。

## 本轮：2B/9B Dense 对照与 MoE 实现阅读

### 条件和方法

- 模型 revision：2B `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`；9B `68c46c4b3498877f3ef123c856ecfde50c39f404`。
- 环境：`llm`，PyTorch 2.9.1、Transformers 5.14.1、PEFT 0.20.0；全程使用本地文件和已安装源码。
- 结构观察：在 meta device 建立 `Qwen3_5ForConditionalGeneration`，仅保存模块和参数形状；按独立参数去重统计，不加载 9B 权重、不进行 9B forward。
- 可复现代码、完整层排列、候选模块名称和代表性 weight shape 位于 Notebook 第 7～9 节；执行命令见阶段 README。

### Dense 对照结果

| 项目 | 2B | 9B |
| --- | ---: | ---: |
| 计算块 / linear / full | 24 / 18 / 6 | 32 / 24 / 8 |
| hidden size / 前馈中间宽度 | 2048 / 6144 | 4096 / 12288 |
| full attention 的 query / KV heads | 8 / 2 | 16 / 4 |
| linear attention 的 key / value heads | 16 / 16 | 16 / 32 |
| 文本主体，含输入 embedding | 1,881,825,088 | 7,936,684,544 |
| 独立输出词表层 | 0（共享 embedding） | 1,017,118,720 |
| 视觉部分 | 331,416,576 | 456,010,480 |
| 完整模型类参数合计 | 2,213,241,664 | 9,409,813,744 |
| 文本路径参数，含完整 embedding/输出矩阵 | 1,881,825,088 | 8,953,803,264 |

两者均确认 `3 linear → 1 full` 循环，前馈模块分别为 24/32 个 `Qwen3_5MLP`，不进行 expert 路由。
参数合计描述当前模型类创建的结构，不是磁盘 checkpoint 的全部 Tensor 总和。两份权重索引均有
15 个 MTP Tensor 名称，meta 结构均未创建 MTP 参数，所以合计不包含这些权重。
9B 尚未执行带 labels 的 forward，不把 2B 的运行结论写成 9B 实测。

Dense 文本块没有选择部分 expert 的稀疏路径；若以完整 embedding/输出矩阵计入 active 规模，
本轮使用表中的文本路径口径。Embedding 实际执行查表，视觉部分在纯文本路径中不运行；上述值不代表
每个 token 实际读取的全部元素数量，也不能直接换算实际显存或速度。

### LoRA 候选覆盖

选择范围为 `model.language_model.layers.*` 内的 `nn.Linear`，完整路径保存在 Notebook 的
`dense_target_modules` 中。排除视觉模块、embedding、输出词表层、normalization、卷积和直接保存的状态控制参数。

| 部分 | 相对名称（斜线仅作缩写） | 2B | 9B |
| --- | --- | ---: | ---: |
| full attention | `self_attn.q_proj/k_proj/v_proj/o_proj` | 24 | 32 |
| linear attention | `linear_attn.in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj` | 90 | 120 |
| 前馈网络 | `mlp.gate_proj/up_proj/down_proj` | 72 | 96 |
| 合计 | 文本块内线性模块 | 186 | 248 |

这是已枚举的候选位置，不是已注入或已验收的训练配置。本轮未设置 LoRA rank、alpha、学习率，
未保存 adapter，也未测量可训练参数量。实际注入和保存重载留到 2B QLoRA 流程调试。

### MoE：实现机制

Notebook 打印了 Transformers 5.14.1 中 `Qwen3_5MoeTopKRouter.forward`、
`Qwen3_5MoeExperts.__init__`、`Qwen3_5MoeSparseMoeBlock.forward` 及 PEFT 0.20.0 的
`LoraConfig.target_parameters` 文档片段，分别解释 router 选择、expert 权重存储、shared expert 合并和参数型 LoRA 目标。

源码显示可选择 expert 的 `gate_up_proj`、`down_proj` 为三维 `nn.Parameter`，不能默认认为
`target_modules="all-linear"` 覆盖它们；PEFT 的 `target_parameters` 用于这类目标。
固定 35B 模块路径、匹配数量、参数口径及候选纳入/排除范围已在下节补齐；所有结构来自固定配置，未采用默认配置替代。

### 验证

Notebook 已完整执行，11 个代码单元均有执行记录，JSON/schema 有效，错误输出为 0。
新增代码只包含配置、结构枚举和源码观察，没有修改训练实现或安装环境依赖。

## 固定 35B-A3B：阶段 10.2 补全结果

### 来源与证据范围

模型为 `Qwen/Qwen3.5-35B-A3B-Base@0f0813072d2358973511097385626f21fcb6d422`。
[固定配置](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/0f0813072d2358973511097385626f21fcb6d422/config.json)、
[模型说明](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/0f0813072d2358973511097385626f21fcb6d422/README.md)
和权重索引原样保存在 `configs/35b-architecture/`，合计 194,829 字节。
固定 revision 响应的 Git blob SHA-1 已与 ETag 精确比较；本地 SHA-256 与下载时收到的原始字节一致。
这些本地摘要不冒称为官方 SHA-256；详细来源见 `sources.json`。

继续使用 PyTorch 2.9.1、Transformers 5.14.1、PEFT 0.20.0。在 meta device 上创建
`Qwen3_5MoeForConditionalGeneration`，未读取权重数值，不运行 35B forward、不注入 adapter。
Notebook 第 10～13 节保存配置读取、形状枚举、参数计算、MTP/loss 源码与结果；执行本身只读取本地文件。

### 9B Dense / 35B MoE 对照

| 项目 | 9B Dense | 35B-A3B MoE |
| --- | --- | --- |
| 计算块 / linear / full | 32 / 24 / 8 | 40 / 30 / 10 |
| 排列 | 3 linear → 1 full | 3 linear → 1 full |
| hidden size | 4096 | 2048 |
| 前馈结构 | 每块一套 Dense MLP | 每块 256 个 routed experts 中选 8 个，另有 1 个 shared expert |
| 前馈中间宽度 | 12288 | 每个 expert 为 512 |
| full attention 的 query / KV heads | 16 / 4 | 16 / 2 |
| linear attention 的 key / value heads | 16 / 32 | 16 / 32 |
| 完整模型类参数 | 9,409,813,744 | 35,107,181,936 |
| 文本路径参数 | 8,953,803,264 | 34,660,610,688 |
| 本文口径的 active 文本参数 | 8,953,803,264 | 3,454,988,928 |

35B 的参数分组：文本主体 34,152,051,328；独立输出层 508,559,360；视觉部分 446,571,248。
所有 routed experts 共 32,212,254,720；每层选择 8/256 后计入 1,006,632,960。
非 routed-expert 文本参数为 2,448,355,968，保留 attention、router、shared expert 等部分。
两者相加得到本节 active 口径 3,454,988,928；不能给整个模型直接乘以 8/256。

本口径包含完整 embedding/输出矩阵、排除视觉和当前模型类未创建的 MTP 参数，且共享参数去重；
它不等于单 token 实际读取的元素数。官方模型说明将语言模型标为约 35B total / 3B activated，
该文件没有逐项定义官方计数细节，因此标称值与本文精确结构计算分开记录，不强行认定二者口径完全相同。
以上均不构成显存、吞吐或量化可用性结论。

### LoRA 候选与明确排除项

完整名称保存为 `configs/35b-architecture/lora_candidates.json`。文本块内原有 350 个 `nn.Linear`，
排除 40 个 shared-expert gate 后，模块目标为 310 个；另有 80 个专家参数 Tensor 目标。

| 对象 | 候选处理 | 数量 |
| --- | --- | ---: |
| full attention 投影 | `target_modules` | 40 |
| linear attention 投影 | `target_modules` | 150 |
| shared expert 的 gate/up/down 投影 | `target_modules` | 120 |
| routed expert 的 `gate_up_proj`、`down_proj` | `target_parameters` | 80 |
| router 的 `mlp.gate.weight` | 冻结候选，不加入目标 | 40 |
| `mlp.shared_expert_gate` | 冻结候选，不加入目标 | 40 |

每个专家库的 gate/up 合并参数 shape 为 `(256, 1024, 2048)`，down 参数为 `(256, 2048, 512)`。
80 表示 40 个块各两组专家库参数，不是 80 个 expert 或线性模块。
候选聚焦表示变换；冻结路由权重不保证路由结果不变，因为上游 hidden states 仍可能随 adapter 改变。
视觉、embedding、输出词表层、normalization、卷积与直接保存的状态控制参数继续排除。
未设置 rank/alpha 或训练超参数，尚未验证 adapter 注入；实际验证留在后续训练流程。

### MTP 与普通 forward 的 loss 边界

索引包含 785 个 `mtp.` 开头的 Tensor 名称；当前 meta 模型中的 MTP 参数/模块数量均为 0。
所以本文模型参数合计不包含这些 checkpoint Tensor；785 是具名 Tensor 数量，不是层数。
当前 `Qwen3_5MoeForConditionalGeneration.forward` 在 labels 存在时使用 `ForCausalLMLoss`，
未显示 MTP loss 路径。只有显式 `output_router_logits=True` 时才进入 router 负载均衡辅助 loss
分支；同时存在 labels 时按 `router_aux_loss_coef=0.001` 加入总 loss。它与 MTP 是不同的训练目标。
冻结 router 不等于关闭该分支，后续训练需明确记录开关。本轮仅核对源码，未实际运行 35B 的 loss。

### 完成检查与后续边界

| 阶段 10.2 要求 | 完成证据 |
| --- | --- |
| 2B / 9B layer_types 循环 | 固定配置及实际读取输出 |
| state / KV 的 shape、增长与 footprint | 2B prefill/decode 和 Tensor 字节统计 |
| DeltaNet 实现、attention backend、短输入现象 | 2B 的 PyTorch fallback、SDPA、forward 与生成 |
| 9B / 35B 层类型、expert/router、total/active、LoRA 目标 | 固定配置与模型说明、meta 结构和完整候选清单 |
| checkpoint / 普通 forward 的 MTP 位置 | 2B 数值前向，9B/35B 索引及 meta 结构，35B loss 源码 |

阶段 10.2 架构审计完成。2B 实测不会被写成 9B/35B 实测；35B 的实际 backend、显存、速度、量化
兼容性和短训练仍留到 capacity run，属于后续任务而非本次遗漏。下一步冻结 generation config 与 LightEval 任务配置。
