# 阶段 10：Qwen 正式后训练

调试学习入口：[DEBUG_NOTES.md](./DEBUG_NOTES.md)。按实验推进顺序串起结果保存、加速尝试、显存不足、训练恢复和合并误差；每项区分现象、原因、处理与验证边界。

## 当前结论

阶段10计划内GPU实验已完成：2B开发流程、9B一次正式QLoRA SFT及其重载/恢复、9B Base/SFT五项评估，以及35B-A3B容量短运行均有实际记录。35B在RTX 5090 32GB上无法完成原生4-bit加载，在RTX 6000D 84GB上沿用同一训练配置完成4次更新，峰值67.40 GiB。最终结果和验收清单见[CLOSEOUT.md](./CLOSEOUT.md)，35B细节见[CAPACITY_35B.md](./CAPACITY_35B.md)。2B正式BF16合并未通过原2%阈值，是保留的负面结果；PEFT合并最小实践已由早期实验完成。

五项9B Base训练前评估已全部完成，结果口径见 [BASELINE_RESULTS.md](./BASELINE_RESULTS.md)。2B正式32+4步QLoRA训练、停止/恢复审计和两次adapter独立重载已通过；最终BF16合并的4条输入相对L2差为5.31%～7.95%，未满足原2%阈值，整个开发实验尚未通过全部验收。小规模诊断支持BF16舍入是重要原因；仅提高合并计算精度仍未达标，不重训、不放宽阈值。详见 [MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)，运行记录见 [QLORA_2B_RUN.md](./QLORA_2B_RUN.md)。下方暂停、待实现等段落属于历史记录。

## 当前阅读与便携复习入口

1. 先读[CLOSEOUT.md](./CLOSEOUT.md)了解最终对照、边界与资产索引。
2. 用[Notebook](../../../notebooks/10_qwen_post_training.ipynb)第14～25节串起训练、验收、结果和35B准备状态。
3. 第22～25节的四个代码单元可在本机独立执行，只读`results/`中的便携JSON，不加载tokenizer或模型权重。
4. 架构部分保留原GPU输出；第6节BF16短运行需要GPU，便携复习直接运行第22～25节。

早期2B的2+2步合并最小实践通过，正式32+4步adapter的BF16合并未通过；
9B一直采用未合并adapter。以下旧命令与运行快照只供追溯，不是当前待办。

[35B-A3B容量短运行](./CAPACITY_35B.md)已完成：固定4次QLoRA更新，只记录参数、显存和吞吐，没有运行完整评估。

## 当前GSM8K存储方式

当前2B/9B训练配置使用 `dataset_name: openai/gsm8k`。`gsm8k_storage.py` 直接读取 `/root/.cache/huggingface/hub/datasets--openai--gsm8k/` 中固定revision的原始Parquet文件，按阶段8清单在内存中划分6973/500/1319条，再在内存中转换训练格式；TRL继续负责模板、分词与标签处理。不再保存项目内的 `gsm8k/`、`gsm8k_conversational/` 或它们的预处理缓存。

项目保留 `data/qwen/stage10/sources.json` 等来源与检查记录。缺少HF原始缓存时直接报错，不回退读取旧副本。旧实验记录保持原样，不增加旧路径别名或跨代码版本恢复放行；历史资产索引中的数据路径不作为当前读取入口。此次仅调整存储与读取，不重新训练或评估。

2026-09-01清理：先预览准确目录、文件数和占用，再删除上述两个项目副本目录（共51个文件，释放131.47 MiB）。HF原始数据和实验产物未删除。7项数据测试通过，新旧全部样本的内容与顺序一致；当前9B训练入口完成CPU数据准备dry-run，不加载模型。这些检查针对数据读取，不代表重新验证了GPU训练。

## 当前产物存储方式

- `docs/stages/10_qwen_post_training/results/`：随项目回传本机的汇总、曲线和真实学习样例。
- `/root/autodl-tmp/stage10-models/`：2B、9B、35B Base模型。
- `/root/autodl-tmp/stage10-runs/`：服务器训练、完整评估与诊断产物；项目内`outputs/`只作空的临时运行目录。
- `exports/stage10/Qwen3.5-9B-GSM8K-QLoRA/`：约83 MiB的最终adapter回传包；随目录复制，但由Git忽略。
- 不使用指向数据盘的项目内符号链接。便携Notebook不检查服务器路径；服务器资产位置及最终adapter摘要记录在`results/manifest.json`。

已完成保留收缩：移除9B兼容/batch测试大型目录与正式训练25～425步checkpoint；2B保留32/36步adapter；9B恢复验收保留400/404步adapter；正式436步adapter和checkpoint保留。历史文档中的旧路径用于说明当时运行位置，当前位置以便携manifest为准。

已执行实验的完整运行身份保存在`results/executed_training_configs.json`。当前2B/9B YAML改用原始HF数据入口并最多保留2个checkpoint，是可重跑模板，不冒充当时逐字相同的配置。

## 历史运行设置

本次修复模型记录的枚举/字符串比较问题后，按用户要求观察约113秒：真实 CUDA OOM 触发96→48降档并恢复计算，MMLU保存分组由49增至57，累计5,472/56,168个候选评分请求（新增768个）；采样时GPU利用率73%、显存23,883MiB。确认有新结果落盘后停止轮询，进程继续运行；此处是观察时快照，不代表全部评估完成。修复、10项测试及追加代码身份记录详见SCORING_OOM.md。

配置 v5 的 batch=96 运行在 MMLU 评分时因显存不足退出。GSM8K（1,319题，80.36%）、MATH-500（500题，57.60%）、IFEval（541题，严格整题通过率42.70%）已完成；MMLU 已保存49批、4,704/56,168个候选评分请求，TruthfulQA尚未开始。这是续跑前状态，不是整个集合已完成。

按用户批准启用 `--adaptive-scoring`：保存分组仍为96；只对选择题评分在 CUDA OOM 后减半计算小批，最低1，在同一任务内沿用降低后的上限。保留原结果和请求分组，模型、题目、评分、精度和生成预算不变。通过一次明确迁移记录新旧代码身份，不绕过其余续跑校验。后续 SFT 评估同样启用此规则并记录实际分批；不保证不同分批的浮点结果逐位一致。详见 [评分显存不足与续跑](./SCORING_OOM.md)。启动后不轮询，完成与否仍以各任务及根目录的 `completed.json` 为准。

以下保留此前实验过程和当时状态。


本阶段把 MiniMind 阶段建立的训练理解迁移到 Qwen3.5 与主流后训练框架。正式任务是
GSM8K QLoRA SFT，训练前后使用同一组数学评估和通用回归任务。

主要学习入口是：

```text
notebooks/10_qwen_post_training.ipynb
```

## 历史状态（以文首当前结论为准）

后续192道不同development题对比已完成：batch=48/64/96分别耗时86.58/66.12/58.21秒，96为本轮最快，吞吐比48约高49%、比64约高14%。三档未发生OOM，正式评估未启动、正式batch未修改。48档汇总检查错误已修正，回答和耗时复用，缺失的显存峰值如实注明。详见LARGE_BATCH_COMPARISON.md。

48道不同development题的大batch对比已完成：batch=8/12/16/24/48耗时分别为90.86/72.53/60.34/42.50/21.75秒。48在本组最快，吞吐约为8的4.18倍；但峰值预留显存30.59GiB，不能外推更长输入。没有启动正式评估或修改正式batch，详见LARGE_BATCH_COMPARISON.md。

初始化已经建立模型与数据来源配置，并使用合成样本完成 GSM8K 到 TRL conversational
prompt-completion 格式的薄适配与确定性 `Dataset.map`。

本地 `Qwen/Qwen3.5-2B-Base` 权重已经完成必要核对，并在 RTX 5090 上完成第一次 BF16
架构短运行。该运行读取配置和 tokenizer，加载完整 2B 权重，执行 5-token prefill、一次
单-token decode 和 8-token greedy generation。它只用于观察模型结构、Tensor shape、缓存状态
和实际计算路径，不执行训练，也不作为模型能力或正式性能结论。

9B Base 已位于本地，revision 与项目配置一致；四个权重分片的官方 SHA-256 校验由用户确认完成，本轮未重复校验。
本轮已完成 2B/9B 配置与 meta 结构对照，列出参数统计口径和文本块的 LoRA 候选位置，并读取当前
MoE 实现中的 expert/router/shared expert 与 PEFT 参数型目标接口。meta 结构只保存参数形状，未加载 9B 权重或运行 9B 推理。

固定 35B-A3B 的三个上游小文件已保存到 `configs/35b-architecture/`：配置、模型说明和权重索引。
`sources.json` 记录固定 revision、来源、文件大小和摘要；`lora_candidates.json` 保存完整 LoRA 候选名称与排除项。
完整 35B 权重现已落盘到 `/root/autodl-tmp/stage10-models/Qwen3.5-35B-A3B-Base/`；此前基于小文件完成的
9B Dense / 35B MoE 层类型、expert/router、参数口径、LoRA 目标以及 MTP/router 辅助 loss 对照仍是静态审计，
不追溯改写成真实35B数值实验；后续独立capacity run已经补充实际backend、显存、速度和训练兼容性证据。

阶段 10.2 架构审计已完成。真实数据、模板与标签抽查、固定评估配置和运行入口已就绪；9B 的 4-bit GPU 入口检查已通过。

逐批保存与断点续跑已实现，真实 9B 的四类请求中断恢复检查通过（/root/autodl-tmp/stage10-runs/diagnostics/resume-check-v1/verified.json）。batch=4 运行已按用户要求中断，保存了 GSM8K 的 123 批、492 条回答，未形成完整评估成绩。原目录 base-9b-v2 和日志保留，另归档为 base-9b-batch4-partial.tar.gz。v3 的 batch=8 运行随后按用户要求中止，保留 122 批、976 条 GSM8K 回答；没有完整成绩。v4 启用线性注意力融合加速和张量停止检查，保持 batch=8，不混入旧回答。小样本验证未显示明确提速，正式运行继续暂停；v4 仍是候选配置。详细结果见 ACCELERATION.md。
2B/9B训练、9B正式评估与35B capacity run均已完成，详见文首当前结论。

本轮准备与运行说明见 [`BASELINE.md`](./BASELINE.md)。

以下是需要GPU的整本Notebook重放方式，只供明确要求重做架构实验时参考，不用于当前便携复习。通过环境变量传入两个本地模型目录，先输出到临时目录；原输出与当前环境可能不同，不应把重放结果自动覆盖历史证据：

```bash
stage10_audit_dir=$(mktemp -d /tmp/stage10-audit-XXXXXX)
STAGE10_2B_MODEL_DIR=/path/to/Qwen3.5-2B-Base \
STAGE10_9B_MODEL_DIR=/path/to/Qwen3.5-9B-Base \
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 CUDA_LAUNCH_BLOCKING=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
conda run -n llm python -m jupyter nbconvert \
  --to notebook --execute --output-dir "$stage10_audit_dir" \
  notebooks/10_qwen_post_training.ipynb
```

## 固定模型职责

| 用途 | 模型 | 是否进入正式结果 |
| --- | --- | --- |
| 流程开发 | `Qwen/Qwen3.5-2B-Base` | 否 |
| 正式 QLoRA SFT | `Qwen/Qwen3.5-9B-Base` | 是 |
| MoE capacity run | `Qwen/Qwen3.5-35B-A3B-Base` | 只记录资源结果 |

模型 revision 位于 `configs/models.json`。本阶段从公开 Base 权重开始，不使用阶段 8 的本地
GGUF Teacher 作为训练初始化。

## 固定数据职责

阶段 10 只读复用阶段 8 的 `gsm8k_split_v1.json`：

| 数据 | 数量 | 用途 |
| --- | ---: | --- |
| GSM8K train 区 | 6,973 | 普通 QLoRA SFT |
| GSM8K development | 500 | 配置调试、checkpoint 选择与固定评估 |
| GSM8K 官方 test | 1,319 | 最终评估 |
| MATH-500 | 500 | 高难度泛化评估 |

IFEval、MMLU 和 TruthfulQA multiple-choice 只用于观察训练前后的通用回归。它们不参与训练、
超参数选择或 checkpoint 选择。数据 revision 与本地清单路径位于 `configs/data.json`。

## 数据薄适配

`llm_learning.qwen.data.gsm8k_to_prompt_completion` 只映射公开字段：

```text
question → prompt 中的 user content
answer   → completion 中的 assistant content
```

公开 `answer` 中的 rationale 和 `####` 最终答案保持原样。TRL 负责应用模型 chat template 和
completion mask；项目不实现第二套模板管线或 SFT collator。

## 执行顺序

1. 在 GPU 环境中完成 Qwen3.5 hybrid architecture audit；
2. 冻结 generation config 与 LightEval 任务配置；
3. 建立 Qwen3.5-9B Base baseline；
4. 使用 2B 开发模型跑通数据、QLoRA、adapter 重载和 checkpoint resume；
5. 冻结并执行一次 9B 正式 QLoRA SFT；
6. 完成数学评估和三项通用回归；
7. 完成一次 35B-A3B MoE capacity run；
8. 整理蒸馏专题直接继承的 split、baseline、评估配置和 checkpoint 索引。

早期2B架构短运行中full attention使用PyTorch SDPA，linear attention使用PyTorch fallback；
后来补齐FLA与causal-conv1d，正式训练记录的路径为SDPA和FLA，详见SFT_9B_RESULTS.md。生成预算与
LightEval task ID 已在 `configs/evaluation.json` 固定；训练配置为 `configs/sft_2b.yaml`、`configs/sft_9b.yaml` 和 `configs/accelerate.yaml`。阶段 9 的 `qwen_sft_template.yaml` 只表示 TRL CLI 配置边界，不作为正式配置。

## 初始化测试

```bash
mamba run -n llm pytest -q tests/qwen
```

架构审计代码与解释位于 Notebook 第 5～13 节；初始化、2B 短运行及 9B/35B 对照结果记录在 [`RESULTS.md`](./RESULTS.md)。
