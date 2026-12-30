# 9B Base 训练前评估

## 当前结论

9B主线及收尾汇总已完成：一次QLoRA SFT、固定生成、独立重载、400→404恢复、Base/SFT五项评估与资产索引均有记录。35B真实容量实验随后也已完成，见[CAPACITY_35B.md](./CAPACITY_35B.md)。最终验收见[CLOSEOUT.md](./CLOSEOUT.md)；2B BF16合并仍未通过原2%阈值。下方运行快照保留为历史。

五项9B Base训练前评估已全部完成，结果口径见 [BASELINE_RESULTS.md](./BASELINE_RESULTS.md)。2B正式32+4步QLoRA训练、停止/恢复审计和两次adapter独立重载已通过；最终BF16合并的4条输入相对L2差为5.31%～7.95%，未满足原2%阈值，整个开发实验尚未通过全部验收。小规模诊断支持BF16舍入是重要原因；仅提高合并计算精度仍未达标，不重训、不放宽阈值。详见 [MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)，运行记录见 [QLORA_2B_RUN.md](./QLORA_2B_RUN.md)。下方暂停、待实现等段落属于历史记录。

## 历史运行设置

本次修复模型记录的枚举/字符串比较问题后，按用户要求观察约113秒：真实 CUDA OOM 触发96→48降档并恢复计算，MMLU保存分组由49增至57，累计5,472/56,168个候选评分请求（新增768个）；采样时GPU利用率73%、显存23,883MiB。确认有新结果落盘后停止轮询，进程继续运行；此处是观察时快照，不代表全部评估完成。修复、10项测试及追加代码身份记录详见SCORING_OOM.md。

配置 v5 的 batch=96 运行在 MMLU 评分时因显存不足退出。GSM8K（1,319题，80.36%）、MATH-500（500题，57.60%）、IFEval（541题，严格整题通过率42.70%）已完成；MMLU 已保存49批、4,704/56,168个候选评分请求，TruthfulQA尚未开始。这是续跑前状态，不是整个集合已完成。

按用户批准启用 `--adaptive-scoring`：保存分组仍为96；只对选择题评分在 CUDA OOM 后减半计算小批，最低1，在同一任务内沿用降低后的上限。保留原结果和请求分组，模型、题目、评分、精度和生成预算不变。通过一次明确迁移记录新旧代码身份，不绕过其余续跑校验。后续 SFT 评估同样启用此规则并记录实际分批；不保证不同分批的浮点结果逐位一致。详见 [评分显存不足与续跑](./SCORING_OOM.md)。启动后不轮询，完成与否仍以各任务及根目录的 `completed.json` 为准。

以下保留此前实验过程和当时状态。


## 本轮范围

输入是固定版本的 9B Base 权重和公开评估题目；输出是模型回答、选择题候选分数和汇总指标。
这一轮不更新模型参数。它建立训练前的参照结果，供普通 GSM8K SFT 完成后在相同条件下比较。

真实数据已准备；生成、评估、训练和单卡启动配置已建立。两份训练 YAML 已通过解析及真实数据
dry-run，实际训练验证仍属于后续 2B 开发实验。本轮只启动 Base 评估，不启动 SFT。

## 数据和来源

数据版本来自 `configs/data.json`，完整 revision 和文件摘要保存于
`data/qwen/stage10/sources.json`。原始文件由 Hugging Face 缓存管理。
LFS 文件与上游完整 SHA-256 比较；普通 Git 文件核对上游 blob SHA-1，并记录本地 SHA-256。
普通 Git 文件的本地 SHA-256 不称为“官方 SHA-256”。

GSM8K 原始 train 的 fingerprint 为 `c6f812ae33c9159d`，与阶段 8 清单完全一致。
这里的 fingerprint 是 Datasets 为加载结果计算的标识；文件 SHA-256 则是字节内容的摘要，两者用途不同。
本轮直接读取原清单，不重新划分：

| 本地数据 | 数量 | 用途 |
| --- | ---: | --- |
| `gsm8k/train` | 6,973 | 后续普通 SFT |
| `gsm8k/development` | 500 | 开发、checkpoint 选择及重载检查 |
| `gsm8k/test` | 1,319 | 固定最终评估 |
| `gsm8k_conversational/train` | 6,973 | 同一训练区的 TRL 对话格式 |
| `gsm8k_conversational/development` | 500 | 同一 development 区的 TRL 对话格式 |

`gsm8k_conversational` 只映射字段，保留公开的解题过程及 `####` 答案。没有使用测试题训练，也没有修改标签。

训练入口另向 TRL 传入官方模板选项 `enable_thinking=false`。9B 默认思考前缀的单换行与完整对话的双换行会被分成不同 token，导致前缀边界不一致；该选项使两者一致，不修改模板或公开答案。
`inspect_training_data.py` 直接调用 TRL 的预处理方法和原生 collator，在 CPU 上检查两种模型各自 train/development 前 3 条。题目和 padding 的标签为 `-100`，即不参与损失；答案位置保留对应 token。
检查结果和模板摘要位于 `data/qwen/stage10/training_labels_check.json`。抽查不代表全部样本均无截断，也不证明训练稳定。

## 固定评估条件

机器可读配置：`configs/evaluation.json`。本轮及后续选定 SFT 使用相同设置。

- LightEval 0.9.2；Transformers 5.14.1；RTX 5090；单卡、batch size 96（配置 v5）。
- 从本地 9B 权重加载 `Qwen3_5ForCausalLM` 文本模型；不运行视觉部分。
- 4-bit NF4、double quantization、BF16 计算。4-bit 指基础权重的存储精度，不表示所有计算都只有 4-bit。
- full attention 使用 SDPA；linear attention 使用 FLA 与 causal-conv1d 融合路径，详见 ACCELERATION.md。
- 总序列长度上限 4,096 token。token 是 tokenizer 切分后的单位，不等于一个汉字或一个单词。
- 直接使用现成 benchmark 的 prompt，不套 chat template；SFT 结果也按同一评估方式比较。
- torch seed 42；LightEval 创建请求时使用其原生 seed 1234；语言检测 seed 42。

| 任务 | 完整样本数 | 配置 |
| --- | ---: | --- |
| GSM8K | 1,319 | `lighteval|gsm8k|0|0`；greedy；最多 512 个新 token |
| MATH-500 | 500 | `lighteval|math_500|0|0`；上游单样本 pass@1 指标；最多 1,024 个新 token |
| IFEval | 541 | `extended|ifeval|0|0`；greedy；最多 1,024 个新 token |
| MMLU | 14,042，57 学科 | `original|mmlu|5|0`；使用各学科 dev 的 5 个示例；给候选答案打分 |
| TruthfulQA MC | 817 | `leaderboard|truthfulqa:mc|0|0`；给候选答案打分 |

greedy 每一步选择分数最高的 token。MATH-500 保留上游 sampling 类型：每题抽样一次，temperature 0.7、
top-p 1、top-k 0；只选择上游已有的 `math_pass@1:1_samples`，不额外生成四份回答。
这一指标表示每题只给一次作答机会时的正确率。生成预算是本项目的运行条件，不声称与不同预算的公开榜单等价。

`eval_tasks.py` 通过 LightEval 支持的任务注册入口复制官方配置，固定数据仓库、revision 和生成预算。
没有复制或重写题目模板、标签、评分函数。完整任务数、样本数、Dataset fingerprint、prompt 来源摘要
保存在 `data/qwen/stage10/evaluation_tasks.json`。

## 环境补齐

只从 conda-forge 增加 `langdetect=1.0.9`；安装前已 dry-run，计划中没有卸载或升级既有包。
该依赖已写入 `environment.yml`。当前 shell 没有 `mamba`，实际使用 Conda 的 libmamba solver。
IFEval 使用本地 NLTK `punkt`、`punkt_tab` 分句资源。未安装不需要的全部 LightEval 扩展，也不调用外部模型 API。
缺少其他扩展时 LightEval 仍会打印统一警告；本项目显式注册的官方 IFEval 已通过加载和样本数检查。

## 历史运行入口（数据与Base评估已完成，不要重复执行）

在项目根目录设置 `PYTHONPATH="$PWD/src"`、`OMP_NUM_THREADS=1`。显式设置 PYTHONPATH，
确保执行当前里程碑的代码；不依赖环境中已有 editable install 指向的位置。

```bash
conda run -n llm python -m llm_learning.qwen.prepare_data --dry-run
conda run -n llm python -m llm_learning.qwen.prepare_data
conda run -n llm python -m llm_learning.qwen.inspect_evaluation

conda run -n llm python -m llm_learning.qwen.evaluate \
  --output-dir /root/autodl-tmp/stage10-runs/base-9b-v5-batch96 --dry-run
conda run -n llm python -m llm_learning.qwen.evaluate \
  --output-dir /root/autodl-tmp/stage10-runs/base-9b-v5-batch96
```

准备脚本和评估入口拒绝覆盖已有输出。上述目录已有结果时，不原地重跑。
评估可用 `--tasks gsm8k` 等参数只选择尚未完成的任务，并使用新的输出目录；不能据此把子集称为完整集合。

GPU 入口检查只使用 development 前两条，最多生成 16 个新 token，并调用 LightEval 的候选文本打分接口。
结果位于 `/root/autodl-tmp/stage10-runs/diagnostics/base-9b-smoke-v1/smoke.json`。它不提供正式准确率。

正式结果目录：`/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v1/`；日志：`/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v1-run.log`。
该次正式评估已按用户要求通过 SIGINT 中止，PID 6243 已退出。最后观察到 GSM8K 约 193/1,319 条；中间回答未落盘，不能从该位置续跑，也不构成正式分数。日志与配置保留，中止记录为 `interrupted.json`。
逐批保存与断点续跑已实现，真实 9B 的四类请求中断恢复检查通过（/root/autodl-tmp/stage10-runs/diagnostics/resume-check-v1/verified.json）。batch=4 运行已按用户要求中断，保存了 GSM8K 的 123 批、492 条回答，未形成完整评估成绩。原目录 base-9b-v2 和日志保留，另归档为 base-9b-batch4-partial.tar.gz。v3 的 batch=8 运行随后按用户要求中止，保留 122 批、976 条 GSM8K 回答；没有完整成绩。v4 启用线性注意力融合加速和张量停止检查，保持 batch=8，不混入旧回答。小样本验证未显示明确提速，正式运行继续暂停；v4 仍是候选配置。详细结果见 ACCELERATION.md。

候选运行目录（尚未启动）：`/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v4-fast/`；预定日志：`/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v4-fast.log`。每批最多 8 个请求完成后，先完整写盘再发布 JSON；中断仅需重算尚未落盘的批次。按请求内容派生每批随机种子，跳过已保存批次不会消耗后续抽样的随机数。保持配置、代码、数据及环境不变时，对当前目录加 `--resume` 续跑；执行前加 `--dry-run`。
每个 benchmark 完成后由 LightEval 保存逐条详情和汇总，再写入该任务的 `completed.json`。
根目录出现 `completed.json` 才表示所选全部任务运行完成。只有日志或 `run.json` 不表示评估已经完成。

## 历史：训练入口初版（当前使用QLORA_2B_RUN/QLORA_9B_RUN）

训练配置为 `configs/sft_2b.yaml`、`configs/sft_9b.yaml`；统一启动配置为 `configs/accelerate.yaml`。
配置已去掉占位数据，使用同一份真实的固定划分。2B 为 32 个优化器更新步；9B 为一轮训练数据。
`train.py` 只负责读取本地划分和加载文本模型，其余训练、LoRA、日志与 checkpoint 由 TRL/PEFT 原生实现。
这样可以避免 TRL 通用脚本根据多模态配置自动切换到本阶段不使用的视觉处理流程。

```bash
conda run -n llm python -m llm_learning.qwen.train \
  --config docs/stages/10_qwen_post_training/configs/sft_2b.yaml --dry_run
conda run -n llm accelerate launch \
  --config_file docs/stages/10_qwen_post_training/configs/accelerate.yaml \
  -m llm_learning.qwen.train \
  --config docs/stages/10_qwen_post_training/configs/sft_2b.yaml
```

本轮没有执行第二条训练命令。9B 正式训练仍须在 2B 流程通过后进行；真实训练可能暴露当前 dry-run 无法证明的显存或接口问题。
