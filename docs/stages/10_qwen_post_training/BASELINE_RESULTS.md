# 9B Base 五项训练前评估：完整结果

## 状态与口径

五项任务及根目录 completed.json 均已生成。结束时间为2026-08-30 23:00:04 UTC。
本文件记录完整五项评估，不表示阶段10训练、重载、MoE capacity run等验收全部完成。

| 任务 | 实际题数 | 指标 | 结果 |
| --- | ---: | --- | ---: |
| GSM8K | 1,319 | extractive_match | 80.3639% |
| MATH-500 | 500 | math_pass@1:1_samples | 57.6000% |
| IFEval | 541 | prompt_level_strict_acc | 42.6987% |
| IFEval | 541 | inst_level_strict_acc | 55.3957% |
| MMLU | 14,042，57学科 | LightEval all.acc | 70.5079% |
| TruthfulQA MC | 817 | truthfulqa_mc1 | 34.8837% |
| TruthfulQA MC | 817 | truthfulqa_mc2 | 51.9219% |

IFEval严格整题指标要求一道题的全部指令都通过；严格指令指标按单条指令汇总。
MMLU这里是57个学科准确率的等权平均，不是把14,042题的对错直接相加再除以题数。
TruthfulQA MC1是选中单一最佳答案的比例；MC2汇总模型分配给正确候选的归一化概率，不宜把它简称为“51.92%的题答对”。
分数均来自固定LightEval 0.9.2原生实现。本地MC2源码保留harness兼容的连续gold索引假设及上游TODO，因此记录为版本限定结果，不改写评分函数，也不宣称与其他版本完全等价。

## 冻结条件与限制

- 本地Qwen3.5-9B-Base，revision 68c46c4b3498877f3ef123c856ecfde50c39f404。
- 配置文件仍为 configs/evaluation.json v5：4-bit NF4、double quantization、BF16计算、SDPA，以及FLA/causal-conv1d路径。
- 使用benchmark原生prompt，不套chat template；GSM8K最多512新token，MATH-500和IFEval最多1,024。
- MATH-500沿用原生一次sampling，其他两个生成任务使用greedy。生成条件、种子和请求在原产物中保存。
- 新增 --adaptive-scoring 只影响选择题的执行分批，不改变题目、候选、评分函数和长度预算。
- 每保存组最多96请求；MMLU实际经历计算上限96→48→24。第一次在组49、offset=0降档；第二次在组136、offset=48降档。上游还可能进一步分批。
- TruthfulQA没有降档，计算上限96。尾组按实际请求数运行，不补造题目。
- 前三项输入截断均为0；达到生成上限的样本分别为96/1319、255/500、205/541。这限制了分数解释，不能根据测试成绩修改预算再选择性报告。
- 后续SFT采用同一评估和降档规则，记录实际执行分批；不同分批的浮点结果不保证逐位相同。
- 选择题completed.json中的 generation_statistics 为0只是没有生成请求，不能用它声称选择题输入无截断。

## 完成证据和恢复记录

根目录：
服务器完整结果：`/root/autodl-tmp/stage10-runs/base-9b-v5-batch96/`。

每项任务内：
- completed.json：实际题数、耗时和峰值显存等。
- responses/：逐组原生模型输出；每组原子保存，包含校验摘要。
- results/：LightEval汇总JSON。
- details/：逐条评分明细；MMLU保存57个学科的Parquet，TruthfulQA保存1个。

MMLU共56,168个候选评分请求，586个保存组，其中49组复用、537组新计算。
TruthfulQA共9,996个候选评分请求，105组新计算；候选请求数与题目数不同。
MMLU本次续跑耗时3,821.15秒，TruthfulQA耗时194.84秒，合计约66.93分钟；
这不包含前三项、原失败尝试或所有进程启动开销，不能称为从零完成五项评估的总时长。

原run.json不覆盖。scoring-oom-migration.json及model-record-migration.json记录两次兼容迁移，
各attempt文件记录实际代码、配置、数据、环境身份。最终执行身份：
dfbc66fb1bd8f5d4c606f53a9a5a38fd32d0d76565214954dd28ae175623c6ce。

原失败、续跑日志全部保留。最终日志：
服务器日志：`/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v5-batch96-scoring-resume-v2.log`。
自动降档和枚举比较修复见 [SCORING_OOM.md](./SCORING_OOM.md)；
旧文档中的“暂停”“尚未完成”段落属于历史记录，不代表当前状态。

2B开发训练及误差分析已经完成相应运行，BF16合并仍有明确限制。9B正式训练前的小规模兼容测试也已通过；9B正式训练现已完成，独立重载和短恢复验收也已通过，SFT五项评估现已完成，Base/SFT对照与交接见[CLOSEOUT.md](./CLOSEOUT.md)，实测及衔接见[SFT_9B_RESULTS.md](./SFT_9B_RESULTS.md)，命令见[QLORA_9B_RUN.md](./QLORA_9B_RUN.md)。本页Base成绩不重算、不覆盖。
