# 阶段 10 结项 · Qwen 正式后训练

阶段 10 按主计划第 10.11 节结项，对应 `core-milestone-5`。后续蒸馏沿用 [9B 正式对照](./results/comparison.csv)、[评估配置](./configs/evaluation.json)与[资产索引](./results/manifest.json)。正式模型使用第 436 步的未合并 adapter，2B 的合并误差单独保留在验收矩阵中。

## 当前结论

9B主线已完成：Base五项评估、一次普通QLoRA SFT、固定生成、独立重载、400→404短恢复、所选SFT五项评估。
“普通SFT”表示使用公开GSM8K答案的监督训练；本次采用QLoRA，不是全参数训练。
没有为收尾新增训练、重评Base、搜索batch或改测试预算。

收尾采用只读汇总脚本summarize_stage10.py，读取LightEval原指标与现成日志，输出：
便携结果位于`docs/stages/10_qwen_post_training/results/`：summary.json、comparison.csv、loss.png、真实学习样例和manifest。原assets.json改名为server-assets-historical.json，仅作收尾时的服务器路径快照。
汇总完成标记只表示这些产物已生成，不能当作整个阶段验收通过。

35B capacity run随后已经完成：RTX 5090 32GB两种分配方式均在4-bit权重加载阶段OOM；RTX 6000D 84GB沿用固定配置完成4次QLoRA更新，峰值67.40 GiB。至此计划内GPU实验全部完成。2B正式BF16合并未通过原阈值，作为负面结果保留；计划要求的PEFT合并最小实践已经完成。

## Base / SFT正式对照

两列都采用相同v5任务、数据版本、prompt、4-bit NF4/BF16、生成预算及停止规则。
只比较原9B Base与正式436步adapter；2B、失败运行和恢复检查模型不进入此表。

| 任务/指标 | 题数 | Base | QLoRA SFT | 差值（百分点） |
| --- | ---: | ---: | ---: | ---: |
| GSM8K extractive_match | 1,319 | 80.3639% | 81.8802% | +1.5163 |
| MATH-500 单样本pass@1 | 500 | 57.6000% | 54.4000% | -3.2000 |
| IFEval 严格整题通过率 | 541 | 42.6987% | 44.5471% | +1.8484 |
| IFEval 严格指令通过率 | 541 | 55.3957% | 56.1151% | +0.7194 |
| MMLU 57学科等权平均 | 14,042 | 70.5079% | 70.4552% | -0.0527 |
| TruthfulQA MC1 | 817 | 34.8837% | 34.2717% | -0.6120 |
| TruthfulQA MC2 | 817 | 51.9219% | 49.9693% | -1.9526 |

本次GSM8K、IFEval分数上升，MATH-500与TruthfulQA分数下降，MMLU接近持平。
因此结论是混合的，不能概括成“数学和通用能力全面提高”。只有一次固定训练与评估，
没有多种子或显著性检验，不把小差异写成稳定因果结论。
MATH-500使用原单次sampling，其余生成任务greedy；保留原生标准误差及IFEval宽松指标于summary.json，不另行挑选有利指标。

MC1为选择最佳正确答案的比例，MC2为正确候选获得的归一化概率，不把MC2直接称为题目正确率。
MMLU沿用57学科宏平均，不能改成所有题目混合平均。

## 截断与执行口径

| 生成任务 | 预算（新token） | Base达到上限 | SFT达到上限 | 两组输入token截断 |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 512 | 96/1,319 | 4/1,319 | 0 |
| MATH-500 | 1,024 | 255/500 | 246/500 | 0 |
| IFEval | 1,024 | 205/541 | 191/541 | 0 |

达到上限统计排除已遇EOS或停止文字的样本；输入截断与生成达到预算是两件事。
GSM8K触顶数量下降不自动等同于推理质量提升，MATH-500仍有接近一半输出触顶；
本次分数是在既定预算下的结果，不根据测试成绩增加预算重测。

本机LightEval 0.9.2的transformers_model.py生成路径中，truncated使用len(context字符串)减input_ids宽度，
混合字符和token单位。原生summary因此把GSM8K全部记为truncated，不能将其解释为全部输入被截断。
报告使用项目既有generation_statistics基于token和去padding输入计算的结果；原生summary仍原样保留，不改库或评分。
选择题路径的截断基于token计数；两组MMLU/TruthfulQA原生summary都记录truncated=0。
这不是从选择题generation_statistics的零请求推导出的结论。

评估分组上限仍为96，不造题补齐尾批。两组MMLU均记录96→48→24：
batch-000049、offset=0首次降档；batch-000136、offset=48再次降档。
TruthfulQA上限96；其余三个生成任务沿用原分批，没有新增生成OOM兜底。
Base/SFT各有717个保存批次；MMLU的56,168个候选请求与14,042道题不能混为一个数量。

| SFT任务 | 本次任务耗时（秒） | 峰值已分配显存（GiB） |
| --- | ---: | ---: |
| GSM8K | 391.33 | 15.08 |
| MATH-500 | 482.86 | 26.66 |
| IFEval | 474.44 | 18.14 |
| MMLU | 4,587.14 | 28.51 |
| TruthfulQA | 221.29 | 12.37 |

这些是各任务attempt_seconds与峰值allocated，不是GPU理论利用率或预留显存。
Base的MMLU包含中断续跑历史，当前任务耗时只覆盖最后续跑段；
不把两组不等范围的时间相除得出“训练后推理加速/减速”结论。

## 训练与验证曲线

![原训练日志与development曲线](./results/loss.png)

左图是训练时按日志窗口记录的loss，右图是同样500条development的loss，样本范围和统计窗口不同，分图显示。
已有真实训练记录：6,973条、436次更新、878,874个有效答案token，训练更新阶段峰值14.06 GiB。
独立重载参数/固定生成一致、development loss差异0；短恢复四项状态核对与4次实际更新通过。
详见[SFT_9B_RESULTS.md](./SFT_9B_RESULTS.md)，不从曲线重新选择checkpoint。

## 资产索引与使用边界

`results/server-assets-historical.json`保存收尾时的绝对路径、关键文件SHA-256、模型revision、数据fingerprint、原训练源码/软件身份与命令，是历史快照。后续存储整理不回写该快照；当前位置以`results/manifest.json`为准。
数据索引保留原split，不重新制作数据，也不复制一套基础模型。

| 资产 | 位置/用途 |
| --- | --- |
| 主索引 | docs/stages/10_qwen_post_training/results/manifest.json |
| 数据划分 | docs/stages/08_distillation/configs/gsm8k_split_v1.json |
| 当前训练数据 | HF hub缓存中的openai/gsm8k原始Parquet；按上述划分在内存中转换，不再保存项目副本 |
| Base结果 | /root/autodl-tmp/stage10-runs/base-9b-v5-batch96 |
| 正式adapter | /root/autodl-tmp/stage10-runs/sft-9b-v2/attempt-01 |
| SFT结果 | /root/autodl-tmp/stage10-runs/sft-9b-v2-evaluation |
| 恢复状态 | 正式attempt下保留完整checkpoint-436 |
| 独立验收 | sft-9b-v2-reload及sft-9b-v2-resume-check；保留400/404步adapter和验收摘要 |
| 本机回传包 | exports/stage10/Qwen3.5-9B-GSM8K-QLoRA；最终436步adapter及加载配置 |
| 原配置与命令 | configs/sft_9b.yaml、accelerate.yaml、evaluation.json及QLORA_9B_RUN.md |
| 35B容量实验 | /root/autodl-tmp/stage10-runs/capacity-35b-a3b-v1；便携摘要为results/35b_capacity_summary.json |

完整checkpoint保留optimizer、scheduler、RNG等状态；adapter用于推理仍需指定原Base。
正式训练结束时曾保存18个checkpoint；整理后删除25～425步，只保留完整checkpoint-436。恢复验收的完整400/404步状态已删除，轻量adapter和结论仍保留。Base/SFT正式逐题评估明细继续保留；大型运行产物已统一放到`/root/autodl-tmp/stage10-runs/`。
本机回传包中的最终adapter已经过SHA-256核对。

服务器汇总实验时的目录没有 Git 元数据，原始记录中的 commit 保留为 null。实验使用的源码和软件版本见运行记录，里程碑标签标识回传后归档的项目版本。

## 收尾实现与必要验证

只新增阶段专用summarize_stage10.py，不新增训练器、评估框架或评分算法。
复用read_json/write_new_json和缓存digest，Parquet只读元数据核对行数，绘图使用已有matplotlib。
两组共1,434个缓存批次的摘要、连续编号、请求/响应数均核对；五项明细及MMLU57学科齐全。
原生结果文件必须唯一，不凭时间选择“最新”文件；指标必须存在且有限。
正式adapter文件与评估记录的哈希匹配，重载和短恢复证据可定位。
比较时允许明确记录的Base续跑迁移与SFT adapter接入差异；不要求完整执行身份逐位相同。

7项小型CPU测试覆盖比较条件、唯一结果、百分点正负、缓存与身份、未完成运行、错误adapter、缺指标。
以下是当时生成收尾结果的命令；当前便携结果目录已存在，不重复执行：

```bash
cd /root/projects/LLM-learning/milestone__core-5-qwen-post-training
export PYTHONPATH="$PWD/src"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 conda run --no-capture-output -n llm python -m llm_learning.qwen.summarize_stage10 --dry-run
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 conda run --no-capture-output -n llm python -m llm_learning.qwen.summarize_stage10
```

若需要重新检查输入，可指定不存在的`--output-dir /root/autodl-tmp/stage10-runs/closeout-review-preview --dry-run`；
它不会生成目录或运行模型。不需要为复习再跑整套GPU实验。

## 验收矩阵

| 要求 | 状态与证据 |
| --- | --- |
| 固定数据与标签边界 | 已有split、data sources、training_labels_check、训练run记录；未重划分或改标签 |
| 架构观察与框架最小实践 | Notebook已有结构、state/cache、MTP、后端、框架职责记录；原GPU实验保留 |
| 9B一次正式QLoRA SFT | 已完成，原训练完成标记与selection |
| 固定生成、独立重载、短恢复 | 已通过，两个验收目录与SFT_9B_RESULTS |
| Base/SFT同口径五项比较 | 已完成，本页及results/summary.json |
| 可供蒸馏继承的资产 | 已整理索引，保留路径、配置、版本与记录；并非已启动蒸馏 |
| PEFT合并最小实践 | 早期真实2B的2+2步兼容实验通过；两条输入误差约1.58%、1.59%，低于2% |
| 正式2B adapter的BF16合并 | 32+4步产物误差5.31%～7.95%，保留为负面结果；计划要求的PEFT合并最小实践已由早期2+2步实验完成 |
| 9B实际使用路径 | 未合并adapter，独立重载和五项评估通过；不要求导出9B合并模型 |
| 35B实际容量实验 | 已完成；5090原生加载容量不足，6000D完成4步；峰值67.40 GiB、总吞吐50.26有效答案token/s |
| 学习解释与复习 | 下节提供自测题，Notebook 第 22～25 节提供结果与学习样例 |

## 学习复习与Teacher交接

复习按计划安排，以下以脱离笔记说明为主：

1. SFT与QLoRA区别是什么？
   SFT是学习公开题目与答案的监督任务；QLoRA是冻结量化Base、只更新LoRA参数的方法。
2. 题目、答案、labels怎样流转？
   Datasets映射公开字段；TRL应用官方模板和答案mask；题目/padding标签不参与loss。
3. 哪些框架负责什么？
   Transformers加载与前向；bitsandbytes量化；PEFT管理LoRA；TRL执行SFT；Accelerate启动与运行状态；TensorBoard记录；LightEval评分。
4. 为什么正式adapter和恢复checkpoint不能混用？
   adapter用于加载所选模型；恢复还需要优化器、学习率日程、RNG和步数。恢复验收产物不替换正式模型。
5. loss降低是否保证五项分数都升高？
   不保证；训练目标、数据范围、生成预算和各任务评分不同。本次实际结果就是混合变化。
6. 线性注意力state和KV Cache有什么不同？
   按Notebook已有shape与短运行记录说明；不能把每个文本块都视为相同full attention，也不能推断MTP自动参与标准SFT。
7. 为什么BF16合并未达标仍可使用adapter？
   已验证的未合并路径保留独立LoRA参数；合并写回BF16有数值舍入限制。保留未通过记录，不放宽阈值。

Teacher来源和工具入口沿用根目录模型与数据来源.md第3.5/3.7节：
来源openai/gpt-oss-20b，已有调研revision 6cee5e8；Open R1 generate.py、Distilabel、openai-harmony各有既定来源记录。
模型输入格式沿用官方模板，输出格式的解析由既有Harmony工具负责；本阶段不手写协议、不生成Teacher数据，
也不把这些来源记录称为已经完成Teacher部署或批量推理验收。
蒸馏专题的服务部署/格式实际运行准备在D1启动前单独确认，不倒灌为本次阶段10新实验。

本阶段没有完整的个人主动学习用时记录，预算对照留空。


## 文档修订与便携复习（2026-09-01）

本次修订统一Notebook当前状态与历史快照，纠正“固定生成另经Math-Verify判分”的旧流程图：
4条固定development生成用于样例观察及重载比较，正式分数由LightEval任务产生。
Notebook第14节说明五项任务的输入、生成/候选评分方式和冻结prompt条件；
第5/15节补充FLA、causal-conv1d、NF4和double quantization的职责，不扩展训练算法。

Notebook第23节从便携JSON展示正式9B首批输入的实际shape和答案监督边界；
第24节展示同一条固定development输入的训练前后batch=4输出，保留64-token短生成限制。
两段代码不加载tokenizer或模型。第22～25节的便携单元可在本机直接运行；第6节的历史架构代码仍需要GPU。

2B早期合并成功与32+4步正式合并未通过原阈值的结论见[便携2B摘要](./results/2b_summary.json)；完整检查记录仅在服务器数据盘。
文档区分最小实践与正式产物验收，没有修改失败标记或放宽阈值。

第22～24节三个结果展示单元已执行成功，真实输出已回填。第25节现读取35B落盘清单及容量实验便携摘要，不加载模型。原架构GPU单元与输出未重跑。
