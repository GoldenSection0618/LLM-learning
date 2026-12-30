# 2B QLoRA 开发短训练：执行方案

## 0. 本轮状态与边界

后续9B主线的冻结方案和前置兼容实测见 [QLORA_9B_RUN.md](./QLORA_9B_RUN.md)。采用未合并adapter继续，不将本页2B的BF16合并失败改记为成功。

训练入口、callback审计、adapter检查和串行总入口已实现，sft_2b.yaml已更新为36步日程。
正式32+4训练已由用户运行，训练、恢复和两次adapter重载通过；最终BF16合并精度检查未通过，尚不能宣称全部验收完成。小规模误差分析已完成，见 [MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)。可执行命令的历史记录及产物说明见 [QLORA_2B_RUN.md](./QLORA_2B_RUN.md)，不为此重新训练。
实现阶段允许在独立目录用2+2步做必要GPU兼容性测试；它不代替正式开发实验。

输入：已下载的Qwen3.5-2B-Base，以及真实GSM8K训练区。
输出：开发adapter、checkpoint、训练记录、固定输入生成结果，以及恢复/合并检查。
目的：证明数据到训练、保存、重新使用的链路可运行。短训练不追求准确率提升，不成为9B正式结果。

不进行2B完整五项评估、超参数或batch搜索、全参训练、35B下载、vLLM部署、训练自动OOM降档。
9B评估结果和原始数据只读。2B开发adapter不能用于9B；两个模型的参数形状不同。
训练OOM不能直接照搬推理拆批：训练还有梯度累积、学习率和优化器状态，先保留checkpoint并报告具体错误。

## 1. 冻结输入与训练条件

| 项目 | 本次方案 |
| --- | --- |
| 模型 | /root/autodl-tmp/stage10-models/Qwen3.5-2B-Base |
| revision | b1485b2fa6dfa1287294f269f5fb618e03d52d7c |
| 环境 | llm，现有torch/Transformers/TRL/PEFT/bitsandbytes/FLA；不预先升级或新增依赖 |
| 训练数据 | gsm8k_conversational/train，共6,973条；按seed=42由Trainer打乱，保留整个训练区 |
| 开发观察 | 现有development前16条，固定原始row ID和转换后内容摘要；不是重新划分 |
| 生成观察 | 上述16条中的前4条，每次相同输入、batch=1、greedy、最多64新token |
| 不使用 | GSM8K test、MATH-500、MMLU、IFEval、TruthfulQA作为训练或短训练选择依据 |
| 模板与标签 | 官方chat template，enable_thinking=false，EOS为im_end；prompt和padding不计loss，只监督答案 |
| 量化 | NF4 4-bit + double quantization；BF16计算；记录实际非量化参数和adapter dtype |
| LoRA | r=16，alpha=32，dropout=0.05；保留现有12类目标名称 |
| 目标模块 | q/k/v/o_proj；in_proj_qkv/z/b/a、out_proj；gate/up/down_proj |
| 排除 | embedding、lm_head、视觉模块、卷积、归一化及其他基础参数不加入本轮可训练集合 |
| 单卡训练batch | 每次1条，累积16次梯度后更新一次；36步共处理576条样本出现次数 |
| 长度 | max_length=2048，packing=false；统计截断和有效答案token数，不静默删掉全屏蔽样本 |
| 训练设置 | AdamW，lr=2e-5，linear scheduler，warmup_steps=2（36×原比例0.03向上取整），seed/data_seed=42 |
| 内存设置 | gradient_checkpointing=true，use_reentrant=false，use_cache=false |
| backend | full attention使用SDPA；记录实际linear attention路径，要求一次真实前向/反向成功 |
| 评估 | 固定16条仅算loss，prediction_loss_only=true；第16/32步，恢复完成后第36步各一次 |
| 保存 | 原运行在第16/32/36步保存完整checkpoint；整理后仅保留32/36步adapter与摘要 |
| 日志 | 每个优化器更新步记录loss、lr等；TensorBoard及可直接读取的JSON/JSONL记录 |

训练样本有不同长度，一步的有效token数不固定。“16条/更新”不能解释为16个token。
不把训练batch=1与此前推理batch=96比较：反向传播需要保存和处理额外数据。
开发子集仅用于流程检查，不作为正式能力成绩或挑选多个adapter的依据。

## 2. 32 + 4 的正确停止与恢复日程

学习率日程描述每个优化器更新步使用多大的调整幅度。
现有linear配置若以32为总步数，会在第32步结束时降到零；恢复时再改成36会改变原日程。

本次从开始就固定 max_steps=36，在第32次更新完成后，通过TrainerCallback设置
should_save=true、should_training_stop=true，完成原生保存后正常退出。恢复时仍为max_steps=36，
移除本次“32步停止”控制，从checkpoint-32接着完成第33～36步。

保存checkpoint只发生在完整优化器更新边界，不中断到16次梯度累积的中间。
用Trainer原生resume恢复adapter、optimizer、scheduler、RNG和数据迭代位置；
保持ignore_data_skip=false、相同数据顺序、batch、累积次数和seed。

warmup可能使第一个优化器更新使用零学习率；LoRA常见初始化也可能使部分参数第一步梯度为零。
因此不要求“第一步所有LoRA参数都改变”，而要求梯度存在且有限，以及到第32步确有LoRA参数更新。

## 3. 已实现的入口与记录

保留 train.py 作为薄入口，训练、优化器和checkpoint由TRL/Transformers/PEFT/Accelerate实现。
只补以下项目，不另写训练循环或collator：

1. ProjectArguments增加stop_after_steps及development_limit。开发限制在验证原始6,973/500划分后应用，
   保存被选的原始row ID；不改变源Dataset，不影响9B配置的默认行为。
2. 增加一个小型TrainerCallback：在32步保存后停止；记录实际模块/dtype、可训练参数、
   训练阶段峰值显存、更新步耗时、loss/lr；对非有限loss/gradient明确失败，记录不能被NaN日志过滤掩盖。
3. 训练前后使用同一组4个development输入，保存token IDs、解码文本、实际生成参数；
   观察前切换eval/no_grad，观察后恢复训练模式、use_cache=false，并隔离/恢复RNG。
   第32步内存中的adapter生成作为随后重载比较的参照。
4. 调用原生save_metrics/log_metrics，显式保存解析后的参数、启动命令、软件版本和模型/data/template摘要。
   配置文件摘要按原样保存；比较枚举或Path等先统一为可序列化表示，避免重复本轮评估的比较错误。
5. 补一个独立的adapter检查入口：顺序加载4-bit重载分支和BF16合并分支，输出reload/merge检查结果；
   不同时把多个完整模型驻留GPU。
6. 补恢复审计：读取本地产生的可信checkpoint，在恢复后第一次on_step_begin采集optimizer、
   scheduler、RNG和global_step；该时点在原生数据跳过/RNG恢复后、下一次forward前。
   记录hash/计数，不只检查“文件存在”。检查代码自身不消耗训练RNG。
7. 输出目录仍禁止覆盖。第一次训练和恢复使用不同目录；读取旧checkpoint，不覆盖它。
   保存的run身份区分不可变训练条件与output_dir、resume路径、stop_after控制这类合法变化。
   成功标记分开写：第一段为stopped_at_step_32；恢复为training_complete_step_36；
   全部验收通过后才写开发实验completed.json。

实现文件边界：
- src/llm_learning/qwen/train.py：参数、原生Trainer连接和记录入口；
- src/llm_learning/qwen/training_checks.py：callback、状态摘要、轻量比较；
- src/llm_learning/qwen/check_adapter.py：重载与合并实践；
- tests/qwen/test_training_checks.py：必要CPU测试。
另有run_2b_development.py串行总入口：先dry-run，再逐段训练、重载、恢复、合并和汇总；任一步失败就停止。

sft_2b.yaml已更新：max_steps=36、prediction_loss_only=true、开发观察限制16、
logging_nan_inf_filter=false，将已弃用的warmup_ratio替换为warmup_steps=2，并固定输出/日志目录。sft_9b.yaml不随之修改。
停止控制通过首次启动参数传入，恢复进程不携带该控制。

## 4. 分步执行与通过条件

### A. 一次性准备与dry-run

- 不重新下载或校验完整权重；读取本地config/tokenizer、既有数据清单和训练标签检查记录。
- 解析新YAML和启动参数，确认36总步数、32停止、16条开发观察、输出目录未占用。
- 确认实际tokenization后存在受监督答案；记录长度超过2048的数量和策略，若有全屏蔽样本先报告并修复原因。
- 确认TensorBoard已安装，输出盘有足够空间。当前检查项目盘约7.5GiB空闲、数据盘约28GiB，
  只是规划时快照；本轮不保存完整BF16合并模型，不自动清理任何旧文件。
- 必要CPU测试通过后，实际启动前再做一次入口dry-run。依赖缺失才处理，优先conda-forge且先dry-run。

### B. 第1～32步真实训练

通过Accelerate单进程启动现有llm环境和修订后的train入口。
正式运行从第一步开始记录实际参数更新与日志；实现验收使用独立的2+2步兼容性测试，不重复正式32+4。

检查输出的可训练参数名只属于计划LoRA目标，基础参数requires_grad=false。
记录输入input_ids/labels shape为[1,L]（L不超过2048），并抽查题目/padding标签为-100、答案标签有效。
记录至少一组LoRA参数训练前后的摘要/差值；要求至第32步至少一组发生非零更新。
loss/gradient有限，训练没有OOM；不要求短程loss单调下降或生成答案变好。

第16和32步保存完整checkpoint并进行16条development loss观察；
第32步保存最终adapter及4条固定生成，记录这仍是开发模型结果。
checkpoint-32至少包含adapter权重/配置、trainer_state、optimizer、scheduler、RNG及相关配置。
BF16通常没有GradScaler；没有scaler文件不单独判失败。

### C. 第32步adapter重载

退出训练进程释放模型，重新以相同4-bit配置加载2B Base，用PEFT加载adapter。
恢复eval、同一tokenizer/template、同一生成输入/参数；不要复用仍留在内存的训练模型代替“重载”。

核对保存和重载的adapter Tensor名称、shape、数值一致；生成4条固定输入并比较token IDs。
同配置同batch应优先要求token一致；若不一致，保存首个差异和数值证据，暂停该项判定，不用“都像正确答案”代替。
这一步不会启动LightEval全套，也不作准确率提升结论。

### D. 恢复第33～36步

新进程、新output_dir，从首段checkpoint-32恢复，max_steps仍为36。
在第一次forward前核对：
- global_step=32；有状态的optimizer参数计数和step、动量Tensor摘要与checkpoint对应；
- scheduler的last_epoch、lr及36步配置未重建为全新日程；
- Python/NumPy/CPU/CUDA RNG已由原生resume恢复；
- 原生Trainer按相同数据和参数跳过32×16条已处理样本；记录首次实际恢复输入摘要作为证据。

之后恰好完成4次更新，global_step=36。确认LoRA参数相对checkpoint-32继续改变，
保存完整checkpoint-36、训练指标、固定16条loss和4条生成结果。
再做一次轻量adapter重新加载，确认最终产物也可使用；沿用同一检查入口，不重复训练。

这些证据确认状态接续，不宣称CUDA运行与另一次不间断36步训练逐位一致。
不为此再跑一遍完整36步；调度控制和恢复逻辑用CPU小模型测试验证。

### E. 一次BF16合并实践

使用第32步或第36步adapter中的一个固定版本，推荐最终checkpoint-36，明确记录路径。
顺序释放4-bit模型，在同一个新的BF16基础模型上先挂adapter进行前向，再执行
merge_and_unload(safe_merge=True)，再对相同输入前向和生成。只在内存中合并，不保存约4GB完整权重。

合并就是把LoRA增量加进相应基础矩阵，让推理不再需要单独挂adapter。
验收比较的两侧都使用BF16基础模型；不能拿“4-bit Base+adapter”和“BF16合并模型”的差异直接判断合并正确性。

核对合并后不再存在LoRA分支，输出shape正确且有限；在固定4条短输入上比较有效位置的logits
（数值分数），报告最大绝对差、平均绝对差、相对L2差和greedy文本差异。
执行前固定数值检查范围为4条输入各最多128个有效token前缀的最后位置完整词表分数；以FP32计算差异统计，
相对L2差定义为norm(after-before)/max(norm(before),1e-12)，开发验收阈值预设为0.02。
这是本次BF16导出检查的工程阈值，不是理论误差保证；超阈值需定位，不能事后放宽。
BF16舍入可能改变少数接近的分数和后续文本，因此不以“所有文本必相同”为唯一标准。
必要CPU小矩阵测试以FP32 torch.testing.assert_close验证W+(alpha/r)BA的数学关系；
真实BF16差异超出该精度舍入可解释范围时保留结果并检查，不能事后把容差放大到通过。
合并只证明导出使用路径可行，不把BF16生成计入4-bit正式基线。

## 5. 必要测试清单

| 测试 | 运行位置 | 目的与边界 |
| --- | --- | --- |
| 现有字段/模板/划分测试 | CPU，本轮可运行 | 数据不改写、划分不重建；已有真实标签抽查不全部重做 |
| 36步日程与32步停止 | CPU，实施后新增 | 到32强制save+stop；恢复没有停止控制；32/36的lr和scheduler步数正确 |
| 小模型中断恢复 | CPU，实施后新增一次 | 4步预算在2步停，再恢复2步，对比原生optimizer/scheduler/RNG和参数；不是再跑2B |
| 参数/记录/覆盖保护 | CPU，实施后新增 | 确认只允许LoRA训练，类型规范化，合法恢复差异放行，源checkpoint与输出不覆盖 |
| LoRA合并数学关系 | CPU，实施后新增一次 | 小矩阵或极小PEFT层验证增量及合并前后FP32输出；不用完整2B做大量单测 |
| 真实前向、反向、更新 | GPU，包含在32步中 | 验证FLA/SDPA和当前量化/LoRA训练兼容；推理成功不能替代反向验证 |
| 真实重载/恢复/合并 | GPU，按C～E执行 | 只做计划要求的有限实践，保存原始输出与判断依据 |

不预跑全部500条development、不重复下载、不跑2B正式benchmark、不做大batch吞吐对比。
出现框架/API错误时定位后修复并重新dry-run；不自动更换模型、数据、精度或attention路径来“凑通过”。

## 6. 产物与最终验收

统一放在 `/root/autodl-tmp/stage10-runs/sft-2b-experiment-v1/`：
- train/：首段run记录、checkpoint-16/32、adapter、TensorBoard及step日志、停止标记；
- resume/：恢复audit、checkpoint-36、最终adapter、最后4步日志、训练完成标记；
- checks/first和checks/final：32/36重载比较、最终BF16合并比较；
- 根目录REPORT.md和completed.json：全部步骤通过才写入。

训练日志至少包括：step、loss、lr、gradient norm（有效时）、样本/有效token统计、耗时及显存峰值。
区分训练计算时间、评估/生成、checkpoint写盘、首次编译开销；不能把单次混合总耗时当作纯训练吞吐。
Trainer的report_to=tensorboard负责每步loss/lr曲线。为覆盖计划10.4的Accelerate原生tracker最小实践，
在现有trainer.accelerator上接入官方TensorBoardTracker，调用init_trackers/log/end_training，
只在首/末步记录execution下的设备、步数和资源指标；与Trainer日志分目录，不再重复一套loss记录，也不另建训练器。
该接入先做一次CPU标量写入/读取测试，再进入GPU实验。

checkpoint中的Tensor文件与轻量JSON分别管理；每步日志及时flush，完整产物成功后才写完成标记。

下列项全部满足才把“2B QLoRA流程开发”记为完成：
真实标签有效、基础权重冻结、LoRA有实际更新、32步有完整状态、重载成功、
32→36优化器/日程/RNG接续、最终adapter可加载、一次合并实践完成、backend/资源/日志可追溯。
短程分数是否上升不属于验收。完成后回填Notebook实测输出和RESULTS，不预填成功或虚构Tensor数值。

本轮实现和测试不替代正式32+4实验。独立兼容性测试的adapter/checkpoint不混入正式目录。
训练阶段使用原生Trainer，因此提前停止时某些原生吞吐汇总可能仍用总预算计算；实际更新数与耗时以training_audit.json的update_seconds及samples_this_attempt为准。

## 7. 实现验收结果

此前7项CPU测试与独立真实2B的2+2步兼容性流程全部通过。随后正式32+4训练、恢复、重载也已通过，但最终BF16合并相对L2超出2%阈值；不能用此前短测试的成功替代实际结果。完整记录见 [QLORA_2B_RUN.md](./QLORA_2B_RUN.md)，诊断见 [MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)。

## 文档准备时的历史核对

- test_qwen_data.py、test_training_data.py、test_stage10_inputs.py共5项CPU测试通过。
- 当前sft_2b.yaml通过train入口dry-run，读取6,973/500条真实划分且不加载权重、不创建训练输出。
  该检查针对现有32步配置，不代表尚未实施的36步停止/恢复接口已经通过。
- 解析器提示warmup_ratio弃用；实施方案改为等价的warmup_steps=2，不升级依赖。
- Notebook JSON有效；原有11个代码单元都有执行记录，无错误输出；本轮仅修改/增加Markdown单元。
- 新callback、恢复、原生tracker和adapter检查的测试列在第5节，须在对应代码实现后执行。
- 未启动训练，未创建adapter或checkpoint，未修改sft_2b.yaml、sft_9b.yaml或train.py。

## 8. 参考依据

优先核对本机安装源码：TRL 0.29.1的sft_trainer.py、Transformers 5.14.1的trainer.py、
PEFT 0.20.0的LoRA实现。当前TRL负责PEFT注入、输入梯度和量化模型可训练参数dtype处理，
不机械重复套用其他版本教程中的初始化步骤。

概念和接口参考：
[PEFT量化训练](https://huggingface.co/docs/peft/developer_guides/quantization)、
[PEFT checkpoint与合并](https://huggingface.co/docs/peft/developer_guides/checkpoint)、
[Transformers Trainer](https://huggingface.co/docs/transformers/main_classes/trainer)。
本机代码与在线文档不同之处以已安装版本和实际验证为准。
