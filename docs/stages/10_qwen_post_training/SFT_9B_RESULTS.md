# 9B普通QLoRA SFT：训练结果与后续验收

## 当前状态

sft-9b-v2的attempt-01已正常完成一轮训练；随后本轮独立重载与400→404短恢复GPU验收也已通过。
完成标记为/root/autodl-tmp/stage10-runs/sft-9b-v2/completed.json，指向attempt-01。
它只代表训练段完成；重载完成证据和恢复planned_stop记录位于下述独立目录。SFT五项评估随后全部完成，题数为1,319/500/541/14,042/817，各项与根目录完成标记齐全。Base/SFT对照、截断、实际分批和资产索引见[CLOSEOUT.md](./CLOSEOUT.md)。

此前v1中断于62步、没有checkpoint；记录保留。v2不接续或混入这62步。
Base五项成绩沿用[BASELINE_RESULTS.md](./BASELINE_RESULTS.md)，2B合并限制沿用[MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)。

## 已保存的真实训练结果（2026-08-31）

| 项目 | 本次记录 |
| --- | --- |
| 模型 | Qwen3.5-9B-Base；4-bit NF4、double quantization、BF16计算，加未合并adapter |
| 训练数据 | 6,973条，完整一轮；436次更新，末次13条 |
| 实际batch / 梯度累积 | 4 / 4；没有发生OOM降档 |
| LoRA可训练参数 | 43,278,336；其余参数冻结 |
| 实际训练路径 | full attention：SDPA；linear attention：FLA chunk_gated_delta_rule |
| 有效答案token数 | 878,874；按实际labels中参与loss的位置统计，不含题目和padding |
| 参数更新审计 | 有限非零梯度、实际adapter参数变化，均为true |
| Trainer训练平均loss | 0.40016044 |
| 更新区间累计耗时 | 847.80秒，包含首次编译，不含验证、保存、生成与模型加载 |
| 更新耗时中位数 | 1.91078秒 |
| 更新区间有效答案吞吐 | 约1,036.65 token/s，即878,874÷847.799386 |
| Trainer训练循环耗时 | 1,084.04秒（约18分04秒），包括循环内验证和保存；不是整个命令墙钟时间 |
| 更新阶段峰值已分配显存 | 14.0607 GiB；不是显存预留量，也不是全进程峰值 |
| 运行时保存 | 每25步及末步，共18个完整checkpoint |
| 当前保留 | 最终adapter与完整checkpoint-436；其余保存点保留指标记录 |
| 选择结果 | checkpoint-436；500条development loss = 0.3785401583 |

训练平均loss是训练过程统计，不是最终模型在全train上的独立重算，也不是数学题正确率。
有效答案token数与输入总token数是不同口径；不把日志中的输入计数或Trainer未启用的零计数冒充监督token数。

development使用同样500条数据，五个候选点如下。数字来自trainer_state.json，不重新评估：

| 更新步 | development loss |
| --- | --- |
| 100 | 0.3963231444 |
| 200 | 0.3857524395 |
| 300 | 0.3804746568 |
| 400 | 0.3786551654 |
| 436 | 0.3785401583 |

所选adapter导出后，训练进程内再次计算的development loss也是0.3785401583。
这不替代新进程重载验收，也不证明五项测试成绩提升。测试集未参与checkpoint选择。

训练前后都保存相同4条development输入的逐条生成和batch=4生成，每条最多64个新token。
这些是后续重载比较的参照，不是500题生成评估或完整benchmark。

## 产物连接与第二步准备检查

训练产物根目录：/root/autodl-tmp/stage10-runs/sft-9b-v2/attempt-01。

- run.json、model.json：实际配置、版本、源码摘要、参数与计算路径。
- training_audit.json、train_results.json：实际样本、监督token、更新审计、时间和显存。
- steps.jsonl、trainer_state.json：完整数值日志；loss曲线原始记录保留，TensorBoard事件位于runs/。
- selection.json、adapter_digest.json、adapter_model.safetensors：所选模型及参数摘要。
- generation_before.json、generation_before_batch.json、generation_after.json、generation_after_batch.json：固定生成参照。
- checkpoint-400曾是独立恢复起点；恢复验收完成后其完整状态已清理。
- checkpoint-436/：当前保留的最终完整训练状态；本次也恰好是最佳checkpoint。

当时`run_9b_formal`将reload指向成功attempt的adapter，将resume指向checkpoint-400，输出分别放到sft-9b-v2-reload和sft-9b-v2-resume-check。验收已经完成；当前不再从已清理的checkpoint-400重复运行resume。

以下保留正式GPU验收前的准备检查结果：

- adapter文件摘要通过已有reload dry-run核对；固定生成四份参照均存在、各4条。
- 验收执行时checkpoint-400恢复文件齐全，保存步数400、原总预算436；当前保留checkpoint-436。
- 原训练记录中的三个源码摘要、记录的软件版本，以及冻结YAML摘要均与当前相同。
- 本地9B四个权重分片及训练数据目录存在；没有重复下载或对基础模型重新做全量SHA校验。
- 无GPU时的reload dry-run已通过；恢复GPU后，resume dry-run通过完整数据准备和原恢复身份核对。
- 准备检查时尚无reload、resume-check或evaluation结果目录；随后前两项已执行，见下节。

结论：第二步所需连接已经具备，无需新增训练器、恢复器或修改冻结的训练源码。
随后已在RTX 5090上按[QLORA_9B_RUN.md](./QLORA_9B_RUN.md)先reload、再resume，均通过；不要无目的重跑。
resume保留原436步学习率日程，只做到404，batch=4、累积4；不再执行完整训练。
dry-run通过仅证明入口准备条件，不代表实际GPU重载、生成或状态恢复已经通过。

无GPU期间导入依赖曾提示缺少CPU 4-bit GEMM内核；只读检查成功，无须为本阶段安装CPU推理依赖。
准备阶段只同步说明和做dry-run，未运行模型；本轮正式执行下述两个GPU验收。未修改环境、训练源码或放宽恢复身份。Notebook只补充Markdown结果，不重复架构实验。

## 两个短GPU验收实测（2026-08-31）

两段均通过既有run_9b_formal入口执行，入口自动先dry-run，再正式运行；没有新增训练器或修改阈值。

### 独立重载

目录：/root/autodl-tmp/stage10-runs/sft-9b-v2-reload。
completed.json标记reload_passed=true、development_checked=true。

- adapter参数摘要一致；相同4条输入的逐条生成与batch=4生成均与训练保存参照一致。
- 完整500条development重算loss为0.37854015827178955，与参照绝对差为0，满足原1e-5容差。
- reload.json、batch_reload.json、development.json保存逐项证据。
- merge_passed=false表示本次未请求合并，不是新增合并失败；本次仅验收未合并adapter。

### 独立恢复400→404

目录：/root/autodl-tmp/stage10-runs/sft-9b-v2-resume-check。
training_completed.json记录global_step=404、status=planned_stop，符合预定停止点；不是失败或应跑到436的漏跑。

- 从原checkpoint-400恢复，保持总预算436，batch=4、累积4。
- resume_audit.json中global_step、optimizer、scheduler、rng均为true；恢复496项优化器参数状态。
- ignore_data_skip=false，按原生逻辑跳过前6,400条；实际再处理64条、8,189个有效答案token，完成401～404四次更新。
- adapter_changed=true、nonzero_finite_gradient=true；当时保存checkpoint-404及完成标记，整理后保留404步adapter和验收摘要。
- 4次更新合计8.82799秒，更新阶段峰值已分配显存12.1638 GiB。时间不含验证、保存、生成或加载。

第404步development loss为0.3786564469，略高于原第400步的0.3786551654。
原生最佳模型选择仍保留第400步，因此恢复目录根部导出的adapter等于恢复起点，
training_audit.json的exported_adapter_changed_from_start=false是预期结果；
实际训练更新由adapter_changed=true及checkpoint-404记录，不应因此误判恢复失败。

恢复段Trainer汇总中的train_loss=0.00377138和samples/s=119.329含累计步数/预算口径，
不能当作仅这4步的平均loss或吞吐；本页用实际64条、8,189个监督token及4段计时描述工作量。
不为改变日志口径重训或修改冻结源码。

两段日志分别为/root/autodl-tmp/stage10-runs/sft-9b-v2-reload.log和sft-9b-v2-resume.log。
正式训练的选中模型仍是原attempt-01中的436步adapter；恢复目录只用于验收，不进入五项对照表。
此次未重跑完整训练、未安装依赖、未启动SFT五项评估。

## 评估完成与剩余边界

两个短验收及所选SFT五项完整评估已通过完成核对，最终Base/SFT对照和收尾汇总已生成，见[CLOSEOUT.md](./CLOSEOUT.md)。下文启动观察为历史：evaluate入口只评估正式436步adapter。启动前dry-run和8项定向CPU测试通过；未改源码或配置。产物：/root/autodl-tmp/stage10-runs/sft-9b-v2-evaluation；日志：/root/autodl-tmp/stage10-runs/sft-9b-v2-evaluate.log；外层日志：sft-9b-v2-evaluate-launcher.log。启动观察时评估PID1602，GPU利用率86%、显存17,691MiB，run.json/model.json已保存，回答批次为0、首批仍在生成。该快照不是完成记录。沿用batch=96、评分OOM减半和原子逐批保存；用户已取消自动关机。
35B-A3B真实容量短运行随后已在RTX 6000D完成；5090加载OOM边界与实际显存、吞吐见CAPACITY_35B.md。2B原合并阈值未通过记录保留；学习复习与Git里程碑状态见收尾清单。
