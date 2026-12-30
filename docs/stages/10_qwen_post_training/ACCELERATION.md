# 9B 评估执行加速

## 当前结论

9B主线及收尾汇总已完成：一次QLoRA SFT、固定生成、独立重载、400→404恢复、Base/SFT五项评估与资产索引均有记录。35B真实容量实验随后也已完成，见[CAPACITY_35B.md](./CAPACITY_35B.md)。最终验收见[CLOSEOUT.md](./CLOSEOUT.md)；2B BF16合并仍未通过原2%阈值。下方运行快照保留为历史。

五项9B Base训练前评估已全部完成，结果口径见 [BASELINE_RESULTS.md](./BASELINE_RESULTS.md)。2B正式32+4步QLoRA训练、停止/恢复审计和两次adapter独立重载已通过；最终BF16合并的4条输入相对L2差为5.31%～7.95%，未满足原2%阈值，整个开发实验尚未通过全部验收。小规模诊断支持BF16舍入是重要原因；仅提高合并计算精度仍未达标，不重训、不放宽阈值。详见 [MERGE_ANALYSIS.md](./MERGE_ANALYSIS.md)，运行记录见 [QLORA_2B_RUN.md](./QLORA_2B_RUN.md)。下方暂停、待实现等段落属于历史记录。

## 历史运行设置

本次修复模型记录的枚举/字符串比较问题后，按用户要求观察约113秒：真实 CUDA OOM 触发96→48降档并恢复计算，MMLU保存分组由49增至57，累计5,472/56,168个候选评分请求（新增768个）；采样时GPU利用率73%、显存23,883MiB。确认有新结果落盘后停止轮询，进程继续运行；此处是观察时快照，不代表全部评估完成。修复、10项测试及追加代码身份记录详见SCORING_OOM.md。

配置 v5 的 batch=96 运行在 MMLU 评分时因显存不足退出。GSM8K（1,319题，80.36%）、MATH-500（500题，57.60%）、IFEval（541题，严格整题通过率42.70%）已完成；MMLU 已保存49批、4,704/56,168个候选评分请求，TruthfulQA尚未开始。这是续跑前状态，不是整个集合已完成。

按用户批准启用 `--adaptive-scoring`：保存分组仍为96；只对选择题评分在 CUDA OOM 后减半计算小批，最低1，在同一任务内沿用降低后的上限。保留原结果和请求分组，模型、题目、评分、精度和生成预算不变。通过一次明确迁移记录新旧代码身份，不绕过其余续跑校验。后续 SFT 评估同样启用此规则并记录实际分批；不保证不同分批的浮点结果逐位一致。详见 [评分显存不足与续跑](./SCORING_OOM.md)。启动后不轮询，完成与否仍以各任务及根目录的 `completed.json` 为准。

以下保留此前实验过程和当时状态。


## 范围与历史

输入仍是固定的 9B Base 和评估题目；改动只针对执行路径，不改变 prompt、评分、量化或生成预算。
batch 固定为 8。旧 v3 运行已由用户要求中止，保留 GSM8K 的 122 批、976 条回答及配置、日志。
它没有形成完整 benchmark 成绩。旧结构结论继续有效；旧速度只代表旧实现，不混入新结果。

## 两项实现

1. 通过 conda-forge 安装 FLA 0.5.2、fla-core 0.5.2、causal-conv1d 1.6.0 和 einops 0.8.2。
   安装先 dry-run，保持 PyTorch 2.9.1、CUDA 12.9 和其余已安装包不变。
   首次 GPU 验证发现 Triton 编译缺少 cuda.h；另从 conda-forge 补齐 cuda-cudart-dev 12.9.79 及必要依赖，同样先 dry-run。
   Transformers 原生选择融合卷积、Gated DeltaNet 和 gated RMSNorm；项目不重写模型公式。
2. `fast_stopping.py` 用 Transformers 原生 `StopStringCriteria` 做张量匹配。
   保留 LightEval 每个停止文字自己的 token 窗口、历史命中记录，以及该停止文字须全批命中的规则。
   原匹配检查窗口内任意位置，因此对窗口各前缀匹配，再累计命中；只检查新生成部分。
   通过本进程的工厂函数替换接入；不改 site-packages，不重写生成循环、题目或评分器。

GSM8K 的 `Question:` 来自 LightEval 的现成任务，不是阶段 10 自定规则。
张量匹配器与原来的文字解码不是形式化证明等价；实际 tokenizer 的边界样例和开发生成对照提供有限验证。
不把有限验证写成对所有 tokenizer 和任务的通用保证。

## 验证与运行

后续192道不同development题对比已完成：batch=48/64/96分别耗时86.58/66.12/58.21秒，96为本轮最快，吞吐比48约高49%、比64约高14%。三档未发生OOM，正式评估未启动、正式batch未修改。48档汇总检查错误已修正，回答和耗时复用，缺失的显存峰值如实注明。详见LARGE_BATCH_COMPARISON.md。

48道不同development题的大batch对比已完成：batch=8/12/16/24/48耗时分别为90.86/72.53/60.34/42.50/21.75秒。48在本组最快，吞吐约为8的4.18倍；但峰值预留显存30.59GiB，不能外推更长输入。没有启动正式评估或修改正式batch，详见LARGE_BATCH_COMPARISON.md。

`tests/qwen/test_fast_stopping.py` 对实际 tokenizer 的停止文字、跨 token、中文前缀和不同结束时间做逐步对照。
`check_acceleration.py` 使用 development 前 8 条、batch=8、512-token 上限，分别测试原实现、融合实现、融合加张量停止。
每组先预热；原始回答、耗时和峰值显存分别保存，额外抽查抽样生成及候选打分入口。
这些样本只用来开发，不根据 test 分数选择设置。单轮八题速度不代表整套任务速度。

第一轮完整 GPU 对照（acceleration-check-v2）：原实现 16.597 秒，融合内核 16.228 秒，融合加直接张量停止 19.122 秒。
停止文字输出一致，抽样与候选打分入口通过；但直接张量停止变慢，因此没有启动正式评估。
编译匹配器的第一版（acceleration-check-v3）因输入视图步幅随生成长度变化，触发多种 CUDA Graph 记录。
修订为连续布局的小窗口并缓存匹配器后（acceleration-check-v4），八题耗时 16.381 秒；相对旧对照 16.597 秒仅约 1.3% 差异。
此修订复用了 v2 的原实现与融合实现结果，没有重复执行这两组。不同进程的单轮小样本差异不能证明实际提速。
修订的停止检查输出与融合实现相同；八条抽样和候选打分检查通过。24 个线性块实际调用 FLA fused_recurrent。
CPU 项目测试 14 项通过。当前结果不支持“大幅加速”，也不足以认定这两处是主导瓶颈。
正式任务保持暂停，没有启动 v4 完整评估；evaluation.json 的 v4 为候选配置，尚未用于正式成绩。

新运行使用独立目录 `/root/autodl-tmp/stage10-runs/diagnostics/base-9b-v4-fast/`，保留逐批原子写盘和相同配置下的 `--resume`。
运行身份包含加速代码摘要与加速库版本。新实现不复用旧回答；后续 SFT 评估沿用同一实现。
优化后的实际路径与旧架构观察分别记录，不抹去旧环境的事实。

## 上游依据

- [FLA 项目](https://github.com/fla-org/flash-linear-attention)
- [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d)
- [Transformers 停止文字匹配](https://huggingface.co/docs/transformers/main/en/internal/generation_utils#transformers.StopStringCriteria)
