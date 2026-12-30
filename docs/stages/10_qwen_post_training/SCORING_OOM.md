# 选择题评分显存不足与续跑

## 当前结论

五项任务已全部完成。MMLU实际两次降档96→48→24后完成，TruthfulQA保持上限96完成；完整结果见 [BASELINE_RESULTS.md](./BASELINE_RESULTS.md)。以下是故障、修复和观察过程的历史记录。

## 模型记录比较修复

首次自动降档续跑在加载模型后退出，尚未计算新的评估请求。原因是写盘时 plain 将量化类型枚举转成 BITS_AND_BYTES 字符串，续跑却直接与内存中的枚举对象比较；不是模型量化条件真的改变。

比较前现在同样调用 plain，保留完整字段校验。新增枚举序列化回归测试，确认相同配置通过、真实量化设置变更仍不相等；相关测试共10项通过。此次仅修改入口比较与身份迁移，不修改模型、评分算法或已保存结果。

原 scoring-oom-migration.json 保留，追加 model-record-migration.json 记录本次修复的父身份及新身份。首次修复续跑仍显式使用 --migrate-scoring-oom；记录建立后常规续跑使用 --resume --adaptive-scoring。新日志为 base-9b-v5-batch96-scoring-resume-v2.log，旧失败日志保留。

用户本次明确要求启动后观察约一分钟，覆盖此前“不轮询”的要求。

本次修复模型记录的枚举/字符串比较问题后，按用户要求观察约113秒：真实 CUDA OOM 触发96→48降档并恢复计算，MMLU保存分组由49增至57，累计5,472/56,168个候选评分请求（新增768个）；采样时GPU利用率73%、显存23,883MiB。确认有新结果落盘后停止轮询，进程继续运行；此处是观察时快照，不代表全部评估完成。修复、10项测试及追加代码身份记录详见SCORING_OOM.md。


## 问题和已完成结果

配置 v5、batch=96 的首次完整运行在 MMLU 评分中退出，尚未写入根目录 completed.json。
GSM8K 1,319题完成，extractive_match=80.36%；MATH-500 500题完成，单样本pass@1=57.60%；
IFEval 541题完成，严格整题通过率42.70%、严格指令通过率55.40%。
这些是既定生成预算下的完整结果，不因后续评分失败而失效。

MMLU 已保存49批、4,704/56,168个候选答案评分请求；它有14,042道题，每题4个候选。
TruthfulQA 尚未开始。日志显示模型计算词表分数时尝试额外分配15.49GiB，而当时空闲11.88GiB。
这一事实不能单独证明内存碎片是唯一原因。192道GSM8K development题上的batch=96成功，也不能证明所有评分任务显存足够。

## 本次规则

保存分组指一个结果文件对应的请求集合，仍保持最多96个，顺序及缓存键不变。
计算小批指每次交给LightEval执行的子集；上游还可能进一步分批，因此记录的子集数不等于每次模型前向的确切batch。

启用命令行参数 --adaptive-scoring 后：

1. 只对 loglikelihood 和 loglikelihood_single_token 评分入口生效；生成入口不变。
2. 每项任务从上限96开始。只捕获 torch.cuda.OutOfMemoryError，其他错误原样报出。
3. 失败后先退出异常栈，释放失败计算的临时对象、清理未使用的CUDA缓存，再将失败子集大小减半重试。
4. 已成功的子集留在内存中，不在本次重试中重复计算；同一任务后续沿用降低后的上限，不自动升回96。
5. 最低1个请求；1仍显存不足时明确退出，不删题、不缩短输入或生成预算。
6. 原保存分组全部成功后原子写盘。若进程在组内退出，下次仍可能重算这一尚未完整保存的组。
7. 降档位置与上限立即保存在 responses/<kind>/oom-events/，重启会恢复已降档上限；各新结果文件的 scoring_execution 记录成功子集及最终上限。

模型、量化、prompt、评分函数、输入长度上限、生成预算均不改。拆批可能改变浮点数值；
后续 SFT 必须使用相同规则并保留实际拆批记录，不能宣称所有输出逐位相同。
没有增加自动提档、性能搜索或其他异常的兜底策略。依赖环境未变。

## 已有结果的兼容方式

原 run.json、请求计划和批次文件不覆盖、不改摘要。
首次迁移只接受已知 v5 身份
7ddf0aff1403d1da30aa2d4469a4339b2bb94bd775b432b220296ac7c49a0695，
只允许 evaluate.py、response_cache.py 的本次改动和评分降档规则加入身份。
模型配置、任务、数据摘要、其余源码摘要、软件和设备条件仍须一致。

首次正式续跑创建 scoring-oom-migration.json，记录完整新身份和新旧摘要。
后续续跑必须匹配这一新身份；旧身份只继续用于既有缓存键，不能用它掩盖新的运行条件。
每次 attempt 文件也记录当前执行身份。已完成的前三项直接跳过；
MMLU 的49个原批次按原校验复用，然后计算未完成部分，最后执行TruthfulQA。

## 验证及范围

- 原缓存测试5项加本次拆批测试4项，共9项通过。覆盖降档、顺序、已保存字节不变、恢复上限、最低1失败、其他异常透传、生成不启用降档及迁移身份锁定。
- 真实9B检查只使用4个GSM8K development候选评分请求。人为注入一次OOM以触发4→2，随后实际在GPU上完成两个子集并保存4个结果。
- 拆批前后最大候选对数分数绝对差0.078125；这不是准确率差，也不是逐位一致验证。记录位于 /root/autodl-tmp/stage10-runs/diagnostics/scoring-backoff-check-v1/verified.json。
- 人为OOM只验证分支和真实评分入口，不声称复现正式运行的显存压力，也不作为batch性能对比。
- 正式续跑的 --dry-run 已通过，确认保留原缓存身份且仅执行允许的迁移。

## 续跑命令

在项目根目录，首次批准迁移：

```bash
env PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
conda run --no-capture-output -n llm python -m llm_learning.qwen.evaluate \
  --output-dir /root/autodl-tmp/stage10-runs/base-9b-v5-batch96 \
  --resume --adaptive-scoring --migrate-scoring-oom --dry-run
```

正式执行移除 --dry-run，输出写入独立日志 base-9b-v5-batch96-scoring-resume.log，原OOM日志保留。
迁移文件建立后，下次续跑只需 --resume --adaptive-scoring，先做同样的dry-run。
后续新建SFT评估使用 --adaptive-scoring，不使用旧Base迁移参数。

本次按用户要求启动后不轮询；文档不提前宣称MMLU或TruthfulQA已完成。
完成状态以各任务和根目录 completed.json 为准。
