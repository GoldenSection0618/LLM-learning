# TinyGPT 阶段 2 结果

## 1,500 步训练

模型包含 3,225,600 个参数，使用 Tiny Shakespeare 固定切分、seed 2026、长度为 128 的样本和 batch size 64，在本地 RTX 4060 Laptop GPU 上训练。

| 训练步数 | 训练窗口 loss | 固定验证子集 loss |
| ---: | ---: | ---: |
| 1 | 4.2957 | 3.6996 |
| 1,000 | 1.6630 | 1.7259 |
| 1,500 | 1.5037 | 1.6082 |

训练窗口 loss 是记录区间内各个 batch 的平均损失，最后一个窗口覆盖第 1,401～1,500 步；周期性验证在 eval 模式下使用固定的 20 个 batch。

固定验证子集 loss 在各个记录点持续下降；训练结束后遍历完整 validation Dataset 的 111,412 个窗口，得到验证 loss **1.5985**。

## 生成结果

样例包含 `ANGELO:`、`CORIOLANUS:` 等角色标签与分行对白，同时仍有不自然词形、重复和不连贯的句子。

完整训练日志、曲线、生成样例与 forward 张量输出见 [02 Notebook](../../../notebooks/02_tinygpt_forward_and_training.ipynb)。
