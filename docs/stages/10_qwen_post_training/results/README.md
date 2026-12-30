# 阶段10便携结果

本目录随代码、文档和Notebook回传本机。`summary.json`、`comparison.csv`和`loss.png`保存9B最终对照；两个example文件保存真实训练标签与固定生成样例；`executed_training_configs.json`区分实际运行配置与当前模板；`35b_model_inventory.json`记录35B落盘状态，`35b_capacity_summary.json`记录5090容量边界和6000D四步实测。`manifest.json`统一列出便携文件和服务器资产。

`server-assets-historical.json`是收尾时的历史索引，其中个别中间checkpoint后来已按保留策略清理，不能作为本机存在性检查。Notebook只读取本目录的便携文件，不依赖服务器绝对路径。
