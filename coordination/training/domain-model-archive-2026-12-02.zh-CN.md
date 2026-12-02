# 领域模型归档目录

共享盘目录为 `/public/home/aclsylqidf/hygon-inference-refactor-20261014/models/domain-model-archive`。每个子目录以实际 Slurm 步号命名，包含适配器权重、配置和模型卡。原运行目录保留完整续训检查点。

| 领域模型 | 作业 | 训练方法 | 固定评测 | 当前效果 |
| --- | --- | --- | --- | --- |
| MiniCPM 通用场景 OCR，64 卡 | `1194900.4194` | LoRA SFT，640 步 | 2,479 条图像隔离的 TextVQA 盲题 | 复评分 73.92%。原底座 1,969/2,479 条生成失败，效果增益未验收。 |
| MiniCPM 通用场景 OCR，128 卡对照 | `1194900.4195` | LoRA SFT，640 步 | 2,479 条独立盲题，与 64 卡版同口径 | 权重和训练终态已验证，待完整独立评测。 |
| MiniCPM 数字读录 | `1194900.4197` | LoRA SFT，160 步 | 593 条数字读录盲题 | 复评分 70.81%。原底座 423/593 条生成失败，效果增益未验收。 |
| MiniCPM 按相对位置读字 | `1103606.7200` | LoRA SFT，96 步 | 82 条相对位置读字盲题 | 权重和训练终态已验证，待完整独立评测。 |

四个适配器均使用 MiniCPM-V-4.6，BF16、LoRA rank 16／alpha 32／dropout 0.05、AdamW 和 cosine 调度，冻结视觉骨干及对齐模块。模型卡内有各自数据版本、训练配置和权重 SHA-256。以相同底座和原模型模板加载后挂入该适配器。归档程序已核验 Slurm 终态、每步有限 loss、更新证据和复制后的哈希；归档副本的独立重载另行记录。

评测完成后保留原模型卡与权重，另附评分版本、逐例回执位置、全部失败和与原底座相同解码口径的对照结果。训练结束、权重归档、盲测通过分别登记。

[四份机器可读模型卡](../../results/bw1000/2026-12-02/domain-model-archive-first-four-adapters.json) · [原盲测复核](../../results/bw1000/2026-12-02/training-minicpm-original-holdout-diagnostic-and-128dcu-terminal.json) · [归档程序](../../tools/archive_completed_adapters.py) · [训练目标和验收](submitted-domain-model-targets-2026-12-02.zh-CN.md)

书刊与唱片封面读录模型 `1103606.7197` 于本轮归档，已核 120 次更新，用于读取可见标题、作者、刊名和专辑名。独立盲测有 105 条，正式效果待核。 [第五份模型卡](../../results/bw1000/2026-12-02/domain-model-archive-publication-reading-120.json)
