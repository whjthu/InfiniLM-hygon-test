# 领域模型归档目录

共享盘目录为 `/public/home/aclsylqidf/hygon-inference-refactor-20261014/models/domain-model-archive`。每个子目录以实际 Slurm 步号命名，包含适配器权重、配置和模型卡。原运行目录保留完整续训检查点。

| 领域模型 | 作业 | 训练方法 | 固定评测 | 当前效果 |
| --- | --- | --- | --- | --- |
| MiniCPM 通用场景 OCR，64 卡 | `1194900.4194` | LoRA SFT，640 步 | 2,479 条图像隔离的 TextVQA 盲题 | 短答重评 `1194900.4204` 运行中。原 32-token 格式下底座 1,969 条生成失败，原成绩只留作诊断。 |
| MiniCPM 通用场景 OCR，128 卡对照 | `1194900.4195` | LoRA SFT，640 步 | 2,479 条独立盲题，与 64 卡版同口径 | 权重和训练终态已验证，待完整独立评测。 |
| MiniCPM 数字读录 | `1194900.4197` | LoRA SFT，160 步 | 593 条盲题／505 张图 | 62.29% → 70.99%，+8.70 个百分点。95% 区间 +6.07 到 +11.37 个百分点。作业 `1194900.4205`。 |
| MiniCPM 按相对位置读字 | `1103606.7200` | LoRA SFT，96 步 | 82 条盲题／78 张图 | 69.39% → 76.34%，+6.95 个百分点。95% 区间 −0.12 到 +14.43 个百分点。作业 `1103606.7212`。 |
| MiniCPM 书刊与唱片封面读录 | `1103606.7197` | LoRA SFT，120 步 | 105 条盲题／89 张图 | 71.52% → 76.29%，+4.76 个百分点。95% 区间 −0.78 到 +10.76 个百分点。作业 `1103606.7215`。 |

四个适配器均使用 MiniCPM-V-4.6，BF16、LoRA rank 16／alpha 32／dropout 0.05、AdamW 和 cosine 调度，冻结视觉骨干及对齐模块。模型卡内有各自数据版本、训练配置和权重 SHA-256。以相同底座和原模型模板加载后挂入该适配器。归档程序已核验 Slurm 终态、每步有限 loss、更新证据和复制后的哈希；归档副本的独立重载另行记录。

评测完成后保留原模型卡与权重，另附评分版本、逐例回执位置、全部失败和与原底座相同解码口径的对照结果。训练结束、权重归档、盲测通过分别登记。

[四份机器可读模型卡](../../results/bw1000/2026-12-02/domain-model-archive-first-four-adapters.json) · [原盲测复核](../../results/bw1000/2026-12-02/training-minicpm-original-holdout-diagnostic-and-128dcu-terminal.json) · [归档程序](../../tools/archive_completed_adapters.py) · [训练目标和验收](submitted-domain-model-targets-2026-12-02.zh-CN.md)

三项重评各自已核实 Slurm 成功结束。底座和适配器在各自完整盲测集上均为零生成失败。区间按原图对底座和适配器作配对抽样，共 5,000 次。数字读录的区间为正，按位置读字和封面读录仍需扩大留出图复核。所有成绩指向公开 TextVQA 验证集派生的独立留出题。

[封面读录模型卡](../../results/bw1000/2026-12-02/domain-model-archive-publication-reading-120.json) · [重评分数和原作业回执](../../results/bw1000/2026-12-02/training-coco-object-and-public-holdout-progress.json) · [后续训练与评测](domain-training-evaluation-queue-2026-12-02.zh-CN.md)
