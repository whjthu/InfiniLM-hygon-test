# 2026-11-28 晚间接续与领域进展

北京时间 21:52。两份分配共 80 台、640 卡，当前 600 卡有 Slurm RUNNING 编号，均为保底作业。SDXL 节点清场后，保底作业 `1194900.2825` 的八卡同一 PCI 计算计数均上涨，短窗最低增量 1400。上一个已完成的 640 卡完整小时驱动忙度为 93.21%，驱动侧业务与保底卡时仍无可复核拆分。 [本次接续](training80-n03-2825-eight-counters-and-600-numbered-cards.json) · [完整小时](training80-0445-640-card-60min-driver-busy-93p2065-independent-terminal.json)

| 指标 | 已核实 |
|---|---:|
| 可立即提交的真实训练储备 | 0/5 |
| 正式训练用例 | 0/17 |
| 正式在线推理 | 0/3 |
| 正式领域底座覆盖 | 0/12 |
| 正式领域模型交付 | 0/50 |

- SDXL 商品棚拍六对诊断已封存。四样本 CP25 比基座 +0.03243、比两样本 CP25 −0.00576，保留两样本版作独立盲评主候选。 [结果](specialized-sdxl-2823-six-new-images-three-arm-clip-diagnostic.json)
- Gemma CP20 的 14 个文件重新逐件核对到原 SHA。继续专用 owner、八卡准入和实际第 21 步。MiniCPM CP2→3 另准备原生数据游标核对。 [Gemma 检查点](specialized-gemma-851-cp20-fourteen-complete-sha256-reconciled.json)
- HY-Motion B9 为开发诊断。完成 128 帧 FK 和标记角度对照，训练候选转独立 Female1 B10。 [开发诊断](specialized-hymotion-b9-128-frame-wooden-heading-development-boundary.json)
