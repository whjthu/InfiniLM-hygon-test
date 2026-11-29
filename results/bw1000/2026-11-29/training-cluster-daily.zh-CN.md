# 2026 年 11 月 29 日集群日报

本报告于北京时间 11 月 30 日补档，覆盖范围限于已归档的 11 月 29 日实证，其他时段及连续卡时未测。

11 月 29 日 08:55:59 的 Slurm 快照显示持有 80 台、640 卡，320 卡处于编号保底步骤，业务卡数为 0。该快照没有驱动忙度采样，连续 60 分钟均值和空闲卡时未知。原件为 `local-only/training80-current-numbered-occupancy-original-3df6872ec0a04508886a15763c6d17ba.json`。当日 18 个续接窗口计划 53 台，其中 22 台收到提交回执。前 9 个窗口的 20 台中，19 台独立确认 RUNNING。见 `results/bw1000/2026-11-29/training80-frozen53-first-nine-windows-38-original-attempts-19-confirmed.json` 和 `local-only/training80-next53-window-00..17-<request>.json`。

MiniCPM 八卡步骤 `1103606.5637` 失败，八个 rank 均记录 372 项初始 AdamW 参数且顺序一致，首个视觉卷积遇到 MIOpen 只读目录错误，未验证出正学习率更新或 CP2。原后检 `.5647` 被取消，独立零卡 `.5650` 确认设备和已查端口清场。见 `results/bw1000/2026-11-29/specialized-minicpm-order2-5637-eight-rank-initial-order-and-miopen-erofs.json`。

SDXL 的 `1194900.2996` 实际解码 3 张商品训练候选图，尚无该批次参数更新。Gemma 地震图表候选在 96 题盲测中为 52/96，原底座为 40/96，仍需恢复及通用能力核验。见 `results/bw1000/2026-11-29/specialized-sdxl-ratchet-2996-native-imagefolder-three-actual-rows.json` 和 `results/bw1000/2026-11-27/specialized-gemma-usgs-cp25-release-audit.json`。

按现有验收账本，第三阶段训练用例 **0/17**、在线推理 **0/3**、领域模型底座覆盖 **0/12**、领域模型交付 **0/50**，可直接提交的真实训练储备 **0/5**。MiniCPM 后续零卡步骤 `1103606.5667` 已通过私有 MIOpen 目录和双进程文件锁检查，实际卷积仍待验证。下一批推进 MiniCPM 实训、SDXL 原生条件，以及 Gemma 恢复和通用能力评测。 [零卡实证](specialized-minicpm-miopen-v4-original5667-native-mount-and-flock.json)验收依据见 `status/bw1000/latest.json` 和 `coordination/training/training-case-acceptance-matrix-v1.json`。

隔日附注：11 月 30 日的一次只读快照显示持有 640 卡、编号计算步骤 0，驱动忙度未测，该观察为单次状态。原件 `local-only/training80-current-registered-20261130-fef313961cb243eebd826395034f387d.json`。
