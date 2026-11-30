# 2026 年 11 月 30 日集群日报

北京时间 18:01 之后归档。报告采用今天已封存的测量和当晚的调度快照。

## 资源与算力

18:01:20 的两路 Slurm 快照确认两个 40 台父作业都在运行。80 台共 640 卡，其中 1 台划给 InfiniOps。项目口径为 79 台、632 卡。两边控制器与记账共同确认 64 个单节点编号保底步骤，覆盖 512 卡。其余 15 台、120 卡有待逐台对账。此次观测没有逐卡驱动忙度值。原回执请求为 2909fe3323554aefbe4cffd17e83d66b，SHA256 为 60c94f3a6f94ddee296820fc3265c5ebca20c92eed36cccec30205936602fcd46。

今天已完成的一小时驱动采样覆盖 632 卡、1,801 个采样点及 2,275,200 卡秒，缺测 0，连续区间均值 **42.13%**，目标为 **95%**。该小时尚无足够证据按业务、保底、空闲、受阻拆分卡时。另一次回执抽查中，403 张卡在 30 秒内有正 BF16 计算计数。SDXL 和 Gemma 两台节点清场后已补位，独立复核时两台 16 张卡均有近期计算回执。[一小时原件](training79-driver-hour-632-cards-original-terminal.json) · [补位原件](training79-two-native-returned-nodes-16-synthetic-compute.json)

18:43 的增量检查确认三个节点的保底步骤均为 RUNNING，24 张卡都有最近 30 秒内的活跃计算回执。这次检查只覆盖三个节点，无法与 18:01 快照相加作为当前全池覆盖数。[增量补位原件](training79-post-daily-three-standby-compute-snapshot.json)

19:08 在第二父分配中补位的 6 个节点均有 RUNNING 步骤，48 张卡有最近 30 秒内的活跃计算回执。[六节点原件](training79-six-f12r3-48-card-standby-compute-snapshot.json)

保底作业集中到期后，19:28 的双视图只共同确认 10 台保底节点。七组重新准入后，19:37 共同确认全池 59 台保底节点、472 张卡。其中新补位的 49 台、392 张卡各有最近 30 秒的活跃计算回执，两台候选物理预检超时。其余 20 台仍需对账。这是时点调度与回执记录，整点驱动忙度沿用上文的实测。[七组恢复原件](training79-seven-wave-post-expiry-392-card-recovery.json)

两台超时探针的原零卡步骤确认正常终结。再次准入后，两台 16 张卡均有近期计算回执。19:58 全池双视图共同确认 61 台、488 张卡落在八卡保底步骤，18 台仍待对账。[两台补位与全池快照](training79-post-expiry-two-probe-recovery-488-matched-cards.json)

20:28 双视图共同确认 62 台保底节点，覆盖 632 卡中的 496 卡，17 台仍待对账。新补位的 f12r2n11 有 8 张卡的近期计算回执。[补位和全池快照](training79-n11-refill-496-matched-cards.json)

20:55 双视图共同确认 61 台、488 卡仍在保底步骤，18 台未落在一致确认的八卡保底步骤。训练接手的 n12 已完成独立清场，当时没有新的运行中 GPU 步骤。此快照未采驱动忙度。[全池快照](training79-post-vizwiz-terminal-488-matched-card-snapshot.json)

21:33 确认 n12 的 .6146 保底在跑，8 张卡都有近期计算回执。同一时段全池快照确认 61 台、488/632 张卡有保底步骤，另 18 台待逐台对账。这次快照没有采集一小时驱动忙度。[补位与全池快照](training79-n12-6146-refill-and-488-matched-card-snapshot.json)

## 今日业务结果

| 工作 | 实证 | 当前边界 |
|---|---|---|
| SDXL 原生续训 | 单卡完成 CP10→20 共 10 次更新。零卡独立复核逐步值、适配器、优化器、调度器和随机状态均一致。恢复适配器与原 CP20 的文件 SHA256 相同。 | 18 点后完成六槽独立开发评分，平均 CLIP 余弦较基座 **+0.0257**，较 CP25 **−0.0201**。[续训记录](sdxl-seven-cp10-to20-6046-ten-updates-and-independent-cp20.json) · [开发评分](sdxl-recovered-cp20-6060-six-generated-6062-independent-development-clip.json) |
| SDXL CP25 场景生成 | 24 张配对生成全部完成，六类目标共 12 对 CLIP 相似度均提高，平均余弦增量 **+0.0561**。两个独立匿名评分包各有 24 槽。 | 预注册人工评分仍为 **0/48**，配对真实图像参考为 0，正式 FID 待测。[留出场景记录](specialized-sdxl-seven-5789-prospective-clip-and-blind-packs.json) |
| Gemma 八卡续训 | .6048 因同一存活进程重复缺少 VmRSS 停止，合格更新 0。原 .6050 清场已由根协调者独立核实。 | 保留原失败，下一范围先验证内存采样。[终态记录](gemma-usgs72-v7-6048-rss-terminal-and-original-post.json) |
| Gemma VizWiz | .6139 验证挂载修复。.6141 识别 8 个独立 PCI 设备并进入真实 worker。八个 rank 在同一运行时配方联合检查处退出，0 次前向、0 次更新。.6142 独立清场通过。 | 日志中 BF16、batch、累积、warmup、名义步数均与配方一致。待定位实际 dataloader 或 trainer 条件。[新八卡终态](training-vizwiz-6141-native-rank-contract-failure-and-clean-post.json) |
| MiniCPM | 八卡 .5725 完成 2 次真实更新，零卡 .5735 独立检查 CP2。随后 .5746 从 CP2 再完成 23 次更新和 736 次原生前向，达到 CP25。.5749 已独立读回 CP10、CP20、CP25。 | 连续尾段配对和留出效果仍需验证。[续训记录](specialized-minicpm-off-5746-resume-through-step25.json) · [检查点复核](specialized-minicpm-off-5749-cp10-cp20-cp25-readback.json) |
| HY Motion | .6127 严格加载 422 个原生状态。B10 首步 worker 已发布，目标端核实 B10 清单、统计文件、官方配置和两套文本提供者配置。 | 完整管线和 B10 首次真实更新待实测。[加载复核](training-hymotion-6127-strict-native-base-checkpoint-load.json) · [目标资产](training-hymotion-b10-first-update-target-assets-bound.json) |

可加载产物包括已复验的 SDXL 恢复 CP20、已用于独立进程生成的 SDXL CP25，以及已独立检查的 MiniCPM CP2、CP10、CP20、CP25。它们的用途边界和原件见上表。

## 验收与储备

| 指标 | 当前 |
|---|---:|
| 第三阶段训练用例 | **0/17** |
| 在线推理验收 | **0/3** |
| 已交付领域模型的底座覆盖 | **0/12** |
| 已交付领域模型 | **0/50** |
| 已验证、可立即提交的真实训练储备 | **0/5** |

53 条训练记录中有 37 条终结、14 条待补证、2 条待对账。MiniCPM 已补入待验证候选，目前可直接提交的训练为空。正在推进 HY Motion 单卡首次更新、MiniCPM 单步对照、Z-Image CP10 配对续训入口、LLaVA 生成边界和 Qwen 原启动权对账。[第三阶段验收矩阵](../../../coordination/training/training-case-acceptance-matrix-v1.json) · [训练储备](../../../coordination/training/real-training-reserve-replenishment-v1.zh-CN.md)
