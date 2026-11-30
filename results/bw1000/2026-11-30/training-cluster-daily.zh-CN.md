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

22:26 的双视图确认 62 台、496/632 张卡有保底步骤，17 台待对账。七台新补位有 56 张卡的近期计算回执，n19 和 n14 也已各自独立确认 8 张卡在计算。新一小时实测的两个零卡采集步骤都在跑，79 台已就绪，已写入 263 个采样点。最新完整采样点忙度为 77.75%，完整小时仍待原采集终态。 [n19 补位](training79-n19-6149-standby-refill-eight-computing.json) · [新快照与测量进度](training79-62-standby-after-seven-refills-hour-in-progress.json)

22:39 小时测量已写入 642 点，最新完整点 632 卡均有数据，忙度降至 16.34%。随后的双视图核实大量旧保底正常到期，当时剩 13 台、104 卡有一致确认的保底步骤。已按原作业归还记录做下一批准入。 [低点与自然结束证据](training79-standby-expiry-during-hour-live.json)

零卡采样步骤阻止了旧保底到期后的补位，22:49 有序中断本次采样，保留 960 个原始点。七组补位后，23:07 的独立观测确认 49 台、392 张卡有近期计算回执，同一时点两父作业共有 60 台、480 张卡匹配运行中的八卡保底步骤，19 台未匹配。完整一小时均值仍采用此前的 42.13%。 [中断终态和七组补位](training79-hour-interrupted-and-guarded-refill.json)

## 今日业务结果

| 工作 | 实证 | 当前边界 |
|---|---|---|
| SDXL 原生续训 | 单卡完成 CP10→20 共 10 次更新。零卡独立复核逐步值、适配器、优化器、调度器和随机状态均一致。恢复适配器与原 CP20 的文件 SHA256 相同。 | 18 点后完成六槽独立开发评分，平均 CLIP 余弦较基座 **+0.0257**，较 CP25 **−0.0201**。[续训记录](sdxl-seven-cp10-to20-6046-ten-updates-and-independent-cp20.json) · [开发评分](sdxl-recovered-cp20-6060-six-generated-6062-independent-development-clip.json) |
| SDXL CP25 场景生成 | 24 张配对生成全部完成，六类目标共 12 对 CLIP 相似度均提高，平均余弦增量 **+0.0561**。两个独立匿名评分包各有 24 槽。 | 预注册人工评分仍为 **0/48**，配对真实图像参考为 0，正式 FID 待测。[留出场景记录](specialized-sdxl-seven-5789-prospective-clip-and-blind-packs.json) |
| Gemma 八卡续训 | .6048 因同一存活进程重复缺少 VmRSS 停止，合格更新 0。原 .6050 清场已由根协调者独立核实。 | 保留原失败，下一范围先验证内存采样。[终态记录](gemma-usgs72-v7-6048-rss-terminal-and-original-post.json) |
| Gemma VizWiz | .6150 定位到预热表示。.6155 使用原生 Swift/HF 调度器验证有效预热 1 步，前三次学习率为 0、0.0001 和约 0.0000995722。.6161 的新生产挂载实测通过，当前保底未停止。 | 待原保底归还和新范围八卡数值验证。本轮 VizWiz 更新 0。 [调度器实测](training-vizwiz-6155-native-warmup-scheduler-cpu.json) · [生产挂载](training-vizwiz-6161-warmup-v4-production-overlay-cpu.json) |
| MiniCPM | 八卡 .5725 完成 2 次真实更新，零卡 .5735 独立检查 CP2。随后 .5746 从 CP2 再完成 23 次更新和 736 次原生前向，达到 CP25。.5749 已独立读回 CP10、CP20、CP25。 | 连续尾段配对和留出效果仍需验证。[续训记录](specialized-minicpm-off-5746-resume-through-step25.json) · [检查点复核](specialized-minicpm-off-5749-cp10-cp20-cp25-readback.json) |
| HY Motion | .6212 在启动前因 Slurm 返回父作业多行而停止。.6216 实测通过修复。.6219 使用 B10 原缓存完成一次正学习率更新，检查点和适配器已独立读回，.6220 清场通过。 | 待新进程恢复 CP1 和留出集效果验证。 [原失败](training-hymotion-b10-6212-zero-card-selector-original-terminal.json) · [新范围实训](training-hymotion-b10-6219-real-first-update-and-6220-clean.json) |

可加载产物包括已复验的 SDXL 恢复 CP20、已用于独立进程生成的 SDXL CP25，以及已独立检查的 MiniCPM CP2、CP10、CP20、CP25。HY Motion CP1 和适配器已完成文件读回，独立进程恢复待测。

HY Motion 清场后的 n14 补位两次止于 Git 远端源码校验，均未生成提交意图。最近一次实时核对未取得回执，补位待重新准入。

## 验收与储备

| 指标 | 当前 |
|---|---:|
| 第三阶段训练用例 | **0/17** |
| 在线推理验收 | **0/3** |
| 已交付领域模型的底座覆盖 | **0/12** |
| 已交付领域模型 | **0/50** |
| 已验证、可立即提交的真实训练储备 | **0/5** |

57 条训练记录中有 39 条终结、16 条待补证、2 条待对账。目前可直接提交的训练为空。HY Motion 首步已完成并移出储备，Astra 以 HunyuanVideo CP20→21 对照补充候选。Sol 正推进已核原对照的 MiniCPM 半学习率实验，VizWiz 八卡、Z-Image 配对续训、LLaVA 生成边界和 SDXL 多视图继续并行补证，Qwen 继续对账。 [第三阶段验收矩阵](../../../coordination/training/training-case-acceptance-matrix-v1.json) · [训练储备](../../../coordination/training/real-training-reserve-replenishment-v1.zh-CN.md)
