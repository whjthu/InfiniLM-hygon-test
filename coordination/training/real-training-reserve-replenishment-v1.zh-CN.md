# 真实训练储备补位计划

2026-11-30 本地台账中，53 条训练记录含终态 37、阻塞 14、待对账 2。当前可提交储备为 0。VizWiz 两个原范围已封存，专职规划智能体已补入独立放置的 MiniCPM 候选。

|训练候选|已核证据|下一项可验证动作与训练出口|
|---|---|---|
|SDXL seven，1 卡|.6046 完成 10 次真实续训更新，.6051 独立复核逐步值和 CP20 完整状态通过|归档该项。下一阶段为冻结留出集、测试原底座及适配器，再核领域效果。|
|Gemma USGS，8 卡|.6048 确实派发，因 VmRSS 持续缺测失败，0 次合格更新。原 .6050 清场证据独立复核通过|归档原 scope。先用已核事件验证进程 RSS 处理，再冻结下一独立训练候选。|
|Qwen TextVQA，8 卡|原 v5 目标目录已验证源码、输入及零卡导入文件。未见匹配的训练记账，旧启动权尚未对账|沿原接收端核 lease/fence 和释放凭据，再锁定原八卡、权重与输入摘要，冻结前两次正学习率更新的调用入口。|
|Z-Image Style18，1 卡|既有 CP10，已定位第 17 步差异待归因|取原连续第 16、17 步状态摘要；缺失则生成配对前缀。绑定相同底座、配方与样本顺序，恢复第 11–17 步，记录首次差异。|
|HY Motion ACCAD，1 卡|目标容器严格加载 422 个原生权重张量。B10 128×201 首步调用已保留原 LoRA 和优化器配方。[严格加载](../../results/bw1000/2026-11-30/training-hymotion-6127-strict-native-base-checkpoint-load.json) · [首步入口](../../code/bw1000/training-hymotion-b10-first-update-v1/README.md)|接齐 GPU 资产和现场准入。执行一次正学习率更新并独立读回检查点。B11 留作开发。|
|Gemma VizWiz，8 卡|.6141 越过挂载问题，在八个 rank 的运行时配方联合检查处退出，0 次更新。.6142 清场已独立核验。[当前终态](../../results/bw1000/2026-11-30/training-vizwiz-6141-native-rank-contract-failure-and-clean-post.json)|先取得实际 dataloader 和 trainer 字段，定位联合检查中的单个失败项，再立新范围。|
|MiniCPM Open Food Facts，8 卡|.5725 的 CP2 和原输入已核，.5746 证明从 CP2 执行原配方第 3 步的真实参数更新。[原配方续训](../../results/bw1000/2026-11-30/specialized-minicpm-off-5746-resume-through-step25.json)|比较同一 CP2、数据游标和优化器状态的一次正学习率更新。冻结半学习率配置和独立 CP3 输出，经 f13r1n19 整节点准入再计可提交库存。|
|LLaVA CLEVR，8 卡|原 CLEVR64 训练链已在 .4983 产出 CP2。.5840 完成 64 对相同输入的 teacher-forced 比较，生成调用为 0。计划节点 f13r3n14 与另外四项不同，当前可用性待核。|用原图像和同一前缀，比较 teacher-forced 前向与真实生成的目标位置及 EOS logits。若结果支持监督边界修正，只屏蔽首个目标 EOS 之后的标签，保留配方与输入，完成两次正学习率更新并读回新 CP2。用同一开发集与原 CP2 比较终止率、触顶率和正确率。若证据不支持，关闭该假设并补下一候选。|

七项对应 [储备台账](training80-backlog-v1.json) 的 reserve-*。两项归档分别记录 [SDXL .6046](../../results/bw1000/2026-11-30/sdxl-seven-cp10-to20-6046-ten-updates-and-independent-cp20.json) 与 [Gemma .6048](../../results/bw1000/2026-11-30/gemma-usgs72-v7-6048-rss-terminal-and-original-post.json)。其余条目继续沿各自的原件补证。

Astra 将 LLaVA CLEVR 列为第五条独立放置的候选。原训练入口、权重和数据已有实证，下一项缺口是生成边界对照。两条 Gemma 路线共用同一组八卡，放置核验时最多计一项。[LLaVA 原 CP2](../../results/bw1000/2026-11-28/specialized-llava-4983-eight-rank-first2-cp2-and-4984-clean.json) · [LLaVA EOS 诊断](../../results/bw1000/2026-11-30/specialized-llava-5840-native-teacher-forced-eos-64-pairs.json)

## 每轮派发与补库存

专职 Astra 储备规划智能体维护候选与顺序。Sol 按计划完善可调用入口和实际训练证据。根协调者核实放置、提交与对账。每次现有目标巡检、入库、派发或终态归档，都重新计算库存和派发后的缺口。

在现有 dispatch snapshot 和 handoff 之间对账。沿用 training_supply 输出，逐项关联 case、目标端证据摘要、可调用命令、真实数据和权重、正学习率训练步数、检查点出口，以及同一时刻可用的节点和卡。核对两个节点保留表、活跃句柄和独占关系。共享卡组只能选一个候选。排队、运行、准备、待对账和缺证条目均计零。

每次提交即移出库存并登记原句柄；提交响应不明先查同一作业，避免重复。按 max(0, 5 − 独立可派发数) 公布缺口，派发前预备足以覆盖本批消耗的额外候选。优先并行推进上述不同卡组的五条路径。每轮缺口逐项给出下一动作、负责人和原件位置，补齐后经现有准入检查重新计数。若可分配卡组不足，分别列出已备妥训练数和实际可派发数，并如实保留缺口。
