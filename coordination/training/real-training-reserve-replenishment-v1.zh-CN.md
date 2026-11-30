# 真实训练储备补位计划

## 2026-12-01 当前补位顺序

专职 Astra 管理真实训练库存。最新复盘的 58 条训练记录中，42 条终态、13 条阻塞、2 条待原请求对账、1 条已提交，当时可立即提交为 0/5。过去有候选刚补齐就被派发，后继准备速度跟不上消耗。Z-Image 双臂和 MiniCPM 原范围均已终结，Gemma 原八卡范围已有提交回执。三项均已移出库存。

报告采用台账的 `reserve_preparation_order`。每次入库、实际提交、归档和现有算力巡检后，检查主线、两条后备及原请求对账。从五项经核未提交库存出发，计划提交 (k) 项时提前补到 (5+k)。高优先级真实作业可先提交，随后即时扣减、补齐并保留缺口。Sol 实现就绪包，根协调者完成目标核验和资源准入。

|顺序|真实训练和准备动作|
|---|---|
|1 HunyuanVideo|从原 CP20 按原率和半率分别执行第 21 步，各存 CP21。目标原件已重哈希，Sol 负责封装真实单卡 owner 和独立读取。|
|2 SDXL ratchet|从原 CP1 对另两个原视角各更新一次，保存 CP3。目标端四件 CP1 已逐字节匹配。原节点 `f12r3n03` 的 `.188` 存在状态冲突，保护原步骤并重新核验独立放置。 [现场证据](../../results/bw1000/2026-12-01/training-reserve-sdxl-ratchet-cp1-rehash-and-node-accounting.json)|
|3 VGGT|用既有 TUM RGB-D 样本和原 CP10 冻结第 11 步两种学习率的真实更新，独立读回两份 CP11。避开原 `.1646` 所在节点。|
|4 HY Motion|用 ACCAD B10 的 128 帧完整 201 维目标构建新双步配方。连续臂产出自己的 CP1 与 CP2，另一新进程从新 CP1 恢复至 CP2。同 InternVL 冲突的放置须重新绑定。|
|5 MiniCPM Open Food Facts|先查明原 CP2 具名适配器和原步前摘要的差异。实际参数等价后才冻结半率 AdamW 更新。原失败保留。|

两条后备分别为 InternVL 首微批数值对齐和 LLaVA CLEVR 监督边界训练。InternVL 依赖 A100 八 rank 同输入元数据，LLaVA 先取得同前缀的生成边界证据。Qwen TextVQA 继续独立对账原启动权。已登记的候选放置需通过当轮核验。以上所有准备项当前计零。

## 历史准备记录

2026-11-30 本地台账中，57 条训练记录含终态 39、阻塞 16、待对账 2。当前可提交储备为 0。HY Motion 已完成首次真实更新并移出储备，以 HunyuanVideo 第 21 步对照补充候选。

|训练候选|已核证据|下一项可验证动作与训练出口|
|---|---|---|
|SDXL seven，1 卡|.6046 完成 10 次真实续训更新，.6051 独立复核逐步值和 CP20 完整状态通过|归档该项。下一阶段为冻结留出集、测试原底座及适配器，再核领域效果。|
|Gemma USGS，8 卡|.6048 确实派发，因 VmRSS 持续缺测失败，0 次合格更新。原 .6050 清场证据独立复核通过|归档原 scope。先用已核事件验证进程 RSS 处理，再冻结下一独立训练候选。|
|Qwen TextVQA，8 卡|原 v5 目标目录已验证源码、输入及零卡导入文件。未见匹配的训练记账，旧启动权尚未对账|沿原接收端核 lease/fence 和释放凭据，再锁定原八卡、权重与输入摘要，冻结前两次正学习率更新的调用入口。|
|Z-Image Style18，1 卡|既有 CP10，已定位第 17 步差异待归因|取原连续第 16、17 步状态摘要；缺失则生成配对前缀。绑定相同底座、配方与样本顺序，恢复第 11–17 步，记录首次差异。|
|HY Motion ACCAD，1 卡|原 .6212 的步骤选择失败已修复，.6219 实际完成一次 B10 更新，检查点和适配器文件均已独立读回。 [实训结果](../../results/bw1000/2026-11-30/training-hymotion-b10-6219-real-first-update-and-6220-clean.json)|首步范围已消耗。用新进程从 CP1 组织恢复验收，B11 留作开发。|
|Gemma VizWiz，8 卡|.6155 验过原生 Swift/HF 调度器的前三个位置，.6161 在目标端验证了新生产挂载。 [原生调度器](../../results/bw1000/2026-11-30/training-vizwiz-6155-native-warmup-scheduler-cpu.json) · [生产挂载](../../results/bw1000/2026-11-30/training-vizwiz-6161-warmup-v4-production-overlay-cpu.json)|核实当前保底归还，封存新八卡范围。保持 96 个前向槽和第 2、3 步正学习率更新。这个数值验证之后还需要具备持久检查点的训练候选。|
|MiniCPM Open Food Facts，8 卡|.5725 的 CP2 已核，.5746 八个 rank 的第 3 步实际 LR 均为 `4e-5`，LoRA 参数变化 L2 为 `0.10008236`。 [原对照读回](../../results/bw1000/2026-11-30/training-minicpm-5746-archived-update3-lr-control.json)|复用同一 CP2、数据游标和优化器状态，只补 `2e-5` 的第 3 步和独立 CP3。以 `f13r1n19` 为候选整节点，准入通过后再计库存。|
|LLaVA CLEVR，8 卡|原 CLEVR64 训练链已在 .4983 产出 CP2。.5840 完成 64 对相同输入的 teacher-forced 比较，生成调用为 0。计划节点 f13r3n14 与另外四项不同，当前可用性待核。|用原图像和同一前缀，比较 teacher-forced 前向与真实生成的目标位置及 EOS logits。若结果支持监督边界修正，只屏蔽首个目标 EOS 之后的标签，保留配方与输入，完成两次正学习率更新并读回新 CP2。用同一开发集与原 CP2 比较终止率、触顶率和正确率。若证据不支持，关闭该假设并补下一候选。|
|SDXL CC0 ratchet，单卡|.5777 真正更新了一次并独立读回 CP1，.5753 已核三个原训练视角的输入。 [CP1](../../results/bw1000/2026-11-30/specialized-sdxl-ratchet-5777-native-first-update-and-independent-readback.json)|在 `1194900/f12r3n03` 验证共享资产的只读挂载，封存两步学习率，从 CP1 在另两个训练视角上更新并独立读回 CP3。该候选验证多视图续训，领域泛化另用独立资产评估。|
|HunyuanVideo 第 21 步对照，单卡|原 .1401 完成 25 次更新，已有 CP20 独立恢复对照。 [原训练](../../results/bw1000/2026-11-23/training-hunyuanvideo-original1401-25-updates-phase-profile-terminal.json) · [恢复对照](../../results/bw1000/2026-11-22/training-hunyuanvideo-resume20-original828-independent830-exact-match.json)|候选放置 `1103606/f13r3n13`。核第 21 步原缓存、学习率和参数变化，准备独立的 CP21 实验臂并读回。|

候选对应 [储备台账](training80-backlog-v1.json) 的 reserve-*。两项归档分别记录 [SDXL .6046](../../results/bw1000/2026-11-30/sdxl-seven-cp10-to20-6046-ten-updates-and-independent-cp20.json) 与 [Gemma .6048](../../results/bw1000/2026-11-30/gemma-usgs72-v7-6048-rss-terminal-and-original-post.json)。其余条目继续沿各自的原件补证。

Astra 将 LLaVA CLEVR 列为第五条独立放置的候选。原训练入口、权重和数据已有实证，下一项缺口是生成边界对照。两条 Gemma 路线共用同一组八卡，放置核验时最多计一项。[LLaVA 原 CP2](../../results/bw1000/2026-11-28/specialized-llava-4983-eight-rank-first2-cp2-and-4984-clean.json) · [LLaVA EOS 诊断](../../results/bw1000/2026-11-30/specialized-llava-5840-native-teacher-forced-eos-64-pairs.json)

## 每轮派发与补库存

专职 Astra 储备规划智能体维护候选、明确阻塞和接替顺序。Sol 按计划完善可调用入口和实际训练证据。根协调者核实放置、提交与对账。每次现有目标巡检、入库、派发或终态归档，都重新计算库存和派发后的缺口。

12 月 1 日本地台账仍为 39 项终结、16 项阻塞、2 项待对账，可立即提交 0/5。当前共同阻塞为既有 SCNet 反向入口未收到此次请求，现场目标文件、作业及设备归属不能据旧收据写成当前有效。保留 MiniCPM 原认领，沿原准入入口补证。优先使用以下相互独立的候选放置，实际以 Slurm 当轮收据为准。

|优先候选|计划更新|下一份准入证据|
|---|---|---|
|MiniCPM Open Food Facts，`f13r1n19` 八卡|同一 CP2 恢复，第 3 步用 `2e-5` 更新一次，保存 CP3|沿 [原认领](../tasks/training-minicpm-off-cp3-half-lr-stage-f14005cbf7b2.json) 核 40 件包的目标收件、原 CP2、数据游标和八卡。|
|Gemma VizWiz，`f13r1n12` 八卡|原 800 行、96 次前向，完成两次正学习率更新并保存 CP3|核 [v5](../../code/bw1000/training-gemma-vizwiz-three-updates-persistent-cp3-v5/HANDOFF.md) 生产挂载、独立 CP3 reader 和当前八卡。旧 v4 挂载证据保留原版本归属。|
|HunyuanVideo，`f13r3n13` 单卡|同一 CP20 的第 21 步按原率与半率各更新一次，分别保存 CP21|核 [两臂](../../results/bw1000/2026-12-01/training79-observer-coexistence-and-hunyuanvideo-cp21-local.json) 的目标缓存、权重、CP20、运行器和同一张卡。|
|SDXL ratchet，`1194900/f12r3n03` 单卡|从原生 CP1 恢复，用另两个原训练视角推进至 CP3|[本地源包](../../code/bw1000/training-sdxl-ratchet-cp1-to3-v1/HANDOFF.md) 已过真实源接口检查。核旧步骤账务、宿主入口、CP1 与只读资产挂载及实际卡。|
|Z-Image Style18，`f13r2n07` 单卡|保持原 12 行与名义 25 步，对齐连续与 CP10 恢复臂的第 16/17 步|按 [首差证据](../../results/bw1000/2026-11-30/zimage-style18-step16-17-original-boundary.json) [配对采集源码](../../code/bw1000/training-zimage-style18-step16-17-native-paired-v1/HANDOFF.md) 已通过本机检查。绑定两个同物理卡的独立宿主入口，再验目标运行包与实际卡。|

后备 LLaVA `f13r3n14` 八卡，先做 [同前缀 EOS 诊断](../../code/bw1000/training-llava-clevr-same-prefix-eos-v1/HANDOFF.md)，证据支持后才冻结新训练。后备 Qwen `f13r1n09` 八卡，沿原 v5 核实旧启动权已撤销或终结后再准备两步真实更新。十五台用户保留已解除。InfiniOps 的独立保留仍按原表执行。

在现有 dispatch snapshot 和 handoff 之间对账。沿用 training_supply 输出，逐项关联 case、目标端证据摘要、可调用命令、真实数据和权重、正学习率训练步数、检查点出口，以及同一时刻可用的节点和卡。核对两个节点保留表、活跃句柄和独占关系。共享卡组只能选一个候选。排队、运行、准备、待对账和缺证条目均计零。

每次提交即移出库存并登记原句柄。提交响应不明时，先查同一作业。按 max(0, 5 − 独立可派发数) 公布缺口。计划派发一项时，以六项独立可提交为补货线，批量派发时再加本批消耗。资源不足时保留现有高优先业务派发权限，并同时报告已备妥训练数、实际可派发数和派发后的缺口。每个缺口由 Astra 记录下一动作、执行负责人和证据位置，补齐后经现有准入检查重新计数。
