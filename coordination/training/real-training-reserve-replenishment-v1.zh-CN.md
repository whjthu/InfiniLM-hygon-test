# 真实训练储备补位计划

## 2026-12-01 17:42 储备补位与执行交接

上一批 SDXL 和 MiniCPM 已出库。登记后继后，共 70 条训练记录，53 条终态、15 条待准备、2 条待对账。已核验未提交 0/5，当轮可派发 0/5。当前缺口在可调用的完整训练包、目标端前提和原请求对账。总卡数和保底计算单列。

| 准备顺序 | 独立训练与产物 | 先完成的动作 |
| --- | --- | --- |
| 1 | Gemma VizWiz，八卡续训第 5 步，产出 CP5 | Sol 从原 .6072 固定八个 rank 各四个微批，复用 .6412 已核的 CP4，核当轮交接。 |
| 2 | HunyuanVideo，单卡两臂各续训第 23–25 步，产出两份 CP25 | 本机包和原缓存、两份 CP22 摘要已核，补生产包发布、目标安装及设备准入。家族互斥仍待独立证明。 |
| 3 | HY Motion，单卡检查 B10 第 2 步学习率，产出单独 CP2 | 先验证两臂共用 B11 骨架和朝向评分，B11 记开发集。 |
| 4 | VGGT，单卡两臂第 11 步，产出两份 CP11 | 对照历史成功运行时和原输入定位视觉卷积故障，再锁单变量。 |
| 5 | LLaVA CLEVR，八卡两次正学习率更新，产出 CP2 | 先用同前缀的监督和实际生成证据定位 EOS，再冻结明确修正。 |

InternVL 和 Qwen 两条后备继续关闭首微批证据和原启动权缺口。[目标源资产证据](../../results/bw1000/2026-12-01/training-reserve-hunyuan-cp25-original-input-pins.json)

专职 Astra 依据台账准备顺序维护这五条和两条后备。Sol 可并行补齐包与目标静态前提，放置保持为候选，根协调者在当轮独立查设备并提交。每次准入变化、提交或归档，沿现有 640 巡检重算储备。计划一次消费 k 项时，按 5+k 准备后继。已经满足条件的高优先级训练直接出库，接手补位记录缺口。只有具备实际优化器更新、明确产物、完整启动入口、目标前提和独立提交权的未提交训练才进入储备。

## 2026-12-01 MiniCPM 八卡续训终态

新生产包 `244bf2cd` 的目标预检独立通过，原保底 .6534 受控正常归还。真实八卡 .6542 的 32 次前向和一次 `6e-5` AdamW 更新已核，八 rank 返回一致。子训练进程正常返回，但外层误用整段续训判据，原八卡范围保留 FAILED 1:0。独立 .6543 清场通过。CP4 目录有 17 件，Sol 准备只读独立加载原件。台账为 53 终态、13 待准备、2 待对账，储备仍 0/5。HunyuanVideo 和 HY Motion 是两条下一候选。 [MiniCPM 实际终态](../../results/bw1000/2026-12-01/training-minicpm-cp4-native-6542-real-update-post-and-completion-gate-failure.json)

SDXL 节点已由新的可中断保底 .3763 接棒，八卡均有实际计算计数增长，节点短窗驱动读数均值 97.625%。该结果随 `6cacc7bb` 归档。后续批次保留原 59 台的时间和编号证据，按同一父作业和资源组划成 45 个候选分片。原 MiniCPM 节点计划中的 .6534 已被业务切换消费，禁止按旧日历补位。 [SDXL 节点回填归档](../../results/bw1000/2026-12-01/training80-sdxl-original3760-to3763-eight-dcu-standby-refill.json)

## 2026-12-01 SDXL CP4 训练与读回完成

生产包 `6b48e56f` 已发布。单卡 .3759 完成一次正学习率更新，.3760 独立清场，零卡 .3761 独立加载并核验 CP4 四件。该项目已出库并归档，领域效果待留出评测。台账现为 52 终态、14 待准备、2 待对账，可立即派发储备仍为 0/5。Sol 已接 MiniCPM 半率 CP3→4 单臂的下一包，Astra 正推进 HunyuanVideo CP22→25 及其他独立后继。 [真实更新与独立读回](../../results/bw1000/2026-12-01/training-sdxl-cp4-native-original3759-and-3761-independent-readback.json)

## 2026-12-01 15:43 任务储备接力

专职 Astra 继续维护真实训练储备。台账 68 项训练中，51 项已终结，15 项待准备，2 项待对账，已核验未提交与当前可派发均为 0/5。常规定时巡检沿用同一负责人，提交和归档后重算。预计派发 `k` 项时按 `5 + k` 提前补货。如有高优先级训练先通过准入，立即提交并补足实际缺口。

本轮增加一组优先复用已完成真实更新并独立读回检查点的候选。六条主线为 SDXL、InternVL GQA56、MiniCPM、HunyuanVideo、Gemma VizWiz 和 HY Motion，LLaVA 与 Qwen 后备。短程候选均需冻结真实数据和权重、正学习率更新、独立检查点出口及所属节点。报告分别统计待准备、目标已验证、等待设备交接和当前可派发，派发即出库。诊断与零卡检查单列。 [Astra 交接单](../../local-only/training-reserve-dedicated-fast-lane-20261201.md)

- SDXL 单卡 CP3→CP4 已交 Sol 制作生产入口和读回器。现场 `1194900/f13r3n03` 在 15:40 无编号步骤。15:43 核实新范围目录与相应四个账务标签均无旧记录，原 `.3755` 连续性结果和 5,056 字节采样器状态摘要相符。15:47 在目标端复算了 CP3 四件，原生产包清单和结果摘要相符。待新包绑定和当前设备准入。 [CP3 只读收据](../../local-only/sdxl-cp4-production-CP3-original-pins-661e3f635ddc4c8facb077fb13c4a5a9.json)
- MiniCPM 原 `.5746` 的八个 rank 已取到第 4 步对应四条输入记录的摘要。原记账保留第 4 步，存档只有步号和状态，八个 rank 均无独立第 4 步优化器调用与返回文件。原数据可用于绑定恢复输入，原率参数更新配对仍需相应证据。
- 15:40 控制器显示 Gemma、MiniCPM、VGGT 和 LLaVA 候选节点各有一个八卡编号步骤。准备期间保留在跑作业，真实训练通过静态准入后再核实是否属于可交接的本项目保底范围。Qwen 与 InternVL 继续对账原请求。 [现场控制器收据](../../local-only/training-reserve-numbered-placement-33637925ffdd4f51b2fa3c06b7c350a8.json) · [目标资产及八 rank 只读收据](../../local-only/training-reserve-sdxl-namespace-and-minicpm-step4-3db288abf9b446efaa633529baf503c9.json)

## 2026-12-01 原 .6417 出库后的储备

HunyuanVideo 在 f13r3n13 完成两次实际 Muon 更新，原 .6417 为 107 秒，.6418 独立清场通过。零卡 .6439 独立读回两份 CP22。设备恢复和领域效果另行验收。台账现有训练 68 项，51 项终态、15 项待准备、2 项待对账。未提交就绪和可立即派发均为 0/5。[本地终态归档](../../results/bw1000/2026-12-01/training-hunyuanvideo-cp22-original6439-independent-two-checkpoint-readback.json)

| 优先 | 独立候选 | 下一项准入证据 |
|---|---|---|
| 1 | LLaVA CLEVR，f13r3n14 八卡 | 目标原位复算证实 .5798 图片在 .5840 的 64 行恰好出现一次，实际 193647 字节、图像及审计摘要均吻合。同前缀诊断 worker 已核原发布 24571788。原诊断 owner 固定 f13r1n14，该处仍有 InternVL 原范围保留。为诊断核无冲突节点及调用映射。证据支持修正后冻结两次正学习率更新及 CP2 读回。 |
| 2 | InternVL，f13r1n14 八卡 | 取 A100 八个 rank 的首微批字段并对照 HIP，先对账原范围，再准备两次正学习率更新。 |
| 3 | SDXL ratchet，f13r3n03 单卡 | 独立零卡 .3755 三臂复核通过。只恢复私有采样器状态即与连续名义参考 view-00 的五字段全相同，未改仍为 view-02。下一步冻结真实设备恢复、同批校验、一次正学习率更新及四件 CP4 独读。 |
| 4 | VGGT，f13r1n01 单卡 | 确认原输入卷积的 dtype、shape、stride、库和缓存，单卡定位后准备两臂 CP11。 |
| 5 | MiniCPM OFF，f13r1n19 八卡 | 原连续 .5746 确实覆盖第 4 步。本地八 rank 细目只保存到第 3 步，先查原第 4 步逐 rank 日志，再绑定恢复输入与学习率。 |

后备为 Qwen TextVQA（f13r1n09，原 v5 待对账）和 Gemma VizWiz（f13r1n12，CP4 已读回，第 5 步训练包待准备）。两项均计零。七条候选对应七个不同的候选节点，当前设备准入须逐项实查。Astra 负责维持并刷新库存，Sol 补齐入口，根协调者负责目标核验与派发。计划一次提交 k 项时，按提交前至少 5+k 项准备，提交后即出库和补货。

## 2026-12-01 北京时间 07:58 后的补位

Gemma VizWiz 原 .6409 已完成八卡 CP3 恢复和第 4 步更新。原 .6411 独立清场，.6412 在新进程读回 17 个 CP4 文件和八 rank 证据。该候选已从储备消费，训练用例验收和领域提升仍需各自的评测。当前台账 67 项训练，50 项终态、15 项待准备、2 项待对账，经核验未提交及可立即派发均为 0/5。[实训与独立读回](../../results/bw1000/2026-12-01/training-reserve-gemma6409-cp4-independent6412-and-successors.json)

| 顺序 | 训练及下一出口 | 当前派发缺口 |
|---|---|---|
| 1 | HunyuanVideo 双 CP21 各做一次第 22 步 Muon 更新，分别读回 CP22。 | 38 件包已在目标端核实，.6410 完成挂载检查。补同镜像实际单卡选择、当轮完整物理准入以及一次性启动权。 |
| 2 | SDXL ratchet 用原三视图、1e-4 的学习率推进到第 4 步，读回 CP4。 | CP3 四件与镜像 Accelerate 已复算。Sol 分别核连续路径和新进程恢复后的第二轮首张图及增强，匹配后封包。 |
| 3 | InternVL 原八卡训练完成首两步，核正学习率更新。 | 按原 A100 与 HIP 八 rank 首微批字段定位输入差异，修复后重核放置。 |
| 4 | VGGT 从 CP10 做第 11 步原率与半率对照，各读回 CP11。 | 原 .6379 视觉 patch 卷积报 MIOpen 错误。先执行同输入单卷积，定位后冻结修复范围。 |
| 5 | LLaVA CLEVR 在证据支持 EOS 标签修正后做两次正学习率更新，读回 CP2。 | 先验证原图唯一性与同前缀的监督和生成边界，再冻结训练视图。 |

后备为 MiniCPM Open Food Facts 从半率 CP3 恢复到第 4 步，以及 Gemma USGS 的独立续训。Qwen TextVQA 继续按原 v5 启动权对账。专职 Astra 维护补位顺序和每项的下一动作，Sol 补齐入口，根协调者核验并提交。沿现有算力巡检及认领、提交、归档事件触发。拟提交 k 项时以 5+k 项为补货线，提交即扣减并在同轮补位。分别报告包已部署、经核验未提交、等待已核实保底交接、可立即派发。只有已就绪训练且有当前独立放置才计可派发。

## 2026-12-01 当前补位顺序

专职 Astra（`/root/astra_training_reserve_planner`）管理真实训练库存。当前 65 条训练记录中，49 条终态、14 条待补前提、2 条待原请求对账，可立即提交为 0/5。Gemma .6375 和 VGGT .6379 已实际派发、失败并独立清场，各保留原训练分母。两台节点已恢复保底，16 卡在约 10 秒内逐卡确认计算计数增加。 [原训练终态](../../results/bw1000/2026-12-01/training-gemma6375-vggt6379-original-terminal-and-clean-post.json) · [两台复填实测](../../results/bw1000/2026-12-01/training-6375-6379-post-refill-16-compute.json)

报告采用台账的 `reserve_preparation_order`。Astra 在现有算力巡检及每次入库、实际提交、归档后，根据 `dispatchable_shortfall` 和 `verified_waiting_by_dispatch_state` 分别安排补包与清理资源阻塞。按批次拟提交数量 (k) 将补货线设为 (5+k)；高优先级作业可先提交，随后即时扣减并记录缺口。Sol 实现训练包，根协调者完成目标核验、资源准入和一次性启动。提交结果未知的条目立即移入原请求对账。

|顺序|真实训练和准备动作|
|---|---|
|1 Gemma VizWiz|原 .6375 在第一个前向前拒绝 Swift RNG 包装方法。验证实际 SwiftMixin 和 Trainer 的两层绑定，同镜像零卡通过后以新业务身份恢复原 CP3；沿用已冻结的 32 个输入槽并独立读回 CP4。|
|2 VGGT|原 .6379 两臂均在视觉 patch 卷积失败。先用原输入获取实际 dtype、shape、stride、设备及 MIOpen 提供者，单卡定位故障。待隔离变量后才冻结两臂训练。|
|3 HunyuanVideo|从已独立验证的两份 CP21 各运行一次第 22 步，读取原 .6311 stdout 证据。两臂均用 `1e-5`，第二臂更新前严格核同输入和 RNG。guest 和 CP22 reader 已通过本机检查，待接宿主与现场准入。|
|4 InternVL|用 A100 八 rank 首微批元数据定位 HIP 的输入指纹差异，并据此准备原八卡训练入口。原放置先清除待对账持有。|
|5 LLaVA CLEVR|先核 .5798 图像在原 64 行的唯一对应，再做同前缀真实 EOS 诊断。证据支持后冻结新训练视图，完成两次正学习率更新。|

SDXL ratchet 的 CP3 已由独立 CPU 步骤读回。把第 4 步作为后备准备项，先核跨越三视图轮次后的实际增强、数据游标、学习率和 RNG，再决定是否冻结一次真实更新。另保留 Qwen TextVQA 八卡路线，先厘清原 v5 启动权和已有请求。Gemma USGS 与 VizWiz 共用放置时只保留一个派发提议。

HY Motion 单卡 .6352 已完成三次参数更新，CP1 恢复后的 CP2 与连续运行一致。MiniCPM 原八卡 .6329 保留失败终态，一次真实更新后的 CP3 已由 .6355 独立打开全部 17 个文件。两项均已消费。Gemma USGS 暂作 VizWiz 同节点备选。Qwen TextVQA 继续独立对账原启动权。候选放置均须当轮验证，准备阶段计零。[HY Motion 恢复证据](../../results/bw1000/2026-12-01/training-hymotion-b10-6352-exact-cp1-cp2-recovery.json) · [MiniCPM CP3 读回](../../results/bw1000/2026-12-01/training-minicpm-6329-original-cp3-independent-CPU6355.json)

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
