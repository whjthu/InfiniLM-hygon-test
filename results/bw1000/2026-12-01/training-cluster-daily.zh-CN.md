# 2026 年 12 月 1 日集群日报

本次覆盖至北京时间 18:00:55 的调度观测。训练和补位引用当日实际作业底账。

## 资源与算力

两父 Slurm 作业均为 RUNNING，各 40 台、320 张卡，共 80 台、640 张。其中 1 台 8 卡划给 InfiniOps，本项目可调度口径为 79 台、632 张。18:00:55 两父运行中编号步骤的 DCU 分别为 200 和 280，合计 **480/640**。剩余 160 张在这份编号统计中未覆盖，实际空闲、物理持有和设备运行仍按逐节点证据确认。本次回执 SHA256 为 `e319ec28049bac4e4c119853d17b1469492281e8516df1d48ec86c90dee0752f`。

17:14 批量到期后，编号步骤分配一度降到 **320/640**。17:32 已回升到 **464/640**，其中接棒的 52 台、416 张卡逐卡确认计算计数增长。这 416 张卡的异步短样平均驱动忙度 96.14%，采样范围仅限该批。已核 52 台从原 Slurm End 到新 worker 进入的中位数约 445 秒，最长约 604 秒。[首批](training80-first-eight-frozen-wave-64-compute-and-occupancy-drop.json) · [52 台接棒](training80-1732-natural-wave-52-nodes-416-verified-compute.json)

17:58 又有四台、32 张卡全部确认两点 BF16 计算计数增长。两个旧控制步骤因子命令超时失败，实际没有创建任何 GPU 子步骤或 GPU 阶段目录。走备用控制节点核验并分配新请求后，原四个自然结束步骤均完成接棒。四台从原 Slurm End 到新 worker 进入约 315–2,126 秒，两台控制超时拉长了交接。另两台原步骤 .6531 和 .6538 在日报末次观察仍运行，预计约 18:05 到期，按原终态逐台接棒。[四台接棒和原失败](training80-1758-four-late-standby-32-verified-and-480-numbered.json)

今天暂无一小时全 640 卡同步驱动忙度。保底卡数已单列，全池的真实业务卡数、连续空闲卡时和本日小时均值未测全。最近一份已完成小时记录来自 11 月 30 日的项目 632 卡，均值 42.13%，有效 2,275,200 卡秒。[上一小时原件](../2026-11-30/training79-driver-hour-632-cards-original-terminal.json)

## 训练与产物

| 工作 | 当天验证 | 后续验收 |
| --- | --- | --- |
| Gemma VizWiz | 八卡 .6409 从 CP3 恢复并完成第 4 步，.6411 独立清场，.6412 核验 CP4 的 17 件和八 rank 证据。 | 第 5 步的目标端输入冻结器、18 件训练 guest 和读回器本机通过四项检查，生产 keeper、目标挂载和准入待验。领域留出评测仍待完成。[原件](training-reserve-gemma6409-cp4-independent6412-and-successors.json) |
| SDXL ratchet | .3759 使用原增强流完成一步 AdamW，1,120 个可训练张量发生变化。.3760 独立清场，.3761 在零卡新进程读回 CP4 四件。 | CP4 可独立读回。留出效果及整段同输入设备恢复待验。[原件](training-sdxl-cp4-native-original3759-and-3761-independent-readback.json) |
| HunyuanVideo | .6417 从两个 CP21 各做一次真实 Muon 更新，.6418 独立清场，.6439 独立加载两份 CP22。新候选的实际训练缓存及两份 CP22 摘要均通过目标原位核对。 | 第 23–25 步双臂续训待安装和设备交接，留出集商品家族互斥待核。[读回](training-hunyuanvideo-cp22-original6439-independent-two-checkpoint-readback.json) · [目标资产](training-reserve-hunyuan-cp25-original-input-pins.json) |
| HY Motion | .6352 完成三次实际更新，在新进程恢复 CP1 后复现连续 CP2。 | 后续候选将改变第 2 步学习率，先验证共用留出开发评分入口。[原件](training-hymotion-b10-6352-exact-cp1-cp2-recovery.json) |
| MiniCPM | 八卡 .6542 完成 32 次实际前向及一步 AdamW，八个 rank 一致。末尾校验将单步范围判为失败，原作业 FAILED 1:0，.6543 独立清场。 | CP4 已产生 17 件。原作业终态保留。第二版独立读回的本地源码及核验资料发送被自动审批拦截，因该具体 SCNet 出站载荷仍需授权。[原件](training-minicpm-cp4-native-6542-real-update-post-and-completion-gate-failure.json) |

上述四条已独立读回的检查点可用于接续工程。领域模型正式交付仍为 **0/50**，覆盖 **0/12** 个底座。业务效果按领域盲测另验，Z-Image 既有 114.86% 同口径工程吞吐仍有待解决的恢复偏差和留出质量验收。HunyuanVideo SFT 和 DP2 单轮工程值约分别为 A100 的 73.09% 和 71.04%，正式三轮待完成。17 项第三阶段验收仍为 **0/17**。[验收矩阵](../../../coordination/training/training-case-acceptance-matrix-v1.json)

## 推理与算子

Kimi、GLM、DeepSeek 本轮无新增可验收的在线性能结果。Kimi 已封存的 330 MiB 组件节省伴随暖态延迟上升。GLM 的 TP16 C1 末次已核完整加载及进入请求，后续终态仍待原件。DeepSeek 的 C4 因果消费者源码和 CPU 工程准备尚待设备数值复验。逐用户 decode 严格大于 15 tok/s 的验收仍为 **0/3**。算子已有正式目录内的历史局部对照，本轮无新增采用结果。[项目状态索引](../../../status/bw1000/latest.json)

## 接棒与训练储备

最新台账在 70 个训练记录中登记了 53 个终态、15 个待准备、2 个待原提交对账。独立 READY 和可立即提交均为 **0/5**。专职 Astra 维护五条准备线和两条后备，Sol 开始 Gemma 的 CP5 训练包。HunyuanVideo、HY Motion 的替补节点仍需新鲜准入，VGGT 先定位视觉卷积故障，LLaVA 核 EOS。每次实际派发即从储备扣减，并按拟消费数补齐后继。[训练台账](../../../coordination/training/training80-backlog-v1.json) · [储备方案](../../../coordination/training/real-training-reserve-replenishment-v1.zh-CN.md)
