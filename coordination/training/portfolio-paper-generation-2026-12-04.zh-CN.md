# 生成方向论文复现（P11–P20）

10 项分别对应 10 篇 2025–2026 年论文。保持 SDXL Base 1.0、Z-Image-Turbo 6B、HY-Motion 1.0 标准 1.0B、HunyuanVideo 1.5 480p T2V 8.3B 的发布版完整结构。论文使用其他底座、专有数据或不同训练预算时，下面明确为迁移复现，并将论文配置与项目预算分别记录。每项只比较一对预注册的控制与候选，按同源图片、演员、资产、片段或提示组划分，使用冻结验证和独立盲测。本文仅为规划，所有卡数均为每臂预算，未产生训练或评估作业。 [领域训练的数据及证据清单](portfolio-domain-generation-2026-12-04.zh-CN.md)

| 编号 | 论文 | 本项目的单项复现 | 小跑及完整计划（每臂） |
| --- | --- | --- | --- |
| P11 | RDPO，ICCV 2025 | SDXL 逐时间步偏好，用 ΔQ 与劣样本约束 | 8 卡 25 步；64 卡 400 步，批 64 个偏好对 |
| P12 | LogCD，CVPR 2026 | SDXL 局部一致性转全局一致性蒸馏 | 8 卡 128＋32 步；64 卡按论文 12,000＋3,000 步，先核等效批量 |
| P13 | Flow-GRPO，2025 | Z-Image Turbo 用真实 SDE 轨迹做组相对在线 RL | 8 卡 8 组；64 卡 2,000 组，4 条轨迹×8 转移／组 |
| P14 | MixGRPO，2025 | Z-Image Turbo 固定步数下的 ODE/SDE 混合滑窗 | 8 卡 25 更新；64 卡 200 更新，每更新 8 组、每组 4 条×8 转移 |
| P15 | REPA-E，ICCV 2025 | Z-Image Turbo 将表征对齐梯度传至原尺寸 VAE | 8 卡 25 步；64 卡 320 步，批 64 张 |
| P16 | HY-Motion 1.0 技术报告，2025 | SMPL-H 高质量动作清洗用于原 FM 精调 | 8 卡 25 步；32 卡 240 步，批 32 条动作 |
| P17 | MotionRFT，2026 | HY-Motion 1.0 逐步奖励更新，解开递归反传 | 8 卡 8 组；32 卡 2,000 组，4 条轨迹×4 步／组 |
| P18 | HunyuanVideo 1.5 技术报告，2025 | HunyuanVideo 1.5 全层 Selective and Sliding Tile Attention 适配 | 8/16 卡 25 步；64 卡 240 步，批 64 条 480p 片段 |
| P19 | DanceGRPO，2025 | HunyuanVideo 1.5 完整采样轨迹上的随机时间步反传 | 8 卡 8 组；64 卡 2,000 组，4 条轨迹×16 转移／组 |
| P20 | VideoREPA，2025 | HunyuanVideo 1.5 帧内与跨帧关系蒸馏 | 8 卡 25 步；64 卡 192 步，批 64 条 480p 片段 |

## SDXL Base 1.0

### P11 · RDPO 的逐步偏好估计与劣样本约束

- **复现机制。** 在同一个状态、提示和 timestep 采两个合法随机后继。按论文逐步奖励用相邻时间状态的价值差排序，并在 DPO 目标中约束输样本相对参考模型的条件似然。A 用官方实现的 TailorPO-G 比较实现；B 用 RDPO。A/B 共享发布版 SDXL 全部权重、更新范围、随机种子、按预算固定的分支集合、奖励模型和冻结参考。保留逐步胜负翻转、相同提示和分支初态的实际轨迹。此项改变偏好算法，DG01 改的是人工可解释计数图注。 [ICCV 2025 论文](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_Rethinking_DPO-style_Diffusion_Aligning_Frameworks_ICCV_2025_paper.html) · [论文作者代码](https://github.com/yushuiwx/RDPO)
- **输入与剂量。** 已准入 COCO4000 可供冻结场景提示，原 96 条 SDXL 计数计划及四类教育流程图留出不进入训练。新增 4,096 个独立训练提示、256 个开发和 512 个盲评提示。真实同状态后继、逐步奖励、参考概率以及人评协议均未生产。8 卡先 25 步，其中首步核相同噪声、ΔQ、劣样本比率与真实 LoRA 梯度。全配 64 卡×400 步×64 对为 25,600 次偏好对曝光，记录实际换代重采次数，每 100 步存完整策略、参考身份和游标。 [已冻结 SDXL 渲染与评估口径](../tasks/eval-sdxl-count-cp80-96-4214-4343-v1.json)
- **独立指标。** 512 条同种子盲评报告偏好胜率、并列和缺失；候选对 A 的严格胜差至少 +5 个百分点、提示组配对区间下界大于 0。另报留出劣样本似然升高占比、GenEval/CLIP 及样本多样性；忽略损失下降但人评未改善的结果。下一段实现是加入随机分支记录和按 timestep 计算的 loss，不改通用恢复入口。 [原 SDXL DDP 入口](../../tools/sdxl_long_training/launch.py)

### P12 · LogCD 的局部到全局一致性蒸馏

- **复现机制。** 同一个完整 SDXL Base 1.0 教师与学生底座，学生只更新 rank64 LoRA，教师保持冻结。两臂先做相同局部区间一致性阶段；A 从共同 CP 继续局部一致性，B 切到论文全局一致性，等训练更新数、种子、教师前向预算和生成评价。用论文的 8 个时间段、教师短轨迹、局部与全局目标，分开保存全局阶段的对抗／DMD 项及潜空间 LPIPS 版本。2、3、4 步是采样步数，UNet 尺寸全程固定。 [CVPR 2026 论文与完整 PDF](https://openaccess.thecvf.com/content/CVPR2026/html/Xie_LogCD_Local-to-global_Consistency_Distillation_for_Few-step_Image_Generation_CVPR_2026_paper.html)
- **输入与剂量。** 教师生成的潜空间轨迹作训练数据，可从已许可的原 COCO4000 文字列表和自制提示出发，目标至少 4,096 个独立训练提示；原盲测与计划中的官方 COCO 验证提示不进入轨迹生成。现场已有原 18 文件 SDXL 权重及 512 图文训练证据，缺教师轨迹、原论文对抗分支、DMD 路径和潜 LPIPS 冻结。8 卡先 128 局部＋32 全局更新并核对等预算控制的两段切换；完整目标采用论文 SDXL 的 12,000 局部＋3,000 全局，64 卡先从作者配置核对实际有效批量，按原批等效更新和采样成本计账。新 LogCD 1024 评测配方先验证完整尺寸和实际占用；512 用于调试时单列。 [项目原 SDXL 18 文件和训练证据](../../results/bw1000/2026-12-03/sdxl4368-min-snr80-native-submission.json)
- **独立指标。** 同提示和种子分别报 2／3／4 步、原 25 步教师的图文 CLIP、GenEval、FID 和每张图完整采样墙钟；2–4 步各自比较 A/B，3 步 CLIP 相对教师退化≤2%且记录盲评退化。小样本 FID 与正式固定 5,000 张口径分开。下一编码为冻结教师算子、缓存按时间段完整存证、全局阶段带训练态重启回归。 [原 SDXL 权重持久化入口](../../tools/sdxl_long_training/checkpoint.py)

## Z-Image-Turbo

三个候选共用原 6B 的 DiffSynth Differential LoRA 路径。保留原 240 个预置融合目标及 `to_q/to_k/to_v/to_out.0/w1/w2/w3` 的既有可训练范围。原生 Style18 的同一 PCI 连续 25 步和恢复 15 步只提供工程恢复证据。新 RL 与表征路径逐项核真实梯度、状态及 DDP，再扩大。 [原生循环](../../code/bw1000/training-zimage-style18-native25-resume20-v3/training_loop.py) · [检查点原件](../../results/bw1000/2026-12-01/training-zimage-style18-same-pci-25-and-15-updates-exact-CP25.json)

### P13 · Flow-GRPO 的 ODE→SDE 概率转换

- **复现机制。** 保留完整 Turbo 底座，将论文的 ODE→SDE 迁移到原 Flow scheduler，并核每步采样方差及实际高斯转移密度。候选用组相对 advantage、裁剪比率和冻结参考 KL；A 用同阶段同预算生成轨迹，按相同奖励选择赢家作再训练对照。两个臂在相同初始策略、奖励源、提示和预算下分开重采样，初始一组共同轨迹可逐元素对账。训练采样步数若使用 reduction，双方一致，推理仍按冻结的原 Turbo 口径。 [Flow-GRPO 原文](https://arxiv.org/abs/2505.05470)
- **输入与剂量。** 原 COCO20 和 Style18 仅是完整模型的训练输入证据；4,000 条原 COCO4000 许可提示可供抽取互斥的测试型图文主题。目标 2,000 个训练提示组、256 开发及 512 盲测，先关注颜色、空间与双物体属性组合，避免与 DG01 已冻结计数集重叠。8 卡先 8 组，每组 4 条×8 次有效随机转移，至少两次真实策略更新。64 卡 2,000 组＝8,000 条 rollout、64,000 次随机转移；8 组/更新为 250 个更新，零方差组及失败保全分母。此是真实模型前提下的小规模迁移剂量。 [原生成训练和数据接入范围](domain-longrun-generation-queue-v2.json)
- **独立指标。** 固定 GenEval 非计数子任务和两人盲判的属性/颜色绑定准确率，报告与选优对照的配对差；要求 ≥5 个百分点且 CLIP/多样性不相对退化超过 2%。下一段实现是写通用 `transition/old_logprob/replay_logprob` 接口、同 seed 复算器，先验证相同策略 ratio 接近 1；确定性 ODE 状态不填高斯概率。只用已核的原图生成器与实际奖励，缓存生成失败可追踪。

### P14 · MixGRPO 的移动随机窗口

- **复现机制。** A 对照固定总步数的全 SDE 策略更新；B 用论文的窗口内 SDE、窗口外 ODE，仅对窗口内实际随机转移反传。先以 `w=4`、每 25 次更新移动 1 步，边界及末段策略按冻结配置；A/B 总采样步数、提示组、每组视频或图像数、奖励、优化器更新数一致。此项比较采样窗口与训练支出，用 P13 的完成全 SDE 配方作为可复用控制，核心变量不同于只比较有无在线 RL 的 P13。 [MixGRPO 原文](https://arxiv.org/abs/2507.21802) · [官方实现](https://github.com/Tencent-Hunyuan/MixGRPO)
- **输入与剂量。** 同 P13 的已准入备选输入，但实际选择与固定独立评估提前冻结。新首段 8 卡 25 次更新，检查窗口内外时序、旧概率只来自窗口内和实际采样次数。64 卡 200 更新，8 组/更新、4 条/组、8 次采样/条，共 6,400 张 rollout、51,200 次总采样步，两臂等预算下候选最多记录 25,600 次有效 SDE 转移。若使用已有 P13 轨迹作为控臂，只取同配置及确切 1,600 组这一段；若状态和训练剂量对不上则重建同口径控制。
- **独立指标。** 统一完成率、配对质量与单位有效 rollout 的总墙钟，含轨迹读写、生成、奖励和优化器；质量退化不超预置 2% 且吞吐至少提升 15%才晋级。下一段代码是实现窗口移动的检查点字段及 ODE/SDE 的真实分母，绑定稳定态记录。Flash 高阶求解器作为独立后续候选。

### P15 · REPA-E 的 VAE 梯度路由

- **复现机制。** 对原 Z-Image VAE 与 DiT 保持张量尺寸。A 使用普通 REPA 对齐，冻结原 VAE；B 允许固定 DINOv2 的 patch 对齐和 VAE 重建正则更新原 VAE 的 LoRA，扩散/flow 主损失对 VAE stop-gradient，两臂保持原 6B 主干和同回归输入。实现论文的运行均值/方差归一与 VAE 的重建、LPIPS、KL、GAN 正则；按明确的 LoRA 更新范围定义迁移版本。该对照改变特征及 VAE 梯度，不添加 DG04 的编号图注或 DG05 的震情数据条件。 [REPA-E 原文 §3.2](https://arxiv.org/html/2504.10483v3) · [官方代码](https://github.com/End2End-Diffusion/REPA-E)
- **输入与剂量。** 已有 COCO4000 图像和 Style18 真 loader 证据，训练语料至少 4,000 个许可合格独立图，另选 256 开发与 256 盲测；冻结 DINOv2 来源、特征对齐层及真实 VAE 缓存。VAE 更新阶段 photo latent 不可复用旧缓存当作当前编码。8 卡先真实核每一路梯度并完成 25 更新，要证明 flow-only 反传在 VAE 处为零；64 卡 320 步×64＝20,480 图曝光，分开记录 VAE 及 DiT 状态和正则支出。论文公开结果来自 SiT 与 ImageNet，本项裁剪预算独立。 [原实际图像预处理说明](long-train-gen.zh-CN.md)
- **独立指标。** 相同预算的重建 LPIPS、rFID 与生成 gFID 的趋势，报告相同规模样本下的配对结构分与 CLIP；gFID 至少相对降 5%且重建 LPIPS 不劣 2%才推进，样本数不足不与论文 50k FID 比。下一实现是先做 patch 索引对齐与两 optimizer 状态恢复，再把重建正则和投影加入训练适配器。

## HY-Motion 1.0 标准版

两项固定 1.0B、128 帧、201 维、原缓存文本与 `qkv/proj/fc1/fc2` rank4/α8 LoRA。ACCAD 已解析三份 BVH 中 299 条，67／18 是 128 帧训练与开发候选，B10 仅有短试训原生缓存。B11 只提供一次两臂真实评估，半学习率方向及接触部分变差，因此仍用原既定学习率做同预算控制。 [ACCAD 清点](../../results/bw1000/2026-11-24/training-hymotion-accad-public-locomotion-128frame-inventory.json) · [B11 真实对照](../../results/bw1000/2026-12-02/training-hymotion-7187-b11-real-paired-evaluation.json)

### P16 · 原技术报告的动作清洗与统一骨架

- **复现机制。** 单独复现报告的“全轨迹清洗后精调”消融。先把两臂合法数据同样重定向为原中性 SMPL-H、统一 30fps、Y 向上、起点归零及初始朝向正 Z。A 从去重后的可用池中按相同演员、动作种类和时长取样；B 进一步按报告剔除异常姿态、位移／关节速率离群与静止/明显脚滑，按同层分布补齐训练曝光。两臂使用相同图注、原 FM 与 LR，排除降低学习率的混杂因素。这里改变训练池质量，DG06 改指令，DG07 改损失。 [HY-Motion 技术报告 §2.1、§4.2](https://arxiv.org/html/2512.23464v1)
- **输入与剂量。** 先用 ACCAD 已解析候选和原 C3D 坐标校准形成带理由的质量审计，扩为 2,400 个可溯源的独立窗口及至少 240／240 演员留出的开发和盲测窗口；这些目标还未生成 201 维文本/cache。8 卡 25 步并做原生恢复，32 卡 240 步×32＝7,680 曝光；比较前用匹配分层核两臂动作跨度与时间长度，未过筛选的数据不替换成同动作近重复。 [原 128 帧坐标审计](../../tools/audit_hymotion_accad_source_fk.py) · [B10 原生 worker](../../code/bw1000/training-hymotion-b10-first-update-v1/worker.py)
- **独立指标。** 不参与训练筛选的演员上，采用 R@1、MotionFD、站立滑移、静止错误和高频抖动。候选至少将预注册物理错误率相对降低 10%，R@1 不退超过 2 个百分点；原存量过小时只报告工程试验。下一代码是生成清洗理由账本、坐标同一性和跨 actor 分组的统一 adapter 参数，不改原模型状态格式。

### P17 · MotionRFT 的 EasyTune 逐步强化微调

- **复现机制。** 固定同一个多表示 MotionReward，沿用文本与动作奖励各 0.5 的项目参考。A 在完整四步去噪轨迹上递归反传，使用预先通过数值对照的 checkpoint 重算；B 使用论文 EasyTune 在去噪步骤上分解、切断跨步递归依赖、分别优化。两臂保持同提示同初始噪声、同目标奖励、LoRA 初始状态与相同实际优化器步。A 显存不够时报告无法同拓扑比较，不能把只跑 B 当作提速证明。 [MotionRFT 原文](https://arxiv.org/abs/2603.27185) · [官方 HY-Motion 适配](https://github.com/Xiaofeng-Tan/MotionRFT)
- **输入与剂量。** 以已知 128 帧 ACCAD 真输入及冻结动作提示作小验证，扩到 2,000 个训练提示组和 256 未见演员/动作组合的盲测组。MotionReward 权重、真正输出来回映射和异常值覆盖尚待核。8 卡首个 8 组，4 条 rollout×4 步，核分项奖励、跨步梯度及恢复后的步身份。32 卡 2,000 组＝8,000 条轨迹、32,000 次采样转移；8 组/更新 250 次更新。此项是可控剂量的原体量 HY 迁移，不引用论文收益充当实测。 [原任务与奖励范围](domain-longrun-generation-queue-v2.json)
- **独立指标。** 同预算比较实际峰值显存、每个可用 rollout 总墙钟及训练后 R@1、MotionFD、独立人工动作自然性。峰值内存下降至少 15%，两项模型主指标其中一项改善且另一项不越退化线，才推进到生产。下一实现是 `step_reward/step_backward` 与 A/B 的阶段一致、原始文本及动作奖励可重算。避免用 B11 离线评分代替策略更新。 [B11 原开发评分](../../tools/score_hymotion_accad_b11_development.py)

## HunyuanVideo 1.5 480p T2V

全程保留原 8.3B Transformer 和 480p 848×480、VAE 与文本条件。利用已通过 DP2 冷恢复的原 `img_attn_q/img_attn_v` rank4/α8 与现有优化器固定配置，三项各自变更注意力、RL 时间步掩码和特征对齐。已有 M39 8 条训练候选+2 条开发短片、2 条 9 帧真实原生 VAE latent；原 DP2 数值与 checkpoint 仅供流程定位。每项先测 33 帧完整模型开销，完整阶段再冻 81/121 帧、卡数及相同全局批。 [DP2 工程恢复](../../results/bw1000/2026-11-23/training-hunyuanvideo-dp2-live-original1612-terminal-recovery-and-standby.json) · [实际两条视频缓存](../../results/bw1000/2026-12-02/training-hunyuanvideo-m39-7023-two-polyhaven-latents.json)

### P18 · 官方 SSTA 在 480p 原尺寸骨干的迁移

- **复现机制。** 复现报告的参数无关时空块选择。B 用池化 Q/K 计算块重要性，扣除 K–K 冗余；为每个查询块选 top-k 并与滑动窗口 mask 取并集。在相同全尺寸 teacher 与 480p 输出下，A 训练和推理保持原稠密注意力，B 使用同一模型权重结构的 SSTA 蒸馏分支。先用显式 dense mask 核 ROCm 上的切分、边界块与 softmax 数值，再用实际块稀疏后端测吞吐。仅通过原 dense mask 数值阶段不可报加速。 [技术报告 §3.1、算法 1](https://arxiv.org/html/2511.18870v2)
- **输入与剂量。** 法律许可可追溯的 Poly Haven／ABO 权重外素材提供 2,400／160／160 个 480p 片段目标，当前只有上述短片与小缓存，上线尺度还要 121 帧按真实媒体时序重新编码。8/16 卡完成 25 更新和第 20 步冷恢复；64 卡×240 步×64 片段＝15,360 曝光，固定原 Muon、VAE 和原分辨率。另做 81／121 帧三轮稳定步 profile 与显存成本。 [已有渲染管线](../../tools/render_polyhaven_hunyuan_turntables.py)
- **独立指标。** 同帧数、采样步数对比墙钟、显存、相同硬件核心耗时和留出 Video CLIP/VBench，要求速度相对改善 ≥15%且质量最多退 2%。披露 top-k 实际活跃块占比，避免填充块计入有效处理。下一代码为纯参考块 mask、目标块稀疏适配和 MAC/显存证据输出，原论文 720p 速度不能映射到这项 480p 实验。

### P19 · DanceGRPO 的随机训练时间步抽样

- **复现机制。** DanceGRPO 的原文给出对时间步随机屏蔽的策略；其中抽样消融在 HunyuanVideo-T2I 进行。把它迁移到完整 480p T2V。A/B 均执行同一个完整有随机性的 SDE rollout 和 VQ/MQ 奖励；A 反传全部有效时间步，B 在反传前随机屏蔽约 40%，轨迹、奖励重算、概率与时间序列仍完整存证。与 P14 的 ODE/SDE 时间窗不同，两臂采样运行均保留全部随机转移；只减少进入梯度聚合的步数。 [DanceGRPO 原文 §3.6](https://arxiv.org/html/2505.07818)
- **输入与剂量。** 从可复算的自制 480p 物体/室内动作提示和已获许可的公开视频任务描述中固定 2,000 个训练提示组及 256 盲测组；已生成的两条 VAE latent 只能用于输入检查。奖励权重与 VideoAlign 运行时需实际核对；冻结后每臂 4 rollout×16 有效转移。8 卡 8 组先复算奖励、old/new 概率及随机掩码冷重现；64 卡 2,000 组＝8,000 条 rollout、128,000 次实际转移，8 组/步＝250 更新，记录 B 实际保留反传时步分母。 [原 SAGE 工程组件与恢复证据](../../results/bw1000/2026-11-13/training-hunyuanvideo-sage-resume-device-1103606-56-terminal.json)
- **独立指标。** 首报完整训练墙钟、反传分量、峰值内存和有效更新数，候选每条可用轨迹的总成本预期下降至少 10%，视频质量不相对退 2%。训练奖励 VQ/MQ 单列；以独立盲评、VBench 运动平滑与通用 Video CLIP 防止奖励过拟合。下一段代码是将 `timestep_mask` 绑定固定策略 RNG，并在原 actor/VAE 通信边界复算组优势，丢失视频仍留原分母。

### P20 · VideoREPA 的帧内和跨帧 token 关系

- **复现机制。** A 为原 HunyuanVideo FM LoRA，B 加入 VideoREPA 的 TRD。冻结 VideoMAEv2，从同一有效帧序列提取教师 token，DiT 中间层通过训练投影并按文章原则对齐时空尺寸；同时用帧内、跨帧两类 token 两两余弦关系做 L1，而非逐 token 硬对齐。视频主干输入继续为完整 480p；教师按论文方法可单独低分辨采样全部帧。对齐投影和 teacher 只在训练期使用。此项针对可测物理关系，与 DG08 单品身份、DG10 反光像素误差均不同。 [VideoREPA 原文 §3.3–3.4](https://arxiv.org/html/2505.23656)
- **输入与剂量。** 复用已验证的物体视频渲染和 VAE 媒体链，新增 2,400 条有轨迹/碰撞条件的自制短片以及 160／160 独立组参考。已有转台样例可核编码；当前无物理片段、教师 token 或 TRD 梯度，避免把旧 9 帧视频标为物理训练集。8 卡 25 步核 teacher 插值与分块相似度同完整参考；64 卡 192 步×64 为 12,288 条片段曝光，CPU/加速卡教师缓存成本单独记。 [Poly Haven 渲染入口](../../tools/render_polyhaven_hunyuan_turntables.py)
- **独立指标。** 使用 VideoPhy 与专门留出的支撑、滚动、轻碰撞提示，按相同 prompt/seed 固定物理正确与语义通过率、VBench 和失败比例。物理正确率至少 +5 个百分点，语义率不降超过 2 个百分点。下一实现是按帧／块读取全部有效关系对或冻结的明确子样本，核计时与显存差额。粗采样的试验单列，不冒充论文完整 TRD。 [原多 rank 循环](../../code/bw1000/training-hunyuanvideo-dp2-live25-recovery-v2/worker.py)

## 继续实施的顺序

先独立准备 P11 的同状态分支与 SDXL 偏好数据、P12 的原尺寸教师轨迹、P16 的演员清洗清单、P18 的纯参考 SSTA mask。P13 的同策略概率复算通过后，才复用全 SDE 控制推进 P14。P17、P19 的 RL 入场均要有真实分项奖励、有限梯度、可复算概率（对使用概率更新的方案）和完整更新回执。P15、P20 先验证特征教师身份与 VAE／视频 token 对齐。所有实际执行接现有训练管线，写真实 `global_step`、累计有效样本、loss、显存、最慢 rank 秒数和同批恢复记录；无独立盲测和真实终态的候选不计交付。 [现有训练工作流](../../tools/run_training_flow.py)
