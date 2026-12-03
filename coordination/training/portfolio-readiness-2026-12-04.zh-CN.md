# 72 项训练的代码、数据与启动条件

更新于 2026-12-04 02:42（北京时间）。这份台账逐项记录真正缺的下一步。公开仓库的完整方案、训练配方和指标可从每行编号跳转。已有的多阶段工作共用原作业号，历史对照无需重跑。

最近一次正式待派发队列读回为空。高性能区两份父分配合计持有 80 台，三倍目标是 **240 台次／1,920 卡次的可接单正式训练**；此前要求的 2,000 卡次保留为更高目标。72 项是项目计划总数，运行中作业、几步验证、评估和导入都不计待派发库存。

## 最近能推进的任务

| 顺序 | 范围 | 代码与数据 | 实测与启动动作 |
|---|---|---|---|
| 1 | 原尺寸 Qwen3-235B-A22B-Instruct-2507，支持核验 16、24、28、32、40 台布局 | BF16 118/118 分片在共享盘，实查所有 36,945 个索引张量头；已有 256 条真实 GSM8K 训练、64 条开发样本用于技术验证。 | `1103606.7525` 在目标容器完成原 94 层、235.09B 参数的空权重构建，实际导入确认缺 Megatron Core 和 mcore-bridge。保留 batch 128，待补海光分片加载、反向和通信。 |
| 2 | Gemma 加权 384 步，8 台 64 卡 | 数据与执行入口已准备，12,000 图不变，只调整 8,974 条监督的损失权重。 | `.7477` 两次更新和 `.7481` 独立重读已完成。全量用途回执未到，原备选 `f12r3n20` 后来被随机训练占用，正式派发重新选 8 台。 |
| 3 | SDXL 计数准确性，两臂各 8 台 64 卡 | 已补逐图归因连接及计数清单导出；6,000/256/256 张 COCO 在盘。 | 零卡作者核验 `1103606.7517` 已启动；覆盖不足按清单追溯。正式两臂各 240 步，数据用途仍待核验。 |
| 4 | Qwen OCR 与问答保持，拟 8 台 64 卡 | 实查旧混合训练里 30,000 条 TextVQA、30,000 条 OCR。教师 CP960 和缓存契约已冻结。 | 6 项 CPU 测试通过。缺真实教师 logits、Swift 正权重接线、新保持性盲集和同配方两步。 |
| 5 | VGGT 最近邻残差补深度，先单卡 32 步到 128 步 | 原版 VGGT，新入口已写；固定 512 训练条、72 开发条。 | 共享盘只读预检通过。旧 DPT 校准的 9 个样本输给 nearest，改用 nearest 起点。新分支需完成单卡更新和恢复。 |
| 6 | Whisper 频带遮挡 | 训练与裸底座、同剂量旧控制、独立语音都已有。 | `1103606.7446` 已结束并确认 CP1250。频带挑战和干净留出的 4 个单卡评估 `1103606.7526–7529` 已运行；以同 512 条语音的配对分数决定是否扩训。 |
| 7 | GLM-5.3 整模 | 数据小批已就绪；共享盘旧权重是 FP8 推理版，缺官方 BF16 权重。 | `1103606.7506` 的 BF16 选键注意力反向通过，训练端仍需 IndexShare、交错 RoPE、MTP 与全尺寸加载。 |
| 8 | DeepSeek 整模 | 三处项目模型目录中存在 V4-Flash；待指定目标检查点。 | 未发现指定的 V4.1 1T；请确认具体型号或共享盘路径。 |

这里真实的卡点集中在数据用途、方法接线和分布式验证。跑通旧配方或找到原始数据，只能复用相应环节。正式长训还必须用新配方和固定数据实际更新、读回并确认可接单。

## 12 项原尺寸随机初始化

| 编号与方案 | 训练代码 | 数据 | 到可启动还差什么 |
|---|---|---|---|
| [S01](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L9) Qwen3-VL 8B | 已有同尺寸图文 LoRA 入口；全参随机训练接线待做 | TextVQA 32,308、HierText 8,826 题可用于起步 | 从完整配置初始化视觉、文本和投影，跑 8 卡更新与恢复 |
| [S02](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L10) Gemma 3 4B | 原尺寸全参 FSDP `1194900.4388` 两次真实更新完成 | 32 张 VizWiz 真实训练图已用；正式图文对齐数据仍需整理 | 8 个权重分片和 8 份 RNG 已确认；下一步异进程恢复后再进入长训 |
| [S03](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L11) InternVL3.5 8B | 原版 HF 视觉入口可复用；未接全参随机初始化 | EuroSAT 16,774 地块及图文问答来源已有 | 构造完整视觉塔、文本、投影，验动态切图和分片恢复 |
| [S04](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L12) LLaVA-OneVision 1.5 8B | 已有图文入口；全参随机与 EOS 边界待验 | 有 HierText/TextVQA；待固定同图和裁剪对 | 补多图区域监督、终止检查与全参更新验证 |
| [S05](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L13) MiniCPM-V 4.6 | 有原图像切片和 LoRA；全参随机入口待接 | 有 TextOCR 3,000 张真值；真实文字图课程待固定 | 随机创建视觉、对齐和语言模块，验证首步覆盖三者 |
| [S06](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L14) SDXL 1.0 | 有 UNet LoRA；随机 VAE 和双编码器训练链待接 | 有 COCO 计数素材、原创图形入口；两路预训练数据未成版 | 先验随机 VAE 重建和图文对齐，再验完整 UNet |
| [S07](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L15) Z-Image-Turbo | 已有原生成运行器；随机原流训练及教师蒸馏待接 | 图像清单与编号方向素材待固定 | 先以原 S3-DiT 完成流训练，再用同项目教师蒸馏 |
| [S08](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L16) HY-Motion 1.0 | 已有 128 帧和 201 维目标入口；随机全链待接 | ACCAD 有原件；统一骨架和表演者留出待做 | 从随机动作和文本模块验证目标、缓存与恢复 |
| [S09](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L17) HunyuanVideo 1.5 | 已有 480p 预训练权重路线；随机 VAE、文本及骨干待接 | 训练需真实连续视频或有轨迹原创演示；尚未冻结 | 补视频重建预训练，保持原分辨率和时序长度 |
| [S10](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L18) TRELLIS.2 | 已规划原 1.3B Shape Flow；随机编码、解码和海光稀疏入口待接 | 原几何和程序化 CAD 可作来源，正式家族留出未固定 | 先完成稀疏编解码和真实整尺寸更新 |
| [S11](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L19) Stable Fast 3D | 有原模型和材质评分；随机整链待接 | 原 8 图只供工程验证；多照明 PBR 训练集未生成 | 生成真值材质数据，验证随机初始化模型与固定视角评估 |
| [S12](portfolio-original-scale-scratch-2026-12-04.zh-CN.md#L20) VGGT-1B | 已用原模型做位姿和深度；全参随机多头入口待接 | TUM 有 8,632 训练对、1,375 开发对 | 补相机、深度、点、轨迹联合训练和独立录制验证 |

## 30 项领域模型后训练 · 视觉语言

| 编号与方案 | 训练代码 | 数据 | 到可启动还差什么 |
|---|---|---|---|
| [D-VLM01](portfolio-domain-vlm-2026-12-04.zh-CN.md#L18) Qwen 文档段落定位 | 原生全量入口已提交 | 8,826 训练、1,688 开发、1,633 盲测已固定 | `1103606.7486` 64 卡运行；结束后评分，决定是否扩大或留用 |
| [D-VLM02](portfolio-domain-vlm-2026-12-04.zh-CN.md#L25) Qwen 街景 OCR 与问答保持 | 已实现教师缓存校验、6 项 CPU 测试通过 | 真实混合清单核实 30,000 TextVQA＋30,000 OCR；CP960 教师已校验 | 导出真 logits、接入 Swift 正权重 KL、固定新盲测，再跑 64 卡技术验证 |
| [D-VLM03](portfolio-domain-vlm-2026-12-04.zh-CN.md#L32) Gemma 降低可答照片误拒 | 64 卡两次真实更新和独立 CP2 读回已通过 | 12,000 图及衍生数据已固定；完整 384 步用途回执未到 | 取得精确加权版本用途批准，并复核 8 个无冲突节点 |
| [D-VLM04](portfolio-domain-vlm-2026-12-04.zh-CN.md#L39) Gemma 跨馆藏分类 | 已有 7 类入口与馆内 128 步训练 | 馆内 879/127/114；馆外独立扩量未固定 | 补跨馆藏与同限选底座对照；旧评估底座 114/114，不重跑旧方案 |
| [D-VLM05](portfolio-domain-vlm-2026-12-04.zh-CN.md#L46) InternVL 双向空间关系 | 有原生图文入口；对称 KL 待接 | GQA 源文件在盘，训练成对标注需扩充 | 构造正反对、固定遮挡/歧义规则，接对称 KL 并真机验证 |
| [D-VLM06](portfolio-domain-vlm-2026-12-04.zh-CN.md#L53) InternVL 地震图表 | 旧 72 条入口未确认更新；单位与数值损失待接 | USGS72 可用于接口调试，独立大样本未冻 | 按事件生成图表标签，接 Huber 辅助目标，实测两步 |
| [D-VLM07](portfolio-domain-vlm-2026-12-04.zh-CN.md#L60) LLaVA 证据约束描述 | 有原生视觉入口；条件化描述和自然终止待验 | 64/16/16 小批已冻结，COCO 全量用途待核 | 固定无 POPE 重叠的字幕，查 EOS、跑全尺寸短验 |
| [D-VLM08](portfolio-domain-vlm-2026-12-04.zh-CN.md#L67) LLaVA 减少幻觉 | DPO 梯度和参考模型缓存未接 | COCO 实例有来源；正负对及 POPE 去重需补 | 先完成证据描述的可靠 SFT，再构建同图高置信偏好对 |
| [D-VLM09](portfolio-domain-vlm-2026-12-04.zh-CN.md#L74) MiniCPM 跨域方向判断 | 已有 8 卡两次实际更新及读回 | 3,996 题成版，完整研究用途批准未到 | 固定正式剂量的用途，复核样本限制与相容布局 |
| [D-VLM10](portfolio-domain-vlm-2026-12-04.zh-CN.md#L81) MiniCPM 八物种识别 | 已有 8 卡试训链；放大版待核 | 现有 2,069/339/293；新观察分组仍需扩量 | 保留按观察者隔离的盲测；为正式放大版单独试跑 |

## 30 项领域模型后训练 · 生成

| 编号与方案 | 训练代码 | 数据 | 到可启动还差什么 |
|---|---|---|---|
| [DG01](portfolio-domain-generation-2026-12-04.zh-CN.md#L22) SDXL 物体数量控制 | 逐图归因连接和 6000 图成对计数导出已实现、本机已验 | 6,000/256/256 已在盘；作者匹配尚未完成 | 零卡 COCO/YFCC 归因 `1103606.7517` 已启动；齐全后两臂各 64 卡、240 步 |
| [DG02](portfolio-domain-generation-2026-12-04.zh-CN.md#L28) SDXL 四色教学图连线 | 有绘制和训练入口；真实配对数据和几何评分待验 | 原创布局需要生成，按模板族隔离 | 复核图形与奖励标签，再做单批更新 |
| [DG03](portfolio-domain-generation-2026-12-04.zh-CN.md#L34) SDXL 单品留白和构图 | 可复用原扩散微调；布局对照待接 | 真实单品需查来源与取景标签 | 按商品族交叉验证，加入裁切与留白或常规 caption 对照 |
| [DG04](portfolio-domain-generation-2026-12-04.zh-CN.md#L44) Z-Image 编号和箭头 | 有原底座入口；编号和方向训练未验 | 原创编号、箭头卡片待批量物化 | 固定分类评分，跑原结构模型更新 |
| [DG05](portfolio-domain-generation-2026-12-04.zh-CN.md#L50) Z-Image 震情教学图 | 有图像生成入口；结构化数值条件未接 | 需独立事件的公开数值与原创渲染 | 按事件留出并对数值与来源做一致性核验 |
| [DG06](portfolio-domain-generation-2026-12-04.zh-CN.md#L60) HY-Motion 急停和左右转向 | 有原动作训练入口；动作标签路径待接 | ACCAD 有原始来源；有效 128 帧片段未冻 | 转换统一骨架，固定转向/急停分层和起止帧 |
| [DG07](portfolio-domain-generation-2026-12-04.zh-CN.md#L66) HY-Motion 减少脚滑 | 有训练入口；接触/脚滑目标待接 | 要有可复算接触真值和独立动作家族 | 先验物理指标，再与同剂量监督对照 |
| [DG08](portfolio-domain-generation-2026-12-04.zh-CN.md#L76) HunyuanVideo 转台单品身份保持 | 有 480p 原入口；对象身份评分待接 | 需同对象、不同视角的原创成组视频 | 按对象和轨迹分组，复验原生缓存与检查点 |
| [DG09](portfolio-domain-generation-2026-12-04.zh-CN.md#L82) HunyuanVideo 控制快慢与方向 | 有 480p 原入口；方向条件与配对指标待接 | 同对象的不同运动参数视频待物化 | 先验证真实运动方向和时间标签，再做同剂量训练对照 |
| [DG10](portfolio-domain-generation-2026-12-04.zh-CN.md#L88) HunyuanVideo 金属反光一致 | 有 480p 原入口；跨帧反光监督未验 | 需要材料和相机光照真值 | 先固定原创材质光照视频与独立材质留出 |

## 30 项领域模型后训练 · 几何

| 编号与方案 | 训练代码 | 数据 | 到可启动还差什么 |
|---|---|---|---|
| [GEO-D01](portfolio-domain-geometry-2026-12-04.zh-CN.md#L24) 十类土地覆盖识别 | 原生 64 卡 EuroSAT 训练已运行过；层级版在跑 | 地理独立 EuroSAT 已固定 | 沿 `1103606.7452` 等终态；取同地块分数后确定提升路线 |
| [GEO-D02](portfolio-domain-geometry-2026-12-04.zh-CN.md#L30) 植被/水体指数估计 | 固定训练中位数和 RGB 岭回归对照已实现；空间解码待接 | 冻结 EuroSAT 16,774/3,069/2,426 图，完全隔离地理分组 | `1103606.7521` 零卡完成，NDBI 地块宏 MAE 下降 51.22%。下一步核对 RGB 与多光谱配准，按冻结开发集比较空间解码，盲测保留 |
| [GEO-D03](portfolio-domain-geometry-2026-12-04.zh-CN.md#L36) 雷达/光学检索 | 双模态检索训练与评分待接 | 有 BigEarthNet 候选；地理配对尚未成版 | 做跨传感器配准与独立地块召回评估 |
| [GEO-D04](portfolio-domain-geometry-2026-12-04.zh-CN.md#L44) VGGT 短基线相对位姿 | 旧训练可读回，但盲评 AUC@30 从 0.241 降到 0.060 | TUM 摄像头轨迹有实际分组 | 冻结录制层面的新对照、延长前先解决泛化退化 |
| [GEO-D05](portfolio-domain-geometry-2026-12-04.zh-CN.md#L50) VGGT 米制深度补全 | 有界 nearest 残差新入口已通过实际只读预检 | 512 训练条、72 开发条已固定，盲测未读取 | 在单卡研究范围验更新与 CP32→128 恢复，之后再定正式剂量 |
| [GEO-D06](portfolio-domain-geometry-2026-12-04.zh-CN.md#L56) 室内相对远近判断 | 现有图文或几何入口可复用；深度到问答未接 | 有 TUM 深度等原件；远近配对和遮挡边界未固化 | 先排歧义，编写自动判断和独立录制分数 |
| [GEO-D07](portfolio-domain-geometry-2026-12-04.zh-CN.md#L64) SF3D 跨照明材质恢复 | 有原材质头；跨光照一致性目标待接 | 已有少量原资产；固定光源与材料真值尚待生成 | 按同物体多灯位构造，保留 LPIPS 和分项材质误差 |
| [GEO-D08](portfolio-domain-geometry-2026-12-04.zh-CN.md#L70) SF3D 工业部件材料边界 | 有原材质推理与像素评分；监督接口未接 | 有公开工业部件候选；真值分割与家族留出待固化 | 加金属/非金属真值，排重后跑原架构 |
| [GEO-D09](portfolio-domain-geometry-2026-12-04.zh-CN.md#L76) TRELLIS.2 遮挡工具补全 | 原 Shape Flow 可复用；遮挡条件和海光稀疏核待验 | 已有公开工具素材；需可复算完整几何 | 制作配对遮挡/完整网格，验原结构缓存和组隔离 |
| [GEO-D10](portfolio-domain-geometry-2026-12-04.zh-CN.md#L82) TRELLIS.2 家具细结构 | 有原 Shape Flow 方案；薄结构监督待接 | 候选家具资产已有，拓扑和家族留出未完成 | 固定细腿、靠背、把手机制，核网格质量和稀疏运行 |

## 30 项论文方法复现 · 视觉语言

| 编号与方案 | 训练代码 | 数据 | 到可启动还差什么 |
|---|---|---|---|
| [P01](portfolio-paper-vlm-2026-12-04.zh-CN.md#L18) Qwen 混合时间标记 | 视频原入口可用；时间标记待接 | 有视频源；时间真值未冻 | 同帧锁定配对时间标记 |
| [P02](portfolio-paper-vlm-2026-12-04.zh-CN.md#L25) InternVL MPO→GSPO | 两阶段衔接待接 | USGS72 只供调试 | 扩独立事件集，验证真实策略更新 |
| [P03](portfolio-paper-vlm-2026-12-04.zh-CN.md#L32) Gemma 教师分布 | 软标签蒸馏与缓存待接 | VizWiz 12,000 有；精确用途待核 | 固定同样本的硬/软教师对照 |
| [P04](portfolio-paper-vlm-2026-12-04.zh-CN.md#L39) LLaVA 概念平衡采样 | 描述入口已在；选样器待接 | 有 COCO 图和实例；发布待核 | 固定组曝光和独立盲测 |
| [P05](portfolio-paper-vlm-2026-12-04.zh-CN.md#L46) MiniCPM Visual-RFT | 科学名奖励和策略更新待接 | GBIF 真实八物种小批已有 | 核奖励、采样、反传 |
| [P06](portfolio-paper-vlm-2026-12-04.zh-CN.md#L53) InternVL 连续 IoU 奖励 | 框输出和连续奖励待接 | 有检测框来源；正式区域任务未冻结 | 固定图组、IoU 与硬标签对照 |
| [P07](portfolio-paper-vlm-2026-12-04.zh-CN.md#L60) MiniCPM AutoSFT | 真错答采集已有；分层与编译待做 | 545 张推理、516 条待复核 | 先核优先 24 条，比较同剂量选样 |
| [P08](portfolio-paper-vlm-2026-12-04.zh-CN.md#L67) Gemma OnceSelect | 监督入口可用；选择器待接 | 有 VizWiz，跨源训练未冻 | 固定原任务保持性和新域输入 |
| [P09](portfolio-paper-vlm-2026-12-04.zh-CN.md#L74) Qwen 计数点位证据 | 点位训练及评分待接 | 有 COCO 实例源，点位题待做 | 冻结只答数字与显式点位配对 |
| [P10](portfolio-paper-vlm-2026-12-04.zh-CN.md#L81) LLaVA 自绘预测框 | 绘框回灌待接 | 检测图源有；迭代留出未固定 | 先验无真值停止规则 |

## 30 项论文方法复现 · 生成

| 编号与方案 | 训练代码 | 数据 | 到可启动还差什么 |
|---|---|---|---|
| [P11](portfolio-paper-generation-2026-12-04.zh-CN.md#L20) SDXL RDPO | 扩散入口可用；逐步偏好待接 | 缺高置信同提示偏好对 | 核方向、权重及 DPO 对照 |
| [P12](portfolio-paper-generation-2026-12-04.zh-CN.md#L26) SDXL LogCD | 局部/全局一致性蒸馏待接 | 有 COCO 与老师；匹配轨迹未物化 | 固定原 UNet 与两阶段输入 |
| [P13](portfolio-paper-generation-2026-12-04.zh-CN.md#L36) Z-Image Flow-GRPO | ODE→SDE 概率和更新待接 | 有图像提示；奖励未锁 | 验概率、采样和真实梯度 |
| [P14](portfolio-paper-generation-2026-12-04.zh-CN.md#L42) Z-Image MixGRPO | 移动随机窗口待接 | 需与 P13 同提示和初始噪声 | 先做等采样成本对照 |
| [P15](portfolio-paper-generation-2026-12-04.zh-CN.md#L48) Z-Image REPA-E | VAE 梯度路由待接 | 有图像；教师表征未绑 | 核冻结与联合更新的参数范围 |
| [P16](portfolio-paper-generation-2026-12-04.zh-CN.md#L58) HY-Motion 统一骨架 | 动作入口已有；归一化待做 | 已有 ACCAD 原片 | 固定同动作家族和接触指标 |
| [P17](portfolio-paper-generation-2026-12-04.zh-CN.md#L64) HY-Motion MotionRFT | EasyTune 目标待接 | 缺独立奖励标签版本 | 先验方向和脚滑奖励 |
| [P18](portfolio-paper-generation-2026-12-04.zh-CN.md#L74) HunyuanVideo SSTA | 有原 480p 入口；稀疏注意力未验 | 现有视频来源可复用，同片段待冻 | 先证参考一致，再比速度质量 |
| [P19](portfolio-paper-generation-2026-12-04.zh-CN.md#L80) HunyuanVideo DanceGRPO | 反传时步抽样待接 | 同轨迹、奖励和盲测未固化 | 固定全轨迹，仅改反传抽样 |
| [P20](portfolio-paper-generation-2026-12-04.zh-CN.md#L86) HunyuanVideo VideoREPA | 帧内/跨帧损失和教师缓存待接 | 有候选视频，表征未生成 | 冻结原帧与 token 对齐 |

## 30 项论文方法复现 · 几何与优化器

| 编号与方案 | 训练代码 | 数据 | 到可启动还差什么 |
|---|---|---|---|
| [P21](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L7) VGGT 联合几何监督 | 原生模型可用；多头有效像素目标待接 | 有 TUM 轨迹与深度 | 先比较相机单头和联合损失 |
| [P22](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L8) MoGe-2 损失迁移至 VGGT | 有米制深度和 nearest；形状/尺度分离待接 | 4,800/720/1,120 源清单已有 | 固定同像素分母和独立录制 |
| [P23](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L9) MASt3R 匹配迁移至 VGGT | 原轨迹头可用；稠密匹配待接 | 8,632/1,375/1,170 轨迹对 | 锁跨视角正负对和重投影评分 |
| [P24](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L10) CUT3R 持续状态迁移 | 无参数状态、重置与恢复待接 | 可复用独立录制的序列 | 以相同帧量比较重置/保留 |
| [P25](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L11) VGGT 流式时序 | 跨帧因果遮罩待接 | 已有 TUM 序列和 ETH3D 迁移源 | 验证历史回放、位姿及显存 |
| [P26](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L12) TRELLIS.2 原生稀疏潜表示 | 稀疏打包与海光算子待验 | 有配对资产；家族留出待冻 | 先验原生缓存与材质对照 |
| [P27](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L13) SF3D 光照解耦 | 材质头可用；跨光照损失待接 | 8 图仅工程，真值合成素材待生成 | 构造 PBR 配对和新灯位盲测 |
| [P28](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L14) DINOv3 Gram 约束迁移至 InternVL | 教师缓存和 patch 掩码待接 | 有 EuroSAT、文字照片 | 同数据比较有无 Gram 项 |
| [P29](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L15) HunyuanVideo Muon 缩放 | 已有 Muon 入口，等剂量对照和恢复待接 | 有 480p 缓存和基础两步 | 用相同矩阵和剂量比较 AdamW |
| [P30](portfolio-paper-geometry-optimization-2026-12-04.zh-CN.md#L16) Qwen SOAP 与 Muon | 状态分片和更新缩放未验 | 有文本数据及图文保持性来源 | 先验恢复，再比同监督 token |
