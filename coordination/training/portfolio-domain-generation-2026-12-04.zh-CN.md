# 生成模型领域训练清单（10 项）

这 10 项用于领域模型交付。全部加载发布版完整底座。SDXL 使用 SDXL Base 1.0 完整 UNet、文本编码器和 VAE。Z-Image 使用 6B 的原版 Turbo 路径，先验证预置 adapter 融合后的底座。HY-Motion 使用标准 1.0B，保留 128 帧、201 维动作目标。HunyuanVideo 使用 8.3B 的 480p T2V 和原生 VAE。训练只调整列出的 LoRA 或局部损失，保留原网络规模与完整推理路径。 [SDXL 模型卡](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [Z-Image 官方项目](https://github.com/Tongyi-MAI/Z-Image) · [HY-Motion 模型卡](https://huggingface.co/tencent/HY-Motion-1.0) · [HunyuanVideo 官方项目](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)

目标步数为每个训练臂的真实优化器更新。曝光量为更新数乘有效全局批量，允许重复遍历，独立样本和资产组数另列。下表的节点放置及卡数是规划。每项在新真机首步和恢复对照过后才可接入待提交，本文没有新增待提交卡或作业。所有大媒体、原始缓存、检查点和原始预测写远端 AFS/NFS。

| 编号 | 模型和交付能力 | 目标训练／开发／盲测 | 每臂卡数 | 首个长训预算 | 当前最近的实证 |
| --- | --- | --- | --- | --- | --- |
| DG01 | SDXL，按数字生成二、三、四件指定物体 | 6,000／256／256 张，另设 96 条生成计数确认 | 64 | 240 步，批 128，30,720 曝光 | COCO4000 计数已有 96 步训练回执，等真实计数盲评 |
| DG02 | SDXL，按文字正确连出四色教学图 | 6,400／160／160 张 | 64 | 240 步，批 128，30,720 曝光 | 全量 PNG 本机内存实测，远端未物化 |
| DG03 | SDXL，完整拍出单品及留白 | 6,000／256／256 张，≥300 训练资产组 | 64 | 192 步，批 128，24,576 曝光 | CC0 24／6 张，八卡进行了 3 步工程训练 |
| DG04 | Z-Image，技术示意图编号及箭头指向 | 6,400／256／256 张，≥300 训练版式组 | 64 | 240 步，批 128，30,720 曝光 | 原创无编号图形生成器有实测，编号有向图扩展未做 |
| DG05 | Z-Image，按真实事件结构生成地震示意图 | 6,400／320／320 张，≥400 训练事件窗口 | 64 | 240 步，批 128，30,720 曝光 | 旧 Style18 12 条原生训练，四个独立真实窗口已取证 |
| DG06 | HY-Motion，行走后急停并按指定方向转身 | 3,200／256／256 条完整 128 帧 | 32 | 300 步，批 32，9,600 曝光 | ACCAD 67／18 个采样候选，单个 B10 缓存工程证据 |
| DG07 | HY-Motion，落脚时保持足底稳定 | 2,400／240／240 条带足接触标签序列 | 32 | 240 步，批 32，7,680 曝光 | 一对 B11 实际轨迹可评分，尚无接触大样本 |
| DG08 | HunyuanVideo，同一件物品完成连续 480p 转台 | 2,400／160／160 条视频，≥400 训练资产家族 | 64 | 160 步，批 64，10,240 曝光 | 8 训／2 开发视频，2 条真实原生 VAE 缓存 |
| DG09 | HunyuanVideo，按文字控制顺逆方向和转速 | 3,200／256／256 条，方向及角速度分层 | 64 | 192 步，批 64，12,288 曝光 | 两条现有 VAE 缓存可复验，专用配对视频待物化 |
| DG10 | HunyuanVideo，转动时金属反光稳定 | 3,600／200／200 条，≥450 训练资产家族 | 64 | 224 步，批 64，14,336 曝光 | 已核 PBR 资源，可编码完整视频的候选仍需扩大 |

## SDXL Base 1.0

### DG01 · 按要求生成准确数量

- **数据。** 已准入 `gen02-coco2017-captions-4000-256-v1` 为 4,000／256／256，原实例框规则可唯一推导 664 条计数图注，覆盖 72 类。旧 `.4343` 已训练正好 96 步，正式扩大候选 `gen02-coco2017-captions-6000-256-fixed-holdouts-v2` 有 6,000／256／256 但逐图归因未过正式授权。补完归因后冻结原图、去重组和每个可见物体实例。原 96 条生成问题用于已锁定 CP80 同预算与 CP96 额外剂量评估；下一长训另锁 96 条独立类别与背景组合的确认提示。 [计数数据与训练认领](../tasks/training-sdxl-coco4000-count-caption-ddp16-96-v1.json) · [6,000 图原件](../../results/bw1000/2026-12-03/two-64-card-training-admissions-and-coco6000-review.json) · [冻结评估](../tasks/eval-sdxl-count-cp80-96-4214-4343-v1.json)
- **训练与验收。** 原 SDXL 512 BF16 Attention LoRA rank4/α4，保留原未加权去噪、初始化与学习率。64 卡重跑同剂量原 caption 和计数 caption；只改变计数表达。独立双盲统计全部提示的准确计数率，每个 2／3／4 单列；同预算计数率至少 +5 个百分点且类别配对置信区间下界大于 0，通用图文 CLIP 相对下降不超过 2%。交付可加载 LoRA 和种子配对图。 [训练入口](../../tools/sdxl_long_training/launch.py) · [计数评分](../../tools/sdxl_long_training/sdxl_count_holdout.py)
- **下一段代码。** 把 6,000 图的作者回执覆盖作为导出器输入，按原授权记录及未重叠的 POPE 排除清单生成新的训练 manifest，输出分计数和物体类的重复/失败明细，再接现有训练入口。 [计数 caption 生成器](../../tools/sdxl_long_training/coco_count_caption.py)

### DG02 · 四色教学图连线

- **数据。** 自制 `sdxl-original-educational-diagrams-v1` 的计划为 6,400／160／160 和 64／8／8 个独立布局。实际本机在内存绘制了 6,720 张唯一 PNG，且 320 张开发和盲测参考图均按真值识别连接。媒体无需外部图案或字体。原 0 卡物化范围仍无共享盘数据回执，下一正式配方以实物清单入场。 [数据与本机实证](../tasks/prepare-sdxl-original-educational-diagrams-zero-dcu-v1.json)
- **训练与验收。** 512 BF16 原 Attention LoRA。两个 64 卡臂共用图像与 caption 中的颜色和形状字段，候选只加逐边关系。盲测按每个图的全部边是否精确记录，完全正确率至少 +8 个百分点且布局组配对置信区间下界大于 0。另报边 F1、无效图、三边和四边、随机抽查误连。 [训练配方](../tasks/training-sdxl-original-educational-diagrams-ddp64-v1.json) · [盲测生成](../../tools/sdxl_long_training/generate_diagram_holdout.py) · [评分](../../tools/sdxl_long_training/score_diagram_corpus.py)
- **下一段代码。** 复用已通过本机验证的生成器，在共享盘完全验收后将双臂 manifest SHA 和许可字段写入通用训练配方；用一段签名核验阻止互换双臂或误用留出组。 [原创图形生成与原加载器接线](../../tools/sdxl_long_training/diagram_corpus.py)

### DG03 · 单品留白与完整构图

- **数据。** 现有 CC0 24 张训练、6 张开发的小数据及同视角条件支持流程验证。规模数据优先用 Poly Haven 已入库 CC0 工具资产和自行搭建的背景。经材质闭包校验后，渲染 300 个以上资产家族的 6,000 张视图；独立开发和盲测各 256，按资产家族、原网格和常见外观近重复隔离。RGB 和前景位置标注由渲染器同步导出。 [CC0 八卡三步及检查点](../../results/bw1000/2026-12-02/training-sdxl-7188-cc0-ddp8-three-updates-and-independent-checkpoints.json) · [Poly Haven 许可](https://polyhaven.com/license)
- **训练与验收。** 512 原 Attention LoRA，A 臂只用物体名称，B 臂增添画面占比档、主体居中或偏置、完整出框要求，保持 MSE 和同图噪声。盲测优先完整主体率和前景中心/占幅误差，设主体完整率 +5 个百分点且轮廓边界 F 不退化，通用 CLIP 不降超过 2%，单品重复和裁切计失败。交付商品构图 LoRA 和多种占幅的对照样张。 [固定相机渲染](../../tools/render_abo_fixed_camera_rgba.py) · [材质闭包校验](../../tools/admit_polyhaven_material_bundle.py)
- **下一段代码。** 在允许再利用的资产清单上批量导出相机及 alpha 的 bounding box，为每个原图归一化像素测量并生成两臂图注。训练沿用 caption 路径。 [SDXL 训练入口](../../tools/sdxl_long_training/launch.py)

## Z-Image-Turbo

两项均保留原 6B Turbo 及 240 处预置融合验证，接目标 `to_q/to_k/to_v/to_out.0/w1/w2/w3` 的 rank4 Differential LoRA。原 Style18 的同一物理卡已做 25 步连续与 15 步恢复对照，不能据此推得 64 卡恢复。两项共用后续由原 `training_loop.py` 提取的分布式 sampler、累计步计数和每 rank RNG 保存，先在 2 节点对照再用 8 节点。 [原生训练循环](../../code/bw1000/training-zimage-style18-native25-resume20-v3/training_loop.py) · [同 PCI 恢复原件](../../results/bw1000/2026-12-01/training-zimage-style18-same-pci-25-and-15-updates-exact-CP25.json)

### DG04 · 可读编号和箭头指向

- **数据。** DG02 的 6,720 张内存实测验证了自制拓扑和设备无关渲染，当前版本无文字、边无方向。本项扩展为每组唯一编号、方向性箭头和局部遮挡，目标 6,400／256／256 图。编号采用程序自绘笔画，保留字符框、起终点、箭尖真值，按拓扑与版式族划分。独立盲集单列未见编号组合。 [现有生成器](../../tools/sdxl_long_training/diagram_corpus.py)
- **训练与验收。** 原 256 图像训练入口。先同图比较原 caption 与附编号、方向关系的结构化 caption。盲测同时要求编号能读出且归属节点正确；精确归属率至少 +5 个百分点，方向 F1 不下滑，通用 CLIP 不相对跌过 2%。交付图示标号 LoRA 和逐图 OCR／连线日志。 [DiffSynth CSV 导出器](../../tools/sdxl_long_training/zimage_csv.py)
- **下一段代码。** 把箭尖及字符作为生成器的小模块并扩展原图评分接口，在 256 真实 resize 后筛除不足可读像素的角落编号。配置化比较臂及分片，冷载原融合底座核 1 次真实更新后再展开生产。 [原 Style18 数据入口](../../code/bw1000/training-zimage-style18-native25-resume20-v3/style18_inputs.py)

### DG05 · 实测震情数据的教学示意图

- **数据。** 旧 Style18 实际 12 条训练图曾用于原生工程长步，对应盲测另有 4 个独立事件组、每个 6 个带 UTC 顺序、震级和深度真值的真实来源点，16 对只是已绑定的评估计划。首个领域版从 USGS FDSN 时间/区域切片取真实事件 ID、时间、深度与震级，程序统一绘制 6,400／320／320 张。至少 400 个训练事件窗口；事件及区域×时间窗口一起分组，剔除训练、开发与盲测跨窗重复和不明确来源。每图保留真实点及示意图样式身份。 [四个独立事件组](../../results/bw1000/2026-11-27/specialized-zimage-style18-four-domain-four-control-source-and-target-nonexecution.json) · [USGS 事件查询说明](https://earthquake.usgs.gov/fdsnws/event/1/)
- **训练与验收。** 原 256 Turbo DiLoRA。与同图通用“地震图表”caption 对照，候选含降序或时间顺序的事件数、深度档和震级对比。冻结同 prompt/seed，验事件数、先后、深浅和符号标注的一致率，对有标签真值图单独报告标签错误；主指标联合正确率提升至少 5 个百分点，保留空图及样式冒充数据的失败。交付教学示意 LoRA，随图保留生成记录供校验。 [旧域匹配盲测绑定](../../results/bw1000/2026-12-02/training-zimage-style18-heldout-16-pair-plan-bound.json)
- **下一段代码。** 复用现有 USGS 深度候选构建与 Style18 绑定，将按窗口事件表改写为 DiffSynth CSV 和矢量真值双输出，锁“震级排序／深度排序”两类 scorer 且保留原图来源逐点引用。 [USGS 候选构建](../../tools/build_usgs_r26_train_depth_candidates.py) · [Style18 留出构建](../../tools/freeze_zimage_style18_blind_source_slots.py)

## HY-Motion 1.0

完整 1.0B Motion 模型，使用原 128 帧缓存条件和 201 维 Flow Matching，`qkv/proj/fc1/fc2` rank4/α8。固定原生学习率作为起始对照，B11 单开发窗口中的半学习率曾使右脚方向误差及参考站立速度变差。原库存三份 BVH 压缩包共 299 条已解析，67 条训练和 18 条开发是筛选候选，尚未批量转成能训练的 201 维数据。 [ACCAD 库存](../../results/bw1000/2026-11-24/training-hymotion-accad-public-locomotion-128frame-inventory.json) · [B11 真配对](../../results/bw1000/2026-12-02/training-hymotion-7187-b11-real-paired-evaluation.json) · [ACCAD 官方数据与归因许可](https://accad.osu.edu/research/motion-lab/mocap-system-and-data)

### DG06 · 急停和左／右转向

- **数据。** 从已清点的 ACCAD BVH 中标记开始、制动、停止和转向时钟，保持同一演员同一轨迹在一个划分。目标 3,200／256／256 个有效完整窗口，需要补充归因一致的演员级录制，开发和盲测使用未训练的演员，盲测方向与速度均衡。现有 B10 一条已实证缓存仅用于验证模型读入和更新，不声称已备 3,200 条。 [原真实 B10 worker](../../code/bw1000/training-hymotion-b10-first-update-v1/worker.py)
- **训练与验收。** 对照仍为原 FM。候选的说明加入时间段标签和指定方向，保留相同骨架重定向。报告停止时刻绝对误差、目标转向正确率、根轨迹末速度及 R@1／MotionFD。目标为停止误差相对降低 10%、转向正确率 +5 个百分点且 MotionFD 不变差超过 5%。交付支持自然语言指定方向的 LoRA 和 128 帧导出。
- **下一段代码。** 补 `BVH→SMPL-H→201维` 批量转换、标注来源追踪和演员分片；每窗口输出真实根角速度及 pad mask。将 B10 原生步从限定 worker 抽成通用逐批更新，封存合格恢复后才扩 32 卡。 [BVH 审计](../../tools/audit_hymotion_accad_bvh.py) · [骨架源坐标校验](../../tools/audit_hymotion_accad_source_fk.py)

### DG07 · 稳定落脚和低脚滑

- **数据。** 已核验 ACCAD `Male2Walking_c3d.zip` 与 B10/B11 轨迹校准入口。保留脚跟/脚尖的标记可见性、方向、合法物理单位和可信接触区间；目标 2,400／240／240 条可用 128 帧窗口，B11 原开发窗口按演员保留。遮挡、标记脱落导致不能做接触监督的行继续出现在数据覆盖报告里。 [BVH/C3D 校准](../../results/bw1000/2026-11-24/training-hymotion-accad-B10-B11-cohort-C3D-calibration.json)
- **训练与验收。** A 原 FM，B 在原解码运动的可微正向运动学中加入可靠接触帧的足端水平速度损失，0.05 作为首个配对权重；不惩罚腾空段。低脚滑指标为参考接触段的足端速度与双脚异常移动，主门槛至少相对下降 10%，步幅和行进速度相对偏差≤5%，R@1/ MotionFD及双脚分项单列。交付落脚稳定 LoRA、接触口径及逐帧图。
- **下一段代码。** 将 C3D 脚端标记置信与 BVH 切窗绑定成 `contact_mask`，在同一原生输入上测动作反传及空接触分母，允许置信掩码跳过辅助项并保留原 FM；复用 B11 现有开发评分计算趾部相对速度与朝向。 [B11 足端评分](../../tools/score_hymotion_accad_b11_development.py)

## HunyuanVideo 1.5 480p

三项均使用原 `img_attn_q/img_attn_v` rank4/α8、原 Muon、完整 8.3B 和原生文本/VAE 缓存。旧 DP2、SP=1 有双 rank 恢复；单卡两次 CP25 读回实证是原缓存另一条谱系。当前 M39 已有 8 训练和 2 开发短片，两条 848×480、9 帧的原生 VAE latent 实测，尚无这两条的实际训练行。新视频首个缓存统一 848×480、33 帧，实际训练前要重验 VAE、时间位置与显存。如果完整 33 帧单卡装不下，改用同节点 SP2、DP32 与累计 2 保持批 64，经新数值与恢复对照后再执行。 [原 DP2 双 rank 恢复](../../results/bw1000/2026-11-23/training-hunyuanvideo-dp2-live-original1612-terminal-recovery-and-standby.json) · [两条原生缓存](../../results/bw1000/2026-12-02/training-hunyuanvideo-m39-7023-two-polyhaven-latents.json) · [原生更新证据](../../results/bw1000/2026-12-02/training-hunyuanvideo-cp25-6864-six-updates-and-readback.json)

### DG08 · 转台视频的单品身份保持

- **数据。** 从 M39 已编码的 `bolt_cutters_01`、`crowbar_01` 和经校验的 ABO 单个 GLB 出发，规模用可追溯 Poly Haven 与逐资产归因的 ABO 合法资源。2,400／160／160 条 33 帧 480p，至少 400 个训练资产家族。保留同物多视角相机、RGB 和同步轮廓。派生渲染与 ABO 原有摄影单列，盲测按资产家族不交叉并加入未见结构。 [ABO 完整首个资产](../../results/bw1000/2026-11-27/specialized-abo-first-complete-glb-and-alpha-admission.json) · [ABO 归因条款](https://amazon-berkeley-objects.s3.amazonaws.com/LICENSE-CC-BY-4.0.txt)
- **训练与验收。** A 原 FM，B 加相机角度明确、主体一致性的文本条件，保持同一视频和训练损失；独立评估跨视角主体一致率、预定转角覆盖、Video CLIP 和 VBench，至少 +5 个百分点且可见转角幅度保留 ≥95%。空视频和不动主体保留失败。交付连续单品 LoRA。
- **下一段代码。** 批量生成相机曲线和视频分片，按每条 33 帧源哈希校验原生 VAE 和文本缓存。在现有 DP2 同步更新流程中扩展 Muon 优化状态和冷恢复检查，覆盖全部实际 rank。 [Poly Haven 转台生成](../../tools/render_polyhaven_hunyuan_turntables.py) · [ABO 转台生成](../../tools/render_abo_hunyuan_orbit_clip.py) · [多 rank 训练源](../../code/bw1000/training-hunyuanvideo-dp2-live25-recovery-v2/worker.py)

### DG09 · 顺逆旋转与快慢控制

- **数据。** 基于已证实可物化的现有 Poly Haven 短片渲染链，给每个可追溯资产单独生成顺／逆时针和快／慢真实相机轨迹。目标 3,200／256／256 个独立视频，用未见资产及未见方向×速度组合做盲测；同一资产的正反转不跨组，帧倒放不计新资产。 [现有转台源和计划](datasets/generation-sources.json)
- **训练与验收。** A 通用转台说明，B 加旋向与分段角速度文字条件，同视频等曝光。生成盲测主报方向正确率及角速度相对绝对误差，目标 +8 个百分点和误差下降至少 10%，单品一致性不降超过 5%，保留少动、跳转、方向不明确视频。交付可通过文本控制转向和快慢的 LoRA。
- **下一段代码。** 在现有渲染路径里引入配方化角度曲线参数和时间戳，通过浓淡对称与变化率检查剔除方向无法人工判断的资产。评测端把角度估计趋零和反向分别归类，独立双盲复核。 [转台脚本](../../tools/render_polyhaven_hunyuan_turntables.py) · [原训练入口](../../code/bw1000/training-hunyuanvideo-dp2-live25-recovery-v2/worker.py)

### DG10 · 金属曲面反光一致

- **数据。** 已有 ABO 首个 GLB 的 PBR metallic/roughness 贴图和完整几何可回读、Poly Haven 有两件工具视频 latent。规模计划 3,600／200／200 条，训练不少于 450 个合法资产家族，选有 PBR 源的金属工具和日用品。用固定相机重渲多种环境光，按资产和光照家族分开，真实视频另作定性外域观察。采样记录表面材质、HDRI、屏幕空间和旋转方向。 [独立 PBR 闭包](../../results/bw1000/2026-11-27/specialized-abo-first-complete-glb-and-alpha-admission.json) · [Poly Haven 资产](https://polyhaven.com/license)
- **训练与验收。** A 原 FM，B 仅添加权重 0.05 的运动补偿后亮度变化约束，在合法前景与可跟踪点上按参考反光曲线做匹配。提高转动时反光连贯性，运动补偿残差至少降 10%，同时角位移、镜面高光强度和正常物体动作保持至少 95%，避免模型靠抹平材质或静止视频达标。交付 PBR 转台 LoRA、逐帧指标及光照分桶对照。
- **下一段代码。** 在已校验资产闭包上批导深度、前景与参考高光轨迹；实现可微前景 warp、遮挡 mask 和全零区域处理。先对一条真实生成缓存做同输入首步检查，再比较 0.05 辅助权重和原损失。 [材质校验](../../tools/admit_polyhaven_material_bundle.py) · [转台渲染](../../tools/render_polyhaven_hunyuan_turntables.py)

## 统一执行与归档

第一批可并行处理 DG01 的原检查点独立评分、DG02 的共享盘数据入场、DG04 的编号渲染与 CSV、DG06 的真实动作批转换。这四项使用各自已经落地的代码或样本证据；其余优先扩独立资产或演员，达到真实覆盖后再安排大作业。单机流程成功只代表原入口可用，先冻结真机跨节点首步、保存点和恢复。卡数加倍时保持相同有效全局批量，并报告实际最慢 rank 训练窗口和停留 I/O。每个候选使用统一运行控制、注册任务身份、输入哈希、真实检查点和失败分母，由相同程序从训练目录读取 loss、有效样本、峰值显存和进度。不需要依赖对话手工填写运行状态。 [统一数据与训练工作流](../../tools/run_training_flow.py) · [长训与恢复约定](long-train-gen.zh-CN.md)
