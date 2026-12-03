# 领域训练方案 · 遥感、室内几何与三维资产

本组共 10 项。训练从原版底座和已冻结权重开始，保留全部原版参数、层数、隐藏维度及提供方入口。LoRA 和材质头、相机头训练只限定更新范围。TRELLIS.2 采用原项目已登记的 1.3B Shape Flow 组件训练配方，评测用完整原生生成链导出 GLB。表里分开标注已有可读数据、仍需冻结的训练量及设备证据。所有数据和检查点存共享 AFS/NFS。

## 优先顺序与预算

| 编号 | 能力与原版模型 | 数据和代码处于哪一步 | 正式预算建议 |
| --- | --- | --- | --- |
| GEO-D01 | Qwen3-VL-8B-Instruct · 遥感图块十类识别 | 冻结数据、原生两步、独立读回和 64 卡原生训练均有记录 | 已登记 8 台／64 卡，512 步，全局 batch 128，65,536 次样本呈现 |
| GEO-D02 | Gemma-3-4B-IT · 从 RGB 估计植被和水体指数 | 已有 22,269 张图及实测波段真值；待写数值监督和评分 | 8 台／64 卡，768 步，batch 64，49,152 次呈现 |
| GEO-D03 | Qwen3-VL-8B-Instruct · 雷达与光学图块互检索 | 已有 207 个配对和多波段 CPU 对照；待扩大图库及接检索损失 | 扩批后 8 台／64 卡，600 步，batch 128 对，76,800 对次 |
| GEO-D04 | VGGT-1B · 室内短基线相对位姿 | 96 对研究训练已完成，旧 23 对回归明显退化；先扩录制覆盖 | 先 1 台，扩批后 2 台／16 卡，400 步，batch 32 对，12,800 对次 |
| GEO-D05 | VGGT-1B · 稀疏传感器补全米制深度 | 6,640 条已冻结，真实深度读取和 CPU 插值已验证；待原生训练验证 | 先 1 台，扩到 2 台／16 卡前测伸缩，600 步，batch 32，19,200 次呈现 |
| GEO-D06 | MiniCPM-V-4.6 · 从 RGB 判断两区域的远近 | 6,450 道实测深度派生题已冻结；待转换原生图文输入 | 先 1 台／8 卡，正式 8 台／64 卡，256 步，batch 64，16,384 次呈现 |
| GEO-D07 | Stable Fast 3D · 不同照明下的固有材质估计 | 已有曝光校验集；待真实多光照渲染及冻结特征 | 1 台／1–2 卡训练每臂，512 步，batch 32 双光图组，16,384 组次 |
| GEO-D08 | Stable Fast 3D · 金属与塑料的表面边界 | 真实 2 训练物件、1 开发物件过本机输入入口；待区域标签及目标验证 | 1–2 台／2–8 卡，600 步，batch 32 视图，19,200 次呈现 |
| GEO-D09 | TRELLIS.2 · 部分遮挡工具的几何补全 | 四件公开物体有条件预处理；待原生几何缓存和更新数值门 | 单卡资格后 8 台／64 卡，512 步，batch 64 同视角输入对，32,768 对次 |
| GEO-D10 | TRELLIS.2 · 家具细腿、靠背和把手重建 | 已有 GLB 距离评分对照；待家具资产、细结构标签和原生缓存 | 单卡资格后 8 台／64 卡，768 步，batch 64，49,152 次呈现 |

建议先完成 D01 的固定留出评分，并行准备 D02/D06 的数据转换、D05 的原生入口和 D03 的配对扩批。三维资产并行生成标签与训练缓存；各行的正式预算在对应输入和目标设备短验完成后才进入待提交库存。已开始的 D01 只沿原句柄消费证据。训练与预测文件逐项绑定原始数据、处理器和检查点 SHA。

## 遥感

### GEO-D01 · 十类土地覆盖识别

- **数据。** 已有 `eurosat-v2-spatial-rgb-multispectral-v1` 的 16,774／3,069／2,426 张训练／开发／留出图，分别属于 662／108／104 个地理块。锁定原图、顺序和十类映射。训练中两条 Qwen 配方的平标签和粗细联合监督可作为同一能力下的对照，共用数据和分母。[EuroSAT 发布项目](https://github.com/phelber/EuroSAT)
- **训练。** 原 Qwen3-VL-8B-Instruct 的语言层 LoRA，rank 16／alpha 32，冻结视觉骨干和对齐模块。沿用原 512 步 BF16 配方及完整上下文模板。复用 `prepare_qwen_eurosat_rgb.py`、原 Qwen launcher 和现有配对评分器。将评分器接到 Qwen 原生处理器的十个普通选项 token 上，先通过含错输入的单图前向核验，再对固定 CP512 和原始底座跑全量同图评分。[训练配方](../tasks/training-slurm-refill-qwen-eurosat-rgb512-qualified-20261203.json) · [配对评分实现](../../tools/vlm_long_training/score_eurosat_hierarchy_pair.py)
- **交付。** 能重载的十类地表制图 LoRA、固定选项映射、逐地理块评分和失败清单。相对底座 macro-F1 至少提升 5 个百分点，失败率不超过 5%，另列各类召回。粗细联合臂单列增益，按原预登记判定。

### GEO-D02 · 植被指数与水体指数分位数估计

- **数据。** 已有 `eurosat-native-ndvi-ndwi-quantiles-v1`，16,774／3,069／2,426 张，662／108／104 地理块。每张仅给 RGB；标签来自官方 TIFF 实测波段计算的 NDVI 与绿光—近红外 NDWI，各有 p10/p50/p90。用同一批地理划分验证纯 RGB 的估计精度，实际测量的近红外不得成为训练输入。[原件与冻结数量](../../../hygon-multimodal-data/evidence/native-multimodal-resupply-20261203.md) · [标签构建器](../../../hygon-multimodal-data/tools/build_native_multimodal_tasks.py)
- **训练。** 原 Gemma-3-4B-IT，语言层 LoRA，保留原图文预处理、512 序列上限和 SDPA。将六个数转为固定十进制 JSON，第一臂做数值字符串 SFT；候选在同输入上追加基于可微离散数值分桶的期望误差和分位数次序惩罚。先写转换器和只允许六个有界数的评分器，用训练集校验有效像素和量化误差。复用 Gemma 原生启动器和 EuroSAT 的按地理块校验。[Gemma 原生 launcher](../../tools/vlm_long_training/launch.py) · [原版 RGB 资格](../tasks/training-slurm-refill-gemma-eurosat-spatial512-qualified-r2-20261203.json)
- **交付。** RGB 指数估计 LoRA、六字段输出和分位数误差报告。主指标为两指数六个分位数的平均 MAE，目标比同划分 RGB 回归基线相对下降 10%，非法或缺字段率不超过 2%。按地理块报告置信区间，按地类报告表现。单独保留真实多光谱计算作为参考上限；产物用途是 RGB 估计。

### GEO-D03 · 地理隔离的雷达—光学互检索

- **数据。** `bigearthnet-radar-optical-retrieval-v1` 已有 128／48／31 对，43／13／5 地理组；另有源波段版 `bigearthnet-v2-native-prefix-scale-v1` 414／99／31 原始块，末尾 31 图是旧固定留出。已有 414 图 CPU 分类对照中加雷达没有提高宏 F1。正式目标扩到 24,000／2,400／3,200 对，至少 30 个独立留出地理区，保持官方 S1/S2 同地块对应，按角点、卫星瓦片及缓冲距离排重。[BigEarthNet v2 发布源](https://bigearth.net/) · [本区波段和对照回执](../../results/bw1000/2026-12-03/cleveland7313-vggt7320-bigearthnet7319-research-results.json)
- **训练。** 两视图联用同一个原 Qwen3-VL-8B-Instruct 权重，原视觉骨干冻结，语言层 LoRA 输出归一化检索向量。固定训练集估计的雷达 VV/VH dB 映射和光学 RGB 归一化。以同地块为正例、同地貌异地块为难负例，加入双向 InfoNCE。复用原配对发布清单、波段校验和 Qwen 模型装载。需补齐双图 collator、跨 rank 可微 gather、同一区域重复屏蔽和双向对称损失测试。先用现有配对完成首步和重载；扩批前保留单机规模。[波段输入读取](../../tools/run_bigearthnet_sensor_baseline.py) · [扩批原件核对](../tasks/bigearthnet-native-band-scale-414-ridge-cpu-v1.json)
- **交付。** 雷达与光学双向检索 LoRA、标准化参数和可重建索引。两方向均报告 Recall@1/5、mAP 与困难负例。目标为 Recall@5 比冻结向量最近邻和波段统计基线各高 5 个百分点，错位或缺图保留为失败。旧 31 对只用于回归检查。

## 室内几何

### GEO-D04 · 短基线相对位姿与跨录制泛化

- **数据。** `vggt-tum-freiburg3-dense48-data-v1-r4` 已有 96 个训练对和 12 个开发对。旧 CP384 的开发 AUC@30 为 0.329→0.453；固定 23 对历史回归却从 0.241 降到 0.060，停止沿这份 CP 升阶。新方案目标 3,200／480／480 对，至少来自 16／4／6 段互不重叠的录制；补官方新轨迹，并按房间、录制和时间窗隔离，旧 23 对只回归。[TUM RGB-D 数据](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) · [旧 23 对实测](../../results/bw1000/2026-12-03/vggt7325-cp384-fixed23-regression-result.json)
- **训练。** 从原 VGGT-1B 底座起训，冻结 aggregator，只更新相机头。以按录制均衡采样的原损失为对照，候选使用 SO(3) 测地角和有效基线掩码下的单位平移方向 Huber。成对验证正反转换、坐标规范和极短基线。复用连续训练、原生 launcher 与新进程评分，补按录制抽样、DDP 采样游标及中间 CP 恢复。[相机训练](../../tools/train_vggt_fr3_camera_epoch.py) · [留出构建](../../tools/prepare_vggt_fresh_tum_holdout.py) · [相机头评分](../../tools/score_vggt_tum_saved_head.py)
- **交付。** 可原生重载的新相机头、配对相机约定和留出报告。新的录制 AUC@30 比原底座和同剂量旧损失均提高至少 3 个百分点，另报 AUC@5/15；两个旧录制任何一个 AUC@30 降超过 2 个百分点均不晋级。

### GEO-D05 · 稀疏传感器补全米制深度

- **数据。** `tum-rgb-sparse-dense-metric-depth-v1` 为 4,800／720／1,120 条，分别来自 3／1／1 条轨迹，全量 3,320 个源帧，各两种固定稀疏采样。零卡 24 条开发子集上已有最近邻 MAE 0.02403 米、RMSE 0.09711 米。正式结果另补至少 4 条来自未见室内环境的实录，采样掩码、同帧和距离区间单独记账。[共享数据回执与基线](../../../hygon-multimodal-data/evidence/native-multimodal-resupply-20261203.md)
- **训练。** 保留原 VGGT-1B、原 DPT 和冻结特征。先用只有观测深度的稀疏锚点把 DPT 结果校准到米制，再训练残差模块。损失只计算未观测的有效像素，源稀疏锚点保持高置信约束。先运行已有入口的一次真实反向校验数值与掩码，再补每步训练、按轨迹 DDP、米制标定回执和断点；扩到 2 台前实测 DPT 前向与 NFS 读取瓶颈。[原生首步方案](../tasks/training-vggt-tum-metric-depth-one-native-update-20261203.json) · [米制深度训练代码](../../tools/geometry_long_training/vggt_metric_depth.py)
- **交付。** 原 VGGT 可加载的残差和校准参数、深度 PNG 及有效掩码。未观测像素 MAE 和 RMSE 对最强的可用插值／冻结 DPT 基线均至少相对改善 5%；报告已观测点误差、缺边和漏预测。原单轨测试只给该轨迹证据，独立环境验证通过后才报告泛化。

### GEO-D06 · 室内区域远近判断

- **数据。** `tum-native-region-depth-order-v1` 已有 4,500／750／1,200 道题，来自 3／1／1 条录制。用 RGB 和两只坐标框作输入，真值从对齐深度的区域中位数派生。原构建要求两区域深度相差至少 0.30 米；保留有效像素覆盖和距差分桶。与 D05 共用照片时沿原录制隔离，D05 的盲集深度不得成为本任务的训练监督。[实际标签构建器](../../../hygon-multimodal-data/tools/build_cross_source_multimodal.py)
- **训练。** 原 MiniCPM-V-4.6 的语言层 LoRA，冻结视觉骨干和对齐。输入为原图加坐标 A/B，先做原生 SFT；候选把同一图交换 A/B 并加反序一致性，固定有效全局 batch 控制总曝光。复用 MiniCPM 原生 loader、恢复和评分入口，补输入转换、框边界验证、同图交换 ID 和同 token 闭集预测。先实际核原处理器视图、一次更新和恢复，再扩节点。[原生训练入口](../../tools/gen_long_training/minicpm.py) · [独立重载](../../tools/gen_long_training/minicpm_archive_reload.py)
- **交付。** 面向机器人和室内照片的近远判断 LoRA、A/B 预测及置信度。原位与交换后准确率均比原底座高至少 5 个百分点，交换前后矛盾率不超过 5%。对照几何捷径、分距差桶报告效果。更换室内环境至少新增 4 条独立轨迹后才作广域判断。

## 三维材质与重建

### GEO-D07 · 跨照明保持固有 PBR 材质

- **数据。** Poly Haven 已有 8／2／3 个资产家族的小样本和 39 对同相机曝光图，当前可做曝光检验。正式拟产出 192／32／48 个不同资产家族，每族 4 个真实 HDRI × 4 个固定视角，得到 3,072／512／768 个视图。同一视角的四种光照可组成六对，对应 4,608／768／1,152 个双光图组。训练、开发和盲测同时隔离资产族和 HDRI 族，保留线性 albedo、roughness、metallic 以及可见 UV 真值。[现有 PBR 输入与缺口](domain-execution-geometry-20261201.zh-CN.md)
- **训练。** 原 Stable Fast 3D，仅更新原 36 张量材质头，冻结编码器和几何。对照以同两张不同光照图分别训练原材质监督；候选对同一 UV 追加跨光 Huber 一致性。用现有 Blender 固定视角渲染脚本补不同 HDRI 实际光照、相机和可见域 SHA，生成真实冻结特征，再测两臂更新和恢复。缓存提取可独立扩并行，材质头训练按测得吞吐使用 1–2 卡。[PBR 构建](../../tools/build_sf3d_polyhaven_atlas_candidate.py) · [原生材质导出](../../tools/export_sf3d_native_material_effect.py)
- **交付。** 可原样载入的 SF3D 材质头和固定视角渲染。盲测三通道平均 MAE、同资产跨光预测差均比同预算对照相对降至少 5%，LPIPS 劣化不超过 3%。低照和强反射单列，恒定预测不得通过。

### GEO-D08 · 工业部件的金属与非金属边界

- **数据。** 现有公开 CC0 surface cohort 以 WaterBottle、Corset 作训练，BoomBox 作开发，已经本机通过原生 CLI 输入边界。另有训练与开发各 256 个独立核查的 UV 槽，其中开发对象为 BoomBox。正式目标为 240／40／60 个工件家族，每个 16 个视角，共 3,840／640／960 张。用已核许可证资产和自生成的金属／塑料组合增加螺丝、接缝和镀层；按网格族与材料布局族双重隔离，把原 PBR ORM 真值映射到逐点边界。[原生输入回执](../tasks/training-sf3d-public-surface-native-route-v1.json) · [ORM 槽核查](../tasks/training-sf3d-BoomBox-ORM-completion-v1.json)
- **训练。** 原 Stable Fast 3D 材质头架构不改。使用原逐查询输出，在金属度上加入窄边界带权重和 soft Dice，对照用完全相同的查询点和材质掩码。复用 BoomBox 固定视角及材质导出脚本，补 UV 查询与 3D 位置映射、重叠三角面和材质缝测试。逐点监督、真实原权重装载和设备端 loss 更新都要核实。[渲染脚本](../../tools/render_sf3d_boombox_material_views.py) · [材质验收规程](training-sf3d-material-effect.zh-CN.md)
- **交付。** 可加载的材质头、分区预测和边缘渲染图。金属边界 F1 至少提高 3 个百分点，连续 metallic MAE 相对降至少 5%，albedo／roughness MAE 劣化各不超过 3%。黑色塑料、反光表面和边界遮挡分别报告。

### GEO-D09 · 单图遮挡下的工具几何补全

- **数据。** Khronos 四件物体已有原生条件准备，未形成合格训练集。扩批以许可证清楚的 Poly Haven/ABO 工具为主，目标 512／64／80 个资产家族，对应 8,192／512／640 个视图。训练每视图生成同相机无遮与有遮图，独立保存可见面、遮挡面、深度和原网格；资产及近重复拓扑按族切分，各视角不得跨集合。
- **训练。** 保留完整 TRELLIS.2 生成链，仅训练原 1.3B Shape Flow 的 rank 2／alpha 4 LoRA。两输入共享时间步与噪声，在配准后且确定为同资产的遮挡支持区域施加形状一致性。先补同一资产的 O-Voxel→shape latent 与图像条件缓存，限制沿用原生 1,024/2,048 token，验证数据裁剪及真实梯度到 LoRA。原首步更新相对 L2 0.258232 未过 0.05，需在原匹配配方修复并独立核验后再训练新目标。[原更新差审计](../../results/bw1000/2026-11-22/training-t10-trellis-original1398-update-repair-floor.json) · [TRELLIS.2 官方工具](https://github.com/microsoft/TRELLIS.2)
- **交付。** 遮挡补全 LoRA、原生导出的 GLB、渲染与遮挡掩码。新资产遮挡区表面召回至少提高 3 个百分点、整体 Chamfer-L1 至少改善 5%，非遮挡 F-score@1% 下降不超 2 个百分点，明确计入导出失败。[原生适配器与导出入口](../../code/bw1000/training-trellis-shape-adapter-common-v1/README.zh-CN.md)

### GEO-D10 · 家具细腿、靠背和把手保真重建

- **数据。** 已有 GLB 距离控制和小规模真实几何条件可验坐标；拟新增 768／64／96 个家具资产家族、12,288／512／768 个视图。家具 SKU、同一网格派生版本或共用纹理聚为同组。用网格局部厚度、细杆连通性与人工抽查标注细结构，保存结构 ID 和原网格 SHA。
- **训练。** 原 TRELLIS.2 1.3B Shape Flow LoRA，冻结其余组件。先在 O-Voxel 到 native latent 的对应关系上验证细结构权重，再给原 flow 中相应有效位置加权，按有效权重和归一。复用原生 latent 生成链、导出和 Chamfer 评分。需补细结构标注器、单位及配准测试和同数据无权重对照；原 T10 更新数值门与 D09 共用一次资格，两个领域各保独立数据和效果试验。[原 GLB 评分路径](../tasks/training-trellis-public-export-prediction-v1.json) · [细结构处理设计](domain-execution-geometry-20261201.zh-CN.md)
- **交付。** 家具细结构 LoRA 和代表性未见家具的 GLB。细结构表面召回至少提高 5 个百分点，整体 Chamfer-L1 不升。按椅腿、靠背、把手分别报告连通率和缺件率，避免平均分掩盖细部失败。

## 正式计时、停止与归档

补齐了全部数据和代码的方案先从原版进行同输入前向、反向和真实参数更新，随后验证连续 25 步及新进程恢复。长训用上表的剂量起跑，首轮按每 50 或 100 个真实优化器步保存一次，再用固定开发集判断。连续三次开发评测未达到预登记改善，或关键回归超过阈值，停止续训并保留损失、失败分母和已完成检查点。学习率或配方调整另开同底座、数据和预算的新实验。

同一方法在海光和 A100 上对照时，固定卡数、批量、精度、数据、检查点边界和按最慢 rank 计时的口径。原 17 用例的功能、数值、恢复和性能资格继续沿它们各自的 A100 配方归档。领域交付还须有独立留出效果、可重载的权重、训练日志和可复跑配置。
