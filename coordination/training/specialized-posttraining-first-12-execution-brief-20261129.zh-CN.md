# 领域模型首批 12 个底座加速执行单

每个底座先完成一个可加载、有独立领域提升证据的候选。评分现有检查点、续训与素材制备并行。采用原统一框架的注册入口、文本模板、精度及冻结范围。领域模型的指标与 17 项 A100 平台适配分别验收。 [现有候选和原证据](specialized-posttraining-first-12-next-runs-20261129.zh-CN.md) · [统一用例矩阵](training-case-acceptance-matrix-v1.zh-CN.md)

## 第一批执行顺序

表中的样本数是下一批的规划预算。已经冻结的盲测沿用原分母、阈值和失败口径。新样本只有在发布方版本、来源条款、完整原件、原生读取和分组隔离都核验后才计入训练储备。

| 底座与领域 | 近期最短验证路径 | 数据扩充与主指标 |
| --- | --- | --- |
| Gemma-3-4B-IT，地震图表和单位 | 保留 CP25 的 96 题独立结果，52/96 对 40/96，提升 12.5 个百分点。并行定位 CP20 恢复偏差、完成 TextVQA/CIDEr 保持性及交付包核验。 | 从 USGS 事件目录按事件及关联事件簇分组，采深度、方向和混合单位。新数据先用于复现，等开发集显示误差集中后再决定增训。主指标为数值与单位联合正确率。 [原结果](../../results/bw1000/2026-11-27/specialized-gemma-usgs-cp25-release-audit.json) · [USGS 接口](https://earthquake.usgs.gov/fdsnws/event/1/) |
| InternVL3.5-8B-HF，真实图空间关系 | 复用已加载复验的 CP25 和已封存的 192 槽。优先闭合原授权边界内的独立评分。 | 用 GQA 场景图补平衡的关系查询和真假反例，按原图 ID 留出。继续使用冻结条件，准确率提升至少 3 个百分点且配对区间下界大于零。 [原生成](../../results/bw1000/2026-11-29/specialized-internvl-5382-confirmatory-paired192-sealed-and-post.json) · [GQA 数据](https://cs.stanford.edu/people/dorarad/gqa/download.html) |
| LLaVA-OneVision-1.5-8B-Instruct，物体幻觉控制 | 先用一张已知图跟踪 EOS 选择和停止事件。原 Val16 两臂各 16 槽均撞上限，保留原结果。修复若能区分停止原因，再冻结新的真实图评测。 | 用 CLEVR 场景图补均衡存在性正负例，视需要加入经核验的真实图监督。用 POPE 报误报、漏报和 F1，另报 CHAIR/CIDEr。 [原终态](../../results/bw1000/2026-11-28/specialized-llava-val16-v4-5232-two-arms-all-cap-and-clean.json) · [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/) · [POPE](https://aclanthology.org/2023.emnlp-main.20/) |
| MiniCPM-V-4.6，包装规格与拒答 | CP2→CP3 实际八卡步骤 1103606.5517 已越过私有缓存并进入八个 rank 的训练回调，随后在恢复的 AdamW 类型、参数组或顺序检查处退出。目标 CPU 原生 AdamW 实测 372 个参数的顺序与模型遍历一致，与旧校验用的字典序从首项起不同。历史 CP2 没有参数名映射。新跑从底座做两次优化器调用，预热后至少一次为正学习率更新，在 CP2 记录八个 rank 的参数名和 ID 并独立复载，再验证 CP2→CP3。原 CP2 的 28 条封存预测仍可独立评分。 [实际 AdamW 顺序](../../results/bw1000/2026-11-29/specialized-minicpm-5624-native-adamw-model-traversal-and-sorted-mismatch.json) | Open Food Facts 按品牌和 SKU 家族留出，先做可读和不可读各 48 题。标签以实际照片可见字段为准，报告值与单位联合准确率以及误拒、错答。记录图片和数据库各自的条款。 [八卡终态](../../results/bw1000/2026-11-29/specialized-minicpm-cp3-5517-eight-rank-optimizer-identity-stop-and-5521-standby.json) · [项目数据条款](https://openfoodfacts.github.io/documentation/docs/Product-Opener/api/tutorials/license-be-on-the-legal-side/) |
| Qwen3-VL-8B-Instruct，街景小字 OCR | 对账原八卡请求后，复用 26 条 TextVQA 和 15 条 TextOCR 过原生 SFT 首次正学习率更新。地震方向已有负结果。 | 再按原图 ID、近重复图及文本实例去重，开发集覆盖小字、多行和反光。冻结 96 张独立评测图，主报 TextVQA 标准分及各困难组结果。 [原负结论](../../results/bw1000/2026-11-22/training-qwen-usgs-multievent72-original1033-dev36-terminal.json) · [TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/html/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.html) |
| SDXL 1.0，电商棚拍单品 | 优先评分已生成的三臂 18 张图。四行 CP25 已通过 25 步及恢复，六组 CLIP 较底座 +0.03243，较两行 CP25 −0.00576。两行 CP25 先进入盲评，保留四行候选作为对照。 | 扳手家族的新训练候选 3 张已过目标 ImageFolder 实际解码，隔离原 3 条留出。下一步在这 3 张图上生成原生 VAE latent，并用实际文案核验双 CLIP 条件，再进行更新。评分看单品完整、背景合格和 CLIP。 [目标 ImageFolder 结果](../../results/bw1000/2026-11-29/specialized-sdxl-ratchet-2996-native-imagefolder-three-actual-rows.json)FID 使用扩大后的冻结样本，两臂同规模。 [三臂原评分](../../results/bw1000/2026-11-28/specialized-sdxl-2823-six-new-images-three-arm-clip-diagnostic.json) |
| Z-Image-Turbo，科学插图 | 用已有 Style18 CP25、原融合底座和冻结 16 对，交两位独立评审盲评风格与结构同时合格率。 | 若科学插图未达到原门槛，使用 The Met Collection API 选明确标记公共领域且有图的陶瓷。按器形家族和时代分组，先核独立留出，再做原 Differential LoRA。 [原盲评包](../../results/bw1000/2026-11-27/specialized-zimage-style18-independent-blinding-and-native-render-package-local.json) · [The Met CC0](https://www.metmuseum.org/hubs/open-access) · [Collection API](https://metmuseum.github.io/) |
| HY-Motion 1.0，行走急停与转向 | 固定 Female1 B10 已核的校准版本。用真实脚部、小腿和双足着地资料检验完整 22 关节，核全部 201 列、缺帧和接触，随后确认原生 128 帧条件缓存。Male2 B9 留作开发。 | 对同一表演者按整试次处理，正式留出按表演者划分。某关节或相位失败就保留失败并停在数据侧。训练后报 R@1、MotionFD 与脚滑。 [真实标定对照](../../results/bw1000/2026-11-29/specialized-hymotion-female1-b10-spine3-chest-heading-native-input-diagnostic.json) · [ACCAD 数据及归因](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) |
| HunyuanVideo 1.5，单品转台 | 复用经过 25 个实际更新的 480p LoRA。以项目节点实际 GRES、PCI 绑定和设备权限为准，通过准入后复载 216 个张量，生成三件未见商品两臂对照。 | 用 ABO 自带旋转序列及自渲染共同扩充。每个物体使用自己的参考帧，按家族报跨帧主体稳定、闪烁和 Video CLIP。 [训练终态](../../results/bw1000/2026-11-27/specialized-hunyuanvideo-abo-v3-4560-25-native-updates-and-4561-independent-post.json) · [ABO CC BY 4.0](https://registry.opendata.aws/amazon-berkeley-objects/) |
| TRELLIS.2，工具与小家电单图重建 | 分开验证两条输入。形状编码器可用即对工具柜生成一份 O-Voxel 与形状 latent，使用实际 1024/2048 上限过原生 loader。DINOv3 条件权重在目标端仍需授权准入和同物体图像验证。物体自身失败才换下一件。 | 从相同资产提取网格真值与输入视图，按资产族切分。采用同一配准与表面采样口径，报告 Chamfer-L1、F-score@1% 和失败数。 [原始工具链](https://github.com/microsoft/TRELLIS.2/blob/main/data_toolkit/README.md) · [DINOv3 发布方](https://github.com/facebookresearch/dinov3) |
| Stable Fast 3D，商品材质估计 | 补齐原权重的有权使用副本后先抽取两条真实冻结特征。优先用恒定 PBR 的资产变体训练原 36 张量；空间变化标签需要逐点接口，独立验证可见点和 triplane 采样。 | 在同源几何上渲染 RGBA、相机和 PBR 真值。按资产及材质族留出，报固定视角 LPIPS 和三项 MAE。保持图像级标签的定义与原训练接口对应。 [原权重缺件记录](../../results/bw1000/2026-11-28/specialized-sf3d-original-weight-destination-metadata-recheck.json) · [官方权重入口](https://huggingface.co/stabilityai/stable-fast-3d) |
| VGGT-1B，室内相机位姿 | 优先完成已有 CP25 的 TUM 固定 20 槽对照，保留已知几何失败。若原候选不足，再用新数据继续训练原相机头。 | 用 TartanAir 隔离完整环境与轨迹作训练开发，真实 TUM 按完整录制留出，按时间戳配对 RGB 和官方动捕轨迹。先核相机坐标与双向重投影，主报 AUC@30，另报 @5/@15。 [原生复载](../../results/bw1000/2026-11-26/training-vggt-3493-cp25-original-native-3712-cpu-reload-pass.json) · [TartanAir 模态](https://github.com/castacks/tartanairpy/blob/main/docs/modalities.rst) · [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) |

## 一次筛选供四个底座制备输入

已在发布方目录核到下列资产页。它们构成候选清单。制备前将原始资产 ID、网格 SHA、家族、许可和历史暴露与已有四路台账对照，使用同一份资产家族划分。工具箱与工具柜按一个储物工具家族处理，台式钻床与手钻按一个钻具家族处理。源模型已提供 CC0 条款。 [Poly Haven 许可](https://polyhaven.com/license)

| 建议角色 | 家族 | 发布方原件 |
| --- | --- | --- |
| 复用训练候选和流水线对照 | 工具收纳、木质座具 | [工具柜](https://polyhaven.com/a/metal_tool_chest) · [工具箱](https://polyhaven.com/a/metal_toolbox) · [漆木凳](https://polyhaven.com/a/painted_wooden_stool) · [漆木长凳](https://polyhaven.com/a/painted_wooden_bench) |
| 新训练候选 | 夹持、紧固 | [台钳](https://polyhaven.com/a/bench_vice_01) · [棘轮扳手](https://polyhaven.com/a/ratchet_wrench) |
| 开发候选 | 钻具 | [老式手钻](https://polyhaven.com/a/vintage_hand_drill) · [台式钻床](https://polyhaven.com/a/drill_press_01) |
| 独立留出候选，历史暴露核验后冻结 | 光学仪器、照明、安防设备 | [工业显微镜](https://polyhaven.com/a/industrial_microscope) · [关节台灯](https://polyhaven.com/a/desk_lamp_arm_01) · [监控摄像机](https://polyhaven.com/a/security_camera_02) |

先取一件已用模型与一件新训练候选，锁定相机路径和坐标，记录可重建网格、纹理、分辨率、无效视图。复用同一源资产和帧编号，分别制备 SDXL RGB 与条件、HunyuanVideo 连续视频、TRELLIS.2 网格与对应视图、SF3D RGBA 与材质真值。每条都经过对应的原生读取。补充 ABO 时，只把目录中同一商品确有完整转台序列和网格的条目纳入跨模型候选。以商品 ID、网格指纹和家族归组，同一转台的所有帧只进同一划分，保留原归因。正式使用以目标端逐项核验为准。 [ABO 官方登记](https://registry.opendata.aws/amazon-berkeley-objects/)

## 调度与实验止损

1. **兑现已有权重。** Gemma 恢复定位、SDXL 盲评、InternVL 独立评分、Z-Image 双盲和 VGGT 原 20 槽可平行准备。分别报告结果、待授权文件和当轮实际缺件。性能参考继续沿用原 A100 口径。
2. **真实训练保持五项储备。** 优先补 MiniCPM 续训、Qwen OCR、SDXL 新资产、HY-Motion 完整缓存、TRELLIS.2 同物体缓存；SF3D 授权权重到齐后作为并行补位。每张卡片登记原入口和提交去重键，要有已核实的输入与权重、节点放置以及计划实际步数。MiniCPM 历史步骤 `1103606.5517` 的 32 个前向槽和一次优化器更新均未达到。新的从底座训练入口与旧恢复记录各自保留证据。SDXL 的 3 张实际解码只证明输入可读。评测与零卡准备独立统计。
3. **先验证首步，再扩训练。** 复用各底座原优化器、冻结范围和训练入口。开发筛选保留原底座及同预算对照，记录有限 loss、裁剪及实际参数差。涉及新配方的正式性能另建同口径参考。连续训练、恢复和独立新进程复载闭合后，用预先冻好的留出集验证领域收益。
4. **先覆盖十二个底座再增数量。** 每个底座限一个主方向，等待硬依赖期间可以制备该底座替补素材。持续记录已取得的权重、真实更新、训练恢复、独立盲测、通用能力保持和新进程复验。无收益时归档同预算负结果，并为同一底座切换已预选的次方向。
