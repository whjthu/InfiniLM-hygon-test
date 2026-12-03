# 近期论文方法训练清单 · 视觉语言 10 项

五个原版基座各两项。所有计划保留完整原版模型，在项目真实数据上复刻论文的一个具体方法。训练卡数、步数和效果阈值是计划值，现有证据单列。

| 编号 | 原版基座 | 要验证的方法 | 正式主臂 | 当前可用的基础 |
|---|---|---|---|---|
| P01 | Qwen3-VL-8B-Instruct | 秒与时分秒时间标记混训 | 64 卡，256 步 SFT | DAVIS 有评测件，训练片段待补 |
| P02 | InternVL3.5-8B-HF | MPO 后接 GSPO | 64 卡，128 + 128 步 | USGS72 和输入代码已有，数值奖励与正式事件待补 |
| P03 | Gemma-3-4B-IT | 抽样教师分布蒸馏 | 64 卡，384 步 | VizWiz 12k 和教师候选已有，待接蒸馏 |
| P04 | LLaVA-OneVision-1.5-8B-Instruct | 图像概念反频率采样 | 64 卡，384 步 | COCO 小集和 6k 候选已有，需核编码器和 EOS |
| P05 | MiniCPM-V-4.6 | 分类可验证奖励强化微调 | 64 卡，256 步 GRPO | 八物种数据和 SFT CP2 已有，待接真实 RL |
| P06 | InternVL3.5-8B-HF | 连续 IoU 奖励的指代定位 | 64 卡，256 步 GRPO | GQA 图及场景图已收齐，需派生唯一目标框 |
| P07 | MiniCPM-V-4.6 | 固定训练剂量的自适应数据搜索 | 64 卡，选中配方 192 步 | 已有 3,996 题训练池，待接配方和开发反馈 |
| P08 | Gemma-3-4B-IT | 跨数据集复用少样本选择器 | 64 卡，128 步 | COCO 与 VizWiz 有候选，待落实源选择器 |
| P09 | Qwen3-VL-8B-Instruct | 计数过程中的点位监督和奖励 | 64 卡，192 + 128 步 | 5,006 题有原图，待逐题绑定实例掩码 |
| P10 | LLaVA-OneVision-1.5-8B-Instruct | 渲染自身预测并迭代修框 | 64 卡，128 + 128 步 | COCO 有实例，轨迹与多图生成接口待验 |

### P01 · Qwen3-VL 混合时间标记

- **论文。** Qwen3-VL Technical Report v2（2025）为视频时间块添加文本时间前缀，训练同时使用秒和时分秒。复刻时间格式混训，固定视频解码、帧序、实际时间和生成上限。 [论文 §2.3、§5.9](https://arxiv.org/html/2511.21631v2)
- **数据。** 共享盘 `davis17-paired-frame-cadence-eval-v1` 有 75 段确认评测，含来自七个序列的 14 段预检。此版本沿既有评测用途。正式计划从独立、有训练用途的 DAVIS 序列按掩码和帧时间派生对象可见区间，按原序列隔离。最低 30 个训练序列，开发与盲测各至少八个原序列，短裁剪按所属原序列统计。 [DAVIS 评测原件](../tasks/eval-davis17-sam2-cadence14-75-r2-20261203.json)
- **训练与对照。** 八卡用获准训练片段做完整视觉位置校验和两个真实 SFT 更新，验证两种格式映射到同一组帧。正式使用 64 卡，每臂 256 步、每步 128 条，共 32,768 次曝光。各臂为同一原模型始终用秒或固定随机交替两种格式，另报格式本身的 token 开销。
- **判定与接口。** 时分秒盲测 Acc@IoU 0.5 至少 +5 个百分点，秒格式最多降 1 个百分点；报区间 mIoU、首尾秒误差和格式失败。复用 `tools/vlm_long_training/davis_cadence_eval.py` 的帧资产读法，补帧 PTS、对象遮挡区间、训练分片与 Qwen 视频时间标记接入。

### P02 · InternVL 地震图表的 MPO → GSPO

- **论文。** InternVL3.5 v2（2025）先以已有偏好对做 MPO，组合 DPO、BCO 和生成损失，再用当前策略生成的组样本做 GSPO。其序列重要性比率按响应长度归一，报告的在线阶段没有参考模型约束。 [论文 §2.3](https://arxiv.org/html/2508.18265v2)
- **数据。** USGS72 有真实图表与答复，历史还无可确认更新。正式扩到至少 8,000 训练题和 1,000 训练事件，开发、盲测各至少 200 不同事件，按事件及时间隔离。训练题由冻结基座生成候选，依据数值、量纲及解析结果构成固定偏好对。 [原 USGS72](../tasks/training-internvl-usgs72-native-first2-hip-v1.json) · [数据合同](portfolio-domain-vlm-2026-12-04.zh-CN.md#d-vlm06--internvl-地震图表数值与单位)
- **训练与对照。** 八卡各完成真实 MPO 和 GSPO 更新并重载，核三项离线损失、在线组优势和序列比率。正式用 64 卡，128 步 MPO × 128 偏好对＋128 步 GSPO × 32 题 × 4 响应，即 16,384 对曝光、4,096 次在线题曝光与 16,384 条 rollout。对照为 256 步纯 MPO 和 256 步纯 GSPO，另报各臂真实 GPU 小时和等资源点。D-VLM06 使用数值 Huber，可作监督参照。
- **判定与接口。** 盲测数值和单位同时正确率较两个单阶段最佳臂 +3 个百分点，按事件报告区间和极端单位出错率。复用 InternVL USGS72 原生数据和载入路径，补多模态 current-policy rollout、纯数值奖励、MPO 三项损失及 GSPO 断点和 log-prob 归档。

### P03 · Gemma 抽样教师分布

- **论文。** Gemma 3 Technical Report v1（2025）按教师概率为每个位置抽样 256 个 logits，重新归一化抽中的概率，用学生交叉熵拟合。复刻抽样分布目标。 [论文 §2.2](https://arxiv.org/html/2503.19786v1)
- **数据。** `vizwiz-gemma-joint-12000-512-v1` 有 12,000 张训练图/24,000 行和 512 张开发图/1,024 行。旧未加权 CP384 为冻结教师候选。以独立的 `vizwiz-gemma-horizon768-confirmation-256-v1` 的 128 可答、128 不可答图确认效果；教师缓存只生成于训练数据，由清单明确禁止访问盲测。 [原训练绑定](../tasks/training-gemma-vizwiz12000-answerweight384-ready-review-r2-20261204.json) · [独立评分配方](../tasks/eval-gemma7363-vizwiz-fresh256-cp384-20261203.json)
- **训练与对照。** 八卡检查 token ID、逐位置概率和 assistant mask 后完成两个更新。正式三臂各 64 卡、全局批 128、384 步、49,152 次曝光，比较 hard CE、固定 top-256 和按概率抽样的 256 项蒸馏。固定同一学生基座、可训练张量和顺序；教师导出时间和盘占用单列。D-VLM03 的 1.5 倍权重是样本加权方法，可另作参照。
- **判定与接口。** 预注册可答性 AP 为主指标，较 hard CE +3 个百分点并超过 top-256，可答 VQA 至多下降 1 个百分点。报误拒、误接收、NLL 与失败。复用 `tools/vlm_long_training/vizwiz_sft.py` 和 `vizwiz_endpoint_flow.py`，补教师稀疏导出、抽样去重、词表与目标位置绑定以及 Swift sparse CE 恢复。

### P04 · LLaVA 图像概念平衡采样

- **论文。** LLaVA-OneVision-1.5 v3（2025）用 MetaCLIP-H/14 对齐图像与概念表，按余弦找 top-k 概念，并以概念反频率加权采样。此项复刻采样机制，所有臂固定同一版图注。 [论文 §3.2](https://arxiv.org/html/2509.23661v3)
- **数据。** `vlm14-coco2017-caption-sft-pilot-v1` 实有 64／16／16 图与 640 个非 crowd 实例。共享版 `gen02-coco2017-captions-6000-256-fixed-holdouts-v2` 候选为 6,000／256／256 图，正式逐图用途待闭合。按原图、近图与来源去重；真实实例标签用于评分尾部类。 [COCO 发布](datasets/domain-priority-releases-20261202.json) · [6k 实际记录](../../results/bw1000/2026-12-03/two-64-card-training-admissions-and-coco6000-review.json)
- **训练与对照。** 八卡从真实小集验证 MetaCLIP 向量近邻、复权和同前缀 EOS，完成两步。正式 64 卡、384 步、全局批 128、49,152 次曝光，比较均匀图像采样、图注词反频率采样和论文图像相似度版。指定组级重复上限。D-VLM07 的变量是响应中的实例证据，此项只改抽样。
- **判定与接口。** 尾部类盲测物体提及 F1 较均匀臂 +3 个百分点，整体 CIDEr 相对最多退化 2%，CHAIR 恶化不超过 1 个百分点。复用 `tools/vlm_long_training/prepare.py` 和 `launch.py`，补 MetaCLIP/概念表版本、权重生成、恢复采样和原入口自然终止。

### P05 · MiniCPM Visual-RFT 八物种分类

- **论文。** Visual-RFT v1（2025）对分类使用正确类别与应答格式两项奖励，按组进行强化微调。此项冻结八个科学名和确定性同义词映射。 [论文 §3.2.1](https://arxiv.org/html/2503.01785v1)
- **数据。** `wildlife-species-v2` 有 2,069／339／293 条，按观察记录、作者与近图隔离。旧八卡 `.7292` SFT 两步和 `.7298` 独立重载可复用为原生入口证据。正式扩大到 8,000 训练、800 开发、800 个新盲测观察记录，保存原逐图许可。 [真实发布和 SFT](../tasks/training-slurm-refill-gbif-wildlife-research256-qualified-20261203.json) · [独立读回](../../results/bw1000/2026-12-03/qwen-registry-utc-repair-and-gbif-two-update-independent-readback.json)
- **训练与对照。** 原生 MiniCPM 八卡用真实四响应组做两个 GRPO 更新和独立检查点重载。构造格式合格但类别错的探针，确认只能领格式奖励。正式 64 卡、256 步、每步 32 题×4 响应，即 8,192 次题曝光和 32,768 条 rollout。与同起点、同题序 SFT 配对，分别记录监督 token 和 GPU 小时。已有 D-VLM10 仅在同剂量时复用作 SFT 控制。
- **判定与接口。** 独立盲测宏 F1 较 SFT +5 个百分点且准确率 +3 个百分点，保留所有无效输出和稀有类召回。复用 `tools/gen_long_training/gbif_species.py`、`minicpm.py`、`tools/vlm_long_training/score_public_classification.py`，补真实多模态 rollout、奖励和策略/RNG 状态恢复。

### P06 · InternVL 用连续 IoU 奖励定位目标

- **论文。** VLM-R1 v2（2025）在指代表达理解里用连续 IoU 作为准确奖励，并对 JSON 框格式计奖励。复刻 REC 连续分数，用二值 IoU 奖励与纯 SFT 控制。 [论文 §4.2](https://arxiv.org/html/2504.07615v2)
- **数据。** GQA 图、问答及场景图官方包已收齐。旧 56 训练/8 开发与 96 图留出用于问答。正式从场景图生成唯一目标项，计划 ≥8,000 训练题、≥3,000 张图，开发和新盲测各至少 500 张不同图，保留相似物与遮挡分层，固定图权利和框坐标。 [GQA 数据交接](datasets/domain-longrun-data-handoff-20261203.zh-CN.md) · [历史 96 图](../tasks/training-internvl-gqa56-cp25-confirmatory-val96-hip-v1.json)
- **训练与对照。** 八卡先核原图框到 HF 视觉图块映射，生成一组候选完成两次更新。正式各 RL 臂 64 卡、256 步、32 题×4 响应，8,192 次题曝光/32,768 条响应。固定格式、采样和 KL，用框 SFT、IoU≥0.5 二值和连续 IoU 三臂。D-VLM05 优化方向问答对称性，此处直接评价目标框。
- **判定与接口。** 连续奖励较二值臂 mIoU +0.03，Acc@0.5 不下降；附 Acc@0.75、未见类与非法框，通用 GQA 下降最多 2 个百分点。复用 `tools/freeze_internvl_gqa64_train56_internal8.py` 的媒体校验，补唯一指代派生、严格框 parser、多模态 RL 接缝与图组盲评。

### P07 · MiniCPM 固定预算的数据配方搜索

- **论文。** AutoSFT v1（2026）固定底座与 SFT 过程，每轮从同一初始点重训，并在共同 token 预算下按开发反馈迭代数据选择、排序及修订。本项复刻其数据实验闭环，将动作限定为可审阅的组重权、难题重采样及可验证标签修复。原论文实证是语言指令任务。 [论文 §2、§3](https://arxiv.org/html/2610.22194v1)
- **数据。** `minicpm-coco-openimages-relation-materialize-v2` 训练 3,996 题/1,167 组、开发 226 题/77 组；COCO 保持性 210 题/73 组，新增独立 Open Images 盲测 360 题/92 组。初始题池固定，标签修复只使用训练实例几何。 [合并版](../tasks/training-minicpm-relation-expansion-native-pilot2-r2-20261203.json) · [确认集](../tasks/training-minicpm-spatial-relation-open-images-expansion192-20261203-r3.json)
- **训练与对照。** 八卡实做两个配方各两步，记录实际行 ID 和 SHA。搜索最多六轮，每轮 32 步，统一训练 token 和反馈次数。人工静态配方、同预算固定搜索、自适应配方各定一个结果，从同原基座各做 64 卡、192 步、全局批 128、24,576 次曝光上限，增加有效监督 token 配额控制。D-VLM09 的数据源变量固定在三臂共同候选池。
- **判定与接口。** 在独立 360 题上，目标超过两个最佳对照 +3 个百分点，COCO 下降至多 2 个百分点；报告找配方的总工时、标签抽检和关系分层。复用 `tools/gen_long_training/prepare_minicpm_relation_expansion.py`、`minicpm.py`，待接受限操作、预算回执、逐轮重训及开发反馈接口。

### P08 · Gemma 复用一次训练的跨源数据选择器

- **论文。** OnceSelect v3（2026）用冻结 CLIP ViT-B/32 表示图像和用户指令，在源域聚类、训练未完全收敛的轻量选择器；目标域复用，结合低置信优先、按簇配额及 k-DPP 控制冗余。 [论文 §3](https://arxiv.org/html/2605.26761v3)
- **数据。** 源为 6,000／256／256 的 COCO 图注候选，训练用途闭合后只读取源训练图及其指令。目标 VizWiz 有 12,000 训练图/24,000 行，以 15% 的照片组得到 1,800 图/3,600 行，两行同进出；保留 512 开发和 256 盲测图。目标答案及留出件不参与选样。 [COCO 交接](datasets/domain-longrun-data-handoff-20261203.zh-CN.md) · [VizWiz 数据](portfolio-domain-vlm-2026-12-04.zh-CN.md#d-vlm03--gemma-可答照片少误拒)
- **训练与对照。** 先在源训练图冻结 CLIP 嵌入、聚类中心与选择器，CPU 核固定随机种子和互斥性，八卡每臂两步验证。正式各 64 卡、128 步、全局批 128，即 16,384 次曝光；对比随机、低置信度和低置信度＋按簇 k-DPP 的等量子集，附同更新上限的全池参照。此处只改样本选择，P03 单独改蒸馏监督。
- **判定与接口。** 独立盲测可答性 AP 较随机 +3 个百分点，且至少保持全池 AP 的 98%，同步报可答 VQA、误拒、簇覆盖和离线选择开销。复用 `tools/vlm_long_training/vizwiz_sft.py`、`vizwiz_endpoint_flow.py`，补源选择器与 CLIP 版本、k-DPP 和照片组级固定数据清单。

### P09 · Qwen 计数过程中的点位证据

- **论文。** Thinking with Visual Grounding v1（2026）先用带框或点的定位轨迹做冷启动 SFT，再联合优化答案与推理过程的视觉定位。点位模式按独立实例掩码匹配计分。原论文基座为 Gemma3-4B-IT，本项目以完整 Qwen3-VL-8B 验证方法迁移。 [论文 §3、§4](https://arxiv.org/html/2606.16122v1)
- **数据。** COCO count 共 5,006／520／528 题、2,389 张训练图和 247 张留出图，旧 MiniCPM 有 CP240。用原图、类别和实例 ID 绑定真值掩码，排除 crowd 和语义歧义，记录覆盖与失效。旧 MiniCPM 作为外部参照。 [冻结数据配方](../tasks/training-minicpm-coco-count-relation-size-dcu8-v1.json) · [数据与检查点记录](domain-training-evaluation-queue-2026-12-02.zh-CN.md)
- **训练与对照。** 八卡先核真掩码点、格式、文本 loss 边界与真实更新。正式 64 卡，SFT 192 步×128＝24,576 题曝光，RL 128 步×32×4＝16,384 条响应。比较直接答、等长度文字推理和显式落点，落点 SFT 后再做有无 grounding reward 的同剂量对照。D-VLM01 的目标是静态文档段落归属。
- **判定与接口。** 同样生成上限下，精确计数准确率较等长文字臂 +3 个百分点且点 F1≥0.75，报告计数 MAE、重复点与类别分层。复用 `tools/gen_long_training/coco_object_questions.py` 和 `tools/m01_bootstrap_trace.py`，补真实掩码映射、点位匹配、逐 token log-prob 和奖励。

### P10 · LLaVA 将自身预测框叠到原图再迭代

- **论文。** Iterative Visual Thinking and the Self-Correction Mirage v2（2026）用学生原错误框和教师修正轨迹做 SFT，再以 IoU 奖励做轨迹 GRPO。论文 +2.4 个百分点来自事后按真值挑每题最好的一步，原文观测到无真值停止策略没有正收益。用完整 LLaVA 复刻训练和真实停步诊断。 [论文 §3–6](https://arxiv.org/html/2606.13156v2)
- **数据。** COCO pilot 64／16／16 图及 640 个非 crowd 实例用于核几何；正式共享 P06 的 GQA 图及唯一目标框派生，目标 ≥3,000 训练图和 500 新盲图。训练轨迹从 LLaVA 自己的错误框起始，冻结教师版本和拆分，排除 POPE 与近图泄漏。 [COCO 小集](datasets/domain-priority-releases-20261202.json) · [GQA 交接](datasets/domain-longrun-data-handoff-20261203.zh-CN.md)
- **训练与对照。** 八卡用真实图预测、绘框、重新入模完成至少一次 SFT 和一次带真实轨迹的 GRPO 更新后重载。正式 64 卡 SFT 128 步×128＝16,384 轨迹曝光，GRPO 128 步×32 题×8 轨迹＝32,768 条轨迹，每轨迹最多三次预测。对照为一次预测、等次数独立重采样和乱框反馈，固定到同测量预算。用户及反馈指令保留 mask。
- **判定与接口。** 固定停在第 0、1、2 步及一个用开发集冻结的无标签策略。等推理时间部署臂 Acc@0.5 目标 +2 个百分点，Acc@0.75 不降；真值挑最好步单报上界。失败按分母保留，部署无增益则提交负结果和重载适配器。复用 `tools/vlm_long_training/prepare.py`，补多图缓存、教师轨迹、轨迹级策略损失和停步评分，先解决真实原图自然终止。D-VLM08 的静态偏好对不使用图像反馈。 [LLaVA 原入口边界](domain-execution-vlm-20261201.zh-CN.md)

## 共同执行和交付标准

- 保留原视觉入口、精度、模板、长度和可训练范围。64 卡 SFT 默认每卡 batch 1、累积 2；多图、偏好对及 RL 按各条指定的样本单位，另报真实 token 和 GPU 时间。128 卡只作为同全局批和剂量的扩容对照，卡数与实测收益分开。
- 每条先用真实输入核零步输出、梯度、真实更新和新进程恢复。正式训练至少保存 25%、50%、75%、100% 的适配器、优化器、调度器、各 rank RNG 及数据游标。RL 另保真实策略更新、旧/新 log-prob、比率、组优势、奖励分项及失败。
- 共用历史控制必须满足同模型、数据、训练剂量和评价口径，满足则直接使用。评测按图、事件、视频或观察组做配对区间。盲测只在模型选择后使用。输出可重载适配器、逐项分数、失败分母、时间及显存、数据和源码 SHA；真实输入和大体积轨迹放共享存储。
