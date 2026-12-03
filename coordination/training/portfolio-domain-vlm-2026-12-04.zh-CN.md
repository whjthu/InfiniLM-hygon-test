# 领域模型训练清单 · 视觉语言 10 项

每个原版基座各做两项。五个基座均保留完整参数和原视觉入口。LoRA 在完整模型上训练，交付时与确切原版底座绑定。卡数和步数是正式训练的规划，实际可提交性取决于精确数据、脚本、恢复和队列收据。以下状态取自仓内已归档证据。

| 编号 | 原版基座 | 交付能力 | 正式规模 | 证据到哪一步 |
|---|---|---|---:|---|
| D-VLM01 | Qwen3-VL-8B-Instruct | 从实拍文档定位同行段落、区分邻段文字 | 8 台 / 64 卡，384 步 | 完整训练数据、原生试训、独立 CP2 和 64 卡预检已有记录 |
| D-VLM02 | Qwen3-VL-8B-Instruct | 街景指定区域转写，同时保留图文问答 | 8 台 / 64 卡，960 步 | 大数据和旧 CP960 已有，新保留损失待实现及验证 |
| D-VLM03 | Gemma-3-4B-IT | 低质量照片可答时少误拒，不可答时可靠拒答 | 8 台 / 64 卡，384 步 | 派生数据、64 卡两步和独立 CP2 已通过，待正式用途及接单记录 |
| D-VLM04 | Gemma-3-4B-IT | 跨馆藏识别七种艺术品类型 | 8 台 / 64 卡，192 步 | 馆内已有成果；跨馆藏训练与盲测数据待扩 |
| D-VLM05 | InternVL3.5-8B-HF | 物体空间方向及正反问一致 | 8 台 / 64 卡，512 步 | 原生小集可复用，正式 GQA 成对关系数据待发布 |
| D-VLM06 | InternVL3.5-8B-HF | 地震图表读震级、深度及单位 | 8 台 / 64 卡，256 步 | 72 条原样本和接入代码可复用，未确认 GPU 更新，生产事件集待扩 |
| D-VLM07 | LLaVA-OneVision-1.5-8B-Instruct | 给真实照片生成有物体证据、自然终止的描述 | 8 台 / 64 卡，384 步 | 真图小集已发布，原 EOS 未过，正式数据与长训入口待验 |
| D-VLM08 | LLaVA-OneVision-1.5-8B-Instruct | 拒绝图中不存在的物体与错误关系 | 8 台 / 64 卡，256 步 | 有图与实例来源，训练偏好对及 DPO 入口待补 |
| D-VLM09 | MiniCPM-V-4.6 | 跨 COCO、Open Images 的左右、上下关系判断 | 8 台 / 64 卡，192 步 | 真实合并数据与旧 CP192 都有，64 卡同口径对照和派生剂量待验 |
| D-VLM10 | MiniCPM-V-4.6 | 自然观察照片的八物种科学名识别 | 8 台 / 64 卡，256 步 | 野生物料与原 8 卡 CP2 已有，64 卡前需补独立观察覆盖和用途 |

### D-VLM01 · Qwen 文档段落归属

- **数据** `hiertext-official-paragraph-region-association-v1`。训练 8,826 题、891 张照片、753 组，开发 1,688 题、170 张照片、161 组。正式封存盲测 1,633 题、149 组。原标注与照片按现有单独归因清单使用，按拍摄组隔离。
- **训练** 在整张照片上输入明确的文字行区域与候选段落，训练 A/B 选择。使用原 `qwen3_vl`、4096、SDPA、梯度检查点和语言 LoRA，保持冻结视觉及对齐模块。64 卡 BF16 每卡 batch 1、累积 2，384 步、49,152 次曝光，建议 CP96/192/288/384。
- **验收** 对比原版 Qwen、框中心距离和最近边缘规则，按独立图组算准确率及区间。目标较原版 +5 个百分点且超过几何基线，失败率 ≤5%，附 TextVQA 保持性。几何开发基线已有 1,256/1,688，历史开发结果不选盲测策略。
- **入口与余项** 复用 `tools/prepare_qwen_hiertext_paragraph.py`、`tools/m01_bootstrap_trace.py`、`tools/vlm_long_training/predict_hiertext_paragraph.py` 和 `score_hiertext_paragraph.py`。已有 `.7464/.7466/.7475` 数据、2 步和读回，64 卡预检成功。核正式接单身份与新鲜位置，完成 384 步后才对 1,633 题生成预测。 [技术与数据记录](../../results/bw1000/2026-12-04/qwen-hiertext-paragraph-7464-7466-7475-qualified64.json) · [正式候选](../tasks/training-slurm-refill-qwen-hiertext-paragraph384-qualified-r2-20261204.json)

### D-VLM02 · Qwen 街景区域转写与问答保持

- **数据** TextOCR v0.1 `vlm05-textocr-regions-grid-v1` 有 151,955 条训练区域、21,105 张训练图，14,506 条开发区域、2,023 张开发图，封存 16,000 条盲测区域、1,000 张图。TextVQA 问答与原 `qwen-textvqa-region-replay-balanced60000-v1` 同源。旧 101 题保持性结果供判断问题，不能替代新正式留出。
- **训练** 沿已有 64 卡、960 步、全局 batch 128 和 122,880 次曝光，固定训练媒体和混合采样表，保留原 OCR 转写 CE。在训练内的 TextVQA 答案位置增加冻结的 TextVQA CP960 教师 logits 保持项，并以 λ=0 做等剂量对照。教师只读取训练分片，按词表、答案掩码及模型 SHA 预生成到共享盘，线上训练保持单份学生底座。新 λ 只在开发集选择一次。
- **验收** TextOCR 区域字词 F1 和顺序，失败和超长目标单列。目标保留纯 OCR 适配器相对原版至少 75% 的区域 F1 收益，同时独立 TextVQA 至少在原版 −1 个百分点以内。旧 `.7294` 的 101 题结果为原版 46.73%、TextVQA CP960 51.88%、混合 CP960 44.85%，据此拒绝直接扩大旧混合配方。
- **入口与余项** 复用 `tools/vlm_long_training/textocr_sft.py`、`textocr_score.py`、`qwen_textvqa_holdout.py` 和 `tools/m01_bootstrap_trace.py`。当前大数据和两类教师检查点有记录。补齐训练内教师缓存、词表和目标位置绑定、KL 权重为零的数值对照、新保持性盲集及 64 卡两步。 [TextOCR 数据和旧训练](../tasks/training-qwen-textocr-grid-dcu64-v1.json) · [旧混合负结果](../../results/bw1000/2026-12-04/qwen7294-fixed-textvqa-retention-and-ready-stock.json)

### D-VLM03 · Gemma 可答照片少误拒

- **数据** `vizwiz-gemma-joint-12000-512-v1`，12,000 张训练图对应 24,000 行，512 张开发图对应 1,024 行。权重版从相同清单派生，顺序、图片和问答原文保持一致。只对 8,974 条可答直接回复标注 1.5 倍权重，3,026 条不可答直接回复和 12,000 条可答性判断均保持原权重。
- **训练** 原 Gemma 512、SDPA、梯度检查点关闭、冻结视觉、语言 LoRA。Swift 4.4.2 非二值 `loss_scale` 已经真实模板与拼批验证。64 卡、全局 batch 128、384 步、49,152 次曝光，CP96/192/288/384。旧 12k 未加权 `.7363` 是等步数对照。
- **验收** `vizwiz-gemma-horizon768-confirmation-256-v1` 冻结 128 张可答与 128 张不可答图。原版、未加权 CP384、加权 CP384 使用同评分器和精确提示。可答误拒下降至少 5 个百分点，可答 VQA 下降不超过 1 个百分点，不可答拒答下降不超过 3 个百分点。已使用的历史盲测单列保持性。
- **入口与余项** `tools/vlm_long_training/vizwiz_answer_weight_data.py`、`launch_vizwiz_answer_weight.py` 和 `vizwiz_endpoint_flow.py`。`.7472` 通过 target CPU，`.7477` 64 卡两步，`.7481` 独立 CP2。正式队列工具已通过配方和位置核验。正式提交前绑定派生数据 SHA、用途评审和接纳收据，效果仍待 384 步盲评。 [正式配方](../tasks/training-gemma-vizwiz12000-answerweight384-ready-review-r2-20261204.json) · [两步与检查点](../../results/bw1000/2026-12-04/Gemma-vizwiz-answerweight384-pilot7477-cp2-independent-terminal.json)

### D-VLM04 · Gemma 跨馆藏七类艺术品识别

- **数据** `cleveland-cc0-artwork-types-v1` 实有 879／127／114 条训练、开发、盲测。七类为陶瓷、素描、绘画、照片、版画、雕塑、纺织。馆外扩充拟用发布方明确标为开放获取的馆藏图，统一七类定义。正式规模以至少 6,000 训练物件、700 开发物件、独立馆藏盲测 700 件为目标，按馆藏 ID、系列、作者和近图去重。`fresh140` 每类 20 张要求及排除规则已写成方案。
- **训练** 完整 Gemma 原视觉预处理和语言 LoRA，短标签监督与类别平衡采样。扩充合格后用 64 卡、全局 batch 128、192 步、24,576 次曝光，每 48 步保存。同等样本数的 Cleveland-only SFT 作为跨源对照。现有 879 件规模保留原 8 卡/128 步配方。
- **验收** 同指令并用相同七项限选解码核原版、馆内 CP128 和跨馆适配器。独立馆藏宏 F1 较馆内适配器至少 +5 个百分点，各类召回和触顶同时报告。旧 `.7313/.7330` 为 109/114、宏 F1 95.58%；裸底座当时 114/114 触顶，须有同限选解码的新底座对照才能解释分类收益。
- **入口与余项** `tools/vlm_long_training/prepare_cleveland_closed7.py`、`public_classification_run.py`、`public_classification_endpoint.py` 和 `score_public_classification.py`。现有馆内数据、原生训练和分数可复用。补独立馆藏许可及标签映射、跨馆藏划分和一轮完整片段恢复。 [馆内结果](../../results/bw1000/2026-12-03/sdxl4293-whisper7332-cleveland7330-actual-research-results.json) · [新留出方案](../tasks/prepare-cleveland-cc0-closed7-fresh140-20261203.json)

### D-VLM05 · InternVL 空间方向和逆关系一致性

- **数据** 官方 GQA 图、问答、场景图三包已收齐。历史真实小批为训练 56、内部开发 8，另有 96 图布置双臂留出，原 192 槽仅作旧配方证据。正式训练至少 12,000 条成对方向题、3,000 张训练图，开发和新盲测各至少 500 张图。按图切分并核主体、客体框和反向关系，待逐图权利清单与派生 release。
- **训练** 相同图片上交换主客体，分别监督方向；对逆置选项重排后的 logits 加对称 KL。用 λ=0 的同剂量 CE 与新方法对照。保留原 InternVL HF 视觉图块、4096、SDPA、梯度检查点和冻结视觉骨干。64 卡、全局 batch 128 条题、512 步、65,536 条题曝光，CP128/256/384/512，正反题成组采样。
- **验收** 同图同题对比原版、历史 CP25 和同剂量 CE。新图方向宏准确率及正反一致性各至少 +3 个百分点，按图片配对区间下界大于零。附非方向 GQA 保持性，保留遮挡、歧义和缺失项。
- **入口与余项** `tools/freeze_internvl_gqa64_train56_internal8.py`、`code/bw1000/training-internvl-gqa56-native-arrow-CPU-epoch1-v1/native_route.py`、`tools/score_internvl_cp25_confirmatory_val96_in_place.py`。补真实大样本、成对归并及 KL 的梯度接缝。正式 score 只读同一 release 的封存标签。 [交接证据](datasets/domain-longrun-data-handoff-20261203.zh-CN.md) · [历史确认集](../tasks/training-internvl-gqa56-cp25-confirmatory-val96-hip-v1.json)

### D-VLM06 · InternVL 地震图表数值与单位

- **数据** 冻结 USGS72 原训练输入和数值指标，历史目标实验没有可确认的 optimizer 更新，原句柄保留。拟基于公开 USGS 事件及来源渲染形成 ≥8,000 条图表问答、≥1,000 独立训练事件；开发与盲测各 ≥200 新事件，按事件和时间段隔离。每条固定震级、深度、量纲与数值来源。Gemma 的历史96确认例可提供评分口径，不能算 InternVL 效果或充作新盲测。
- **训练** 原 InternVL HF 视觉图块和语言 LoRA。使用结构化 `value/unit` 答案，在单位统一后的数值标记上增加 Huber 辅助目标。对照只用同批监督 CE。64 卡、全局 batch 128、256 步、32,768 次曝光，每 64 步保存。训练数据达到正式门槛前只利用 72 条做接口修复与最小诊断。
- **验收** 新事件数值与单位同时正确率较等剂量 CE +5 个百分点，报深度 MAE、震级误差、非法单位、各量纲及极端值分层，另看原 GQA 保持。正负号和单位换算边界由固定评分器处理。
- **入口与余项** 复用 `code/bw1000/training-internvl-usgs72-native-first2-hip-v1` 及 `tools/dispatch_internvl_usgs72_cpu_once.py`，参考 `tools/materialize_gemma_usgs72_matched_dev36.py` 的数据合同。补新事件集、分词数值读取与 Huber 接缝，冻结一致输入，并对新 scope 重新证原生更新和恢复。 [InternVL 原件及状态](../tasks/training-internvl-usgs72-native-first2-hip-v1.json) · [指标来源](domain-execution-vlm-20261201.zh-CN.md)

### D-VLM07 · LLaVA 视觉证据约束的自然描述

- **数据** `vlm14-coco2017-caption-sft-pilot-v1` 已有 64／16／16 张独立照片，关联 640 个非 crowd 实例。复用共享 COCO `gen02-coco2017-captions-6000-256-fixed-holdouts-v2` 的 6,000／256／256候选作为媒体来源。正式转成 LLaVA 专用满分辨率字幕，按照片、近图、摄影者拆分，保留原实例及术语映射，逐图核训练用途，排除 POPE 原图和同内容图。
- **训练** 原 OneVision 4096、eager、梯度检查点关闭和语言 LoRA。监督带实例证据的原图描述，自然 EOS 放在原响应边界；单独核对同前缀终止 logit。64 卡、全局 batch 128、384 步、49,152 次曝光，每 96 步保存。旧 CLEVR `.5840` 两臂每 64 个同输入的 EOS 均未成 argmax，只作负诊断。
- **验收** 对比原版和未加实例条件的等剂量描述 SFT。用封存真实图核 CIDEr、CHAIR 和自然 EOS。目标 CHAIR 降至少 3 个百分点、CIDEr 下降不超过 2%、自然终止率 ≥99%，触顶也计失败。
- **入口与余项** `tools/vlm_long_training/prepare.py` 及 `launch.py`，复用 `code/bw1000/training-llava-clevr-same-prefix-eos-v1` 的原前缀诊断。补 6,000 图派生发布的使用范围、确认 EOS 是原入口或模型问题，并核对应 GPU 启动和 checkpoint 恢复。 [真实数据发布](datasets/domain-priority-releases-20261202.json) · [LLaVA 原生边界](domain-execution-vlm-20261201.zh-CN.md)

### D-VLM08 · LLaVA 物体和关系幻觉抑制

- **数据** 从上一项有官方实例证据的 COCO 照片中构建同图同提示的偏好对。保留一条受支持描述，替换一个经筛查确实不在图中的物体或改变一条明确的几何方向作为负例。COCO 标注可能漏物体，未能判定的负例排除。正式目标 ≥12,000 对、≥6,000 图，开发 ≥500 对，并留出真实 POPE 三套各自原分母。已核 500 个 POPE 图号排除与 74 张有可比内容哈希，完整内容排除和偏好对仍缺。
- **训练** 完整 LLaVA-8B、冻结视觉、原 eager。先使用验明终止边界的同预算 SFT 作为初始化；再做 DPO，β 初选 0.1，原 SFT 作为不更新的参考，参考 log-prob 以完整序列掩码预计算。64 卡、每优化步 128 个偏好对、256 步、32,768 对曝光，CP64/128/192/256。重算开销和参考缓存分别记录。
- **验收** 和同起点继续 SFT 的对照测试 POPE 随机、热门和对抗三套，同时核同一 COCO 描述留出。目标 POPE macro F1 +3 个百分点，CIDEr 下降 ≤2%，空答和生成触顶不得以正确拒答计入。
- **入口与余项** `tools/vlm_long_training/pope_assets.py` 管盲评资产，`tools/vlm_long_training/prepare.py` 可复用媒体及模板入口。DPO 接入尚缺，需实现首批 reference/policy 同权重 ratio、chosen/rejected 位置及 mask 校验，再做一次真实更新和配对读回。 [COCO/POPE 数据原件](datasets/domain-priority-releases-20261202.json) · [DPO/EOS 实施边界](domain-execution-vlm-20261201.zh-CN.md)

### D-VLM09 · MiniCPM 跨照片源判断空间关系

- **数据** `minicpm-open-images-geometry-dual-license-v1` 与原 COCO 关系数据已形成独立合并版 `minicpm-coco-openimages-relation-materialize-v2`。合并训练 3,996 题、1,167 组，开发 226 题、77 组；原 COCO 保持性 210 题、73 组。新域盲测试用冻结的 360 题、92 个 Open Images 独立图组。两套分数各报分母。
- **训练** 保留原 MiniCPM 原生图文入口、4096、SDPA、无梯度检查点、冻结视觉和对齐模块、保留 5 步预热。在同一总剂量下加去重后的 Open Images 方向题，限定左右和上下，不混入大小比较。64 卡、全局 batch 128、192 步、24,576 次曝光，CP48/96/144/192。若要归因于数据源，COCO-only 控制也必须用相同 64 卡、剂量与学习率；历史 8 卡 CP192 作为外部参照。
- **验收** 新域方向宏准确率较同剂量 COCO-only +5 个百分点，原 COCO 下降不超过 2 个百分点。报交换主客体后的两题一致性和所有失败。旧 `.7219` 在 COCO 为 194/210，裸底座 119/210，不能外推到 Open Images。
- **入口与余项** `tools/gen_long_training/prepare_minicpm_relation_expansion.py`、`tools/gen_long_training/minicpm.py`。合并实际数据、内部用途及旧 CP 都有证据。队列正式使用 64 卡前，新验证有效批、rank/采样与独立重载，按新剂量审派生用法。 [合并的实际数据](../tasks/training-minicpm-relation-expansion-native-pilot2-r2-20261203.json) · [控制与新盲集](../tasks/training-minicpm-spatial-relation-open-images-expansion192-20261203-r3.json)

### D-VLM10 · MiniCPM 八物种科学名识别

- **数据** `wildlife-species-v2` 实有 2,069／339／293 条训练、开发、测试。冻结八物种分类定义和 GBIF occurrence 来源，按观察记录、作者与近图隔离，继续补独立观察至至少 8,000 条训练、800 条开发和 800 条新盲测。物种原图实行逐条许可绑定，长尾类另报。更早八类小版 477／50／82 条不可直接替换本版。
- **训练** 完整 MiniCPM 原生预处理和冻结视觉、对齐模块的 LoRA。先固定八个科学名及同义名规范，再按观察组、物种类平衡做监督分类。扩充后用 64 卡、全局 batch 128、256 步、32,768 次曝光，CP64/128/192/256；等预算自然频率采样为内部对照。现有2,069条原本对应 8 卡/256 步的隔离研究，不能直接继承大剂量授权。
- **验收** 同一受约束八类输出下比较裸底座、均匀物种采样和自然频率对照。宏 F1 +5 个百分点，准确率 +3 个百分点，失败率 ≤5%，独立报告稀有种召回和样本来源，泛化结论限八类。
- **入口与余项** `tools/gen_long_training/gbif_species.py`、`tools/gen_long_training/minicpm.py` 和 `tools/vlm_long_training/score_public_classification.py`。8 卡两步 `.7292` 与独立 `.7298` 已验证两步和 372 个 optimizer 状态。补独立观察扩量、完整内部研究用途、64 卡精确几何和新盲测。 [实际数据及256步候选](../tasks/training-slurm-refill-gbif-wildlife-research256-qualified-20261203.json) · [独立读回](../../results/bw1000/2026-12-03/qwen-registry-utc-repair-and-gbif-two-update-independent-readback.json)

## 共用训练与验收

- 固定原模型与适配器初值、数据版本和逐图许可，保留原模型的图文模板、序列、冻结范围和精度。64 卡方案默认每卡一个样本、累积两次；多图和偏好对用自己的样本单位，额外报告图像数、有效监督 token 和每步实际样本。改用 128 卡时单列同有效 batch、卡间通信与最慢 rank 的验证，执行前另核完整节点数量。
- 开跑前完成同输入零步前向、真实更新、检查点及恢复边界，比对训练管线可用性。正式检查点归档适配器、优化器、调度器、各 rank RNG 和数据游标。保留运行日志，区别更新、触顶、缺失和失败。吞吐沿已有 A100 协议单独测，启动、缓存和排队单列。
- 用开发集固定超参和模型选择。封闭盲测按图、物件、事件或观察组抽样，原预测和标签留共享盘，交付公开摘要、版本、分母、配对区间和可重载制品。持续退化先在开发集审查原因，训练窗口内不拿盲测调整阈值。
