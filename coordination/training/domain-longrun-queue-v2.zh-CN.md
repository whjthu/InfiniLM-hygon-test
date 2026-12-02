# 领域模型长训队列

共 **54 个目标、12 个底座**。12 月 2 日 21:12 核对，原先可立即提交的 5 项已启动，连同此前两项共 7 项正在训练，另有 1 项待盲测复核、46 项缺正式训练数据。 [本轮作业回执](../../results/bw1000/2026-12-02/training-domain-five-longrun-admission-and-data-status.json)

下方命令保留本轮已经执行的配方。作业号和采集时间见上方的作业回执。

| 编号 | 模型和目标 | 当前状态 | 首段长训预算 | 交付物 |
| ---- | ---- | ---- | ---- | ---- |
| VLM01 | Qwen3-VL-8B-Instruct · 街景与招牌文字问答 | 训练中 · 1103606.7193 | 64 卡 · 960 步 · 全局 batch 128 | 场景文字问答 LoRA |
| VLM02 | Qwen3-VL-8B-Instruct · 印尼零售收据总额与币种 | 缺生产数据 | 64 卡 · 192 步 · 全局 batch 128 | 收据总额与币种 JSON LoRA |
| VLM03 | Qwen3-VL-8B-Instruct · 指针表盘读数与量程判断 | 缺生产数据 | 64 卡 · 320 步 · 全局 batch 128 | 读数和区间误差 LoRA |
| VLM04 | Qwen3-VL-8B-Instruct · 同图中英文混排文字抄读 | 缺生产数据 | 64 卡 · 512 步 · 全局 batch 128 | 混排文本转写 LoRA |
| VLM05 | Qwen3-VL-8B-Instruct · 密集小字区域定位与转写 | 已启动 `1103606.7201` | 64 卡 · 960 步 · 全局 batch 128 | 输出文字框和转写的 LoRA |
| VLM06 | Gemma-3-4B-IT · 地震信息卡数值与单位联合识别 | 缺生产数据 | 64 卡 · 512 步 · 全局 batch 128 | 事件卡数字和单位 LoRA |
| VLM07 | Gemma-3-4B-IT · 弱画质照片回答或拒答 | 缺生产数据 · 1103606.7194 | 64 卡 · 384 步 · 全局 batch 128 | VizWiz 回答及拒答 LoRA |
| VLM08 | Gemma-3-4B-IT · 读屏助手的一句话回答 | 缺生产数据 | 64 卡 · 240 步 · 全局 batch 128 | 简明读屏回答 LoRA |
| VLM09 | Gemma-3-4B-IT · 模糊或反光小票的总额识别 | 缺生产数据 | 64 卡 · 192 步 · 全局 batch 128 | 模糊小票总额 LoRA |
| VLM10 | InternVL3.5-8B-HF · 空间关系的互逆一致性 | 缺生产数据 | 64 卡 · 768 步 · 全局 batch 128 | 双向空间关系 LoRA |
| VLM11 | InternVL3.5-8B-HF · 遮挡场景多物体计数 | 缺生产数据 | 64 卡 · 640 步 · 全局 batch 128 | 遮挡计数 LoRA |
| VLM12 | InternVL3.5-8B-HF · 流程图节点、连线与终点推理 | 缺生产数据 | 64 卡 · 384 步 · 全局 batch 128 | 流程图结构推理 LoRA |
| VLM13 | InternVL3.5-8B-HF · 多对象图片的短语框定位 | 缺生产数据 | 64 卡 · 512 步 · 全局 batch 128 | 指代表达框排序 LoRA |
| VLM14 | LLaVA-OneVision-1.5-8B-Instruct · 物体描述的幻觉抑制 | 缺生产数据 | 64 卡 · 384 步 · 全局 batch 128 | 保真一图一描述 LoRA |
| VLM15 | LLaVA-OneVision-1.5-8B-Instruct · 零售货架物品位置和数量 | 缺生产数据 | 64 卡 · 384 步 · 全局 batch 128 | 货架货位计数 LoRA |
| VLM16 | LLaVA-OneVision-1.5-8B-Instruct · 工业装配外观异常证据 | 缺生产数据 | 64 卡 · 320 步 · 全局 batch 128 | 装配异常分类与证据 LoRA |
| VLM17 | LLaVA-OneVision-1.5-8B-Instruct · 分镜先后和同一角色跟踪 | 缺生产数据 | 64 卡 · 320 步 · 全局 batch 128 | 多图分镜理解 LoRA |
| VLM18 | MiniCPM-V-4.6 · 普通现场文字问答 | 待盲评 · 1194900.4194 | 64 卡 · 640 步 · 全局 batch 128 | MiniCPM 场景文字 SFT LoRA |
| VLM19 | MiniCPM-V-4.6 · 图片日期、价格和数字读取 | 训练中 · 1194900.4197 | 64 卡 · 160 步 · 全局 batch 128 | 数字读录 LoRA |
| VLM20 | MiniCPM-V-4.6 · 食品包装净含量与单位 | 缺生产数据 | 64 卡 · 320 步 · 全局 batch 128 | 包装净含量+单位 LoRA |
| VLM21 | MiniCPM-V-4.6 · 表格交叉单元格和读序定位 | 缺生产数据 | 64 卡 · 512 步 · 全局 batch 128 | 表格定位与抄录 LoRA |
| VLM22 | MiniCPM-V-4.6 · 指示牌左右和去向辨认 | 缺生产数据 | 64 卡 · 288 步 · 全局 batch 128 | 方向判断 LoRA |
| GEN01 | SDXL 1.0 · 从文字生成商品主图的准确轮廓 | 缺生产数据 | 64 卡 · 80 步 · 全局 batch 128 | SDXL 商品轮廓 UNet Attention LoRA，附同图 MSE 对照与直接生成脚本 |
| GEN02 | SDXL 1.0 · 按自然语言生成常见物体和关系 | 缺生产数据 | 64 卡 · 100 步 · 全局 batch 128 | SDXL COCO 场景描述 LoRA 与独立 COCO 盲评清单 |
| GEN03 | SDXL 1.0 · 稳定生成指定颜色与表面材质的商品图 | 缺生产数据 | 64 卡 · 64 步 · 全局 batch 128 | SDXL 商品材质 LoRA，附固定光照的颜色基准 |
| GEN04 | SDXL 1.0 · 双商品提示的颜色绑定 DDPO | 缺生产数据 | 64 卡 · 64 步 | 源自同数据 SFT 的颜色绑定策略 LoRA 与采样配置 |
| GEN05 | Z-Image-Turbo · 科学流程图的节点、连边和方向 | 缺生产数据 | 64 卡 · 80 步 · 全局 batch 128 | Z-Image-Turbo 科学结构 DiLoRA 与关系盲评 |
| GEN06 | Z-Image-Turbo · 指向正确位置且能读清的小字号标注 | 缺生产数据 | 64 卡 · 64 步 · 全局 batch 128 | Z-Image 标号可读性 DiLoRA，附 OCR 与对象关联评测 |
| GEN07 | Z-Image-Turbo · 电商主图为结构化广告版面留空间 | 缺生产数据 | 64 卡 · 60 步 · 全局 batch 128 | Z-Image 商品版面 DiLoRA 与商品占位坐标校验 |
| GEN08 | Z-Image-Turbo · 用 Flow GRPO 提高对象计数和颜色组合 | 缺生产数据 | 64 卡 · 64 步 | Z-Image Turbo 策略 LoRA，附可复现实例计数奖励和种子 |
| GEN09 | HunyuanVideo 1.5 · 480p 商品转台视频保持产品身份和运动平滑 | 缺生产数据 | 64 卡 · 40 步 · 全局 batch 128 | 可加载的 HunyuanVideo 转台 LoRA，附相机与评测配置 |
| GEN10 | HunyuanVideo 1.5 · 连续视频中保持反光金属和玻璃材质一致 | 缺生产数据 | 64 卡 · 40 步 · 全局 batch 128 | HunyuanVideo 材质时间一致性 LoRA，附反光分型测试样本 |
| GEN11 | HunyuanVideo 1.5 · 按照顺时针、逆时针和指定速度转动商品 | 缺生产数据 | 64 卡 · 40 步 · 全局 batch 128 | HunyuanVideo 方向与速度可控 480p LoRA |
| GEN12 | HunyuanVideo 1.5 · 用 SAGE-GRPO 训练视频动作顺序与一致性 | 缺生产数据 | 64 卡 · 32 步 | HunyuanVideo 复合奖励策略 LoRA 与可加载 480p 采样器 |
| GEN13 | HY-Motion 1.0 · 听懂急停并向正确方向完成 201 维转向 | 缺生产数据 | 64 卡 · 40 步 · 全局 batch 128 | HY-Motion 急停转向 LoRA，保存 128 帧动作导出 |
| GEN14 | HY-Motion 1.0 · 脚落地时稳定支撑，减少步态脚滑 | 缺生产数据 | 64 卡 · 40 步 · 全局 batch 128 | HY-Motion 低脚滑 LoRA 与逐帧接触可视化 |
| GEN15 | HY-Motion 1.0 · 听懂先拾取再放下并保持动作先后顺序 | 缺生产数据 | 64 卡 · 40 步 · 全局 batch 128 | HY-Motion 拾放顺序 LoRA 与 128 帧时间段基准 |
| GEN16 | HY-Motion 1.0 · 用 MotionRFT 提升文本动作对齐并减少转向脚滑 | 缺生产数据 | 64 卡 · 48 步 | HY-Motion MotionRFT 策略 LoRA，保留文本与动作双奖励 |
| GEO01 | TRELLIS.2 · 单图工具硬表面重建 | 缺生产数据 | 64 卡 · 128 步 · 全局 batch 128 | LoRA rank 2/alpha 4，冻结其余组件，可用原 Shape Flow 1.3B 入口重载并导出 GLB |
| GEO02 | TRELLIS.2 · 家具细腿与把手重建 | 缺生产数据 | 64 卡 · 192 步 · 全局 batch 128 | LoRA rank 2/alpha 4，冻结其余组件，可用原 Shape Flow 1.3B 入口重载并导出 GLB |
| GEO03 | TRELLIS.2 · 部分遮挡物体几何补全 | 缺生产数据 | 64 卡 · 192 步 · 全局 batch 128 | LoRA rank 2/alpha 4，冻结其余组件，可用原 Shape Flow 1.3B 入口重载并导出 GLB |
| GEO04 | TRELLIS.2 · 单图背面几何蒸馏 | 缺生产数据 | 64 卡 · 128 步 · 全局 batch 128 | LoRA rank 2/alpha 4，冻结其余组件，可用原 Shape Flow 1.3B 入口重载并导出 GLB |
| GEO05 | Stable Fast 3D · 商品线性 PBR 材质恢复 | 缺生产数据 | 16 卡 · 288 步 · 全局 batch 64 | 原 36 张量材质头权重及线性材质预测入口，可用原冻结底座重载 |
| GEO06 | Stable Fast 3D · 跨 HDRI 的固有材质恢复 | 缺生产数据 | 16 卡 · 384 步 · 全局 batch 64 | 原 36 张量材质头权重及线性材质预测入口，可用原冻结底座重载 |
| GEO07 | Stable Fast 3D · 商品金属与非金属边界分区 | 缺生产数据 | 16 卡 · 384 步 · 全局 batch 64 | 原 36 张量材质头权重及线性材质预测入口，可用原冻结底座重载 |
| GEO08 | Stable Fast 3D · 不可见背面的多视图材质恢复 | 缺生产数据 | 16 卡 · 384 步 · 全局 batch 64 | 原 36 张量材质头权重及线性材质预测入口，可用原冻结底座重载 |
| GEO09 | VGGT-1B · 室内 RGB 短基线位姿 | 缺生产数据 | 64 卡 · 320 步 · 全局 batch 128 | 原 camera head 权重、相机约定及推理配置，冻结 aggregator，可原生重载 |
| GEO10 | VGGT-1B · 商品环拍大视差位姿 | 缺生产数据 | 64 卡 · 192 步 · 全局 batch 128 | 原 camera head 权重、相机约定及推理配置，冻结 aggregator，可原生重载 |
| GEO11 | VGGT-1B · 暗光与运动模糊位姿 | 缺生产数据 | 64 卡 · 320 步 · 全局 batch 128 | 原 camera head 权重、相机约定及推理配置，冻结 aggregator，可原生重载 |
| GEO12 | VGGT-1B · 低纹理位姿置信度与拒绝 | 缺生产数据 | 64 卡 · 320 步 · 全局 batch 128 | 原 camera head 权重、相机约定及推理配置，冻结 aggregator，可原生重载 |
| NEW01 | MiniCPM-V-4.6 · 商品品牌读录 | 已启动 `1103606.7198` | 64 卡 · 192 步 · 全局 batch 128 | Reloadable BF16 MiniCPM LoRA with training, holdout and runtime manifest |
| NEW02 | MiniCPM-V-4.6 · 书刊与唱片封面读录 | 已启动 `1103606.7197` | 8 卡 · 120 步 · 全局 batch 32 | Reloadable BF16 MiniCPM LoRA with training, holdout and runtime manifest |
| NEW03 | MiniCPM-V-4.6 · 图中文字精确转录 | 已启动 `1103606.7199` | 8 卡 · 160 步 · 全局 batch 32 | Reloadable BF16 MiniCPM LoRA with training, holdout and runtime manifest |
| NEW04 | MiniCPM-V-4.6 · 按方向读取文字 | 已启动 `1103606.7200` | 8 卡 · 96 步 · 全局 batch 32 | Reloadable BF16 MiniCPM LoRA with training, holdout and runtime manifest |

## 本轮已执行的启动命令

### VLM05 密集小字区域定位与转写

冻结数据 151,955 条训练、14,506 条开发、1,000 张盲测图。64 卡 · 960 步 · 全局 batch 128。确认时间为 2026-12-02T09:47:03.653801+00:00。

```bash
/usr/local/python3.12/bin/python3 -B /public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming/vlm05-qwen-textocr-grid-59019bbdcd199e7d/tools/m01_bootstrap_trace.py --project /public/home/aclsylqidf/hygon-inference-refactor-20261014 --source /public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming/qwen-textvqa-dcu64-5b45a7e16656447a/tools --data /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/vlm05-textocr-regions-grid-v1 --run /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/vlm05-qwen-textocr-regions-dcu64-v1 --dataset-contract /public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming/vlm05-qwen-textocr-grid-59019bbdcd199e7d/coordination/training/qwen-textocr-grid-contract-v1.json --parent 1103606 --nodes f12r2n10 f12r2n11 f12r2n12 f12r2n13 f13r1n10 f13r1n11 f13r1n12 f13r1n13 --steps 960 --minutes 720 --port 49553
```

### NEW01 商品品牌读录

冻结数据 3,978 条训练、276 条开发、304 条盲测。64 卡 · 192 步 · 全局 batch 128。确认时间为 2026-12-02T09:34:15.474727+00:00。

```bash
/usr/local/python3.12/bin/python3 -B /public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming/minicpm-textvqa-domain-batch-5a247f66a58e2aea/tools/run_training_flow.py /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/minicpm-textvqa-brand-192-dcu64-v1 /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/minicpm-textvqa-brand-192-dcu64-v1/plan.json
```

### NEW02 书刊与唱片封面读录

冻结数据 1,278 条训练、93 条开发、105 条盲测。8 卡 · 120 步 · 全局 batch 32。确认时间为 2026-12-02T09:34:15.474727+00:00。

```bash
/usr/local/python3.12/bin/python3 -B /public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming/minicpm-textvqa-domain-batch-5a247f66a58e2aea/tools/run_training_flow.py /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/minicpm-textvqa-publication-120-dcu8-v1 /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/minicpm-textvqa-publication-120-dcu8-v1/plan.json
```

### NEW03 图中文字精确转录

冻结数据 1,681 条训练、117 条开发、125 条盲测。8 卡 · 160 步 · 全局 batch 32。确认时间为 2026-12-02T09:34:15.474727+00:00。

```bash
/usr/local/python3.12/bin/python3 -B /public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming/minicpm-textvqa-domain-batch-5a247f66a58e2aea/tools/run_training_flow.py /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/minicpm-textvqa-lettering-160-dcu8-v1 /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/minicpm-textvqa-lettering-160-dcu8-v1/plan.json
```

### NEW04 按方向读取文字

冻结数据 986 条训练、73 条开发、82 条盲测。8 卡 · 96 步 · 全局 batch 32。确认时间为 2026-12-02T09:34:15.474727+00:00。

```bash
/usr/local/python3.12/bin/python3 -B /public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming/minicpm-textvqa-domain-batch-5a247f66a58e2aea/tools/run_training_flow.py /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/minicpm-textvqa-orientation-96-dcu8-v1 /public/home/aclsylqidf/hygon-inference-refactor-20261014/results/minicpm-textvqa-orientation-96-dcu8-v1/plan.json
```

## 每项训练的详细配方

原始条目包含训练方法、独立盲测与对照、第一段预算、续训条件、缺失数据和已有证据。
训练中使用开发集判断是否续训。所有迭代结束后，用固定盲测及新进程加载来验收。

- [视觉语言训练](domain-longrun-vlm-queue-v2.json)
- [生成与动作训练](domain-longrun-generation-queue-v2.json)
- [几何、材质和位姿训练](domain-longrun-geometry-queue-v2.json)
- [MiniCPM 专项训练及实际预检回执](domain-longrun-textvqa-ready-v2.json)
