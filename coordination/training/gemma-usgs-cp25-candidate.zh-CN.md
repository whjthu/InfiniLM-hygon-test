# Gemma-3-4B-IT 地震图表问答候选

这个语言 LoRA 候选在 USGS 地震图表上训练了 25 个优化器步。原八卡训练步骤为 `1103606.851`。适配器已在新进程复载，检查覆盖 476 个 LoRA 张量。SCNet 项目内的适配器副本包含配置和权重两个文件，共 119,281,889 字节，已重新打开并核对完整 SHA-256。 [训练终态](../../results/bw1000/2026-11-22/training-gemma-usgs72-v2-original851-eight-rank-25-updates-terminal.json) · [项目内副本回执](../../results/bw1000/2026-11-27/specialized-gemma-usgs-cp25-internal-adapter-copy-verified.json)

96 题确认集上，候选答对 52 题，底座答对 40 题，问题文本对照答对 23 题。相对底座提高 **12.5 个百分点**，按 8 个独立事件组配对的 95% 区间为 **+3.125 至 +20.833 个百分点**。现有证据支持地震图表问答；正式交付仍待第 21 步恢复等价、TextVQA 和 COCO CIDEr 保持性检查。 [盲测与恢复证据](../../results/bw1000/2026-11-27/specialized-gemma-usgs-cp25-release-audit.json)

## 在 SCNet 项目环境中试用

`ADAPTER_DIR` 指向项目内候选 `specialized-gemma-usgs-cp25-verified-staging-810e40abfc3c` 的两个适配器文件所在目录。`GEMMA_BASE_DIR` 指向已核过 16 个成员的 Gemma-3-4B-IT 底座。在已分配、仅有一张可见 HIP DCU 的原生 Swift 4.4.2 环境运行。 [底座清单](../../code/bw1000/gemma-usgs-confirmatory96-native-owner-v2/core/MODEL_BINDING.json) · [单图试用入口](../../tools/run_gemma_usgs_cp25_candidate.py)

```bash
python tools/run_gemma_usgs_cp25_candidate.py --adapter-dir "$ADAPTER_DIR" --verify-only

python tools/run_gemma_usgs_cp25_candidate.py \
  --base-dir "$GEMMA_BASE_DIR" --adapter-dir "$ADAPTER_DIR" \
  --image /path/to/chart.png --question 'What is the depth shown for the highlighted event? Include the unit.'
```

单图入口会核对两个适配器成员，并按 BF16、SDPA、512 输入上限、262144 像素上限、贪心生成和 256 输出上限构造请求。它输出回答和结束原因。正式盲测使用封存计划和原逐项评分。USGS 图表按原始页面记录作者和来源，若使用标注为第三方出品的素材，按该素材的权利说明处理。 [原评测实现](../../code/bw1000/gemma-usgs-confirmatory96-native-owner-v2/core/infer_blind36.py) · [USGS 素材说明](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits)
