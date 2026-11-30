# MiniCPM Open Food Facts CP2→CP3

原 .6227 在第 3 步更新前失败。原入口把第 3 步意图文件的 SHA256 当作具名张量摘要。独立只读复核了原 CP2 的 372 个 float32 LoRA 张量，按归档的原参数名、形状及 dtype 重建的摘要，与原 .5746 八个 rank 意图中实际记录的张量摘要一致。[实际证据](../../../results/bw1000/2026-12-01/training-minicpm-cp2-372-tensors-original-step3-start-identity.json)

用 `python -I -S -B render.py --out <fresh-directory> --reader <fresh-reader.py>` 渲染。修正前后只有 `resume_callback.py`、`resume_runtime.py`、`stage.py` 和清单变化。训练前后两个入口统一使用张量摘要。新启动器排除 `.6227`、原控制和原生产者请求。CP3 独立读回脚本保持原字节。

沿用原 [阶段命令和放置](../training-minicpm-off-5725-cp3-half-lr-v1/HANDOFF.md)，将其中的 `carriers.py` 换成本目录版本。GPU 认领使用 `training80.minicpm-off-5725-cp3-half-lr-owner.v2`，冻结本版清单和渲染后的启动器。使用新请求、新端口及独立八卡准入。仍从原 CP2 恢复，以 `2e-5` 执行一次 AdamW 更新，八 rank 各四个 microbatch，并保存 CP3。当前尚无 v2 目标端准入或训练结果。
