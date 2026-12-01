# SDXL CP3→CP4 单卡续训

业务请求为 `9feb64c3695e4ef4a235d424e1e28417`，目标为 `1194900/f13r3n03`。复用原生 SDXL trainer、权重、三视图缓存和 CP3 四件。仅在名义 25 步日程内执行第 4 步，AdamW 学习率为 `1e-4`。

用计算主机 Python 3.12 运行 `host.py stage`，传入当前包清单摘要、业务请求和原 `sdxl-ratchet-cp1to3-v3-f3c01f22ebec-stage` 中的 `common.py` 与 `support/`。该入口在写新范围前只读核验原资产，零 Slurm 提交。暂存、场内设备检查、时间绑定的启动权分别归档。运行 `host.py start` 后，入口先做零卡容器预检。运行环境、原 CP3 及 .3755 三臂证据均通过后才进入 GPU 更新。训练检查第 4 步的真实首批与连续名义参考一致、恢复同一可见设备的 RNG、参数实际变化、AdamW 与 scheduler 从 3 到 4。独立零卡后检查通过后再用 `host.py cpu-read` 在新进程重开 checkpoint-4 四件。

目标端原采样器状态、权重和训练数据通过只读挂载使用。派发需要当轮核实该节点、卡和端口。CPU 预检与源测试均计零次训练更新。
