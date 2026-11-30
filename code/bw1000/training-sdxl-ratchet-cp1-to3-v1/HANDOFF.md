# SDXL ratchet 原生 CP1→3

从 `1103606.5777` 的四文件 Accelerate CP1 恢复，使另两个原训练视角各形成一次真实 AdamW 更新。原第 1 步已经消费 `view-02-rgb.png`。续训沿用原三行 ImageFolder、随机种子、累积和名义 25 步常数调度。两个新训练视角采用原采样器给出的实际顺序。若其中任何一次更新重复消费原视角、重复选择一个新视角、跳步或 LR 不符，保留失败并停止。

使用 `python -I -S -B render.py --out <fresh>` 产生 8 件运行源码和清单。实际源验证应调用生成目录中的 `run.py verify-source --trainer <exact-stock-source> --backend <exact-common-backend>`。官方 trainer 和共同框架入口的两个摘要沿用原首步认领。恢复调用使用原生 `Accelerator.load_state`，恢复点保持在只读目录。启动前重哈希独审过的原 CP1 四件，并在真正的第 2 步前记录恢复出的适配器、AdamW 计数和实际调度位置。

新生产范围须绑定一台在当前清单上独立通过的 8 卡节点，计划在 `1194900/f12r3n03` 使用 1 张 DCU、8 CPU、64000 MiB。生成的设备入口绑定该候选。沿用原 owner 的作业及物理检查接口，为新范围重新绑定宿主 runner、只读数据和权重、零卡前后检查、精确卡归属和新授予。还需在容器内将 `results/sdxl-ratchet-first-native-a0b179fcd5464490b783f9d55b005be1/durable/once/native` 以只读方式挂至 `/original-state`。原作业和授权仅用于证据引用。现场部署前应复核该节点的旧步骤和最新归属，按真实情况选择或放弃。

原生结果要求实际全局步 2 和 3、两个新视角、每步更新前后适配器摘要、两个本次生成的 checkpoint 及最终适配器一致性。独立取回时先重新哈希 CP2/CP3 的四件状态，并用新进程读回。此只验证同一资产的多视角早期续训。连续 25 步、独立资产盲测和交付仍保持原目标门槛。
