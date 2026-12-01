# 海光长训与数据采集

Astra 或 Sol 先冻结数据、配方、训练时长、检查点和验收条件。独立 Slurm 作业执行训练。公开数据使用可恢复脚本采集，脚本把心跳、进度和终态写在可读的位置。监控与作业各自运行。

Luna 巡检每 10 分钟执行一次 `tools/check_long_run_events.py --refresh-slurm`。活跃作业直接结束该轮巡检。仅正常终态、失败、确认的心跳停滞或连续三次观测失败生成待交接事件。Slurm 的终态须匹配登记的精确步骤、作业名称、退出码和实际结束时间。观察不到的作业保留原状态。

Sol 先消费原终态和产物，决定归档、修复、从检查点恢复或进入下一轮。巡检通过 `--claim` 取得独占交接，Sol 落盘后通过 `--ack` 确认。原提交未知时继续对账。已有出站限制和节点保留继续生效。

## 登记运行

本机注册表位于 `local-only/long-run-operations/registry.json`。每个实际运行登记唯一 ID。训练登记 `kind=slurm`、准确的 `step` 和 `job_name`。只有拿到原步骤后才登记。现有只读 SCNet 适配器只查询登记中的未终结步骤。

采集登记 `kind=data`、`state_file` 和 `stall_seconds`。状态文件提供 `run_id`、`status`、RFC 3339 格式的 `heartbeat_utc` 和终态时可读的 `terminal_result_path`。状态使用 `RUNNING`、`COMPLETED` 或 `FAILED`。恢复时使用独立运行 ID，并校验和复用已验收文件。

Sol 的决策收据写入同一工作目录，包含 `event_id`、`run_id` 和非空 `decision`。注册表、原始状态、SQLite 数据库以及私有数据均留在本机。

算力接棒和日报由原 640 任务管理。它独立处理 Slurm 到期、节点准入及现有资源保留。训练及采集的日常状态不进入此任务。
