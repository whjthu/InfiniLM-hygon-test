# 79 台驱动采样期间的单节点保底接续

上轮两个零卡采样步骤在线时，普通保底准入将采样步骤视为目标节点的占用。采样在第 960 点后中断，随后恢复多节点保底。连续一小时仍需重新实测。[原终态](../../results/bw1000/2026-11-30/training79-hour-interrupted-and-guarded-refill.json)

修订入口只用于一次取证明确的单节点补位。普通训练、推理和保底的准入规则保持各自的既有入口。采样覆盖 79 台、632 卡、连续 3,600 秒，受保护的 `f12r2n10` 由原父分配保留。

1. 取得同一新采样请求的 `launch.json`、`host-intent.json`、`ready.json` 和目标父分配的 `<parent>.controller.json`。采样控制器与申请步骤进程必须在运行补位入口的同一 HOST，进程启动时间和命令须匹配。旧 `.6160/.3451` 已归档。
2. 选取实际完成的原八卡保底节点。根协调者在短期派发范围内核实用户保留、控制节点、训练优先、队列保留和未决请求，封存同一请求的 `protected-nodes.json`。文件包含 `request`、`inventory_request` 和 `nodes`。
3. 新的 `claim.json` 固定 `request`、`parent`、`node`、`predecessor`、`predecessor_label`、`observer_request`、`observer_step`、`seconds=10800`、八个 `pci`、当天要核的 `ports` 和 `submit_by_UTC`。绑定 `ready_SHA256`、`observer_launch_SHA256`、`observer_intent_SHA256`、`observer_parent_controller_SHA256`、`protection_SHA256`、`collector_stage`、五件 `collector_SHA256`、已发布的 `controller_SHA256` 与 `worker_SHA256`。
4. 用既有认证链路布置新私有目录 `training80-observer-refill-<request>`。普通推送现地认领后，按下面的隔离入口只运行一次。冻结的五件物理探针位于既有独立目录 `training80-replacement-admission-<collector_stage>`。

```sh
/usr/local/python3.12/bin/python3 -I -B /private/training80-observer-refill-<request>/run_training80_standby_with_observer_once.py <claim-sha256> <publication>
```

运行时持现有派发锁，探测前后复核采样运行、父分配、编号步骤和实时调度。任何额外就地步骤均阻止这条路径。探针必须通过 PCI、KFD、设备 FD、端口和独立零卡终态。采样步骤只有在两份精确 Slurm 视图一致时才允许共存，`squeue` 缺行会记录，矛盾的行会拒绝。

现场先验一台。补位提交回执到达后，独立核对新八卡步骤和逐卡计算计数，并确认采样连续。只有完整一小时证据通过，才提高利用率验收进度。
