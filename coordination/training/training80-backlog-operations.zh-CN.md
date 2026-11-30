# 80 台资源监测与训练待派发队列

资源监测智能体从当次认证连接取得已核验父作业的编号 step 和设备准入收据。`tools/collect_training80_dispatch_snapshot.py` 提供逐节点的 Slurm、PCI、KFD、进程和端口观测。使用调用方原始单调时钟在接收时绑定收据。老收据可回看当时的编号 step，派发提议只使用有效期内的原收据。

原双父作业使用 `training80-dispatch-v1`。仅存活的 `1103606` 使用固定的 40 节点账本和 `training40-dispatch-v1`，由同一报告及批量派发入口自动识别。该收据只覆盖 320 张卡，原父作业的训练与预约保留历史身份。需要原父作业节点的任务在重新绑定到有效节点前不会产生派发提议。仅有 Slurm 成员关系时可用 `--ledger` 指定账本查看，设备准入仍需有效的现场收据。

设备准入恢复到 `1103606` 和 `1194900` 后，采集器参数用 `tools/prepare_training80_dispatch_probe_args.py --ledger coordination/training/training80-replacement1194900-node-task-map-v1.json` 生成。报告和交接入口按新收据的账本身份识别恢复后的 80 节点资源。同名节点从旧父作业转到新父作业时，旧请求继续绑定原作业，原收据继续保留其历史身份。

```powershell
& 'C:/Users/WangHaojie/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -B -X utf8 tools/report_training80_backlog.py <原收据路径>
```

报告从 `local-only/tuning/queue.sqlite3` 只读提取在途预留，保留 `UNKNOWN` 原句柄的节点。`admission_by_zone_and_parent` 给出各组可提议、已保留或待查节点，`proposed_for_root` 给出互不重叠的候选。根协调者负责核对直接启动器的其他预留、再次确认实际归属并提交原冻结启动器。编号 step 的设备数和驱动 busy 分开报告，驱动 busy 使用另一次同步采样的原件。

报告当前运行的卡数使用 `minimum_running_numbered_step_assigned_DCU` 和 `maximum_running_numbered_step_assigned_DCU`，只纳入控制器报告 `RUNNING` 的编号步骤。原 `minimum_numbered_step_assigned_DCU` 和 `maximum_numbered_step_assigned_DCU` 保留所有已列出记录的分配界限，供派发保护。控制器和账务冲突的原步骤仍须独立核对；只缺运行编号的事实不能释放节点。旧收据缺运行卡数字段时显示未知。

数据和任务构建智能体维护 `training80-backlog-v1.json`。每项训练须有正数的实际优化器更新计划。既有数据的新独立回归也可登记，按原用例使用配方、盲测和质量阈值。开发集评分、推理、算子和下载独立列队。报告只把启动器调用已闭合、发布认领和任务前提齐备的未提交训练计入 `outstanding_training_ready`，并计算距离 5 项的缺口。缺少启动器入参绑定的任务列为 `manual_launcher_binding_required`。现场设备准入在派发时单独检查。任务一旦收到原提交意图转入 `reconcile` 或 `submitted`。

训练储备由专职规划智能体维护准备顺序，协调者负责证据闭合和派发。报告的 `training_supply` 同时给出队列声明、经验证未提交、当前可派发三种数量。准备队列的名额取当前可派发缺口与本轮提议全部提交后的库存缺口中较大的一项。即使已验证的训练都被同一节点或既有预留挡住，专职规划智能体也能看到需要准备的候选。每次认领发布、实际提交或终态归档时，重算并推进 `preparation_queue` 中的缺项，同时单独处理 `original_reconciliation`。下一轮的准备顺序以 [真实训练储备补位计划](real-training-reserve-replenishment-v1.zh-CN.md) 和共享 backlog 为准。首轮认领保留当时的范围。

现有算力巡检和每次实际提交后，由专职 Astra（`/root/astra_training_reserve_planner`）核对至少五条准备线及两条后备的当前证据。优先并行补齐可执行清单，Astra 把具体实现交给 Sol，根协调者按现有目标端准入流程验收、登记和实际提交流程。已有执行者时延续原工作。资源可用且需要先派发时，以 `5 + 本批拟提交数` 为补货线，不阻挡高优先级训练。每项实际提交立即扣减并带原句柄进入对账。汇报区分本地包已准备、经核验未提交和当前资源可派发三种数量。认证未恢复时，继续独立的本机准备，实时准入列未核实。

进入 `ready` 时在 `launch` 登记 `request`、`publication_commit`、`workload_SHA256`、`required_ports`、`authorization_key` 和原 `attempt_receipts` 的准确本机路径。用带 SHA-256 的路径绑定 `claim`、`manifest`、`launcher` 和三份收据。队列核对源码清单及其逐文件 SHA-256，包内启动器和认领也须列在清单中。三个收据由协调者在查验发布、目标前提和真实原命名空间后登记，收据的字段包含以下信息。

| 收据 | 记录字段 |
|---|---|
| `publication_receipt` | `request`、`state=PUBLISHED_MATCHED`、`publication_commit`、`claim_SHA256`、`manifest_SHA256`、`launcher_SHA256` |
| `prerequisite_receipt` | `request`、`state=TARGET_PREREQUISITES_VERIFIED`、`workload_SHA256`、`placement`、`required_ports`、`min_updates` |
| `original_request_receipt` | `request`、`state=REMOTE_UNSTARTED_VERIFIED`、`original_namespace_absent=true`、`accounting_label_matches=0`、`prior_invocation=false` |

原调用有本地意图、连接关闭或远端执行未定时，保留原请求并对账。空闲节点可优先补位真实训练，再从独立评分、推理和算子回归中选择已具备前提的任务。低优先级算子也需有可比较配置、有限时长和结果产出。

同一次有效设备收据给出多个互不重叠的提议时，`tools/prepare_training80_dispatch_handoff.py <原收据路径> --claim-batch <批次文件>` 可一次登记已具备启动条件的任务。批次文件是 JSON 数组，每项包含原提议 `packet` 和该任务自己的冻结 `intent` 路径。启动器所需的连接和资源确认后再选入批次。协调器在同一个 SQLite 写事务中重新核对每项原提议、节点预留、原调用标记和有效期。任何一项失效，整批回滚，可用同一份仍有效的原收据重新生成交接包。保留 `--claim-packet` 单任务入口。

批次登记仅获得本机的 `DISPATCHING` 记录。每项使用自己的原请求调用启动器，独立记录 Slurm 提交及退出。批次里已有预留但尚无实际句柄的任务应按其原请求对账。登记数、Slurm 作业数和 GPU 实测繁忙度分别统计。
