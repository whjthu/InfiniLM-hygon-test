# 海光训练管线

用同一套协调程序管理数据、训练、断点恢复、评测和交付。训练后端复用统一配方入口和现有作业启动器。每个尝试保留冻结配置、原作业身份、失败日志和接受回执，供工作台只读展示。

## 执行顺序

| 阶段 | 输入及核对条件 | 可见产出 |
| --- | --- | --- |
| 数据准备 | 可写远端 AFS 或 NFS、冻结的数据和权重清单、独立的训练/开发/留出集，按实际字节复算 SHA-256 | 数据与分组清单 |
| 固定对照 | 原 A100 配方或同预算领域对照，输入、初态、评测分组和计时口径可复用 | 固定对照和基线 |
| 首步数值 | 同输入、同初态、一次真实更新，比较 loss、裁剪前后梯度、参数更新和优化器状态 | 单步比较 |
| 连续训练 | 按冻结步数真实更新，保存中间和最终检查点 | 步日志和检查点 |
| 断点恢复 | 新进程加载指定检查点，同一后续输入和更新数与连续训练比较 | 恢复对照 |
| 性能 | 同配方、三轮计时、A100 分母和完整窗口口径一致 | 三轮耗时与吞吐 |
| 留出评测 | 固定同一分组和模型摘要，保留失败数，同基线和同预算对照比较 | 逐项指标、分母和失败 |
| 交付读回 | 新进程加载已评测检查点，核对产物 SHA | 模型或适配器及交付清单 |

阶段三仍沿用盘点中的原卡数、启动配方、吞吐至少 90% A100 和逐项留出退化不超过 5%。领域配方单独冻结改进阈值和指标方向。未达到门槛的阶段保留失败结论，避免继续产生不具备交付意义的运行。

## 代码入口

- `tools/training_pipeline.py` 提供 `catalog`、`advance`、`status`、`tick` 和 `inventory`。每次 `advance` 最多启动一个新阶段。`tick` 先核对所有原作业，再按登记优先级做有界派发。`inventory` 读取已有回执。
- `tools/training_pipeline_prepare.py` 和 `tools/training_pipeline_assets.py` 负责共享存储上的数据与权重准备。默认核对现有文件。使用 `--fetch` 时核对可用空间，从清单指定的 HTTPS 来源直接写入远端共享盘，并校验体积与摘要。数据、缓存和检查点使用共享盘。
- `tools/training_pipeline_recipe.py` 按冻结入口 SHA 组装通用训练命令，支持以 dry-run 验证统一配方参数。设备执行使用按用例登记、已审核的启动适配器。
- `tools/training_pipeline_stage_adapter.py` 可以为既有启动器增加管线回执。冻结启动器字节及参数后，既有启动器将 JobID、作业名和 owner 写到约定位置，适配器归档原句柄。训练完成后用同一上下文封存实际产物及指标。
- `tools/receive_training_pipeline_status.py` 读取授权通道取得的 `inventory` 或 `tick` 状态 JSON，只保存工作台所用状态字段。它和 HTML 构建皆不传输训练数据、权重或检查点。
- `tools/test_training_pipeline.py` 通过独立 Python 进程走完整条合成 CPU 管线，并覆盖失败、重跑、排队、原请求不明等转移。合成测试使用临时文件，结束自动清除。

## 冻结一次运行

生产配置 JSON 用 `schema: 1`、`profile: "stage3"` 或 `"domain"`、唯一 `run_id`、`case`、`plan` 和 `stages`。配方声明更新步数、恢复步、评测分母、数值阈值、卡数和各指标方向。阶段三的配方和卡数与原验收矩阵绑定。八个阶段都声明相对代码根的脚本路径、实际 SHA-256、参数数组、执行方式和超时，可增加预计秒数和预期产出。

适配器接收 `--context`。上下文包含运行 ID、阶段、尝试号、配置摘要及各前置已通过回执。受控适配器写入 `result.json`，字段为 `identity`、`status`、`artifacts` 和 `metrics`。产物必须提供运行目录内的相对路径、大小和 SHA-256。设备适配器沿用已有资源准入与已发布启动器，并在提交后写 `submitted.json`，包含同一身份、JobID、作业名和 Slurm owner。校验器还会核对原 Slurm 成功终态及卡数后才接受结果。

```powershell
python -B tools/training_pipeline.py catalog --matrix coordination/training/training-case-acceptance-matrix-v1.json
python -B -m unittest discover -s tools -p "test_training_pipeline.py"
```

在共享项目目录和实际配方确认后，将带 SHA 的配置写入 `{"schema":1,"runs":[{"spec":"相对配置路径","sha256":"实际配置摘要","priority":10}]}`。接入既有调度周期后，每轮可限制新启动阶段数。运行 ID 绑定不可变配置。失败重跑需保留原失败收据和 `--retry-fix`。状态为 `RECONCILE` 的原提交由程序查询调度记录。旧回执缺失时，先实查 Slurm、设备和原启动入口，确认不再运行或启动后关闭旧尝试并记录依据。

```bash
python3 -B tools/training_pipeline.py tick --shared-root "$PROJECT_SHARED" --registry "$PIPELINE_REGISTRY" --matrix "$ACCEPTANCE_MATRIX" --max-new-stages 1
python3 -B tools/training_pipeline.py inventory --shared-root "$PROJECT_SHARED" --registry "$PIPELINE_REGISTRY" --matrix "$ACCEPTANCE_MATRIX"
```

## 验证边界

17 项统一配方可以从原验收矩阵读出。本机合成 CPU 测试证明文件校验、实际优化更新、不同进程恢复、计时、评分和独立交付读回串通。正式适配仍需要登记各设备阶段的启动与结果适配器，在实际训练容器上验证共享盘读写和 Slurm 资源，再用真实数据完成验证。工作台接到远端回执后才更新生产运行和交付状态。
