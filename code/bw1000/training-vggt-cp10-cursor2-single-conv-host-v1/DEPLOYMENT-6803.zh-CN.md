# VGGT n01 部署与 .6803 清场交接

原保底 1103606.6803 的工作进程已正常返回。原目录业务身份为 afa1ba4fabd14080b38ce858f9912fb1，最终八卡记录全部为 inactive。2026-12-01 19:24:17 UTC 的控制器和队列均未见 n01 新编号步骤，父作业仍持有该节点八卡。当前 KFD、设备 FD、遗留进程和端口需要编号零卡步骤实测。

本轮诊断业务身份为 6a09aa1aeba34a2eaed828eed6f14221。已封存的本机安装载荷为 local-only/vggt-n01-conv-source-install-6a09aa1aeba34a2eaed828eed6f14221-posix。源码包有 19 个原运行成员、manifest 和单独的物理探针。源码安装只写项目共享目录。

## 源码安装

根协调者发布精确 HOST 与 guest 源后，使用发布提交运行一次以下命令。若回复不明确，通过原业务路径和 installed.json 对账。

```sh
python -B code/bw1000/training-vggt-cp10-cursor2-single-conv-host-v1/prepare_source_install.py send --prepared local-only/vggt-n01-conv-source-install-6a09aa1aeba34a2eaed828eed6f14221-posix --publication "$PUB"
```

确认当前用户对源与结果共享目录的访问后，执行 plan.json 中的 stage_command。该阶段复核原 CP10、396 项框架源、69 项上游源和原数据绑定，只安装禁用诊断命名空间。GPU owner 仍待单独签发。

## 当前物理快照与 release

根协调者先复核本轮普通业务排除及当前双调度视图，然后选一个可保留的端口。上传目录由 installed.json 提供。使用现有已授权控制方式执行一次以下编号零卡诊断。stdout 保存为独占的 physical.json，步骤退出后由独立 sacct 返回该编号对应的精确 UTC 九列，并将这九列存为 probe-accounting.json 的 row。

```sh
srun --jobid=1103606 --exact --immediate=5 --threads=1 --chdir=/ --nodes=1 --ntasks=1 --nodelist=f13r1n01 --cpus-per-task=2 --mem=2048M --gres=none --time=00:01:00 --job-name=vggt-conv-release-n01-6a09aa1aeba3 /usr/local/python3.12/bin/python3 -I -S -B "$UPLOAD/release_probe.py" probe --request 6a09aa1aeba34a2eaed828eed6f14221 --port "$PORT"
TZ=UTC LC_ALL=C SLURM_TIME_FORMAT=standard sacct -n -P -j "$PHYSICAL_STEP" -o JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End
```

探针使用原 HOST/DRM/KFD 源，要求当前八卡身份精确等于 .6803 的已记录 roster，核对旧步骤 cgroup 无同 UID 活进程、设备 FD/KFD 归零、端口可绑定，并记录启动身份与 /opt/hyhal。该阶段不占 GPU，不打开模型。

```sh
python -B code/bw1000/training-vggt-cp10-cursor2-single-conv-host-v1/release_probe.py reduce --request 6a09aa1aeba34a2eaed828eed6f14221 --worker-proof local-only/vggt-n01-6803-exact-worker-and-current-slurm-c70c46d87db0481594fb5a08b0c1b2c3.json --probe-proof "$PHYSICAL_JSON" --probe-accounting "$PROBE_ACCOUNTING" --out "$RELEASE_JSON"
```

签发与上面端口一致的新 authority 后，使用原 handoff 的 start/readback 命令。启动器会重新确认当前 controller、队列读法及 SHA、物理设备和 .6803 最新释放连续性。若出现后续 n01 GPU 作业，按实际当前前驱重新对账。
