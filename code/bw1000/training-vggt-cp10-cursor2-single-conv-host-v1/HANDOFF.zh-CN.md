# VGGT 第一处卷积故障复现

原 1103606.6379 在 f13r1n01 的两条学习率路径均报 miopenStatusUnknownError。第一处有证据的失败为视觉模型 patch_embed.py 第 72 行调用原生 Conv2d。此前已恢复原 CP10，未取得可核验的第 11 步参数更新。1103606.3493 在 f13r1n19 用同一 CP10、八对训练数据和后端源码完成第 11–25 步。两次设备回执的总线地址均为各自节点上的 0000:09:00.0。两次运行的物理设备、日期和 owner 有差异，旧结果缺少同位置的实际张量和 MIOpen 映射，尚无法归因。

诊断使用真实 CP10 和原第 11 步的第三个 batch。保持原 BF16 autocast、PatchEmbed 和 Conv2d 调用，记录真实输入形状、数据类型、stride、layout、库文件映射及缓存位置，再执行这一处卷积并同步。计划为 0 次参数更新、0 个训练检查点。保持原容器启动及 MIOpen 设置。优先选择原 n01 卡，实际结果分别报告是否同 BDF、是否同启动身份。

## 安装源码

```sh
python -B render.py --source <原6379的17文件运行包> --out <新的空目录>
```

源包使用 manifest SHA256 f8377267a261d6fe5a5071aac4324f96a6e392395632a3e9e7e8bbf3281f09bc 校验。新运行包有 19 个成员和自己的 manifest。上传源码后，在共享项目目录用新的 32 位十六进制请求执行 stage。该入口只校验和安装，不创建 Slurm 步骤。

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$UPLOAD/host.py" stage --request "$REQUEST" --manifest-sha "$MF"
/usr/local/python3.12/bin/python3 -I -S -B "$STAGED/host.py" observe --request "$REQUEST" --manifest-sha "$MF"
```

STAGED 为 R/results/vggt-cp10-cursor2-conv-n01-<request 前12位>。observe 只读返回原失败和清场行以及后来该节点的 GPU 记账。主协调者按当前控制器和队列检查节点归属、保留和占用，再用原位清场证据签发本轮授权。

## 资源与执行

父作业为 1103606，节点为 f13r1n01。GPU 步骤用 1 DCU、4 CPU、65536 MiB。前后两个独立步骤各用 2 CPU、2048 MiB、0 GRES。GPU 步骤与完整窗口上限为 1200 秒和 1800 秒，按同一截止时间缩减。活动、未知、资源不符或后续 GPU 记账晚于清场回执时拒绝提交。

- release.json 提供 request、node、parent、row（UTC 九列）、pci（排序后的八个 BDF）、boot、source_SHA256、owned_worker_returned、independent_clean_post 和 kind。没有晚于原 GPU 的 n01 GPU 记账时，可用 original_clean_post 和原 .6380。否则用 owned_standby_terminal 与本轮核验的最新自有保底正常终态。原 .6342 不适用。
- authority.json 提供 request、node、parent、root_GO=true、diagnostic_GO=true、training_GO=false、ordinary_exclusion_until_post=true、port、issued_epoch、valid_through_epoch、stage_SHA256、source_manifest_SHA256 和 release_SHA256。资源准入时授权已经生效，签发则须在 60 秒内。

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$STAGED/host.py" start --request "$REQUEST" --manifest-sha "$MF" --stage-sha "$STAGE_SHA" --authority "$AUTH" --authority-sha "$AUTH_SHA" --release "$RELEASE" --release-sha "$RELEASE_SHA"
/usr/local/python3.12/bin/python3 -I -S -B "$STAGED/host.py" readback --request "$REQUEST" --manifest-sha "$MF" --outcome-sha "$OUTCOME_SHA"
```

SYNCHRONIZED 表示卷积在本轮实际分配和运行设置下返回并完成同步。MIOPEN_STATUS_UNKNOWN 表示原调用再次报同名错误。同步失败、卷积进入前失败、无终态、无 guest 回执各有单独状态。独立核实 pre/GPU/post、同启动身份、同八张卡、端口和 KFD 清场后才交回资源。未知执行保留普通占用排除，并沿原请求和编号对账。
