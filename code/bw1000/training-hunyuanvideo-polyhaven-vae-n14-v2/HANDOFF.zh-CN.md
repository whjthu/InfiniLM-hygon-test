# M39 两条单品视频的 VAE 编码

原 c2bb5dd64fe8480e8d0c7c1e87a70461 未在目标建立结果目录或编号作业。旧前驱 .6738 已结束。其后 .6821 也已结束。2026-12-01 20:22:14 UTC，n14 控制器及记账均显示最新保底 1103606.6921 仍在使用八卡，队列步骤查询为空。当前不能交接。该保底的单独 worker 查询已收到发送回执，远端执行结果未观测到。新 owner 在实际进程内再次核精确前驱的本地回执。

原两条 CC0 视频的 20 件文件已在远端 NFS 全量复核，编码使用 bolt_cutters_01 和 crowbar_01，各 9 帧。只读匹配原 VAE 源、配置、权重头和文件长度。首次真正 GPU 调用读完 5,042,560,980 字节权重并重验完整 SHA。编码只建一份原生 VAE，用原 BF16 输入和 posterior mode 输出两个浮点 latent。训练样本、文本 embedding 和参数更新均为 0。

## 当前前驱完成后的执行

主协调者保留 f13r3n14，待 .6921 跑完其冻结 worker 预算并正常退出，核实 controller、队列、实际编号记账及有无更晚 GPU 步骤。候选要求 .6921 为当前最后一次 GPU 使用，并拒绝提前退出的保底。若出现更晚使用，须按新的真实前驱重建此候选。运行时还读取该保底业务唯一前缀下的 worker/terminal 和八卡最终状态。

本机候选位于 local-only/hunyuan-m39-n14-reelected-v2-final，业务身份 259a06a8ad254f39a73f56b17f99f7c6。发布冻结的 gates.py、render.py、coordination/tasks/training-hunyuanvideo-polyhaven-two-native-vae-n14-v2.json 和原 GPU/reader 来源后生成真实执行载荷。入口读取 Git 发布字节并在本机重派生 controller，遇到不符时拒绝。根协调者签发当前节点排除并保留到后置清场。

```sh
python -B render.py payload --runtime "$RUNTIME" --publication "$PUBLISHED_COMMIT" --out "$FRESH_PAYLOAD.json"
```

既有认证传输的 program 为程序生成的 carrier.py，前置由这次传输生成的 REQUEST。data 是对应的 payload.json。回复分别记录业务身份和传输身份。送出后若结果不明，仅按原业务身份和实际编号对账。

实际运行保持父 1103606/f13r3n14、1 DCU、8 CPU、128000 MiB 和总预算 600 秒。前置及后置用独立零卡步骤。前置检查八 PCI、当前 KFD/FD 及原 worker roster，GPU gate 与后置检查同一启动身份、八 PCI 和当前占用。GPU 只请求能留出后置的整分钟预算。未观察到精确 GPU 终态时保留普通占用排除，不启动后置、不重提。

原 readback.py 逐一验证实际 GPU 记账和两个 latent。验证过程留在 NFS，公开少量身份、形状和有限值摘要。VAE 输出验收后，可进入独立新范围的文本条件构建。
