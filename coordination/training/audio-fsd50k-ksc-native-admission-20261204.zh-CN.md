# FSD50K 波形恢复与 KSC 哈萨克语转写

两项共用的零卡工作节点 `1103606.7765` 在 `f13r3n14` 运行 24 秒并成功退出。两份原发布回执均不授权正式训练。本轮完成实际数据和入口准备，未派发这两项 GPU 训练。

## fsd50k-native-band-restoration-residual96-v1

保留原 handoff ID。`1103606.7328` 原生只有 CPU3、240000 MiB，实际完成数据构建。已查两个现有父分配标签，无同任务 GPU 训练。事件标签、检索和转写频带遮挡都是独立任务。

- 原发布 `datasets/multimodal-releases/fsd50k-recorded-bandwidth-restoration-v1`，SHA `f28d930dd2b7b4eeea8fa3b18ddc72ebdbb51613d9aaadaa87d2fb69de691c3b`。训练 14,819 条／2,298 上传者组，开发 40 条／38 组，留出 41 条／39 组。逐录音 CC0 1.0 或 CC BY 3.0。 [原始发布](https://zenodo.org/records/4060432)
- 16 kHz 真实输入与原波形目标。2,400／3,400／4,200 Hz 训练覆盖 5,648／4,801／4,370。原 913,928 参数模型完成三种频带各一对训练、一对开发输入的前向，初始模型逐位透传低通输入，六对目标高频能量均高于条件输入。`results/audio-fsd50k-restoration-ksc-whisper-originals-zero-v1/fsd.json` SHA `b80e981a344e5f195aba5f2e8640be660ad0f7bebabb8e252efdba592961ba46`。
- 已部署实际训练源 `incoming/domain-audio-handoff-20261204-v1/fsd50k-dtk/train.py` SHA `e19c4d74c7d46dd44db24e90b1bb3c0cc591dac50882768b09c75e0ce3ab6051`。适配 DTK Python 3.10 的 SHA 读取及节点本地设备计数。原模型、目标、loss、训练剂量和配对评分沿用。资格脚本 `tools/vlm_long_training/admit_fsd50k_restoration.py`，安装器 `tools/vlm_long_training/stage_fsd50k_residual96_runtime.py`。
- 原四卡短验 `train.py --release <冻结目录> --out <新共享盘输出> --epochs 24 --global-batch 32 --expected-devices 4 --pause-after 25`，新进程 `--resume --pause-after 26`，绑定相同物理拓扑和 CP25 参数、优化器、调度、数据坐标。需明确批准上述 800＋32 次真实波形曝光。正式 24 轮、每轮 463 步，共 11,112 更新、355,584 次一秒片段曝光。
- 规模对照选 4 卡、8 卡和两节点 16 卡，固定全局批量 32。64 卡必须另设不少于 64 的批量和独立对照。16 卡若不到 4 卡的 3.2 倍实测吞吐，会增加超过 25% 卡时。正式墙钟以实测稳态步时、加载、独立恢复和存盘时间计算。冻结41条按39上传者组评分，主标准高频 LSD 改善至少1 dB、配对区间下界为正、低频误差恶化不超过3 dB。

## ksc-whisper-turbo-asr-2448-v1

两节点零卡原生 1103606.7778 的真实 Gloo 规约在 f13r2n10 和 f13r3n14 各得到 3，FSD 训练入口也实际导入。该作业整体失败是 KSC 原训练加载器缺少 soundfile。两项证据分别保留。修订后，仅 KSC 原生 16 kHz 分支改用已验 libsndfile，不重采样。1103606.7785 在 f13r2n10 零卡实测训练、开发各 4 条，原 fit_audio.collator 生成 [4,128,3000] 特征及完整前缀、EOS 标签，COMPLETED 0:0/12s。使用修订后的共享盘入口 incoming/ksc-whisper-native-dtk-consumer-v1/fit_audio.py，SHA fb9c8df8b3ba6c12ca349f0b79aaf1882866228ab3d57c953fdbdc4094401bc7。原入口保留作对照。零卡 worker SHA b0d8bc5e0877227238442f178f6368cc6674d2a1cc97e394559040897d0e48da。

保留 Wave 3 ID。`1103606.7712` 为零卡原数据构建。相同 ID 无已派训练。16 kHz 原 FLAC 训练 147,235 条、开发 3,283 条，正式测试仅从回执确认 3,334 条，未消费测试输入或标签。全量 train/dev 未发现重复 PCM／ID 或超过 30 秒。训练设备组 1,554、开发 29，实测设备 ID 交叉 1 个，清单无说话人 ID。原论文说明划分设计，本地仅可按现有设备分层报告，不能认定严格新设备或新说话人。 [KSC 原始发布](https://openslr.org/102/) · [原始论文](https://aclanthology.org/2021.eacl-main.58/)

- 实机用原冻结多语 Whisper-large-v3-turbo processor 编码 8 条训练及 8 条开发 FLAC，原生 `[1,128,3000]` 输入。完整前缀 `[50258,50316,50360,50364]` 是 BOS、kk、转写、无时间戳。只读真实587张量头。`results/audio-fsd50k-restoration-ksc-whisper-originals-zero-v1/ksc.json` SHA `bd711b2fd5e57e62ea5d07a3845a6c377502e8d2f8758de94402d7c303f6705d`。
- 已生成 `results/ksc-whisper-turbo-asr-2448-v1-fit-inputs` 内 147,235 训练和 3,283 开发训练输入。`prepared.json` SHA `68940adb9482f64d31c64ae42ae3573c15e0ab87c53d8572a00fd370d37dd33a`，train SHA `c7db0c9d41643d99de6b3605b8e3699e9d691158e67b1d90e843094625a807ee`，dev SHA `ea1adee3478f03198cd17b106558d0392c52a117f0474dbdffb356807adf1535`，原十资产 `model-files.json` SHA `c5c60e47c8fb4332a32c1f7c15ef97d466a0d9865abdf3760cbc981236452283`。正式测试清单未写。安装器 `tools/vlm_long_training/prepare_ksc_fit_inputs.py`。
- 已部署原训练入口 `incoming/domain-audio-handoff-20261204-v1/ksc/fit_audio.py` SHA `266184a23fd11b9ec99302261fda3d56421e600948b61039a7ab692dbfbcd9dc`。使用 `--id ksc-whisper-turbo-asr-2448-v1 --expected-world 8 --batch-per-rank 1 --stop-after 25 --seed 20261204`。数据授权需绑定原 release、派生训练清单 SHA、全局 128、实用卡数和 25×128=3,200 次曝光。独立恢复第26步另列，正式规模和剂量另留证据。
- 原底座 BF16、q/v LoRA rank16/alpha32、全局 128、2,448 步调度。每卡一条时，8／16／64／128卡分别累积16／8／2／1次。正式313,344次曝光必须留样本重复和末批。`tools/vlm_long_training/audio_node_torchrun.py` 校验 Slurm 编号、节点顺序及 nproc，单机支持数字回环，跨机使用实测可达地址。两节点真实更新先验证剂量、梯度、检查点及 NFS，64／128 卡按实际慢 rank 和卡时取舍。用户提交时需新鲜确认独占资源。
