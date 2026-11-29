# LLaVA 原生解码停止诊断

同一进程加载一次固定的 OneVision BF16 底座，在已曝光的 `CLEVR_train_014344.png` 上依次生成底座与原 `.5000` CP25 两臂。沿用 `.5232` 的模板、贪心配置、128 token 上限、缓存位置修复和 504 个 CP25 张量逐值核验。两臂在真实 collator 出口核对模型输入身份。

停止列表在原生循环每次追加 token 后调用。诊断逐步保存 EOS 是否被选中、原停止条件是否触发，以及 Swift 最终返回的终止原因。原停止条件每步执行一次且原样返回。临时 token ID 在进程内用于核对 Swift 的实际续写序列，结果只保留计数、位置与一致性判断。两臂的结果分别落盘，失败和缺失按原定两臂保留。

## 计算步骤入口

通过现有单卡 owner 生成新请求的 `OWNER.json`。沿用 `.5232` 的容器、只读模型及运行时挂载、8 CPU、64,000 MiB、1 DCU，使用原资源与清场机制。将诊断源码、冻结的原生 v4 四个文件和一张曝光图分别只读挂载到 `/eos-diag`、`/native-v4` 和 `/exposed`。使用原 `llava_clevr_cp25_reload.py` 的已核身份。`OWNER.json` 的 `requests_SHA256` 和 `images_SHA256` 分别取 `pair_bindings` 返回的请求和曝光图清单摘要。

```sh
/usr/bin/python3 -B /eos-diag/run_once.py \
  --native-source /native-v4 --input /exposed \
  --model /llava-base/model --model-receipt /llava-base/receipt.json \
  --checkpoint /llava-trained/train/checkpoint-25 \
  --resume-receipt /llava-trained/independent-resume25.json \
  --reload-tool /native-v4/llava_clevr_cp25_reload.py \
  --owner /owner/OWNER.json --owner-sha "$owner_sha" \
  --request "$request" --output /eval-output/once
```

激活 owner 前核对新请求、目标节点准入和独立清场入口。`test_local.py` 检查固定源码、原图绑定、停止判定边界和 token 数据留存。目标侧固定 Transformers 源码已核实追加与停止调用顺序。实际双臂解码和 Slurm 交接仍待执行，原 `.5232` 的 32 个触顶结果保留。
