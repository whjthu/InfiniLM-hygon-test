# Gemma VizWiz 实际训练参数模块核验

原八个 rank 在 `1103606.6042` 都通过运行时识别，随后在 `transformers.training_args` 文件校验退出。挂载文件的读取回执给出了候选摘要，实际导入文件尚待核验。[原失败](../../../results/bw1000/2026-11-30/training-reserve-vizwiz-6042-arrow-transformers-binding.json)

在原 `1103606/f13r1n15` 父分配中选择一个新的零卡步骤。沿用 .6042 的 DTK、Torch、Swift、Transformers、处理器元数据和离线环境，将原 V3 封存源码只读挂载至 `/vizwiz-arrow-source`，将本目录另行只读挂载至 `/provider-check`。只提供处理器元数据，维持三种设备可见性变量为 `-1`。传入本次独占、空白、权限为 0700 的临时目录。

```sh
python3 -B /provider-check/verify_provider.py \
  --source /vizwiz-arrow-source --request "$request" --scratch "$scratch"
```

检查实际导入源文件身份、`TrainingArguments` 别名、继承链、实参解析和原 sampler 闭包。原生解析器实际执行一次。通过后才能用该回执绑定修复后的八 rank Arrow 预检，原 800 次输入和每 rank 12 个槽位均保留。当前 3 项本地测试通过，目标端尚未派发，训练储备仍为 0。
