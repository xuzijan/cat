## SkipCat 复现计划（Qwen3-8B 优先）

### 目标
在你们现有 `SVD-LLM`（`svdllm`）工程基础上复现论文 **SkipCat: Rank-Maximized Low-Rank Compression of Large Language Models via Shared Projection and Block Skipping** 的核心效果。

重点实现与对比：
- `naive SVD-LLM`（你们当前基线）
- `Cat-only`（Cat：同一层内共享 projection）
- `Skip-only`（Skip：对投影做 block skipping + 数值稳定）
- `SkipCat`（Cat + Skip 组合）

主目标模型：**Qwen3-8B**

主实验压缩率：`20%` 与 `30%`（以你们工程当前的 compression-rate 口径为准，并在 Cat/Skip 模式下保持口径一致）

### 现有工程定位（你们当前闭环）
入口脚本：
- `bash playground.sh`

你们当前实现的核心逻辑（按你给的说明理解）：
1. （采集）用 `helper` hooks 收集 calibration 统计（用于 whitening）
2. （分解）对目标线性层做（whitening 后的）截断 SVD，保存中间产物到磁盘
3. （替换 forward）用 `helper.apply_sola_to_model()` 把低秩参数注册为 buffer，并在 `hook_svd_llm_qwen3.py` 重写 forward，推理时用低秩近似替换原线性层
4. （评测）ppl（WikiText-2 / C4）与零样本任务（`lm-evaluation-harness`）

推理 forward 注入机制：
- 不是必须改上游 `transformers` 源码，而是通过 `hook_svd_llm_qwen3.py` 对 Qwen3 模块的 `module.forward` 做部分绑定/替换

建议复现时仍沿用同样机制，尽量“插入式改造” `helper` 与 `hook`。

### 复现约束（强烈建议）
1. **只复现 Qwen3 路径**：优先处理 `Qwen3PreTrainedModel` + `Qwen3Attention/Qwen3MLP` 的 forward 注入逻辑。
2. **先限定 `pretraining_tp == 1`**：你们当前 hook 代码里存在 `pretraining_tp > 1` 的分支，会改变 q/k/v 的张量拼接/切分方式；Cat/Skip 的对齐更复杂，建议先排除。
3. **压缩率口径必须一致**：
   - 你们当前 compression-rate 可能是按低秩参数量/有效参数估计。
   - Cat/Skip 改变了参数表示方式（共享 projection、以及 Skip 的额外结构参数/索引）。
   - 必须确保四种方法在“同一口径的预算/压缩率”下比较。

### 需要改动/新增的文件（按工程拆解）
1. `Model Compression through Low-Rank Decomposition/SVD_LLM_Qwen3/playground_svd_llm_qwen3.py`
   - Cat/Skip 的“压缩阶段实现”：怎么做联合分解、怎么保存 Cat/Skip 需要的参数或索引、怎么生成在 hook 里可用的低秩表示。
   - calibration 口径：建议对齐论文的混合集（WikiText2 + C4，512 样本），但工程可行性优先，至少保证与基线一致的统计流程。

2. `Model Compression through Low-Rank Decomposition/SVD_LLM_Qwen3/helper_svd_llm_qwen3.py`
   - Cat/Skip 的“推理阶段装配”：把压缩阶段产物加载并注册为 buffer（共享 projection 端只加载一次/可复用）。
   - 保持兼容：关闭 Cat/Skip 时仍使用你们现有 `*_weight_U_top` 与 `*_weight_SVh_top` 路径，保证 baseline 不被破坏。

3. `Model Compression through Low-Rank Decomposition/SVD_LLM_Qwen3/hook_svd_llm_qwen3.py`
   - forward 计算图替换：
     - Cat：在同一层里共享 projection 的中间量复用（至少保证输出正确；后续再优化 compute reuse）
     - Skip：把投影端的计算替换为 SkipCat 论文的等价稳定重写形式（列置换 + block skipping）
   - SkipCat 组合：当 Cat 共享 projection 启用时，Skip 的置换/重写必须与共享投影保持一致。

4. `Model Compression through Low-Rank Decomposition/SVD_LLM_Qwen3/utils.py`
   - 评测口径：ppl（WikiText-2 / C4）与 lm-eval 任务集合，确保四种方法对比时完全一致的评测流程。

### 落盘与中间结果控制（结合你们要求）
你说：
- `./data` 目录下有你需要的模型，不用额外下载
- 中间结果也存这里
- 不要存太多中间结果，最终结论再存 `/home/xuzijian/cat/`（cat 目录下）

因此建议：
- 中间结果：只保存“推理必须的低秩参数/索引 + 可选的少量调试信息”
- 结论：每次运行只落一个小文件（例如 `metrics.json` 或短 `result.md`），包含：
  - mode（naive/cat-only/skip-only/skipcat）
  - compression_rate（确保四方法口径一致）
  - wikitext2 ppl / c4 ppl
  - 零样本任务平均 accuracy（以及各子任务如有需要）

### 里程碑执行顺序（最小风险）

#### Phase 0：工程脚手架（让后续 Cat/Skip 变成可配置模式）
在开始真正实现 SkipCat 之前，先把你们的 `playground_svd_llm_qwen3.py` 做成“可通过参数选择 mode/预算/输出路径”，并保证每次运行都会产出一个可追溯的小结论文件。
建议最小改动目标：
1. 新增 `--mode`（至少支持：`naive`、`svdllm`、`cat-only`、`skip-only`、`skipcat`；当前先让除了 `svdllm/naive` 之外的 mode 退化到 `svdllm`，避免先期功能不全导致大崩溃）
2. 让 `target_rate` 可配置：通过参数传入 `target_rate`，并通过循环/迭代找到最终打印的 `Compression rate:` 接近 `0.20/0.30`
3. 中间结果落盘路径可配置：以避免不同 mode/不同 target_rate 混在一起（保持“不要存太多中间结果”原则）
4. 产出结果文件：每次运行只落一个小文件（例如 `metrics.json` 或短 `result.md`），写明：
   - mode、target_rate、最终 `Compression rate:`（从日志/计算口径读取）
   - wikitext2 ppl / c4 ppl
   - 若启用 lm-eval accuracy：写入平均 accuracy drop 及（可选）各子任务

配套运行方式：
- `SVD_LLM_Qwen3/playgroud.sh` 现在已默认传入 `--mode svdllm --target_rate 0.8 --calib_num 3`（用于快速验证脚手架不破坏流程）。
- 后续要拿到论文的 `20%/30%`，需要修改/循环 `--target_rate`，直到脚本打印的 `Compression rate:` 落到目标区间（并记录对应 `target_rate` → `Compression rate` 的映射关系，便于后续对齐 Cat/Skip 预算）。

#### Milestone 1：先跑通 Qwen3-8B baseline（naive SVD-LLM）
1. 用你们现有脚本跑出：
   - `20%` 与 `30%` 的 ppl / accuracy
2. 记录：
   - ranks 分配（`desired_ranks`）
   - compression-rate 计算口径与数值（必须后续复用）
3. 验收标准：
   - baseline 稳定跑完推理与评测，无 NaN/崩溃

#### Milestone 2：实现 Skip（只做单矩阵版本验证稳定与正确）
目标：让 Skip-only 在最少改动下可跑通并改善/至少不劣化 baseline。
建议选择优先投影端进行复现（例如先对 `o_proj` 或 MLP 某一端做 Skip-only）。
1. 压缩阶段：
   - 只对一个投影端做 Skip 表示生成
   - 保存 Skip 所需的最小集合（例如列置换 perm 与 Skip 重写等价参数表示）
2. 推理阶段：
   - 只替换该投影端的 forward 计算路径
3. 验收标准：
   - 与 naive low-rank 在相同 rank 下输出形状一致
   - 在低精度下避免溢出/NaN（或至少与论文现象对齐：列置换显著改善 FP16 稳定性）
   - 跑完 ppl + lm-eval

#### Milestone 3：实现 Cat-only（先做结构正确）
目标：Cat-only 相比 naive SVD-LLM 在相同预算下取得更好的效果趋势。
1. 压缩阶段：
   - attention：对同层 `q_proj/k_proj/v_proj` 做联合分解，得到共享 projection（Cat 共享端）与各自重建端
   - MLP：对同层 `gate_proj/up_proj` 做联合分解（Cat 共享端 + 各自重建端）
2. 推理阶段：
   - 改 forward 计算图：确保 q/k/v（以及 gate/up）使用 Cat 的共享投影表示，并最终输出形状与 dense 一致
3. 验收标准：
   - Cat-only 在 `20%/30%` 下能稳定跑完评测
   - Cat-only 不崩溃且性能趋势优于 naive（或至少与论文方向一致）

#### Milestone 4：实现 SkipCat（Cat + Skip 组合）
目标：把 Skip 应用到 Cat 的共享投影上，并在同预算下得到最优或次优效果。
1. 压缩阶段：
   - 共享投影端（Cat shared projection）要能产生 Skip 所需的重写参数/perm
   - q/k/v（或 gate/up）只在“各自重建端”处分化，Skip 的共享重写应与共享投影对齐
2. 推理阶段：
   - forward 中共享投影相关的计算只做一次（至少正确复现；优化 compute reuse 可后续）
   - down/o 等非共享模块先保持 naive 或只启用 Skip（由你们实现难度决定，建议先保持最小组合）
3. 验收标准：
   - SkipCat-only 跑完 `20%/30%` 的评测，并对比 naive/Cat-only/Skip-only

#### Milestone 5：消融实验与结果固化
对每个压缩率 `20%` 与 `30%` 输出：
 - naive SVD-LLM
 - Cat-only
 - Skip-only
 - SkipCat

并记录：
 - `wikitext2 ppl`
 - `c4 ppl`
 - 零样本任务平均 accuracy drop（沿用你们现有 lm-eval 任务集合）

### 评测一致性清单（务必逐项确认）
1. ppl 评测：
   - 使用你们的 `svd_llm_ppl_eval` / 同口径数据集切片
2. 零样本任务评测：
   - 使用你们当前 `playground_svd_llm_qwen3.py` 的任务列表（例如：`piqa, hellaswag, boolq, winogrande, arc_easy, arc_challenge, openbookqa` 等）
3. 同一压缩率下：
   - 四种 mode 使用完全一致的评测脚本、tokenizer、dtype、batch/seq 配置（除非论文必须调整）

### 主要风险点与建议调试方式
1. 维度/reshape 错误：
   - Cat 更容易出错。最先 debug：q/k/v reshape 前后的维度检查与对照。
2. KV-cache 路径：
   - Qwen3 attention forward 中有 RoPE 与 cache update。Cat/Skip 修改必须保证 cache 形状一致。
3. 数值稳定：
   - Skip 在 FP16 下可能 overflow。建议优先验证：
     - 是否出现 NaN/Inf
     - 列置换是否能显著改善数值范围
4. compression-rate 口径偏差：
   - 若 Cat/Skip 表示的参数预算定义不同，会导致“等价压缩率”不成立；必须修正你的 budget 计算口径或在对比报告中解释差异。

### 你需要提供/确认的信息（为了真正落地）
1. `desired_ranks` 是如何由脚本得到的（目前脚本是“固定 target_rate”，再看最终打印的 compression rate）：
   - 在 `Model Compression through Low-Rank Decomposition/SVD_LLM_Qwen3/playground_svd_llm_qwen3.py` 里：
     - `target_rate = 0.8`
     - `mlp_rank = int(M * N * target_rate / (M + N))`
     - `attn_rank = int(M * M * target_rate / (M + M))`
     - `attn_rank_k_v = int(K * M * target_rate / (K + M))`
     - 形成 `config = { gate_proj: mlp_rank, up_proj: mlp_rank, down_proj: mlp_rank, q_proj: attn_rank, k_proj: attn_rank_k_v, v_proj: attn_rank_k_v, o_proj: attn_rank }`
     - `desired_ranks[layer_idx][suffix] = (config[suffix], None)`（每层按同一套公式统一分配）
   - 因此要得到论文口径的 `20%/30%`，需要修改/循环 `target_rate`（或直接改 `desired_ranks`），让脚本最终打印的 `Compression rate:` 接近 `0.20/0.30`（当前脚本没有提供命令行直接传入 `20%/30%`）。
2. `compression rate` 的计算口径（用于等价预算对齐）：
   - 同一个 `playground_svd_llm_qwen3.py` 里：
     - `active_params = model_params = 8030269440`（固定常数）
     - 每个被压缩线性层：`active_params -= module.weight.numel() - v.numel() - u.numel()`（此处的 `u/v` 已经通过 `utils.get_uv(..., k)` 截断到 rank `k`）
     - 最终：`Compression rate: {1 - active_params/model_params:.4f}`
   - 这个口径按“截断后的参数量”估算压缩率；复现 Cat/Skip 时需要同步更新并解释预算口径，否则对比会不公平。
3. 结论输出目录：最终指标/结论文件统一保存到 `/home/xuzijian/cat/`（按你当前要求）。

