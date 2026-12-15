# Neural CBR（NN-kNN）周报，2026-12-15（中文说明）

覆盖 2026-12-07（周一）至 2026-12-15（周二）。

**本报告中所有结果都是探索性的。** 每个实验用 3 个种子，设置由我们自己选定，没有任何结果是确认性结论。

全文用到的术语：

- **NN-kNN**：从存储的训练案例做预测的神经网络。每个案例根据一个分数（逐案例偏置减去学习到的距离）得到注意力权重，预测是案例标签按注意力加权的投票。
- **ac**：全案例（all-case）NN-kNN 核心，所有存储案例都参与投票。**acft**：按 2026-12-03 数学审计的修正重新训练、并重新选择温度的 ac。
- **温度** \( \tau \)：softmax 内分数的除数；\( \tau \) 越大，注意力分散到越多案例上。
- **pair-RF**：复用（适配）阶段。一个随机森林以查询、一个检索到的案例及二者之差为输入，预测该案例的答案应如何修正；对注意力最高的 10 个案例做修正后合并。
- **仅检索**：核心本身的预测，不加 pair-RF。
- **基线**：TabPFN v2（预训练的表格 transformer，不调参）、CatBoost（梯度提升树）、TabM（带共享权重集成头的 MLP）、ModernNCA（带学习嵌入的神经最近邻模型）。
- **误差**：分类为 1 − 准确率；回归为按训练集标准化后目标的 RMSE。越低越好。
- **GMR**：各任务上误差比 A/B 的几何平均。小于 1 表示 A（先提到的方法）更好。
- **W/T/L**：A 相对 B 在种子均值上胜 / 平 / 负的任务数。
- **Holm p**：任务层面的 Wilcoxon 符号秩检验 p 值，在该研究的比较族内做 Holm 校正。
- **任务**：29 个任务，14 个分类、15 个回归。9 个 TabArena 任务的训练集有 3,000 行上限。
- **开发种子** 20/21：用于设计和选择。**评估种子** 50–52：测试行，用于最终比较。在 "SOTA gap" 研究中（第 4–11 点），29 个任务中有 16 个（开发任务）参与了设计。

# Progress

1. 完成 ac 核心的三项检查（12-07/08）：在审计修正后的核心 acft 上加 pair-RF、核心的逐案例消融、重新选择温度后的输入编码；同时完成解释评估。
2. 让 CatBoost、TabM 和 ModernNCA 用各自原生的输入处理重跑，并与 NN-kNN + pair-RF 比较（12-08）。
3. 完成审计消融的第 3 阶段（12-09/10）：对 2026-12-03 数学审计各项决定做公平重测，每个分支各自重新选择温度、top-K 或惩罚系数，并获得更大的训练预算。
4. 在开发种子上对 NN-kNN + pair-RF 与 TabPFN v2 之间的差距做诊断性探测（12-13）。
5. 诊断与 ModernNCA 的差距：发现此前的 ModernNCA 参照是在被评分的同一批行上选出的；构建了与 ModernNCA 对齐的宽核心（wide2），在同一协议下比较。
6. 构建新的检索核心 **be**：wide2 核心的 8 或 16 个成员的共享权重集成；预测是各成员"注意力 × 案例标签"的平均。测量了宽核心中哪些组件带来增益。
7. 测量复用阶段（pair-RF）在各个核心上的增益。
8. 测试缩小与 TabPFN v2 差距的路径：在 be 检索到的案例上拟合 TabPFN、二者混合、对最好的若干配置取平均。
9. 测试联合训练的逐案例适配项（bea）。
10. 在评估种子和测试行上做最终比较：按验证排名选择并对前 5 个配置取平均的 be（be_eval_top5），对比 TabPFN v2、CatBoost、TabM、ModernNCA 以及我们之前的模型。
11. 给 CatBoost、TabM 和 ModernNCA 与 be 相同的选择和 top-5 处理，并测量这种处理本身给它们带来多少提升。
12. 撰写项目文档（引言、相关工作、方法、评估框架、分析）。无实验。

# Experiments

## 1. ac 核心的检查（12-07/08）

| comparison | retrieval only: W/T/L, GMR, Holm p | + pair-RF: W/T/L, GMR, Holm p |
|---|---|---|
| acft vs ac (same adapter recipe on both) | - | 10/5/14, 0.973, 0.484 |
| ablation: no per-case bias vs ac | 9/3/17, 0.9738, 1.0000 | 17/6/6, 0.9570, 0.1919 |
| ablation: shared feature weights instead of per-case weights vs ac | 14/1/14, 1.0100, 1.0000 | 13/1/15, 1.0243, 1.0000 |
| ablation: both removed (soft kNN with a learned metric) vs ac | 11/0/18, 1.0267, 0.9435 | 12/1/16, 1.0115, 1.0000 |
| ablation: plain soft kNN on raw inputs (nothing learned) vs ac | 1/0/28, 1.9982, 0.0000 | 9/1/19, 1.0502, 0.4350 |
| encoding q_tau (quantile inputs, temperature re-selected) vs ac | 16/2/10, 0.9593, 1.0000 | 15/2/11, 0.9991, 1.0000 |
| encoding ple_tau (quantile + piecewise-linear inputs, temperature re-selected) vs ac | 17/0/11, 0.9238, 1.0000 | 8/0/20, 1.1077, 0.1683 |

行：各项比较，每个分支（A）对照 ac（B），29 个任务（编码为 28 个），评估种子 50–52。列：仅检索与加 pair-RF 两种情形的结果。

解读。pair-RF 在审计修正后的核心上与在 ac 上效果相同，说明适配器的增益不依赖于审计去掉的负权重。在仅检索时，学习到的距离明显重要：什么都不学的软 kNN 误差约为两倍。逐案例偏置和逐案例特征权重的好处在 29 个任务上检测不到；加上 pair-RF 后，连普通软 kNN 也没有可检出的劣势。这削弱了"逐案例参数是准确率来源"的说法。没有任何输入编码能改善 NN-kNN + pair-RF，重新选择温度后也一样。解释评估表明：最终预测可以截断到前 10 个案例而不损失（GMR 0.999，6/12/11）；删除被点名的前 5 个案例对预测的改变，大于删除 5 个随机案例（25/4/0）或按学习距离最近的 5 个案例（19/10/0）。

## 2. 使用原生输入处理的基线（12-08）

| comparison | W/T/L | GMR | Holm p |
|---|---|---|---|
| CatBoost (native) vs CatBoost (our one-hot inputs) | 8/11/10 | 1.0151 | 0.9421 |
| TabM (native) vs TabM (our inputs) | 19/1/9 | 0.7621 | 0.0345 |
| ModernNCA (quantile inputs) vs ModernNCA (our inputs) | 15/2/12 | 0.8550 | 0.9421 |
| NN-kNN + pair-RF vs CatBoost (native) | 10/1/18 | 0.9182 | 0.5929 |
| NN-kNN + pair-RF vs TabM (native) | 10/0/19 | 1.0421 | 0.5929 |
| NN-kNN + pair-RF vs ModernNCA (quantile) | 10/2/17 | 1.0546 | 0.5929 |

行：29 个任务、评估种子 50–52 上的各项比较。列：A 相对 B 的 W/T/L、GMR 和 Holm p。

解读。只有 TabM 用自己的输入后有可检出的提升，而且这依赖两个很小的 Zebra 任务（去掉它们后 Holm 0.1018）。在平均排名上，NN-kNN + pair-RF 从 3.57（8 个方法中第二）降到对原生基线时的 3.93（第四）。两两比较中它与三者都没有可检出的差异，但对原生 CatBoost 和 TabM 输的任务多于赢的任务，所以这不等于持平。

## 3. 审计消融第 3 阶段：审计决定的公平重测（12-09/10）

| arm (A) vs control (B) | what A changes | retrieval only: W/T/L, GMR, Holm p | + pair-RF: W/T/L, GMR, Holm p |
|---|---|---|---|
| entx vs ac (phase 1, for reference) | Entmax15 instead of softmax, ac's temperature | 5/1/23, 1.157, 0.007 | 9/1/19, 1.063, 0.186 |
| entx_t vs ac | Entmax15, temperature re-selected (×0.5 to ×4) | 13/0/16, 0.969, 1.000 | 19/1/9, 0.985, 0.494 |
| entx_tw vs ac | Entmax15, temperature re-selected on a wider grid (×2 to ×32) | 16/0/13, 0.998, 1.000 | 11/3/15, 0.987, 0.927 |
| msk vs ac (phase 1, for reference) | top-K mask before attention, ac's temperature | 5/3/21, 1.167, 0.010 | 14/1/14, 1.112, 0.554 |
| msk_t vs ac | top-K mask, temperature and K re-selected | 8/2/19, 1.076, 0.042 | 15/2/12, 1.019, 0.494 |
| acg_t vs ac | positive feature weights, temperature re-selected | 10/3/16, 1.034, 0.316 | 13/5/11, 0.971, 0.942 |
| acg_lb vs ac_lb | positive feature weights, both with the larger budget | 9/2/18, 1.099, 0.040 | 11/3/15, 1.031, 0.942 |
| all_lb vs ac_lb | all audit decisions together, both with the larger budget | 12/1/16, 0.992, 0.891 | 15/3/11, 1.003, 1.000 |
| all_fin vs ac | all audit decisions, temperature and penalty coefficients \( \lambda \) re-selected | 15/3/11, 0.912, 0.454 | 15/5/9, 0.986, 1.000 |
| all_fin vs ac_lb | as above, against ac with the larger budget | 14/2/13, 0.927, 0.828 | 14/4/11, 0.995, 1.000 |

行：各分支；两行 phase 1 是此前不公平的比较，供参照。"更大预算"指 600 个 epoch、patience 60。\( \lambda \) 是中心化案例偏置惩罚和回归局部性损失的系数，可选 0。列：分支相对对照在 29 个任务、评估种子 50–52 上的结果；所有选择只用开发种子 20/21 和验证行。对 Entmax15 和 mask 这几行，GMR 大于 1 表示审计的选择（softmax、不加 mask）更好。

解读。第 1 阶段发现 Entmax15 比 softmax 差很多（GMR 1.157），原因是温度：Entmax15 需要更大的温度（29 个任务中有 22 个选到了网格上限 4×），给它自己的温度后它与 softmax 持平。注意力之前的 top-K mask 即使重新选择 K 和温度，在仅检索时仍然更差（GMR 1.076，Holm 0.042），所以去掉 mask 有依据。正特征权重在回归的仅检索上损失准确率（acg_t 回归 4/0/11，GMR 1.029，Holm 0.035）。所有审计决定合在一起、系数重新选择后，与 ac 没有可检出的差异（仅检索 GMR 0.912，Holm 0.454），pair-RF 又抹平了大部分差别。案例偏置系数在 29 个任务中有 6 个选为 0。结论：审计的修正让模型更干净，但不改变准确率。

## 4. 与 TabPFN v2 差距的诊断性探测（开发种子）

| probe | comparison | tasks | W/T/L | GMR | decision by the pre-stated rule |
|---|---|---|---|---|---|
| starting gap | ac + pair-RF vs TabPFN v2, all | 29 | 7/3/19 | 1.0768 | defines the target |
| starting gap | ac + pair-RF vs TabPFN v2, regression | 15 | 3/0/12 | 1.1195 | - |
| starting gap | ac + pair-RF vs TabPFN v2, classification | 14 | 4/3/7 | 1.0329 | - |
| "no adapter" as a fifth pair-RF option | 5 options vs 4 | 29 | 7/18/4 | 0.9894 | keep 4 options |
| local linear correction (regression) | vs ac + pair-RF | 9 | 4/0/5 | 1.0540 | local-constant bias is not the main cause |
| do the cases matter to pair-RF? | top-10 cases replaced by random cases, error ratio | 29 | - | 3.2274 | the cases matter |
| cross-fitted pair-RF | vs in-sample pair-RF | 16 | 1/4/11 | 1.0020 | not supported |
| pair-RF on ModernNCA's retrieval | vs ModernNCA alone | 15 | 7/2/6 | 1.0078 | no gain on a strong encoder |
| TabPFN v2 fitted on the core's retrieved cases | vs TabPFN v2 on all rows | 29 | 14/3/12 | 0.9816 | a route to TabPFN exists |
| training-loop hygiene for ac | ac_hyg vs ac | 16 | 7/1/8 | 0.9580 | keep |
| leave-one-out also by distance | acd vs ac | 17 | 8/4/5 | 0.9587 | keep |

行：各项探测。列：比较内容、任务数、A 相对 B 的 W/T/L 和 GMR，以及按事先规则做出的决定。探测在一个开发种子的验证行上选择、在另一个种子的验证行上评分，选择行与评分行从不重合。另外两项检查发现：没有任务接近其噪声下限；目标偏度与差距之间没有关联（Spearman \( \rho = 0.186 \)，p 0.508），因此没有加入目标变换。

解读。起点时 NN-kNN + pair-RF 落后 TabPFN v2 7.7%，主要在回归上（落后 12%）。pair-RF 确实用到了它的案例（换成随机案例后误差约为 3 倍），但在 ModernNCA 的检索之上没有任何增益，这提示它的增益在更好的核心上会缩小（第 7 点）。对 ac 训练循环的小改动带来约 4%。大的差距需要更强的核心（第 5、6 点）。

## 5. 与 ModernNCA 的差距

| comparison | tasks | W/T/L | GMR |
|---|---|---|---|
| leaky ModernNCA reference vs fair ModernNCA reference | 15 | 14/0/1 | 0.8601 |
| part 1: early stopping on the scoring rows too vs not | 15 | 12/3/0 | 0.8830 |
| part 2: configuration picked on the scoring rows vs on the other seed | 15 | 10/1/4 | 0.9741 |
| wide (our first wide core) vs leaky ModernNCA | 15 | 0/0/15 | 1.1975 |
| wide vs fair ModernNCA | 15 | 7/0/8 | 1.0300 |
| wide2 in ModernNCA's configuration vs ModernNCA at the same grid point (parity arm) | 15 | 5/1/9 | 1.0033 |
| wide2 vs fair ModernNCA | 15 | 7/1/7 | 0.9832 |

行：开发种子上的比较，仅检索。"wide" 是带 MLP 嵌入、欧氏距离、逐案例偏置、对所有案例做 softmax 的 NN-kNN 核心；"wide2" 是把 wide 与 ModernNCA 的每一处差异都做成开关、默认取 ModernNCA 选择的版本。"有泄漏"的参照是此前的 ModernNCA，它的配置选择和早停都用了被评分的同一批行；"公平"参照是在我们协议下重跑的 ModernNCA。列：任务数、A 相对 B 的 W/T/L 和 GMR。

解读。看起来与 ModernNCA 的差距（按 GMR 约 14%）大部分来自有泄漏的参照，而不是模型本身。在同一协议下，wide2 在相同配置时与 ModernNCA 持平（GMR 1.0033），与公平参照也持平（0.9832）。因此在公平比较下，宽 NN-kNN 核心与 ModernNCA 一样强。

## 6. 新检索核心 be 及其组件

| comparison | tasks | W/T/L | GMR |
|---|---|---|---|
| be vs wide2 (paired configurations) | 16 | 12/2/2 | 0.8686 |
| be vs fair ModernNCA | 15 | 13/0/2 | 0.8743 |
| wide vs ac | 16 | 11/1/4 | 0.8942 |
| factorial: periodic numeric embeddings on vs off | 16 | 8/1/7 | 0.8578 |
| factorial: width 256 vs 32 | 16 | 12/1/3 | 0.8695 |
| factorial: regularisation (weight decay and dropout) on vs off | 16 | 6/0/10 | 1.0357 |

行：开发种子上的比较，仅检索。周期性数值嵌入把每个数值列先映射为正弦、余弦特征再进入 MLP。析因（factorial）各行比较只在一个因素上不同的配对配置。列：任务数、W/T/L 和 GMR。

解读。共享权重集成是最大的单项增益（比 wide2 好 13%），be 在开发任务上领先公平的 ModernNCA 13%。在宽核心内部，周期性嵌入和更大宽度各带来约 13–14%；正则化没有作用。be 保留了基于案例的预测（存储标签的凸组合），但没有逐案例特征权重。

## 7. 各核心上复用阶段的增益

| core | pair-RF on the core vs the core alone: W/T/L | GMR |
|---|---|---|
| ac | 10/2/4 | 0.8967 |
| wide | 9/1/6 | 0.9286 |
| wide2 | 4/3/9 | 0.9788 |
| be | 6/2/8 | 1.0329 |
| ModernNCA (15 tasks) | 7/2/6 | 1.0078 |

行：各核心，从弱到强。列：核心加 pair-RF 相对核心本身，16 个开发任务，开发种子。

解读。核心越强，适配器的增益越小：在 ac 上约 10%，在 wide2 上约 2%，在 be 上反而变差 3%。pair-RF 主要是在修补弱核心的错误。这对"完整 CBR 循环"的叙事很关键：用最好的核心时，现有的复用阶段不再带来准确率提升。

## 8. 通向 TabPFN v2 的路径

| arm (A) | vs B | tasks | W/T/L | GMR | rule | outcome |
|---|---|---|---|---|---|---|
| be | TabPFN v2 | 16 | 6/2/8 | 1.0506 | reference | - |
| TabPFN v2 fitted on the cases retrieved by be | TabPFN v2 | 16 | 6/1/9 | 1.0395 | keep if ≤ 0.98, drop if ≥ 1.02 | dropped |
| equal-weight mix of be and the above | TabPFN v2 | 16 | 8/1/7 | 1.0136 | reference | - |
| be_top5 (mean of the 5 best configurations) | be | 16 | 10/1/5 | 0.9823 | keep if ≤ 0.98 | not met |
| wide2_selAB_top5 (selection rule test) | wide2 | 16 | 12/0/4 | 0.9434 | lowest GMR among the rules, ≤ 0.97 | selAB_top5 kept |
| be_selAB_top5 | TabPFN v2 | 16 | 7/3/6 | 1.0198 | reference | - |

行：开发种子上的各分支。selAB 按 32 个配置在两个验证半区上排名的平均来排序；selAB_top5 对该排序下最好的 5 个配置的预测取平均。TabPFN 各行每个划分最多用 500 个验证行评分。列：比较、W/T/L、GMR、事先规定的规则和结果。

解读。在开发任务上没有一条路径能消除与 TabPFN v2 的差距。在 be 检索到的案例上拟合 TabPFN 比完整 TabPFN 差 4%，按规则放弃。对 be 而言，简单的 top-5 平均以微小差距未达到规则；但在 wide2 上测试的选择规则 selAB_top5 通过了，并被带到评估种子上。用这条规则时，be 在开发任务上落后 TabPFN v2 2%。

## 9. 联合训练的逐案例适配（bea）

bea 给每个案例加一个学习到的修正：\( \hat y = \sum_i w_i \, (y_i + \delta_\theta(q, i)) \)，其中 \( w_i \) 是案例 \( i \) 的注意力权重，\( \delta_\theta(q, i) \) 是与检索一起训练的小网络。

| comparison | scope | tasks | W/T/L | GMR |
|---|---|---|---|---|
| bea vs be (decision row) | all | 16 | 9/3/4 | 1.0298 |
| bea vs be | regression | 8 | 5/0/3 | 1.0719 |
| bea vs be | classification | 8 | 4/3/1 | 0.9893 |
| bea vs fair ModernNCA | all | 15 | 13/0/2 | 0.9051 |
| bea_top5 vs be_top5 (post-hoc reading) | all | 16 | 9/4/3 | 0.9815 |
| bea_top5 vs be_top5 (post-hoc reading) | regression | 8 | 6/0/2 | 0.9786 |

行：开发种子上的比较。列：范围、任务数、W/T/L 和 GMR。规则是：在全部 16 个任务上 bea 相对 be 的 GMR ≤ 0.98 才保留。

解读。bea 不保留（GMR 1.0298）。它赢的任务多于输的，但两个小回归任务明显变差（car 误差比 1.31，yacht 1.37），说明在案例很少的地方修正项会过拟合。加 top-5 平均后 bea 领先 be 2%，但这是在规则之后才看的结果，不改变结论。

## 10. 评估种子上的最终比较（测试行）

| be_eval_top5 vs | all: W/T/L, GMR | classification GMR | regression GMR | 13 tasks not used in development: W/T/L, GMR |
|---|---|---|---|---|
| TabPFN v2 | 10/2/17, 0.9973 | 0.9550 | 1.0385 | 4/2/7, 1.0023 |
| CatBoost, same treatment | 18/2/9, 0.8474 | 0.7048 | 1.0063 | 6/2/5, 0.8040 |
| TabM, same treatment | 15/3/11, 0.9902 | 0.9664 | 1.0130 | 2/3/8, 1.0286 |
| ModernNCA, same treatment (28 tasks) | 18/2/8, 0.9761 | 0.9769 | 0.9754 | 5/1/7, 1.0041 |
| ac (all-case core, retrieval only) | 26/0/3, 0.7008 | 0.5464 | 0.8841 | 10/0/3, 0.5810 |
| ac + pair-RF | 25/1/3, 0.8658 | 0.7892 | 0.9440 | 9/1/3, 0.8341 |

行：各基线和我们之前的模型。"相同处理"指基线用自己的 32 点网格在每个评估种子上拟合，用与 be 相同的规则排序，再对最好的 5 个取平均（第 11 点）。TabPFN v2 没有配置选择，按原样使用。列：be_eval_top5（A）相对各 B 在全部 29 个任务、按任务类型、以及在 13 个未参与 be 设计的任务上的结果。

相对 TabPFN v2 的逐任务误差比：最差的是 yacht 1.44、body_fat 1.13、airfoil 1.11、energy_efficiency 1.08（都是回归）；最好的是 zebra_special 0.40、balance 0.50、tabarena_363614 0.75、car 0.79。

解读。be 在分类上领先所有基线。在回归上，它与 CatBoost 和 TabM 持平，领先 ModernNCA 约 2.5%，落后 TabPFN v2 约 4%；最大的损失出现在目标平滑的小回归任务上。总体上它与 TabPFN v2 和 TabM 持平，领先 CatBoost 和 ModernNCA；它没有超过所有基线。在 13 个未参与开发的任务上，它与 TabPFN v2 和 ModernNCA 持平，领先 CatBoost（GMR 0.8040），落后 TabM（2/3/8，GMR 1.0286）。相对我们自己之前的模型进步很大：误差比 ac 核心低 30%，比 ac + pair-RF 低 13%。局限：29 个任务中有 16 个参与了设计；只比较了 TabPFN v2（没有更新的版本）；3 个种子；9 个任务上有 3,000 行训练上限（正在去掉，见 TODO）。

## 11. 相同处理给基线带来的提升

| comparison | W/T/L | GMR |
|---|---|---|
| TabM, same treatment vs TabM (earlier tuned version) | 21/2/6 | 0.9385 |
| CatBoost, same treatment vs CatBoost (earlier tuned version) | 17/4/8 | 0.9663 |
| ModernNCA, same treatment vs ModernNCA (earlier tuned version, 28 tasks) | 18/6/4 | 0.9742 |
| be_eval_top5 vs TabM (earlier tuned version) | 18/3/8 | 0.9293 |
| be_eval_top5 vs CatBoost (earlier tuned version) | 20/1/8 | 0.8189 |
| be_eval_top5 vs ModernNCA (earlier tuned version, 28 tasks) | 21/2/5 | 0.9509 |

行：每个基线在相同处理下相对其此前调好的版本（在开发种子上选定一个配置的单一模型），以及 be 相对这些此前版本。列：29 个任务、评估种子 50–52 上的 W/T/L 和 GMR。

解读。这种处理（每个种子重新选择并对最好的 5 个配置取平均）给 TabM 带来 6%，给 CatBoost 和 ModernNCA 各约 3%。如果拿 be 和此前的单模型基线比，会夸大它的领先（例如对 TabM 是 0.9293 而不是 0.9902），所以应引用第 10 点中同等处理的那几行。

## 12. 项目文档

无实验。文档包括引言、相关工作、方法、评估框架和分析。

# TODO

正在运行：

- 第 10 点的最终比较去掉 3,000 行训练上限后重跑，只在上限确实删掉了行的 5 个任务上（训练集大小 6,342 到 26,970）。截至 2026-12-15 13:53 UTC：TabPFN v2 和 CatBoost 已完成；be 137/480 个单元，TabM 44/45，ModernNCA 34/303。尚未读取任何结果。

计划中：

- 完成并报告去掉上限的比较。
- 再次尝试缩小目标平滑的小回归任务上的差距（yacht、body_fat、airfoil、energy_efficiency）。
- 只有在 PI 同意时，才在评估种子上评估加 top-5 平均的 bea：这会偏离运行前规定的规则。
- 与 ModernNCA 比较可解释性（各模型点名哪些案例、这些解释有多忠实）。
- 随案例库大小的扩展性。
- 把原始 NN-kNN 和普通 kNN 作为基线加入最终比较。
- 在从未参与设计的新任务上做确认性研究，先冻结方案。

需要 PI 决定：

- 投稿会议：IJCAI-27 还是 ICCBR。
- 主模型：be（最强，但没有逐案例特征权重，也没有适配器），还是保留这些 CBR 组成部分的模型。
- 定位：复用阶段在最强核心上增益消失（第 7 点），论文如何呈现它。
