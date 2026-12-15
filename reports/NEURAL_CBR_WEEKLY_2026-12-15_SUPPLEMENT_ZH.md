# Neural CBR（NN-kNN）周报 2026-12-15 补充：数学审计（中文说明）

本补充直接接续 2026-12-15 周报，沿用其编号（从第 13 点开始），汇总 2026-12-03 数学审计之后所做实验的全部结果。周报的第 1 点和第 3 点已经给出其中一部分；为了让审计的全貌在一处完整呈现，这些行在这里重复列出。

**本补充中所有结果都是探索性的。** 每个实验用 3 个种子，设置由我们自己选定，没有任何结果是确认性结论。评估种子 50–52 以前用过，不是新的留出种子。

全文用到的术语：

- **NN-kNN**：从存储的训练案例做预测的神经网络。每个案例根据一个分数（逐案例偏置减去学习到的距离）得到注意力权重，预测是案例标签按注意力加权的投票。学习到的距离对每个案例的每个特征单独加权：有效权重 \( W \) = 混合系数 \( G \) × 共享模式 \( F \)；\( S \) 是模式数。
- **ac**：全案例 NN-kNN 核心，所有存储案例都参与投票，按审计之前的方式训练（对照组）。**acft**：按审计的修正重新训练、并重新选择温度的 ac。其他分支名在出现它们的那一点里定义。
- **温度** \( \tau \)：softmax 内分数的除数；\( \tau \) 越大，注意力越分散。
- **pair-RF**：复用（适配）阶段。一个随机森林以查询、一个检索到的案例及二者之差为输入，预测该案例的答案应如何修正；对注意力最高的 10 个案例做修正后合并。
- **仅检索**：核心本身的预测，不加 pair-RF。
- **误差**：分类为 1 − 准确率；回归为按训练集标准化后目标的 RMSE。越低越好。
- **GMR**：各任务上误差比 A/B 的几何平均（审计消融中分类误差加 0.5/n 的偏移）。小于 1 表示 A（先提到的分支）更好，大于 1 表示 B 更好。
- **W/T/L**：A 相对 B 在种子均值上胜 / 平 / 负的任务数。
- **Holm p**：任务层面的 Wilcoxon 符号秩检验 p 值，在该研究的比较族内做 Holm 校正。"reference"（参考）行给出的是未校正的 p。
- **任务**：29 个任务，14 个分类、15 个回归。**Zebra**：两个很小的 Zebra 任务（测试集 22 行和 44 行）；"without Zebra"指其余 27 个任务。
- **种子**：评估种子 50–52（测试行）。所有选择（温度、top-K、系数）只用开发种子 20/21 和验证行。

# Progress

13. 列出 2026-12-03 审计的各项决定，以及每项由哪个实验检验。
14. 不训练模型，测量审计指出的失效模式在已记录模型中出现的频率（审计探针）。
15. 按审计的修正重新训练全案例核心，逐项开启和全部开启（acg、acl、acr、acf、acft），仅检索。
16. 在审计修正后的核心 acft 上跑 pair-RF，并与 ac 上的 pair-RF 比较。
17. 比较 ac 与 acft 学到的距离的几何性质和解释的集中程度。
18. 对 ac 核心做逐案例消融：分别去掉、以及同时去掉逐案例偏置和逐案例特征权重。
19. 跑审计消融的试点，确定案例偏置惩罚和回归局部性损失的系数网格。
20. 跑审计消融第 1 阶段：每项审计决定单独开启（softmax 和无掩码这两项是单独关闭），与 ac 比较。
21. 跑审计消融第 2 阶段：全部审计决定一起开启（ALL）与 ac、acft 比较；ALL 每次去掉一项；两种惩罚形式的比较。
22. 跑审计消融第 3 阶段：公平重测，每个分支各自重新选择温度、top-K 或系数，并使用更大的训练预算。
23. 阅读 Heuzi 的基于案例的 CDH 试点，它包含我们消融之外唯一一次带掩码模型与全 softmax 模型的对比（带掩码的第一层是复用的，全 softmax 的第一层是重新训练的）。
24. 在我们的 29 个任务上复现基于案例的 CDH（校准版）。
25. 从代码核对后来的核心 wide2 和 be 保留了哪些审计选择。无实验。
26. 总结性解读：哪些审计决定有证据支持、哪些中性、哪些损失准确率，以及把审计选择设为默认的几种选项。

# Experiments

## 13. 审计的各项决定及其检验方式

| # | decision | what changes in the model or training | why (as recorded) | tested by |
|---|---|---|---|---|
| P1 | softmax, not Entmax15 | attention normaliser is softmax | Entmax15 gives exact zero weights; the audit retired it from training | entx (phase 1), entx_t and entx_tw (phase 3) |
| P2 | no pre-attention top-K mask | every eligible case gets attention during training and prediction | with the mask some queries give zero probability to their true class and get no useful gradient, and many cases are never reached (point 14) | probe (point 14), msk (phase 1), all_m (phase 2), msk_t (phase 3), CB-CDH pilot (point 23) |
| P3 | top-K taken after attention | top-K used only to pick cases for explanations and for the locality loss | a selection rule, not a mask | not trained (no accuracy effect on its own; it enters training only through the locality loss) |
| P4a | positive feature weights ("glocal fix") | \( W = \mathrm{softmax}(G)\,(\mathrm{softplus}(F)/\mathrm{mean}\,\mathrm{softplus}(F)) \) instead of LeakyReLU weights that can be negative | negative weights make the distance non-metric and let a distance be clipped to zero for two different rows (collapsed neighbour) | acg, acf, acft (point 15), all_g (phase 2), acg_t and acg_lb (phase 3) |
| P4b | independent pattern initialisation for \( S > 1 \) | the \( S \) patterns start from different values | not stated in the sources read | gid (phase 1, reverse) |
| P5 | leave-one-out by ID or by distance | in training a query excludes its own case by ID and also any case at learned distance below \( 10^{-8} \) | a collapsed case acts as the query itself | acf, acft (with other fixes), idd and dloo (phase 1), all_i (phase 2) |
| P6 | regression locality loss in target units | adds \( \lambda_{loc} L \), where \( L \) is the mean over queries of \( \sum_k \tilde w_k \, \mathrm{relu}(\lvert y_k - y \rvert - 0.1\,\sigma_y)^2 \) over the top-K cases (attention renormalised within K), in target units; the legacy term is \( L / \sigma_y^2 \) | not stated in the sources read | la (phase 1), ll and all_c (phase 2), all_fin (phase 3) |
| P7 | log-space classification loss | negative log of the true-class mass computed in log space instead of a mass floored at \( 10^{-8} \) | queries at the floor get no gradient | acl (point 15) |
| P8 | centred case-bias penalty | adds \( \lambda_b \, \mathrm{mean}((b - \bar b)^2) \) | penalises the spread of the biases, not their common level | bc (phase 1), bp and all_b (phase 2), all_fin (phase 3); in acf/acft the coefficient was 0 |
| P9 | one scalar target per query | regression targets flattened before training | not stated in the sources read | not trained: the code already flattens the targets |
| P10 | adapter-only phases in eval mode | frozen retrieval in eval mode, explicit IDs, distance exclusion | not stated in the sources read | not trained: the adapter phase already runs in eval mode with explicit IDs |
| P11 | re-select \( \tau \) after the changes | temperature chosen again on development seeds | positive mean-one weights change the distance scale | acf vs acft (point 15), all_tac (phase 2), all phase-3 arms |
| P12 | support and validity checks | diagnostics recorded on every unit | - | diagnostics only |
| P13 | five gradient-audit items | none | not on the all-case path used here; they concern code shared with the published Table 1, which was not changed | not trained |

行：审计的各项决定，编号与消融一致。列：决定、改动内容、来源中记录的理由、检验它的分支。"Reverse"（反向）分支去掉 ac 本来就有的审计选择（softmax、无掩码、独立初始化），所以对它们来说 GMR 大于 1 表示审计的选择更好。

解读。审计之前 ac 已经具备四项审计选择：softmax、无掩码、独立初始化、按 ID 留一。审计对 ac 的实际改动是正的特征权重（P4a）、留一中按距离排除的部分（P5）、log 空间损失（P7）、两个惩罚项（P6、P8）以及重新选择 \( \tau \)（P11）。P3、P9、P10、P12、P13 没有训练。

## 14. 已记录模型上的审计探针（不训练）

| measure (test rows unless noted) | masked, with neural adapter | masked core | all-case, with neural adapter | all-case core |
|---|---|---|---|---|
| classification queries whose true class gets zero probability | 3.13% | 3.02% | 0.00% | 0.00% |
| share of training loss held by those queries | 73.68% | 75.08% | 0.00% | 0.00% |
| negative effective-weight entries, classification / regression | 21.32% / 17.42% | 12.84% / 14.25% | 22.97% / 20.49% | 22.16% / 17.81% |
| cases with at least one negative weight, classification / regression | 55.88% / 53.01% | 44.00% / 46.20% | 67.19% / 66.54% | 64.81% / 58.40% |
| queries whose top case is a collapsed neighbour, classification / regression | 9.82% / 3.39% | 9.55% / 1.67% | 1.43% / 16.98% | 1.38% / 12.42% |
| collapsed non-duplicate test pairs, classification / regression | 9.39% / 33.80% | 5.09% / 33.34% | 0.02% / 2.25% | 0.02% / 0.92% |
| stored cases never reached in training, classification / regression | 60.70% / 40.92% | 55.19% / 33.08% | 0.00% / 0.01% | 0.00% / 0.01% |

行：各失效模式。塌缩近邻是指与查询的学习距离小于 \( 10^{-8} \)、但输入并不相同的案例。列：四类已记录的模型（掩码 = 只有前 K 个案例投票；全案例 = 所有案例投票），每类 87 个单元，种子 50–52。

解读。掩码带来的问题真实且常见：约 3% 的掩码查询给真实类的概率为零，拿不到有用梯度，却占了约四分之三的训练损失；分类中一半以上的存储案例从未被触达，它们的偏置从未被训练。全案例模型两个问题都没有。权重问题与掩码无关：每类模型中 12.8–23.0% 的有效权重为负；全案例模型中 12–17% 的回归测试查询以塌缩案例作为首选案例。探针只统计频率，不能说明这些失效模式损失了多少准确率。

## 15. 按审计修正重新训练的全案例核心（仅检索）

| arm vs ac | all 29: W/T/L, GMR, Holm p | classification (14) | regression (15) | without Zebra (27) | classification NLL (14) | negative weight entries | top case collapsed (test) | effective neighbours (median) | units at the epoch budget |
|---|---|---|---|---|---|---|---|---|---|
| ac (control) | - | - | - | - | - | 20.01% | 10.53% | 124.9 | 13 of 87 |
| acg: positive weights only | 11/2/16, 1.096, 0.090 | 6/2/6, 1.153, 0.838 | 5/0/10, 1.045, 0.121 | 11/2/14, 1.053, 0.261 | 3/0/11, 1.177, 0.054 | 0.00% | 0.43% | 102.4 | 28 of 87 |
| acl: log-space loss only | 0/14/0, 1.000, not computable | 0/14/0, 1.000, not computable | not applicable | 0/12/0, 1.000, not computable | 8/0/6, 1.010, 1.000 | 22.15% | 1.35% | 94.6 | 8 of 42 |
| acr: negative weights clipped to zero | 9/12/8, 1.000, 0.687 | 1/10/3, 1.002, 0.930 | 8/2/5, 0.998, 0.279 | 9/10/8, 1.000, 1.000 | 6/1/7, 1.009, 1.000 | 0.00% (20.94% exactly zero) | 12.01% | 124.2 | 14 of 87 |
| acf: all fixes at ac's \( \tau \) | 11/2/16, 1.090, 0.090 | 6/2/6, 1.141, 0.838 | 5/0/10, 1.045, 0.121 | 11/2/14, 1.048, 0.261 | 3/0/11, 1.178, 0.054 | 0.00% | 0.00% | 99.9 | 29 of 87 |
| acft: all fixes, \( \tau \) re-selected | 10/3/16, 1.024, 0.517 | 5/3/6, 1.013, 0.930 | 5/0/10, 1.034, 0.214 | 10/3/14, 1.001, 1.000 | 6/0/8, 1.070, 0.724 | 0.00% | 0.00% | 91.9 | 23 of 87 |

行：在与 ac 相同的划分、相同的网格最优配置上重新训练的分支，只改开关。"All fixes"（全部修正）指正的权重、log 空间损失（分类）、按 ID 或距离留一，以及系数为 0 的中心化偏置惩罚（所以惩罚实际不起作用）。列：分支对 ac 的测试误差，然后是分类对数损失（对 ac），然后是该分支所有单元汇总的诊断（acl 只有 42 个分类单元，应与 ac 的分类部分比较：负权重项 22.16%，塌缩 1.39%，有效邻居 94.6）。预算：300 轮，耐心 40。

解读。修正达到了审计的目的：没有负权重，acf 和 acft 也没有塌缩的首选案例。在 ac 的温度下修正损失准确率（acg 和 acf 在 29 个任务中 16 个变差，GMR 约 1.09，Holm 0.090），并抬高分类对数损失（GMR 约 1.18，Holm 0.054）。acg 和 acf 的数字几乎相同，说明变化来自正的权重；其他开关没有可见影响。重新选择 \( \tau \) 后（acft）准确率回到持平（GMR 1.024，Holm 0.517；去掉 Zebra 后 1.001）。acft 在回归上（5/0/10，GMR 1.034）和 20 个 legacy 任务上（5/3/12，GMR 1.060，Holm 0.070）仍略差，在 9 个迁移任务上略好（5/0/4，GMR 0.948）。单独的 log 空间损失在任何任务上都没有改变，因为全案例模型从不触到概率下限（第 14 点）。只把负权重截成零（acr）不够：20.94% 的项恰好为零，塌缩首选案例从 10.53% 升到 12.01%。修正后的分支训练更久（最佳轮次中位数 129–133，ac 为 76；跑满预算的单元 28–29 个，ac 为 13 个），所以一部分差距可能来自训练不足；第 3 阶段检验了这一点。

## 16. 在审计修正后的核心 acft 上用 pair-RF

| comparison | all 29: W/T/L, GMR, Holm p | classification (14) | regression (15) | without Zebra (27) |
|---|---|---|---|---|
| acft + pair-RF vs ac + pair-RF (row of point 1) | 10/5/14, 0.973, 0.484 | 5/5/4, 0.922, 1.000 | 5/0/10, 1.023, 0.333 | 9/4/14, 1.016, 0.329 |
| ac + pair-RF vs ac retrieval only | 16/4/9, 0.809, 0.092 | 7/4/3, 0.692, 0.237 | 9/0/6, 0.937, 0.416 | 14/4/9, 0.937, 0.272 |
| acft + pair-RF vs acft retrieval only | 16/3/10, 0.769, 0.139 | 7/3/4, 0.630, 0.640 | 9/0/6, 0.926, 0.362 | 14/3/10, 0.951, 0.329 |
| gain on acft vs gain on ac | 14/3/12, 0.950, 0.990 | 5/3/6, 0.911, 1.000 | 9/0/6, 0.989, 0.679 | 12/3/12, 1.015, 0.458 |

行：两个核心用完全相同的适配器配方（K = 10，在验证集上选设置，测试一次）。最后一行比较两个核心的误差比（pair-RF / 仅检索）；小于 1 表示在 acft 上增益更大。列：任务范围，种子 50–52。

解读。加上 pair-RF 后两个核心持平（GMR 0.973，Holm 0.484；去掉 Zebra 后 1.016）。适配器的增益不依赖 ac 的负权重（增益比 0.950，Holm 0.990），在两个核心上犯的错也一样：回归中 ac 的 149,800 次修正有 43.3% 方向错误，acft 的 149,272 次有 42.8%；分类中被改变的预测里改坏的比例是 36.0%（1,998 次中 720 次）和 39.9%（1,469 次中 586 次）。所以"适配器的错误来自 ac 的塌缩近邻"这一猜想不成立。在 ac 下首选案例塌缩的查询是容易的查询（ac 下回归误差 0.1243，其余查询 0.5064），修正后它们也没有变好（acft 仅检索 0.1314）。汇总增益主要来自 Zebra：在那里 pair-RF 把误差从 0.33–0.48 降到 0–0.05。在本研究自己的 Holm 族内，两个核心上相对仅检索的增益都不显著（0.092、0.139）。插入研究（不重训地加入案例）及其 pair-RF 分支只在 ac 上跑过，没有在 acft 上跑，所以"审计修正核心 + 插入案例 + pair-RF"没有记录。

## 17. 距离几何与解释：acft 对比 ac（不训练）

| measure | tasks where acft is lower / same / higher | mean difference (acft − ac) | Wilcoxon p (uncorrected) |
|---|---|---|---|
| share of negative weight entries | 25 / 4 / 0 | −0.200 | < 0.001 |
| distance asymmetry, maximum, relative to the median distance | 28 / 0 / 1 | −3.483 | < 0.001 |
| distance asymmetry, median, relative to the median distance | 29 / 0 / 0 | −0.132 | < 0.001 |
| share of triples that violate the triangle inequality | 26 / 2 / 1 | −0.028 | < 0.001 |
| share of queries whose top case is not the nearest case | 11 / 0 / 18 | +0.108 | 0.080 |

行：学到的距离和首选案例的性质，在 29 个任务上配对。列：acft 比 ac 更低、相同、更高的任务数，均值差，以及 p 值（未做多重比较校正）。

解读。acft 的距离更像一个度量：没有负权重，几乎对称，在 26 个任务上违反三角不等式的三元组更少（例如 yacht：负权重项从 77.8% 到 0.0%，最大不对称从 2.416 到 0.000，被截成零的距离从 5.0% 到 0.0%，三角不等式违反从 15.4% 到 0.0%）。它的解释更集中：前 10 个案例占注意力 0.575（ac 为 0.475），占 90% 注意力的案例数中位数从 97.3 降到 53.0（50%：从 14.7 降到 6.7）。但修正没有让距离决定点名哪个案例：在 acft 下首选案例不是最近案例的情况反而更多（+10.8 个百分点，18 个任务更高，p 0.080），所以首选案例仍由逐案例偏置决定，修正后更是如此。审计修的是距离的符号和尺度，没有约束偏置相对距离的大小。两个核心点名的首选案例大多不同（逐任务重合度 0.038 到 0.671）。

| explanation measure (final prediction = retrieval + pair-RF unless noted) | ac | acft |
|---|---|---|
| keep only the top 10 cases vs all cases: GMR (W/T/L) | 0.999 (6/12/11) | 1.002 (5/13/11) |
| keep only the top 5 cases vs all cases | 1.031 (5/6/18), Holm < 0.05 | 1.012 (4/7/18) |
| retrieval only, keep the top 10 cases vs all cases | 1.216 (5/2/22), Holm < 0.05 | 1.151 (4/4/21), Holm < 0.05 |
| delete the top 5 cases vs 5 random cases: W/T/L, mean d | 25/4/0, 0.070 | 26/3/0, 0.082 |
| delete the top 5 cases vs the 5 nearest cases by learned distance: W/T/L, mean d | 19/10/0, 0.021 | 22/7/0, 0.034 |

行：对解释做的截断和删除检验，29 个任务，种子 50–52，不重训（来源：2026-12-08 周报第 13 点）。截断行给出截断后预测对完整预测的误差比（大于 1 表示截断有损失）。"d" 是删除首选案例时预测的变化减去删除对比案例时预测的变化（为正表示被点名的案例更重要）；所有删除行的 Holm p 都低于 0.001。列：两个核心。

加 pair-RF 后，两个核心上只留前 10 个案例与用全部案例误差相同（GMR 0.999 和 1.002）。在 acft 上只留前 5 个已不再可检出地变差（1.012），在 ac 上则可检出（1.031，Holm < 0.05）。两个核心上删除被点名的案例都比删除随机案例或最近案例更改变预测，acft 上差距略大（d 0.082 和 0.034，ac 为 0.070 和 0.021）。

## 18. ac 核心的逐案例消融

| arm vs ac | retrieval only, all 29 | retrieval only, classification | retrieval only, regression | retrieval only, without Zebra | + pair-RF, all 29 | + pair-RF, classification | + pair-RF, regression | + pair-RF, without Zebra |
|---|---|---|---|---|---|---|---|---|
| nob: no per-case bias | 9/3/17, 0.974, 1.000 | 6/3/5, 0.932, 0.858 | 3/0/12, 1.015, 0.096 | 8/3/16, 0.976, 0.881 | 17/6/6, 0.957, 0.192 | 6/6/2, 0.940, 0.885 | 11/0/4, 0.974, 0.542 | 17/5/5, 0.951, 0.083 |
| shw: shared feature weights | 14/1/14, 1.010, 1.000 | 9/1/4, 1.006, 1.000 | 5/0/10, 1.014, 0.359 | 13/0/14, 0.996, 0.933 | 13/1/15, 1.024, 1.000 | 6/1/7, 1.050, 0.885 | 7/0/8, 1.001, 1.000 | 13/0/14, 0.995, 1.000 |
| wknn: both removed (soft kNN, learned metric) | 11/0/18, 1.027, 0.943 | 9/0/5, 0.949, 1.000 | 2/0/13, 1.105, 0.008 | 9/0/18, 1.052, 0.272 | 12/1/16, 1.011, 1.000 | 4/1/9, 1.052, 0.885 | 8/0/7, 0.975, 1.000 | 12/0/15, 0.982, 1.000 |
| knn: plain soft kNN, nothing learned | 1/0/28, 1.998, < 0.001 | 1/0/13, 2.016, 0.016 | 0/0/15, 1.982, < 0.001 | 1/0/26, 2.009, < 0.001 | 9/1/19, 1.050, 0.435 | 4/1/9, 1.114, 0.885 | 5/0/10, 0.994, 1.000 | 8/0/19, 1.103, 0.196 |

行：与 ac 同一条代码路径、冻结部分参数后训练的分支（偏置固定为 0、混合系数固定在初值，或全部固定）；knn 分支的温度没有调。列：各分支对 ac（仅检索）或对 ac + pair-RF，按范围给出 W/T/L、GMR、Holm p。周报第 1 点给出过"all 29"两列。

解读。学习距离是有用的：什么都不学的软 kNN 在仅检索时误差约为两倍（GMR 1.998）。只去掉逐案例偏置，或只去掉逐案例特征权重，都测不出差别。两者都去掉，回归的仅检索变差（wknn 2/0/13，GMR 1.105，Holm 0.008），所以回归里两者至少要留一个。加上 pair-RF 后四个分支都与 ac + pair-RF 持平，连普通软 kNN 也一样（GMR 1.050，Holm 0.435），而且适配器在最弱的核心上增益最大（knn + pair-RF 对 knn：GMR 0.425）。去掉偏置让塌缩更严重（首选案例塌缩 34.29%，ac 为 10.53%），像是模型在没有偏置时改用零距离来突出某些案例；共享权重把塌缩降到 1.24%，但负权重更多（28.24%）。结合第 17 点：偏置改变的是点名哪个案例，对误差贡献很小。局限：消融是在未修正的 ac 上做的，没有在 acft 上重复，也没有重调学习率或温度。

| pair-RF gain on each arm (arm + pair-RF vs the same arm, retrieval only) | ac | nob | shw | wknn | knn |
|---|---|---|---|---|---|
| all 29 | 16/4/9, 0.809, p 0.023 | 19/5/5, 0.796, p 0.001 | 16/5/8, 0.821, p 0.025 | 21/4/4, 0.797, p < 0.001 | 28/0/1, 0.425, p < 0.001 |
| regression (15) | 9/0/6, 0.937, p 0.208 | 11/0/4, 0.899, p 0.030 | 11/0/4, 0.925, p 0.022 | 12/0/3, 0.826, p 0.002 | 15/0/0, 0.470, p < 0.001 |

行：任务范围（来源表中没有记录分类这一行）。列：各分支；每格是该分支加 pair-RF 对同一分支仅检索的 W/T/L、GMR 和未校正 p（来源：审计 handoff 第 6.3 节）。

另外两个未校正的参考比较（2026-12-08 周报第 16 点）：仅检索时，学度量的软 kNN 在 29 个任务中 28 个胜过普通软 kNN（wknn 对 knn 28/0/1，GMR 0.5138）；在 15 个回归任务上它每个都比共享权重差（wknn 对 shw 0/0/15，GMR 1.0905，p 0.0001）。适配器在每个分支上都有增益（四个有学习的核心上 GMR 0.796–0.821），在什么都不学的核心上增益最大。

## 19. 审计消融试点：系数网格

| term | \( \lambda \) | tabarena_363681 (cls) | zebra (cls) | car (reg) | body_fat (reg) | airfoil (reg) | median over pilot tasks |
|---|---|---|---|---|---|---|---|
| bias penalty | 0.01 | 0.0021 | 0.0093 | 0.0013 | 0.0053 | not in pilot | 0.0037 |
| bias penalty | 0.1 | 0.0121 | 0.0904 | 0.0128 | 0.0481 | not in pilot | 0.0304 |
| bias penalty | 1 | 0.0384 | 0.7680 | 0.0460 | 0.2786 | not in pilot | 0.1623 |
| bias penalty | 10 | 0.0870 | 4.0077 | 0.1711 | 0.5625 | not in pilot | 0.3668 |
| bias penalty | 100 | 0.4015 | 8.3109 | 0.4760 | 1.0269 | not in pilot | 0.7515 |
| locality loss | 0.01 | not in pilot | not in pilot | 0.0259 | 0.0450 | 0.0104 | 0.0259 |
| locality loss | 0.1 | not in pilot | not in pilot | 0.2795 | 0.3007 | 0.0600 | 0.2795 |
| locality loss | 1 | not in pilot | not in pilot | 1.4064 | 1.1740 | 0.5104 | 1.1740 |
| locality loss | 10 | not in pilot | not in pilot | 13.1376 | 10.3924 | 4.3874 | 10.3924 |

行：两个惩罚项及其候选系数。列：试点任务（偏置项取每种任务类型中最大和最小的任务；局部性项取最大、最小和中位数大小的回归任务）以及中位数。每格是第 1–30 轮上梯度范数比 ‖惩罚项的梯度‖ / ‖任务损失的梯度‖ 的中位数（偏置项：在案例偏置参数上计算；局部性项：在全部参数上计算；取每轮第一个批次），一个开发种子（20），只用验证行。比值由记录值四舍五入到 4 位小数。

解读。事先声明的规则是：从中位数比值达到 0.01 的最小 \( \lambda \) 起取连续三个数量级。由此得到 \( \lambda_b \in \{0.1, 1, 10\} \) 和 \( \lambda_{loc} \in \{0.01, 0.1, 1\} \)；局部性网格从试点的最低值开始（该值的比值已经超过 0.01）。各任务之间比值相差一个数量级以上（例如 zebra 对 tabarena_363681），所以一个网格不能适合所有任务。第 1 阶段证实了这一点：选出的偏置系数在 29 个任务中 20 个落在网格边缘，局部性系数在 15 个任务中 7 个落在下边缘；这就是第 3 阶段扩大两个网格并允许取 0 的原因。

## 20. 审计消融第 1 阶段：每项决定单独检验

| arm (A) vs B | decision | the audited choice helps if | retrieval only, all | retrieval only, classification | retrieval only, regression | + pair-RF, all | + pair-RF, classification | + pair-RF, regression |
|---|---|---|---|---|---|---|---|---|
| entx vs ac (reverse) | P1: Entmax15 at ac's \( \tau \) | GMR > 1 | 5/1/23, 1.157, 0.007 | 3/1/10, 1.161, 0.518 | 2/0/13, 1.153, 0.002 | 9/1/19, 1.063, 0.186 | 5/1/8, 1.097, 0.836 | 4/0/11, 1.032, 0.077 |
| msk vs ac (reverse) | P2: top-K mask, K = 10 | GMR > 1 | 5/3/21, 1.167, 0.010 | 3/3/8, 1.216, 0.652 | 2/0/13, 1.123, 0.002 | 14/1/14, 1.112, 0.554 | 6/1/7, 1.259, 0.836 | 8/0/7, 0.990, 0.804 |
| acg vs ac (add-one) | P4a: positive weights | GMR < 1 | 11/2/16, 1.096, 0.108 | 6/2/6, 1.153, 0.628 | 5/0/10, 1.045, 0.121 | 11/4/14, 0.996, 0.697 | 6/4/4, 0.976, 0.859 | 5/0/10, 1.016, 0.378 |
| gid vs acg (reverse, 21 tasks with \( S = 4 \)) | P4b: identical pattern initialisation | GMR > 1 | 11/0/10, 1.001, 0.919 | 5/0/5, 0.997, 1.000 | 6/0/5, 1.004, 0.765 | 4/3/14, 1.002, 0.396 | 3/3/4, 0.994, 1.000 | 1/0/10, 1.008, 0.084 |
| idd vs ac (add-one) | P5: leave-one-out by ID or distance | GMR < 1 | 9/10/10, 1.040, 0.601 | 5/7/2, 1.041, 0.628 | 4/3/8, 1.038, 0.142 | 8/11/10, 0.991, 0.948 | 4/8/2, 0.974, 0.465 | 4/3/8, 1.008, 0.547 |
| dloo vs idd (reverse, 10 tasks) | P5: leave-one-out by distance only | GMR > 1 | 0/9/1, 1.005, descriptive | 0/5/1, 1.008, descriptive | 0/4/0, 1.000, descriptive | 0/10/0, 1.000, descriptive | 0/6/0, 1.000, descriptive | 0/4/0, 1.000, descriptive |
| la vs ac (add-one, 15 regression tasks) | P6: locality loss in target units | GMR < 1 | 4/0/11, 1.008, 0.124 | not applicable | 4/0/11, 1.008, 0.124 | 10/0/5, 0.990, 0.697 | not applicable | 10/0/5, 0.990, 0.554 |
| acl vs ac (add-one, 14 classification tasks) | P7: log-space loss | GMR < 1 | 0/14/0, 1.000, not computable | 0/14/0, 1.000, not computable | not applicable | not run (acl equals ac) | not run | not applicable |
| bc vs ac (add-one) | P8: centred bias penalty, \( \lambda_b \) selected | GMR < 1 | 15/4/10, 0.956, 0.484 | 6/4/4, 0.918, 0.628 | 9/0/6, 0.993, 0.561 | 15/3/11, 0.961, 0.697 | 7/3/4, 0.932, 0.465 | 8/0/7, 0.988, 0.679 |

行：第 1 阶段的分支，每个与其对照只差一个开关。"Add-one"（加一项）分支给 ac 加上一项审计选择；"reverse"（反向）分支去掉 ac 本来就有的审计选择。所有分支都在对照的网格最优配置和温度下运行，预算 300/40。acg 和 acl 复用第 15 点的单元；这里的 Holm p 是在本研究的比较族内计算的（acg 这里是 0.108，第 15 点是 0.090）。dloo 对 idd 只有 10 个任务，不做 Holm 校正。列：A 对 B 的 W/T/L、GMR、Holm p，按流程和任务类型分列。

解读。只有两个分支显示出可检出的效果，二者都是反向分支（entx 和 msk），而且只在仅检索时：在 softmax 的温度下用 Entmax15（GMR 1.157，Holm 0.007）和 top-K 掩码（GMR 1.167，Holm 0.010）明显更差，主要在回归上。加上 pair-RF 后两者都检测不到。所有加一项分支都是"没有可检出的差别"：正的权重（acg）在仅检索时略差，偏置惩罚（bc）略好（GMR 0.956），按距离留一（idd）大多没有变化（10 个持平），局部性损失在 15 个回归任务中 11 个变差但比值很小（1.008）。第 1 阶段对 Entmax15 和掩码不公平：它们用的是为无掩码 softmax 选出的温度和 K。第 3 阶段纠正了这一点。诊断（第 22 点最后一张表）还有一条与 P5 所记理由相反的结果：训练时按距离排除案例，反而让首选案例塌缩的测试查询比例从 10.53%（ac）升到 19.15%（idd），只按距离排除时（dloo，10 个任务）升到 52.28%。

## 21. 审计消融第 2 阶段：全部决定一起开启，以及每次去掉一项

| arm (A) vs B | what A is | the audited choice helps if | retrieval only, all | retrieval only, classification | retrieval only, regression | + pair-RF, all | + pair-RF, classification | + pair-RF, regression |
|---|---|---|---|---|---|---|---|---|
| all vs ac (headline) | ALL: every audited choice | GMR < 1 | 13/3/13, 1.006, 1.000 | 9/3/2, 0.912, 0.068 | 4/0/11, 1.104, 0.096 | 16/3/10, 0.990, 0.877 | 8/3/3, 0.976, 0.495 | 8/0/7, 1.003, 0.804 |
| all vs acft (headline) | as above | GMR < 1 | 13/3/13, 0.983, 1.000 | 7/3/4, 0.900, 0.248 | 6/0/9, 1.067, 0.454 | 13/3/13, 1.017, 0.877 | 5/3/6, 1.058, 0.790 | 8/0/7, 0.981, 0.505 |
| all_g vs all | ALL with LeakyReLU weights (P4a removed) | GMR > 1 | 12/4/13, 1.017, 0.810 | 4/4/6, 0.987, 0.937 | 8/0/7, 1.046, 1.000 | 14/5/10, 0.992, 1.000 | 4/5/5, 1.003, 1.000 | 10/0/5, 0.982, 0.482 |
| all_tac vs all | ALL at ac's \( \tau \) (P11 removed) | GMR > 1 | 3/16/10, 1.065, 0.456 | 2/6/6, 1.181, 0.372 | 1/10/4, 0.967, 1.000 | 3/17/9, 1.026, 0.356 | 0/7/7, 1.066, 0.072 | 3/10/2, 0.990, 1.000 |
| all_i vs all | ALL with leave-one-out by ID only (P5 removed) | GMR > 1 | 8/18/3, 0.995, 0.456 | 3/10/1, 0.991, 0.803 | 5/8/2, 0.999, 0.947 | 7/20/2, 0.999, 0.304 | 1/12/1, 0.999, 1.000 | 6/8/1, 0.998, 0.168 |
| all_b vs all (15 regression tasks) | ALL without the bias penalty (P8 removed) | GMR > 1 | 10/0/5, 0.955, 0.456 | not run (classification cells equal acft) | 10/0/5, 0.955, 0.603 | 6/0/9, 1.018, 1.000 | not run | 6/0/9, 1.018, 1.000 |
| all_c vs all (15 regression tasks) | ALL without the locality loss (P6 removed) | GMR > 1 | 11/0/4, 0.970, 0.287 | not applicable | 11/0/4, 0.970, 0.287 | 6/0/9, 1.008, 1.000 | not applicable | 6/0/9, 1.008, 1.000 |
| all_m vs all | ALL with a top-K mask, K = 10 (P2 removed) | GMR > 1 | 9/1/19, 1.053, 0.738 | 3/1/10, 1.180, 0.803 | 6/0/9, 0.947, 1.000 | 14/2/13, 1.050, 1.000 | 4/2/8, 1.138, 0.519 | 10/0/5, 0.974, 0.416 |
| bp vs bc (form) | plain penalty \( \lambda_b \, \mathrm{mean}(b^2) \) instead of centred, same \( \lambda_b \) | GMR > 1 | 14/7/8, 1.005, 0.976 | 1/7/6, 1.019, 0.025 | 13/0/2, 0.992, 0.012 | 16/7/6, 0.997, 0.108 | 3/7/4, 0.998, 1.000 | 13/0/2, 0.996, 0.026 |
| ll vs la (form, 3 flagged regression tasks) | old locality term instead of target units, same \( \lambda_{loc} \) | GMR > 1 | 2/0/1, 1.111, descriptive | not applicable | 2/0/1, 1.111, descriptive | 3/0/0, 0.911, descriptive | not applicable | 3/0/0, 0.911, descriptive |

行：ALL 是在 ac 上开启全部审计选择：正的权重、独立初始化、softmax、无掩码、按 ID 或距离留一、log 空间损失（分类）、中心化偏置惩罚和局部性损失（回归，系数用第 1 阶段选出的值），温度用 acft 的，预算 300/40。"去掉一项"各行从 ALL 中去掉一项选择；对它们来说 GMR 大于 1 表示被去掉的选择有帮助。两行"form"（形式）在相同系数下比较惩罚形式；GMR 大于 1 表示审计的形式更好。列：A 对 B 的 W/T/L、GMR、Holm p。

解读。全部审计选择一起开启，与 ac 和 acft 都持平（GMR 1.006 和 0.983，Holm 1.000），加不加 pair-RF 都一样。按任务类型，ALL 在分类上略好（对 ac GMR 0.912，Holm 0.068），在回归上略差（4/0/11，GMR 1.104，Holm 0.096）。从 ALL 中去掉任何一项，经 Holm 校正后都没有可检出的差别（未校正的交互对比见表后）。有两个方向值得注意但不可检出：ALL 用 ac 的温度时分类更差（GMR 1.181）；ALL 去掉局部性损失后回归的仅检索更好（11/0/4，GMR 0.970），所以局部性损失在这里没有帮助。惩罚形式的影响方向相反：中心化形式在分类上更好（Holm 0.025），普通形式在回归上更好（仅检索 Holm 0.012，加 pair-RF 0.026）。ALL 去掉了负权重（0.00%）和几乎所有塌缩首选案例（1.19%，ac 为 10.53%），但它的 87 个单元中有 30 个跑满了轮次预算，ac 为 13 个。

| interaction contrast (reference, not corrected) | pipeline | tasks | mean | median | p |
|---|---|---|---|---|---|
| P4a: log(all_g/all) − log(ac/acg) | retrieval only | 29 | 0.1085 | 0.0296 | 0.016 |
| P4a: log(all_g/all) − log(ac/acg) | + pair-RF | 29 | −0.0118 | 0.0000 | 0.970 |
| P2: log(all_m/all) − log(msk/ac) | retrieval only | 29 | −0.1020 | −0.0376 | 0.066 |
| P2: log(all_m/all) − log(msk/ac) | + pair-RF | 29 | −0.0574 | −0.0110 | 0.274 |
| P5: log(all_i/all) − log(ac/idd) | retrieval only | 29 | 0.0341 | 0.0000 | 0.936 |
| P5: log(all_i/all) − log(ac/idd) | + pair-RF | 29 | −0.0100 | 0.0000 | 0.647 |

行：三项决定各自"在 ALL 内部的效果减去单独开启时的效果"，按任务取对数误差比；为正表示该审计选择在 ALL 内部比单独开启时表现更好。列：任务上的均值、中位数和未校正的 Wilcoxon p。

P4a 的交互对比说明：正权重单独开启（acg）有损失，在 ALL 内部则没有。仅检索时这个差别在未校正时可检出（均值 0.1085，p 0.016）；加 pair-RF 后没有（p 0.970）。掩码和留一的交互对比都没有可检出的差别。

## 22. 审计消融第 3 阶段：公平重测

| arm (A) vs B | what A changes | the audited choice helps if | retrieval only, all | retrieval only, classification | retrieval only, regression | + pair-RF, all | + pair-RF, classification | + pair-RF, regression |
|---|---|---|---|---|---|---|---|---|
| acg_t vs ac | positive weights, \( \tau \) re-selected | GMR < 1 | 10/3/16, 1.034, 0.316 | 6/3/5, 1.040, 0.929 | 4/0/11, 1.029, 0.035 | 13/5/11, 0.971, 0.942 | 6/5/3, 0.924, 1.000 | 7/0/8, 1.018, 0.459 |
| acg_lb vs ac_lb | positive weights, both at 600/60 | GMR < 1 | 9/2/18, 1.099, 0.040 | 6/2/6, 1.160, 0.622 | 3/0/12, 1.044, 0.005 | 11/3/15, 1.031, 0.942 | 5/3/6, 1.051, 1.000 | 6/0/9, 1.013, 0.459 |
| entx_t vs ac (reverse) | Entmax15, \( \tau \in \{0.5, 1, 2, 4\} \times \tau_{ac} \) | GMR > 1 | 13/0/16, 0.969, 1.000 | 7/0/7, 0.899, 1.000 | 6/0/9, 1.038, 0.779 | 19/1/9, 0.985, 0.494 | 8/1/5, 0.984, 1.000 | 11/0/4, 0.986, 0.406 |
| entx_tw vs ac (reverse) | Entmax15, \( \tau \in \{2, 4, 8, 16, 32\} \times \tau_{ac} \) | GMR > 1 | 16/0/13, 0.998, 1.000 | 7/0/7, 0.994, 1.000 | 9/0/6, 1.001, 0.779 | 11/3/15, 0.987, 0.927 | 6/3/5, 0.975, 1.000 | 5/0/10, 0.999, 0.890 |
| msk_t vs ac (reverse) | top-K mask, \( \tau \) and \( K \in \{5, 10, 20\} \) re-selected | GMR > 1 | 8/2/19, 1.076, 0.042 | 4/2/8, 1.117, 0.456 | 4/0/11, 1.040, 0.106 | 15/2/12, 1.019, 0.494 | 7/2/5, 1.060, 1.000 | 8/0/7, 0.982, 0.406 |
| all_lb vs ac_lb | ALL, both at 600/60 | GMR < 1 | 12/1/16, 0.992, 0.891 | 9/1/4, 0.889, 0.186 | 3/0/12, 1.100, 0.065 | 15/3/11, 1.003, 1.000 | 6/3/5, 1.009, 1.000 | 9/0/6, 0.998, 1.000 |
| all_fin vs ac_lb | ALL, \( \tau \) then \( \lambda \) re-selected (0 allowed), 600/60 | GMR < 1 | 14/2/13, 0.927, 0.828 | 8/2/4, 0.848, 0.186 | 6/0/9, 1.007, 0.842 | 14/4/11, 0.995, 1.000 | 6/4/4, 1.003, 1.000 | 8/0/7, 0.987, 1.000 |
| all_fin vs ac | as above, against ac at 300/40 | GMR < 1 | 15/3/11, 0.912, 0.454 | 8/3/3, 0.824, 0.186 | 7/0/8, 1.002, 0.842 | 15/5/9, 0.986, 1.000 | 6/5/3, 0.986, 1.000 | 9/0/6, 0.986, 1.000 |
| reference: ac_lb vs ac | budget alone | - | 8/19/2, 0.984, p 0.047 | 3/10/1, 0.972, p 0.144 | 5/9/1, 0.995, p 0.075 | 7/20/2, 0.991, p 0.086 | 3/11/0, 0.983, p 0.109 | 4/9/2, 0.999, p 0.463 |
| reference: acg_lb vs acg | budget alone | - | 8/14/7, 0.986, p 0.589 | 3/7/4, 0.977, p 0.672 | 5/7/3, 0.995, p 0.263 | 10/13/6, 1.026, p 0.393 | 4/6/4, 1.059, p 0.944 | 6/7/2, 0.996, p 0.036 |
| reference: all_lb vs all | budget alone | - | 13/15/1, 0.970, p 0.004 | 5/9/0, 0.947, p 0.043 | 8/6/1, 0.992, p 0.066 | 8/16/5, 1.005, p 0.552 | 1/10/3, 1.017, p 0.465 | 7/6/2, 0.994, p 0.038 |
| reference: acg_t vs acg | \( \tau \) alone | - | 14/13/2, 0.943, p 0.002 | 8/5/1, 0.902, p 0.011 | 6/8/1, 0.984, p 0.043 | 9/14/6, 0.975, p 0.211 | 5/6/3, 0.947, p 0.161 | 4/8/3, 1.002, p 0.866 |
| reference: acf vs acft | \( \tau \) alone, all fixes on (P11) | - | 3/15/11, 1.065, p 0.009 | 2/5/7, 1.127, p 0.038 | 1/10/4, 1.010, p 0.080 | not recorded | not recorded | not recorded |
| reference: acf vs acg | the fixes other than positive weights, at \( \tau_{ac} \) (P5 in the glocal context) | - | 6/18/5, 0.995, p 0.594 | 2/10/2, 0.990, p 1.000 | 4/8/3, 1.000, p 0.499 | not recorded | not recorded | not recorded |
| reference: entx_t vs entx | \( \tau \) alone | - | 23/2/4, 0.837, p < 0.001 | 10/1/3, 0.774, p 0.023 | 13/1/1, 0.901, p 0.002 | 21/4/4, 0.926, p 0.003 | 8/3/3, 0.897, p 0.155 | 13/1/1, 0.955, p 0.002 |
| reference: entx_tw vs entx | wider \( \tau \) grid against no re-selection | - | 23/0/6, 0.862, p 0.003 | 10/0/4, 0.856, p 0.149 | 13/0/2, 0.869, p 0.001 | 20/2/7, 0.928, p 0.029 | 8/2/4, 0.888, p 0.308 | 12/0/3, 0.967, p 0.026 |
| reference: entx_tw vs entx_t | wider \( \tau \) grid against the first grid | - | 16/7/6, 1.030, p 0.140 | 7/3/4, 1.105, p 0.534 | 9/4/2, 0.964, p 0.091 | 9/8/12, 1.002, p 0.322 | 5/4/5, 0.991, p 0.878 | 4/4/7, 1.013, p 0.155 |
| reference: msk_t vs msk | \( \tau \) and K alone | - | 17/4/8, 0.923, p 0.107 | 6/2/6, 0.919, p 0.753 | 11/2/2, 0.927, p 0.007 | 14/5/10, 0.917, p 0.083 | 8/3/3, 0.842, p 0.060 | 6/2/7, 0.992, p 0.507 |
| reference: all_t vs all_lb | \( \tau \) alone, inside ALL | - | 6/15/8, 0.959, p 0.594 | 2/10/2, 0.993, p 1.000 | 4/5/6, 0.929, p 0.508 | 6/15/8, 1.006, p 0.875 | 2/10/2, 1.021, p 0.715 | 4/5/6, 0.992, p 0.959 |
| reference: all_fin vs all_t | \( \lambda \) alone, inside ALL | - | 17/5/7, 0.973, p 0.040 | 5/5/4, 0.961, p 0.441 | 12/0/3, 0.985, p 0.026 | 12/7/10, 0.986, p 0.274 | 4/7/3, 0.974, p 0.208 | 8/0/7, 0.998, p 0.804 |
| reference: all_fin vs all_lb | \( \tau \) and \( \lambda \) together, inside ALL | - | 17/5/7, 0.934, p 0.063 | 5/5/4, 0.955, p 0.594 | 12/0/3, 0.915, p 0.035 | 12/7/10, 0.992, p 0.394 | 4/7/3, 0.994, p 0.484 | 8/0/7, 0.990, p 0.679 |

行：第 3 阶段各分支对其对照，然后是分离出预算、温度或系数单独作用的参考行（未校正 p）。"_lb" 分支用 600 轮、耐心 60；其他用 300/40。除非另注，\( \tau \) 在 \( \{0.5, 1, 2, 4\} \times \tau_{ac} \) 上重新选择（all_t 还试了 \( \tau_{acft} \)）。all_fin 在 all_t 的温度下选择 \( \lambda_b \in \{0, 0.01, 0.1, 1, 10, 100\} \)，回归上同时选择 \( \lambda_{loc} \in \{0, 0.001, 0.01, 0.1, 1\} \)。每次选择：在开发种子 20/21 上以 60/15 做筛选，3 个入围者按分支的预算重新拟合，验证误差最低者胜出。第 3 阶段是在看过第 1–2 阶段结果后声明的，entx_tw 是在看过 entx_t 的选择后声明的。acf 的两行复用第 15 点的单元（仅检索；它们没有记录 pair-RF 比较）。列：A 对 B 的 W/T/L、GMR、Holm p（或未校正 p）。entx_t、entx_tw 和 msk_t 三行是反向行：GMR 大于 1 表示审计的选择（softmax、无掩码）更好。

网格选出了什么：entx_t 在 29 个任务中 22 个选了网格上端（4×）；entx_tw 在 20 个任务上选了内部值，5 个选了下边缘（2×），4 个选了上边缘（32×）。msk_t 在 17 个任务上选 K = 20，7 个选 10，5 个选 5。acg_t 在 10 个任务上选 0.5×，10 个选 1×，8 个选 2×，1 个选 4×。all_fin 在 29 个任务中 6 个选了 \( \lambda_b = 0 \)（1 个分类、5 个回归），在 15 个回归任务中 6 个选了 \( \lambda_{loc} = 0 \)。

解读。

- **Entmax15（P1）。** 它在第 1 阶段的劣势来自温度：用它自己的温度时与 softmax 持平（entx_t GMR 0.969，entx_tw 0.998），单是重新选择 \( \tau \) 就让 Entmax15 的 GMR 达到 0.837。在更宽的网格上它仍在 29 个任务中 9 个选到边缘。在 19 个原始输入任务上加 pair-RF 时，entx_t 比 softmax 更好（14/1/4，GMR 0.943，Holm 0.025；见下一张表）。所以准确率证据不偏向任何一个归一化方式；softmax 让每个案例的权重都为正，也不需要移动温度（entx_tw 选出的 \( \tau \) 平均为 12.60，ac 为 0.97）。
- **掩码（P2）。** 重新选择 K 和 \( \tau \) 后，掩码在仅检索时仍然更差（GMR 1.076，Holm 0.042；去掉 Zebra 后 1.113，Holm 0.019）；加 pair-RF 后在全部 29 个任务上没有可检出的差别，但在 19 个原始输入任务上 msk_t + pair-RF 比 ac + pair-RF 更好（12/1/6，GMR 0.926，Holm 0.025；见下一张表）。去掉掩码只在仅检索时有证据支持。
- **正的权重（P4a）。** 用自己的温度时，acg_t 总体持平，但回归的仅检索更差（4/0/11，GMR 1.029，Holm 0.035）；在更大预算下损失在总体上可检出（acg_lb，GMR 1.099，Holm 0.040），在回归上也可检出（Holm 0.005），在 20 个 legacy 任务上（acg_t Holm 0.049，acg_lb Holm 0.048）和 19 个原始输入任务上（acg_lb Holm 0.014）同样可检出。加 pair-RF 后损失消失。更大的预算没有消除它，所以训练不足不是原因。重新选择 \( \tau \) 让正权重的 GMR 达到 0.943（acg_t 对 acg，p 0.002）；保留 ac 的 \( \tau \) 则让全部修正一起付出 GMR 1.065 的代价（acf 对 acft，3/15/11，p 0.009；legacy 上 1.063）。在 ac 的 \( \tau \) 下，正权重之外的其他修正没有改变什么（acf 对 acg 6/18/5，GMR 0.995）。
- **全部一起（ALL）。** 重新选择温度和系数后，all_fin 与 ac 没有可检出的差别（仅检索 GMR 0.912，Holm 0.454；加 pair-RF 0.986）。在分类上略好（对 ac 0.824），但不可检出（Holm 0.186）；回归上持平（1.002）。在更大预算下不重新选择时，ALL 在回归上落后（all_lb 3/0/12，GMR 1.100，Holm 0.065）。先重新选择 \( \tau \)、再重新选择系数（允许取 0），两步一起消除了回归劣势（all_fin 对 all_lb 在回归上 12/0/3，GMR 0.915，p 0.035）。两步之中，只有系数这一步在各任务上方向一致（all_fin 对 all_t 12/0/3，GMR 0.985，p 0.026）；\( \tau \) 这一步的 GMR 变化更大（all_t 对 all_lb 4/5/6，GMR 0.929），但方向不一致（p 0.508）。
- **预算。** 单独加大预算只有一点帮助，而且大多是持平（ac_lb 对 ac 8/19/2，GMR 0.984；all_lb 对 all 13/15/1，GMR 0.970）。

其他任务范围中经 Holm 校正后显著的结果（第 1–3 阶段）。上面的表给出全部、分类和回归三个范围；消融还报告了 legacy（20 个任务）、transfer（9）、去掉 Zebra（27）、原始输入任务（19）、MLP 嵌入任务（10）、\( S = 4 \)（21）和 \( S = 1 \)（8）。transfer、MLP 嵌入和 \( S = 1 \) 的行只作描述，从不做 Holm 校正。下表列出 Holm p 小于 0.05 的每一行：

| decision | A vs B | pipeline | scope | W/T/L | GMR | Holm p | reading in the source |
|---|---|---|---|---|---|---|---|
| P1 | entx vs ac (reverse) | retrieval only | without Zebra (27) | 4/1/22 | 1.209 | 0.002 | the audited choice helps |
| P1 | entx vs ac (reverse) | retrieval only | raw-input (19) | 3/0/16 | 1.137 | 0.021 | the audited choice helps |
| P1 | entx vs ac (reverse) | retrieval only | \( S = 4 \) (21) | 4/1/16 | 1.168 | 0.024 | the audited choice helps |
| P1 | entx_t vs ac (reverse) | + pair-RF | raw-input (19) | 14/1/4 | 0.943 | 0.025 | the audited choice hurts |
| P2 | msk vs ac (reverse) | retrieval only | without Zebra (27) | 4/3/20 | 1.223 | 0.002 | the audited choice helps |
| P2 | msk vs ac (reverse) | retrieval only | \( S = 4 \) (21) | 4/2/15 | 1.111 | 0.048 | the audited choice helps |
| P2 | msk_t vs ac (reverse) | retrieval only | without Zebra (27) | 7/2/18 | 1.113 | 0.019 | the audited choice helps |
| P2 | msk_t vs ac (reverse) | + pair-RF | raw-input (19) | 12/1/6 | 0.926 | 0.025 | the audited choice hurts |
| P4a | acg_t vs ac (add-one) | retrieval only | legacy (20) | 5/3/12 | 1.075 | 0.049 | the audited choice hurts |
| P4a | acg_lb vs ac_lb (add-one) | retrieval only | legacy (20) | 5/2/13 | 1.139 | 0.048 | the audited choice hurts |
| P4a | acg_lb vs ac_lb (add-one) | retrieval only | raw-input (19) | 6/0/13 | 1.138 | 0.014 | the audited choice hurts |
| P8 | bp vs bc (form) | + pair-RF | legacy (20) | 11/7/2 | 0.991 | 0.023 | the audited choice hurts |

行：全部、分类、回归之外各范围中 Holm p 低于 0.05 的每一个比较；其他决定（P4b、P5、P6、P11、ALL）都没有这样的行。列：与上面的表相同；"reading" 是来源对审计选择给出的标签。

其中两行在加 pair-RF 时与审计选择相反：在 19 个原始输入任务上，用自己温度的 Entmax15 和重新选择后的掩码，都比无掩码的 softmax 更好（各自 Holm 0.025）。仅检索时情况与全部任务上相同：在 softmax 温度下的 Entmax15 和掩码更差，正权重损失准确率。

| arm | negative weight entries | top case collapsed (test) | zero true-class mass (test) | effective neighbours (median) | units at the epoch budget |
|---|---|---|---|---|---|
| ac | 20.01% | 10.53% | not recorded | 124.9 | 13 of 87 |
| idd | 19.20% | 19.15% | 0.00% | 127.4 | 9 of 87 |
| dloo | 8.93% | 52.28% | 0.00% | 286.8 | 6 of 30 |
| entx | 10.05% | 24.59% | 1.43% | 16.3 | 2 of 87 |
| msk | 14.10% | 18.42% | 1.09% | 8.5 | 7 of 87 |
| gid | 0.00% | 0.00% | 0.00% | 105.5 | 18 of 63 |
| bc | 19.22% | 27.28% | 0.00% | 120.8 | 17 of 87 |
| la | 18.88% | 2.19% | not applicable | 112.5 | 9 of 45 |
| bp | 19.92% | 25.97% | 0.00% | 121.6 | 18 of 87 |
| ll | 26.33% | 0.92% | not applicable | 28.5 | 3 of 9 |
| all | 0.00% | 1.19% | 0.00% | 113.7 | 30 of 87 |
| all_g | 18.28% | 11.75% | 0.00% | 121.9 | 7 of 87 |
| all_tac | 0.00% | 1.19% | 0.00% | 124.1 | 31 of 87 |
| all_i | 0.00% | 0.00% | 0.00% | 113.6 | 30 of 87 |
| all_b | 0.00% | 0.00% | not applicable | 77.3 | 10 of 45 |
| all_c | 0.00% | 1.29% | not applicable | 139.9 | 15 of 45 |
| all_m | 0.00% | 0.00% | 2.11% | 8.2 | 9 of 87 |
| ac_lb | 20.69% | 10.62% | 0.00% | 123.2 | 7 of 87 |
| acg_lb | 0.00% | 0.43% | 0.00% | 100.2 | 10 of 87 |
| all_lb | 0.00% | 0.00% | 0.00% | 111.2 | 10 of 87 |
| acg_t | 0.00% | 0.04% | 0.00% | 89.1 | 27 of 87 |
| entx_t | 10.15% | 8.26% | 0.42% | 54.2 | 7 of 87 |
| msk_t | 14.63% | 6.01% | 1.90% | 11.8 | 4 of 87 |
| all_t | 0.00% | 0.00% | 0.00% | 82.7 | 13 of 87 |
| all_fin | 0.00% | 0.71% | 0.00% | 92.1 | 11 of 87 |
| entx_tw | 18.08% | 5.02% | 0.28% | 126.6 | 10 of 87 |

行：对照组以及第 1、2、3 阶段的每个分支。列：在该分支所有单元上取均值的诊断量（来源：消融的 P12 诊断表；有效邻居数四舍五入到一位小数）。真实类质量为零这一项针对分类；来源中 ac 和只有回归的分支没有这一项的值（"not applicable"）。

诊断。所有用正权重的分支都没有负权重项。按距离排除会增加首选案例塌缩（idd 19.15%，dloo 52.28%，ac 为 10.53%），两种偏置惩罚也会（bc 27.28%，bp 25.97%），在 ac 温度下的 Entmax15 也会（24.59%）。只有掩码分支和 Entmax15 分支会让部分测试查询的真实类质量为零（msk 1.09%，msk_t 1.90%，all_m 2.11%，entx 1.43%）；训练中 all_m 在最佳轮次平均还漏掉 5.86 个训练查询。掩码分支投票的有效邻居只有 8.2–11.8 个，ALL 为 113.7 个。

## 23. 基于案例的 CDH 试点：top-K 掩码对比全 softmax

| method | setting (both tiers) | Yacht RMSE | Diabetes RMSE | Iris error | Zebra Special error |
|---|---|---|---|---|---|
| retrieval only | mask (cb1) | 0.1150 | 0.7658 | 7.78% | 28.03% |
| retrieval only | full softmax (cb2) | 0.0903 | 0.7367 | 6.67% | 39.39% |
| CB-CDH, fixed Euclidean metric | mask (cb1) | 0.1285 | 0.7622 | 5.56% | 5.30% |
| CB-CDH, fixed Euclidean metric | full softmax (cb2) | 0.3734 | 0.7570 | 6.67% | 35.61% |
| CB-CDH, shared metric | mask (cb1) | 0.1151 | 0.7917 | 5.56% | 18.94% |
| CB-CDH, shared metric | full softmax (cb2) | 0.0907 | 0.7607 | 6.67% | 31.82% |
| CB-CDH, independent metric | mask (cb1) | 0.1120 | 0.7779 | 5.56% | 12.88% |
| CB-CDH, independent metric | full softmax (cb2) | 0.0887 | 0.7541 | 6.67% | 21.97% |
| CB-CDH, calibrated (cb3 redesign) | full softmax | 0.0699 | 0.7390 | 5.56% | 5.30% |
| same-core pair-RF refit | full softmax | 0.1860 | 0.7474 | 6.67% | 0.00% |

行：Heuzi 的两层"基于案例的案例差异启发式"（CB-CDH：第二个 NN-kNN 检索存储的案例对，用它们答案的差来修正每个检索到的案例）。cb1 复用已记录的带掩码第一层检查点（am1，3 个或 10 个近邻），并在两层都用掩码（第二层：最多 8 个适配近邻，温度 0.25）；cb2 从初始化开始用全 softmax 重新训练第一层，两层都用全 softmax。所以两者在两层的掩码上不同，第一层的训练方式也不同。最后两行来自之后在全 softmax 第一层上做的 cb3 研究。固定度量：不加权的欧氏距离；共享度量：第一层冻结的特征权重；独立度量：自己的权重。列：4 个数据集，种子 40–42 的均值（Heuzi 的种子，用的是以前看过的划分）；回归 RMSE 用记录的目标尺度。这些单元不在我们的 29 任务协议内；结果文件不在我们这边，只有 Heuzi 报告里的数字。

解读。全 softmax 让检索在 4 个数据集中 3 个上变好（Yacht 从 0.1150 到 0.0903，Diabetes 从 0.7658 到 0.7367，Iris 从 7.78% 到 6.67%），在 Zebra Special 上变差（从 28.03% 到 39.39%）。它也改变了第二层的需要：所有案例对都投票时，不加权的距离分不开有用和无用的对（Yacht 0.3734，Zebra Special 35.61%），所以第二层的度量必须学习。Heuzi 的 cb3 重新设计（在案例对中点权重、案例对库组成、特征缩放和温度上的 36 种组合验证网格，其中 Zebra Special 选中了温度 0.05；另加从 0 到 1 的五个修正强度）把全 softmax 下的 CB-CDH 救了回来（Zebra Special 5.30%，Yacht 0.0699）。cb4 的另外四个数据集（Wine、Balance、Body Fat、Energy Efficiency）没有掩码分支。只有 4 个数据集、3 个种子，只能当线索。

## 24. 在我们的 29 个任务上运行基于案例的 CDH

| CB-CDH (calibrated) vs | all 29: W/T/L, GMR, Holm p | classification (14) | regression (15) | without Zebra (27) |
|---|---|---|---|---|
| retrieval only | 18/3/8, 0.829, 0.070 | 10/1/3, 0.711, 0.198 | 8/2/5, 0.957, 0.428 | 16/3/8, 0.936, 0.204 |
| pair-RF | 12/1/16, 1.025, 1.000 | 6/1/7, 1.027, 0.917 | 6/0/9, 1.023, 0.718 | 12/0/15, 0.999, 1.000 |
| the earlier all-case model with its own neural adapter | 13/2/14, 0.877, 1.000 | 9/2/3, 0.755, 0.312 | 4/0/11, 1.008, 0.428 | 11/2/14, 0.991, 1.000 |
| ExtraTrees directly on the inputs (no cases) | 17/1/11, 0.874, 0.289 | 8/1/5, 0.784, 0.312 | 9/0/6, 0.967, 0.718 | 15/1/11, 0.957, 0.744 |

行：用 Heuzi 校准策略的 CB-CDH（cb3/cb4 的验证网格、10 个锚点案例、在验证集上选设置、测试一次）与之比较的对象。第一层是已记录的全案例检索，冻结。列：任务范围，种子 50–52。

解读。CB-CDH 在多数任务上胜过仅检索（18/3/8，GMR 0.829），但不可检出（Holm 0.070），去掉 Zebra 后优势缩小（GMR 0.936）。它与 pair-RF 持平（GMR 1.025）。Heuzi 试点里 pair-RF 在 Yacht 上的大败（0.1860）在这里没有出现（ac + pair-RF 在 yacht 上是 0.0810，见审计 handoff 中 pair-RF 研究的逐任务表）；两边用的随机森林配方和核心不同。CB-CDH 在准确率相同的情况下更符合 CBR 的叙事（用案例修正案例）。局限：第一层是未修正的 ac，第二层也没有用正权重修正；CB-CDH 没有在 acft 上跑过。

## 25. 后来的核心保留了哪些审计选择（来自代码，无实验）

| audit decision | ac | acft | wide2 | be |
|---|---|---|---|---|
| P1 softmax, not Entmax15 | softmax | softmax | softmax of score / \( \tau \) | softmax per member; prediction uses the mean attention over members |
| P2 no pre-attention top-K mask | no mask | no mask | no mask; in training the candidates are the batch plus a random sample of the other cases (ModernNCA's sampling), not a top-K | as wide2 |
| P4a positive feature weights | no: LeakyReLU weights, can be negative | yes: softmax mixing × softplus patterns, mean one | not applicable: no per-case feature weights; Euclidean distance between learned embeddings, non-negative and symmetric by construction | as wide2 |
| P4b independent pattern initialisation | yes | yes | not applicable (no patterns) | not applicable; members differ by random-sign input adapters |
| P5 leave-one-out by ID or distance | ID only | ID or distance below \( 10^{-8} \) | ID only; distance exclusion is refused | as wide2 |
| P6 regression locality loss | none | none | none: regression loss is the MSE of the weighted label | as wide2 |
| P7 log-space class loss | no: mass floored at \( 10^{-8} \) | yes | switch: default "mnca" = negative log of (mixture + \( 10^{-7} \)), a floored form; "exact" = log space | as wide2 |
| P8 centred case-bias penalty | none | centred, coefficient 0 (inactive) | none; the per-case bias itself is a switch, off by default, trained by its own Adam step without decay | as wide2 |
| P11 re-selected temperature | grid winner | re-selected after the fixes | fixed (a grid value) or learned, a switch | as wide2 |

行：涉及核心模型和训练的审计决定（P3、P9、P10、P12、P13 不列：它们是选择规则、数据处理或诊断）。列：四个核心。ac 和 acft 按审计实验的记录；wide2 和 be 从其模型代码读出，每个开关的默认值是 ModernNCA 的选择。be 的每个入选配置用了分类损失和案例偏置开关的哪个值，在这里读过的来源中没有记录。

解读。后来的核心保留了 softmax、注意力前无掩码和按 ID 留一。它们避开权重符号问题，不是靠审计的修正，而是完全去掉了逐案例特征权重：嵌入之间的欧氏距离不可能为负。它们没有保留留一中按距离排除的部分、偏置惩罚和局部性损失；默认的分类损失是审计替换掉的带下限形式（下限是 \( 10^{-7} \)，不是 \( 10^{-8} \)）。所以审计对逐案例权重的分析不适用于 be；它关于掩码、归一化方式和温度的结论仍然适用。

## 26. 审计证据的总结性解读

| decision | main evidence (point) | reading |
|---|---|---|
| P1 softmax, not Entmax15 | Entmax15 at softmax's \( \tau \): GMR 1.157, Holm 0.007 (20); with its own \( \tau \): 0.969 and 0.998, no detectable difference over all tasks (22); with pair-RF on the 19 raw-input tasks entx_t is better than softmax (14/1/4, GMR 0.943, Holm 0.025) (22) | neutral on accuracy overall, against softmax on raw-input tasks with pair-RF; softmax is simpler and needs no temperature shift |
| P2 no pre-attention mask | probe: zero-probability queries and unreached cases only with the mask (14); msk 1.167, Holm 0.010 (20); msk_t 1.076, Holm 0.042, without Zebra 1.113, Holm 0.019 (22); with pair-RF no detectable difference over all tasks, but on the 19 raw-input tasks msk_t is better (12/1/6, GMR 0.926, Holm 0.025) (22); full softmax better on 3 of 4 pilot datasets (23) | supported in retrieval only; against with pair-RF on raw-input tasks |
| P4a positive feature weights | removes negative weights and collapsed top cases, cleaner metric and more concentrated explanations (15, 17); costs accuracy in retrieval only on regression (acg_t Holm 0.035, acg_lb Holm 0.040 overall and 0.005 on regression), on legacy tasks (Holm 0.049, 0.048) and on raw-input tasks (acg_lb Holm 0.014) (22); no detectable cost with pair-RF; inside ALL the cost is smaller than alone (interaction contrast mean 0.1085, p 0.016 in retrieval only, uncorrected) (21) | costs accuracy in retrieval only, neutral with pair-RF; gains interpretability |
| P4b independent pattern initialisation | gid vs acg 1.001, Holm 0.919 (20) | neutral |
| P5 leave-one-out by ID or distance | idd 1.040, Holm 0.601; all_i 0.995, mostly ties (20, 21); development seeds, probe rule: acd vs ac 8/4/5, GMR 0.9587, 17 tasks, kept (point 4 of the 2026-12-15 report); idd raises collapsed top cases from 10.53% to 19.15% (22) | neutral on accuracy; does not reduce collapse on its own |
| P6 locality loss in target units | la 1.008, Holm 0.124, worse on 11 of 15; ALL without it better on 11 of 15 (GMR 0.970, Holm 0.287); selected 0 on 6 of 15 when 0 was allowed (21, 22) | neutral, leaning against |
| P7 log-space class loss | identical to ac on all 14 tasks (15, 20) | neutral on the all-case core (it matters only with a mask) |
| P8 centred bias penalty | bc 0.956, Holm 0.484; all_b 0.955, Holm 0.456; centred form better on classification (Holm 0.025), plain form better on regression (Holm 0.012) (20, 21); selected 0 on 6 of 29 (22) | neutral overall; the better form depends on the task type |
| P11 re-select \( \tau \) | acf → acft brings the fixes from GMR 1.090 to 1.024 (15); acf vs acft directly: 3/15/11, GMR 1.065, p 0.009 (22); worth 0.837 to Entmax15 (22); all_tac 1.065, Holm 0.456 (21) | supported as a procedure whenever the parametrisation changes |
| P3, P9, P10, P12, P13 | not trained; P9 and P10 already hold in the code | no accuracy evidence |
| all together | all vs ac 1.006 (21); all_fin vs ac 0.912, Holm 0.454 in retrieval only, 0.986 with pair-RF (22) | no detectable difference from ac |

行：每项审计决定以及全部组合。列：主要数字（分支对其对照的 GMR，方向在对应的点里说明）和解读。

解读。证据支持在仅检索时去掉 top-K 掩码，以及在参数化改变后重新选择温度。加 pair-RF 时情况不同：在 19 个原始输入任务上，用自己温度的 Entmax15 和重新选择后的掩码，都比审计的选择更好（各自 Holm 0.025）。softmax 对 Entmax15、独立初始化、按距离留一、log 空间损失和偏置惩罚在准确率上都是中性的。正权重修正在仅检索时损失回归的准确率，加 pair-RF 后中性；它的好处是更干净的距离和更集中的解释，但决定点名哪个案例的仍是偏置而不是距离。局部性损失没有显示出好处。全部审计选择一起开启并重新选择温度和系数后，得到一个更干净、准确率与 ac 相同的模型，代价是训练更久（all_fin 平均 267 轮，ac 为 146 轮）和多一个选择网格。

给 PI 的选项（由 PI 决定）：

- **A. 把重新选择后的 ALL（all_fin）设为全案例核心的默认。** 准确率与 ac 相同，距离是度量，没有塌缩近邻，也能回答检查数学的审稿人。代价：轮数约为 1.8 倍，每个任务多一个系数网格；如果不重新选择系数，仅检索时回归有少量损失。
- **B. 保留 ac 为默认，把审计作为稳健性检查来报告。** 论文可以写：审计的选择没有改变任何准确率结论（第 15、21、22 点），掩码模型的失效模式在全案例模型中不存在（第 14 点）。
- **C. 只采用有证据支持的子集。** 无掩码和 softmax（所有核心已经具备），重新选择温度；逐案例权重修正、两个惩罚项和局部性损失不开启。
- 三种情况下，后来的核心 be 都已经保留 softmax、无掩码和按 ID 留一，而且没有逐案例特征权重，所以只有当论文中保留 ac 类核心时，逐案例权重相关的决定才有意义。

# TODO

审计方面还没做的：

- 逐案例消融（第 18 点）没有在审计修正后的核心上重复。
- CB-CDH 没有在 acft 上跑，它的第二层也没有用正权重修正。
- 插入和 retain 没有在审计修正后的核心上跑。
- 第 3 阶段只做了一次坐标轮换（先温度、后系数），没有在 600/60 下重新选择对照，也没有重新选择学习率和模式数 \( S \)。
- 在更宽的温度网格上，Entmax15 仍在 29 个任务中 9 个选到边缘。
- 五个梯度审计条目（P13）涉及与已发表的 Table 1 共用的代码，保持未改。
- 4 个数据集上的掩码对全 softmax 试点（第 23 点）在 29 个任务上没有对应的重训对比，只有消融中的 msk 分支。

需要 PI 决定的：

- 审计的选择是否成为全案例核心的默认（第 26 点的选项 A、B、C）。
- 如果论文保留 ac 类模型，用 ac 还是审计修正版（acft 或 all_fin）。
- 复用阶段用 pair-RF 还是 CB-CDH（第 24 点：准确率相同，CB-CDH 更贴近 CBR 的叙事）。
- 审计是否作为稳健性章节进入论文。
