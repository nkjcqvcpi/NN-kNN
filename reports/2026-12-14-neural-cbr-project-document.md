# Neural CBR（T1）项目文档：以 NN-kNN 为基础的全周期神经案例推理

状态日期：2026-12-14。本文是项目文档，按 CBR 论文（ICCBR / IJCAI）的结构组织，但不是稿件正文。

---

## 0. 文档说明

### 0.1 目的

本文是 neural-cbr 工作流（T1，"full-cycle Neural CBR"）目前最完整的单一描述。它把问题、相关工作、方法、评估框架和探索性分析放在一处，供 PI、合作者（Leake、Ye）和后续执行者阅读。它不替代各次实验报告；每个数字的来源在文中注明，原始记录以 `runs/` 中的 TensorBoard 记录和 `results/t1/` 下的汇总为准。

### 0.2 已确定的内容

- 研究问题和 4R 映射以 `docs/t1_spec/T1_FULL_CYCLE_IMPLEMENTATION_PLAN.md`（"PI-confirmed architecture"）为准。
- 先前的两篇 NN-kNN 论文（IJCAI-2025 分类、IJCAI-2026 回归）是本项目的基础，不是本项目的新贡献。
- 复用阶段（reuse）的默认实现是 pair random-forest adapter（owner 2026-12-01 的决定）。
- 实验平台是 r760（Linux），CPU 用于全案例核心，GPU 用于 wide2 / be / bea。
- 每个实验 3 个 seed；开发 seed 为 20、21，评估 seed 为 50、51、52。
- 已运行的 sota_gap 研究（2026-12-13 起）的协议、规则和阈值写在 `configs/t1/sota_gap_20261213/DECLARATION.md`，均在读结果之前声明。

### 0.3 未决定的内容

以下事项属于 owner 的决定，本文只列出选项和各自的含义（详见 §5.8）：投稿场合（IJCAI-27 或 ICCBR）、主模型（be、ac + pair-RF 或 bea）、结果的定位方式、是否在新任务上做确认性研究、是否取消 3000 行训练上限、基线集合与指标，以及 11-30 状态报告中留下的叙事选择（S1/S2/S3）、核心类型、seed 数、是否提及 MCB、十月研究的定性。

### 0.4 如何读本文的标签

- 本文所有数字都是 **探索性** 的：3 个 seed，在 29 个任务上做出，其中 16 个任务参与了 be 的设计与选择规则。按诊断计划 §4.0（DECLARATION 第 5、7 行引用）和 DECLARATION §14，这些数字中没有一个可以称为"胜出"。
- 文中的实验选择（阈值、网格、选择规则）是"我们的选择，不是 PI 的决定"。
- GMR 小于 1 表示比较中的第一个方法误差更小。W/T/L 是第一个方法的胜 / 平 / 负任务数。
- 标为"未核实"的内容在仓库文件中没有找到直接依据，引用前需要核对。

### 0.5 命名约定

| 名称 | 含义 |
|---|---|
| ac | all-case NN-kNN 核心（`nnknn_ac`，`model/t1/allcase_fix.py`），带每案例特征权重和每案例偏置 |
| acd / ac_hyg | ac 的去重留一版本 / 训练流程整理版本（`model/t1/allcase_hyg.py`） |
| wide / wide2 | 与 ModernNCA 对齐的宽表示检索核心（`model/t1/nnknn_wide.py`、`nnknn_wide2.py`） |
| be | wide2 上的共享权重集成（TabM-mini 风格，8 或 16 个成员） |
| bea | be 加一个联合训练的每案例适配项 \( \delta \) |
| *_rf | 在对应核心上加 pair random-forest adapter，如 ac_rf、be_rf |
| pairrf_F | 11 月 handoff 线上的 F 核心加 pair-RF（F 的调参方式在 Stage 2 中未确定） |
| mnca_q / mnca_s1 | ModernNCA-q 参考线：mnca_q 是有泄漏的早期参考，mnca_s1 是同协议的公平参考 |
| *_eval_top5 | 在评估 seed 上按 selAB_own 排名（§3.6）取前 5 个配置平均 |
| wine_cls / wine_quality_reg | 分类 wine（仓库 ID `classification__wine`）/ 回归 wine（仓库 ID `regression__wine`）；diabetes 的仓库 ID 是 `regression__diabets` |

**假设编号的冲突。** 诊断报告 §3 中的 H7 表示"调参预算"，而 DECLARATION §16 又用 H7 表示"标签平均无法离开邻居的标签范围"。本文保留诊断报告的 H1–H11，把 §16 的那条假设改记为 **H12（标签范围假设）**。

---

## 1. Introduction

### 1.1 问题

很多表格数据上的预测任务需要能被检查的决策：在医疗、保险、教育等场景里，使用者希望知道一个预测依据了哪些历史记录，以及这些记录分别起了多大作用。案例推理（CBR）给出了一个自然的形式：检索相似的历史案例，复用它们的解，必要时修正，并维护案例库（Aamodt and Plaza, 1994）。在这个形式下，"哪些案例、各占多少权重"本身就是解释。

本项目关心的问题是：在表格数据的分类和回归上，一个基于案例的预测器能否在预测精度上与当前的强方法相当，同时让它的每个预测都能追溯到具体的案例、权重和修正量。

### 1.2 为什么需要"本身就是 CBR 系统"的神经网络

把案例检索与神经网络结合有两条常见路线。第一条是事后解释：先训练一个黑箱网络，再用一个 CBR"孪生系统"或在网络表示上做 k-NN 找出相似样本来解释它（Kenny and Keane, 2019；Papernot and McDaniel, 2018）。这类解释不一定忠实于网络的实际计算。第二条是让网络的计算本身就是检索与投票：预测是存储案例的解的加权组合，权重由网络学得。NN-kNN（Ye X. et al., 2024；2025；2026）属于第二条路线：它的层分别对应特征距离、特征权重、案例激活和类别/解的激活，因此预测由哪些案例决定是计算的一部分，而不是事后估计。

这条路线的价值在于，解释与预测共用同一组量；代价在于，模型的表达能力受限于"存储解的加权组合"这一形式。

### 1.3 先前 NN-kNN 工作留下的缺口

先前的 NN-kNN 论文确立了这个模型族在图像、文本和小型表格任务上的可行性，并在回归版本中加入了注意力聚合、glocal 特征权重、局部性正则和可选的 NN-CDH 适配器（Ye X. et al., 2026）。相对于本项目的目标，仍有三处缺口：

1. **能力主要来自检索。** 先前的回归论文报告，适配和局部性正则在部分数据集上有帮助、在另一些上有害；检索与适配需要分阶段训练，因为联合训练会让检索变得不够有选择性。没有一个在多数任务上稳定起作用的、学得的复用步骤。
2. **没有与当前表格 SOTA 对比。** 先前的比较对象是加权 k-NN、MLKR 和 MLP，数据集是十余个 UCI 规模的集合。TabPFN v2、CatBoost、TabM、ModernNCA 等方法没有进入比较，因此不知道这个模型族离当前最强方法有多远。
3. **4R 周期中只有检索被认真建模。** 复用、修订（revise）和保留（retain）在先前工作中要么缺失，要么只是可选组件。

### 1.4 本项目的思路

本项目把 NN-kNN 扩展为一个覆盖 CBR 周期的系统，并在当前表格基准的标准下评估它。技术核心（T1.1）包含检索、复用、Momentum Case Base（MCB；是否在论文中提及待 owner 决定，§5.8 #10）和保留，修订关闭；人工修订（T1.2）是第二个目标。当前阶段（2026 年 12 月的 sota_gap 研究）集中在预测竞争力，即检索加复用，对照 TabPFN v2、CatBoost、TabM 和 ModernNCA。

具体做法有两部分。检索部分保持 NN-kNN 的输出形式（预测是存储标签的凸组合，权重是案例激活的 softmax），但替换输入这个投票的表示：从原始输入或小 MLP（ac），换成带周期数值嵌入的宽编码器（wide / wide2），再到共享权重的成员集成（be）。复用部分在冻结的检索之上训练一个基于案例对的随机森林（pair-RF），它按案例差异启发式（CDH）学习"查询与案例之间的差异对应多大的解差异"；另一个选项是与检索联合训练的每案例适配项（bea）。

### 1.5 设计原则

- **预测保持为显式投票。** 每个变体的最终预测都写成"案例权重乘以（可能经过修正的）案例解"的求和，使得每个预测可以分解到案例。
- **复用是一个独立、可命名、可移除的阶段。** 适配器的贡献可以单独度量（修正量、方向、移除后的变化），以区分"适配"与"第二个预测器绕过案例"（Ye X. et al., 2022 提出的担忧）。这一原则只对事后拟合的 pair-RF 成立：bea 的编码器与适配项联合训练，令 \( \delta = 0 \) 并不能恢复 be，因此 bea 的适配不是可移除的阶段。
- **对比在对齐的协议下进行。** 基线与本方法使用同样的划分、同样的验证行、同样数量的候选配置和同样的选择规则（like-for-like）。
- **先声明，再读结果。** 每一步的假设、阈值和保留/放弃规则在运行前写入声明文件。
- **证据强度如实标注。** 在设计用过的任务上得到的数字只作探索性阅读。

### 1.6 评估概要

这是引言中唯一出现结果的段落，所有数字均为探索性（3 个 seed，29 个任务中 16 个参与了设计）。在评估 seed 的测试行上，be 的前 5 配置平均（be_eval_top5）相对 TabPFN v2 的 GMR 为 0.9973（分类 0.9550，回归 1.0385）；在同等待遇（like-for-like）下，相对 CatBoost 为 0.8474、TabM 为 0.9902、ModernNCA 为 0.9761；在未参与 be 的 Stage 1 设计的 13 个任务上（它们参与过更早的 ac / pair-RF 决定），相对 TabPFN v2 为 1.0023、相对 TabM 为 1.0286。读法是：分类上 GMR 低于四个基线（对 TabPFN v2 为原生协议），回归上与 CatBoost、TabM 持平、领先 ModernNCA、落后 TabPFN v2 约 4%；当前证据不支持"超过所有 SOTA"的说法。复用阶段（pair-RF）对弱检索核心有明显作用，对最强的核心（be）没有收益。

### 1.7 预期贡献（候选，不是主张）

以下各条是论文可能主张的贡献，是否采用以及措辞取决于 §5.8 中的 owner 决定和后续确认性实验：

- C1：一个保持显式案例投票的检索核心族（ac → wide2 → be），以及对哪些组件带来精度提升的分解（数值嵌入、宽度、成员集成，相对每案例特征权重和偏置）。
- C2：一个基于案例对的复用阶段（pair-RF），以及它的收益与检索核心强度之间关系的系统性度量；它与联合训练适配项（bea）的对照。
- C3：一个面向案例推理模型的对齐评估协议（半验证集交叉选择、等数量候选、对基线施加同样的集成与选择），以及它对先前"领先/落后"判断的修正（例如 ModernNCA 早期参考的泄漏）。
- C4：解释质量的度量：投票集中度、截断到前 10 个案例的代价、删除被点名案例与删除其他/最近案例的对比。
- C5（取决于叙事选择）：保留与修订方面的发现，例如偏置作为维护信号、压缩记忆与完整记忆的比较、模拟审阅者修订的结果。

---

## 2. Related Work

本节按文献图的六组组织（§2.1–§2.6），§2.7 对照最接近的工作，§2.8 和 §2.9 补充案例库维护与基于案例的解释两组；每组最后说明本项目与该组的区别。Leake 和 Ye 的 NN-kNN 及相关适配论文是本项目作者团队的先前工作，下文把它们作为本项目扩展的基础来描述，而不是独立的外部先例。

### 2.1 CBR 基础与知识容器

Aamodt and Plaza (1994) 把 CBR 周期定义为检索、复用、修订、保留四步（4R），并综述了各类方法与系统。知识容器（词汇、相似度度量、案例库、解的变换/适配）的概念来自 Richter (1995) 在 ICCBR-95 的特邀报告；Richter and Aamodt (2005) 与 Richter and Weber (2013) 的教科书对它做了系统阐述。Cover and Hart (1967) 给出了最近邻规则及其误差界；Aha et al. (1991) 提出了基于实例的学习算法 IB1–IB3，包括存储压缩和噪声容忍。Wettschereck et al. (1997) 对 k-NN 的特征加权方法做了分类和实证比较，发现基于性能反馈的加权优于预设加权。

在相似度学习方面，Ricci and Avesani (1995) 为每个案例学习局部度量；Bonzano et al. (1997) 从检索失败中学习全局和上下文相关的局部特征权重；Stahl and Gabel (2003) 用进化程序学习每个属性的局部相似度函数；Mathisen et al. (2020) 为 CBR 设计了神经相似度度量，并在 14 个数据集上评估。Leake et al. (1997) 研究了在规划系统 DIAL 中同时学习案例、适配知识和相似度，以及三者之间的相互作用。

**与本项目的区别。** 本项目不提出新的 CBR 理论。它把 4R 中的检索和复用实现为可训练的组件，以训练集作为案例库；修订与保留在 sota_gap 研究中不是学得的组件（保留即"训练集就是案例库"），这一点需要在论文中明说。用知识容器的语言按变体描述：ac 学习相似度容器（必要时加一个小 MLP 表示）；wide2 / be 学习表示与相似度，复用为恒等加权平均；pair-RF 在冻结检索之后单独学习适配容器；bea 联合学习三者。案例库容器在 sota_gap 中不被学习（训练集即案例库）。NN-kNN 的特征权重属于 Wettschereck et al. (1997) 分类中的"性能反馈型"加权；ac 的每案例（glocal）权重延续了 Ricci and Avesani (1995) 与 Bonzano et al. (1997) 的局部度量思想，以梯度训练。PLR 对每个数值特征单独做非线性映射，这一步与 Stahl and Gabel (2003) 的属性级局部相似度相似；但随后的线性层和 MLP 混合了各特征，最终距离不能分解为属性级相似度之和，因此不保留 local-global 相似度原则。由于嵌入位于权重之前，"特征权重"解释的对象随之改变，这一点在 §3.8 讨论。

### 2.2 案例适配学习

案例差异启发式（CDH）由 Hanney and Keane (1996) 提出：比较案例对，把解的差异归因于问题的差异，得到适配规则。McSherry (1998) 给出了面向数值估计的、与领域无关的差异适配；Patterson et al. (2002) 用回归在查询的邻居之间学习局部适配知识；Craw et al. (2006) 从案例库自身内省地学习适配知识，并使用适配学习器的集成。Jalali and Leake (2013；2016) 提出 EAR：从局部/全局案例对生成大量 CDH 规则，对多个源案例的适配结果取集成平均；Jalali et al. (2017) 提出其分类版本 EAC（IJCAI 2017 Sister Conferences（best papers）track；期刊版本见 Jalali and Leake, 2017，*AI Communications*，待核实）。Smyth and Keane (1998) 指出最相似的案例不一定最容易适配，检索应当利用适配知识（adaptation-guided retrieval）。

神经 CDH 方面，Liao et al. (2018) 用神经网络学习回归任务的差异适配（问题差异 → 解差异）（此描述只依据二手引用，投稿前须下载原文核对）。Leake et al. (2021) 提出回归用的 NN-CDH；Ye X. et al. (2021a) 提出分类用的 C-NN-CDH；Ye X. et al. (2021b) 在深度网络提取的特征上应用 CDH，发现总体略逊于深度回归器，但在新颖查询上更好。Ye X. et al. (2022) 把 NN-CDH 扩展到名义属性和两类任务，发现 NN-CDH 能帮助朴素检索，却可能损害基于网络的检索，并提出：输入成对样本的适配器可能在做直接预测而不是适配。Leake and Ye (2021) 发现分开训练的检索与适配会互相冲突，提出把适配损失并入检索损失并交替优化。

**与本项目的区别。** pair-RF 是一个 CDH 学习器：训练样本是案例对，目标是解的差异（回归）或是否同类（分类）。它最接近的经典前身是 EAR / EAC；不同之处在于 EAR 在固定、人工设定的相似度和普通 k-NN 检索之上惰性生成规则集成，而本项目在案例对上训练一个随机森林，并把它施加在由学得检索选出并加权的邻居上。pair-RF 的训练对取自学得检索自己的前 \( K \) 邻域（而 EAR 取自固定相似度下的局部/全局对），因此适配知识与检索分布一致，可以看作一种与检索一致的 CDH；这一差别本身可作为消融（训练对来自普通 k-NN vs 来自学得检索）。bea 的联合训练适配项属于神经 CDH 一族，并且是 Smyth and Keane (1998) 思想的可微形式（检索在训练时"看见"适配）；pair-RF 则在检索之后拟合，不是适配引导的检索。Ye X. et al. (2022) 关于"适配器绕过案例"的担忧是本项目必须用消融回应的问题（S0-4 的案例替换测试，§4.6、§5.2）。Leake and Ye (2021) 提出的检索-适配协调问题，在本项目中以"事后适配器 vs 联合训练项"的对照、在更大规模和更强基线下重新提出。

### 2.3 神经 CBR 融合、孪生系统与基于案例的解释

NN-kNN 由 Ye X. et al. (2024) 提出：网络由特征距离、特征权重、案例激活和类别/解激活层组成，因此它是一个其决策可由特征、权重和邻居解释的 k-NN。Ye X. et al. (2025) 解决了原模型的可扩展性、参数量和对表层特征的依赖，接入特征提取器，用于图像和语言分类。Ye X. et al. (2026) 把 NN-kNN 用于回归：对案例激活 \( z_{qi} = b_i - d_{qi} \) 做 softmax 或 sparsemax 注意力聚合，使用 glocal 每案例特征权重，用局部性正则惩罚对标签相距较远的前 K 个邻居的注意力，并提供可选的 NN-CDH 适配器 \( \hat y = y_0 + g(z_q - \bar z, y_0) \)；适配器以聚合后的检索标签为条件，以免重建查询（"嵌入泄漏"）。检索与适配分阶段训练。Leake et al. (2023) 综述了用神经网络增强 CBR 的三条线：用于检索的深度特征、神经适配学习、相似度与适配学习的协调；Leake and Crandall (2020) 主张把 CBR 方法论（流程，而不仅是样例）带入深度学习。

孪生系统把黑箱网络与一个 CBR 孪生配对，用检索到的案例事后解释网络（Kenny and Keane, 2019；Keane and Kenny, 2019）。原型网络通过与学得原型的距离分类（Li et al., 2018；Chen et al., 2019）。Deep k-NN 在训练好的网络各层表示上做 k-NN，以获得置信度和样例解释（Papernot and McDaniel, 2018）。

**与本项目的区别。** 本项目延续 NN-kNN 的显式加权投票输出层，替换的是输入投票的表示和投票之后的复用。与孪生系统和 Deep k-NN 不同，案例就是计算本身，而不是事后解释。但这一说法严格地说只对检索投票成立：一旦学得的适配器修改了检索到的解，解释就变成"这些案例，按这些学得的差异平移"，因此本项目需要定义并度量适配项相对投票的大小（§3.8、§4.7）。与原型网络不同，本项目的"原型"是真实存储的案例，而且有适配阶段。与 Ye X. et al. (2026) 的具体差别见 §2.7。

### 2.4 基于检索/邻居的深度表格模型

NCA（Goldberger et al., 2004）通过最大化随机留一 k-NN 得分学习线性映射，Salakhutdinov and Hinton (2007) 把它扩展为非线性嵌入（ModernNCA 与 wide2 的直接前身）；MLKR（Weinberger and Tesauro, 2007）通过最小化留一核回归误差学习距离。TabR（Gorishniy et al., 2024）在前馈网络中加入类注意力的 k-NN 模块，每个邻居贡献 \( W_Y(y_i) + T(k - k_i) \)，其中 \( T \) 把键空间中的差异翻译为标签嵌入空间中的差异，相当于一个学得的案例差异修正项。ModernNCA（Ye H.-J. et al., 2025）在 NCA 上加入深度非线性嵌入（含数值嵌入）和训练时的随机邻域采样，在整个训练集上做软最近邻预测，在 300 个数据集上评估。NPT（Kossen et al., 2021）和 SAINT（Somepalli et al., 2021，arXiv 预印本）在样本之间做注意力；Hopular（Schäfl et al., 2022，arXiv 预印本）在每层用现代 Hopfield 记忆存储训练集。Neural Nearest Neighbors Networks（Plötz and Roth, 2018）给出 k-NN 选择的连续松弛。从统计角度看，NN-kNN 回归、MLKR 和 ModernNCA 回归都是带学得核的 Nadaraya-Watson 估计（Nadaraya, 1964；Watson, 1964）；Tsai et al. (2019) 把注意力解释为核平滑。

**与本项目的区别。** 本项目的纯检索变体在结构上接近 ModernNCA，也接近 MLKR / Nadaraya-Watson 平滑器；wide2 的默认设置就是 ModernNCA-q 的选择，并能逐步复现其预测、损失、梯度和 BN 统计（§3.4.3）。因此本项目不能主张"检索"或"邻居修正"对表格数据是新的。可主张的区别是：预测始终保持为对案例解的显式投票，集成在投票内部进行（be 的预测仍是存储标签的凸组合），适配是一个独立、可移除的阶段。TabR 的 \( T(k-k_i) \) 是 CDH 在机器学习侧的类比，但其修正后的值是标签嵌入，还要经过后续 MLP，输出不是可读的投票；TabR 不在四个基线中，审稿人可能要求加入。NPT、SAINT、Hopular 的跨样本注意力不能分解为对每个案例的投票。

### 2.5 表格 SOTA 基线与基准

TabPFN（Hollmann et al., 2023）和 TabPFN v2（Hollmann et al., 2025）是在合成数据先验上预训练的 transformer，通过对训练集的上下文学习一次前向完成预测；v2 覆盖分类和回归，适用约一万个样本以内。CatBoost（Prokhorenkova et al., 2018）使用有序提升和有序目标统计。TabM（Gorishniy et al., 2025）是一个以大量共享权重产生多个预测的 MLP，机制来自 BatchEnsemble（Wen et al., 2020）。周期/分段线性数值嵌入（PLR）来自 Gorishniy et al. (2022)；FT-Transformer 等深度表格基线见 FT-Transformer（Gorishniy et al., 2021）。RealMLP 与预调默认值（Holzmüller et al., 2024）显示深度模型与树模型的差距很大一部分来自调参和预处理。Grinsztajn et al. (2022) 分析了树模型在中等规模数据上占优的归纳偏置（对无信息特征的稳健性、不平滑目标、非旋转不变性）；McElfresh et al. (2023) 在 176 个数据集上发现神经网络与 GBDT 的差距常小于轻量调参的影响。基准方面有 TALENT 工具箱及其基准分析（Liu et al., 2024；Ye H.-J. et al., 2024）和 TabArena（Erickson et al., 2025）；后者是一个持续更新的基准，规定了调参加集成的比较协议。检索与上下文学习的结合有 LoCalPFN（Thomas et al., 2024）、TabDPT（Ma et al., 2025）和 TabICL（Qu et al., 2025）。

**与本项目的区别。** 这些方法是比较对象，不是同类方法。TabPFN 与上下文学习模型在推理时也使用训练集，但训练行到预测的映射是不透明的多层注意力，并依赖预训练先验；因此"推理时使用案例"本身不是本项目的区别点，区别点是"使用案例的方式是可读的投票"。LoCalPFN 和 TabDPT 是"检索 + 不透明复用"，本项目是"学得检索 + 显式复用"，两者互为镜像。be 的成员集成借用了 TabM / BatchEnsemble 的思想，但每个成员本身是一次案例投票。Grinsztajn et al. (2022) 指出的失败模式（无信息特征、不平滑目标、非旋转不变性）正是基于距离的模型最容易受影响的地方，特征加权和适配可以作为对它们的回应来检验。ac 的对角加权距离保留了轴对齐，wide2/be 的线性混合编码器则放弃了它，这是 ac→be 改变归纳偏置的一处，需要在 §5.2 中检验。本项目借用 TabArena 的"调参 + 集成"对齐思想；TabArena 任务使用 OpenML 官方外层划分（§4.4），但不使用 TabArena 的指标、聚合方式（Elo / 归一化分数）和 bagging 协议。

### 2.6 局部回归与回归适配

LOWESS（Cleveland, 1979）用带稳健权重的局部多项式拟合平滑数据；Atkeson et al. (1997) 综述了局部加权学习，包括距离函数、核、带宽和局部线性拟合。局部线性回归消除了局部平均的一阶偏差。DNNR（Nader et al., 2022）在每个邻居处估计局部梯度，用一阶泰勒展开 \( y_i + \nabla_i \cdot (x_q - x_i) \) 预测，并用梯度缩放特征，在 250 多个数据集上与 GBDT 和 MLP 竞争。Patterson et al. (2002) 和 McSherry (1998) 是这一组在 CBR 侧的条目；TabR 的修正项和 NN-CDH 是神经侧的"在邻居上加残差"条目；MLKR 和 Nadaraya-Watson 是不带修正的参照。

**与本项目的区别。** 复用阶段是局部线性偏差修正的学得版本：CDH 适配器 \( y_i + g(\cdot) \) 用一个全局、非线性、学得的函数替代每个查询的局部斜率。本项目的贡献（若成立）在于在学得的相似度之上（或与之联合）学习修正，而不在于"修正邻居平均"这个想法本身。DNNR 是复用阶段最接近的非 CBR 类比（固定度量、估计的局部梯度、仅回归），在回归落后于 TabPFN v2 的分析中它是一个候选方向（§5.5）。

### 2.7 最接近的五项工作

| 工作 | 共同点 | 区别 |
|---|---|---|
| Ye X. et al. (2026)，NN-kNN for Regression | 同一基础模型、同一适配家族（CDH）、同样关注分阶段与联合训练 | 该工作使用小特征提取器加 glocal 权重，NN-CDH 作用于注意力聚合后的原型，分阶段训练，仅回归，基线为 k-NN / MLKR / MLP。本项目替换检索核心（PLR 嵌入、宽编码器、成员集成），使用 pair-RF 和联合训练每案例项，覆盖分类，对比 TabPFN v2、CatBoost、TabM、ModernNCA |
| Ye H.-J. et al. (2025)，ModernNCA | 检索阶段的预测形式相同：在学得嵌入中对训练标签做软加权投票，带数值嵌入和邻域采样 | ModernNCA 没有显式特征/案例权重和案例偏置，没有投票内集成，没有复用阶段，定位是深度表格基线而非可解释 CBR 系统。本项目必须说明每个新增部件相对 ModernNCA 带来什么 |
| Gorishniy et al. (2024)，TabR | 在训练行上做学得的 L2 检索，并用查询-邻居差异修正邻居标签 \( T(k-k_i) \) | TabR 的修正值经过后续 MLP，输出不是可读投票，修正不能作为一个阶段检查或移除，无 CBR 框架。本项目把解保持在输出空间，投票显式，适配是独立阶段 |
| Jalali and Leake (2013；2016)，EAR；Jalali et al. (2017)，EAC | 基于集成、源自 CDH、从案例对学习并作用于多个检索案例的适配 | EAR 在固定相似度和普通 k-NN 之上惰性生成规则；本项目在案例对上训练一个随机森林，并作用于学得检索选出的邻居，另外研究联合训练的替代方案 |
| Leake and Ye (2021)；Ye X. et al. (2022) | 研究问题相同：分开训练的检索与适配会冲突，适配可能损害好的检索 | 该工作在小型回归集上交替优化检索网络和 NN-CDH；本项目在 NN-kNN 内对照事后非神经适配器与联合训练每案例项，覆盖两类任务，对照当前表格 SOTA。候补：DNNR（Nader et al., 2022） |

### 2.8 案例库维护

Aha et al. (1991) 的 IB3 为每个存储实例记录分类成绩，只保留成绩显著好于类别频率的实例；这是"用每案例统计量作为保留信号"的直接前身。Smyth and Keane (1995) 提出基于能力的删除策略（"Remembering to Forget"），按案例对能力的贡献类型决定删除顺序；Smyth and McKenna (2001) 用覆盖集和可达集（footprint）建立能力模型，用于维护。Wilson and Martinez (2000) 系统比较了基于实例学习的约简技术（DROP 族等）。

**与本项目的区别。** 本项目的保留信号来自学得的案例偏置 \( b_i \) 与检索来源统计，而不是基于能力/覆盖的人工定义；11 月结果显示压缩从未超过完整记忆，因此本项目目前不主张维护方法的贡献。

### 2.9 基于案例的解释及其评估

Doyle et al. (2004) 提出面向解释的检索：最适合作解释的案例不一定是最近的案例，而是更能支持结论的案例。Cunningham et al. (2003) 用用户研究评估基于案例的解释的有用性；Sørmo et al. (2005) 梳理了 CBR 中解释的目标；Nugent and Cunningham (2005) 为黑箱系统构造基于案例的解释。Rudin (2019) 主张在高风险决策中使用本身可解释的模型，而不是事后解释黑箱，这是 §1.2"本身就是 CBR 系统"论证的一般形式。忠实性评估方面，ERASER（DeYoung et al., 2020）定义了 comprehensiveness 与 sufficiency，ROAR（Hooker et al., 2019）通过移除后重训练评估归因；Jain and Wallace (2019) 指出注意力权重不一定是忠实的解释。

**与本项目的区别。** 在本项目中注意力权重线性地决定投票（\( \hat y = \sum_i w_i y_i \)），因此在"哪些案例、各占多少"这一层面解释是忠实的（不同于 Jain and Wallace 讨论的注意力）；但"为什么这些案例得到这些权重"由不透明的编码器决定，这一层面不忠实。§4.7 的删除/截断度量对应 ERASER 的 comprehensiveness/sufficiency。Doyle et al. (2004) 的观点与 §3.8 中"被点名的案例不一定是最相似的案例"直接相关。

---

## 3. Approach

### 3.1 问题设定与记号

- 案例库是 \( \mathcal{C} = \{(x_i, y_i)\}_{i=1}^{N} \)，其中 \( x_i \in \mathbb{R}^{D} \) 是第 \( i \) 个案例的问题描述（预处理后的输入），\( y_i \) 是它的解。在 sota_gap 研究中，案例库就是训练集（TabArena 迁移任务中有 9 个的训练集上限为 3000 行）。测试时案例库 = 训练行（不含验证行）；配置选择之后不重拟合，预测直接使用被选中的已训练单元（`allcase_pair_adapter.build_context` 断言存储案例与训练行一致）。
- 输入预处理（`model/t1/data.py`）：数值列做缺失值填补和标准化；类别列用众数填补后做 one-hot 编码；两者都只在训练行上拟合。ac 直接在这个表示（或其上的小 MLP）上计算距离。wide2 / be 在 `input = quantile` 时只对前面的数值列做分位数变换，PLR 只作用于数值列，one-hot 列原样拼接后进入编码器（`nnknn_wide2.py` 模块说明与 `Encoder2.forward`）。tabarena_363702（splice）没有数值列，此时 wide2 / be 不做 PLR，编码器直接作用于 one-hot 列。
- 回归中 \( y_i \in \mathbb{R} \) 是按训练集标准化后的目标；分类中 \( y_i \in \{1,\dots,C\} \)，\( \mathbf{o}(y_i) \in \{0,1\}^{C} \) 表示它的 one-hot 编码。
- \( q \) 表示查询，\( Y \) 表示把所有案例解按行堆叠的矩阵（回归为向量，分类为 one-hot 矩阵）。
- 编码器记为 \( E \)（ac 中是恒等映射或小 MLP；be 中成员 \( m \) 的编码器是 \( E_m \)），\( h_q = E(q) \) 和 \( h_i = E(x_i) \) 分别是查询和案例的表示。
- \( d_i(q) \) 是查询到案例 \( i \) 的学得距离，\( b_i \) 是案例 \( i \) 的偏置，\( z_i(q) = b_i - d_i(q) \) 是案例激活，\( \tau \) 是温度，\( w_i(q) \) 是案例 \( i \) 的注意力（投票权重）。
- 留一：训练时查询自身对应的案例被排除在候选之外。

**符号表。**

| 符号 | 含义 |
|---|---|
| \( N \)，\( D \)，\( C \) | \( N \) 是案例数，\( D \) 是输入维度，\( C \) 是类别数 |
| \( \mathbf{o}(y_i) \) | \( \mathbf{o}(y_i) \) 表示 \( y_i \) 的 one-hot 编码 |
| \( E \)，\( E_m \) | \( E \) 表示编码器，\( E_m \) 表示 be 中成员 \( m \) 的编码器 |
| \( h_q \)，\( h_i \) | \( h_q \) 和 \( h_i \) 是查询和案例的编码器输出 |
| \( z_i(q) \)（也写作 \( z_{qi} \)） | \( z_i(q) \) 是案例激活 \( b_i - d_i(q) \) |
| \( w_i(q) \)，\( \bar w_i(q) \) | \( w_i(q) \) 是注意力；\( \bar w_i(q) \) 是 be 中成员平均的注意力 |
| \( \tau \) | \( \tau \) 是注意力温度 |
| \( r_{task} \) | \( r_{task} \) 是规格中保留部分的自由修正半径 |
| \( P \) | \( P \) 是 ac 中共享权重模式的个数 |
| \( M \) | \( M \) 是 be / bea 的成员数 |
| \( K \)，\( \mathcal N_K(q) \) | \( K \) 是复用阶段的锚点数；\( \mathcal N_K(q) \) 表示查询 \( q \) 注意力最大的 \( K \) 个案例的集合 |
| \( \Delta_i \) | \( \Delta_i \) 是 pair-RF 给案例 \( i \) 的修正量 |
| \( \tilde y_i \) | \( \tilde y_i \) 是案例 \( i \) 修正后的解 |
| \( \delta_\theta(q, i) \) | \( \delta_\theta(q, i) \) 是 bea 的联合训练适配项 |
| \( k_{cfg} \) | \( k_{cfg} \) 是配置层面 top-k 集成的配置数 |
| \( \varepsilon_{A,t,s} \) | \( \varepsilon_{A,t,s} \) 表示方法 \( A \) 在任务 \( t \)、seed \( s \) 上的误差 |
| \( T \)，\( \lvert \mathcal S \rvert \) | \( T \) 是任务数，\( \lvert \mathcal S \rvert \) 是 seed 数 |

### 3.2 CBR 周期映射与知识容器

| CBR 步骤 | 本项目中的实现 | 所属知识容器 | 在 sota_gap 研究中的状态 |
|---|---|---|---|
| 检索（Retrieve） | 学得表示 \( E \)，每案例特征权重 \( W_i \)，案例偏置 \( b_i \)，温度 \( \tau \)，注意力 \( w_i(q) \) | 词汇（表示）、相似度（权重、偏置、温度） | 学得，主研究对象 |
| 复用（Reuse） | 无修正时：\( \hat y = \sum_i w_i y_i \)；有修正时：pair-RF 修正后的解 \( \tilde y_i \)，或 bea 的 \( c_i = y_i + \delta_\theta \) | 解的变换 / 适配知识 | pair-RF 是 owner 规定的默认复用阶段，但 §1.6 / §5.4 的主数字（be_eval_top5）不含复用阶段，即复用为零适配的加权平均（取 5 个配置的平均是模型集成，不是复用）；be_rf 在开发 seed 上 GMR 1.0329（§5.3） |
| 修订（Revise） | 规格中定义为授权的人工修正（编辑/强制案例、改偏置和特征权重、保护或移除案例、受控再训练），检查点 M0 / M1 / M2 | 跨容器 | 关闭（`revise_enabled = false`）；11 月有模拟审阅者实验 |
| 保留（Retain） | 规格中定义为固定预算 \( K \) 下的案例库维护，使用来源统计 \( R_i, A_i, C_i, H_i \) 与偏置分数 \( B_i \) | 案例库 | 不在 sota_gap 中；训练集即案例库；11 月有维护实验 |
| MCB | EMA 表示稳定器，跨步骤，不是第五步 | 词汇 | 不在 sota_gap 中；11 月实验无收益 |

规格（§3）中的可解释性要求是：系统必须暴露案例、距离、激活、偏置和权重，并给案例稳定的 ID；复用必须同时报告修正前和修正后的预测。分类的聚合名义残差适配器在规格中写作 \( p_{0,q} = \sum_i w_{qi} \mathbf{o}(y_i) \)（规格原文用 \( a_{qi} \) 表示注意力），\( \hat r_q = \tanh(g_\psi([\Delta z_q, p_{0,q}])) \)，\( s_q = p_{0,q} + \hat r_q \)，损失为 \( \lambda_{diff}\mathrm{MSE} + \lambda_{cls}\mathrm{CE} \)；信息流规则禁止把 \( [z_q, \bar z_q] \) 作为输入。这个适配器在当前研究中被 pair-RF 取代（owner 决定），但信息流规则的精神（适配器不得绕过检索到的案例）仍然适用。

保留部分的质量分数在规格中定义为 \( Q_i = (C_i + s)/(C_i + H_i + 2s) \)，其中 \( C_i \) 和 \( H_i \) 分别是案例 \( i \) 被检索后帮助正确与导致错误的次数，\( s \) 是平滑常数；规格要求不要把 \( Q \) 与 \( B \) 合并。后续的同步目标写作
\[
L_R = w_{pre}L_{pre} + w_{post}L_{post} + w_{near}L_{near},\qquad
L_A = v_{post}L_{post} + v_{delta}L_{delta} + v_{small}L_{small},
\]
其中 \( L_{near} \) 鼓励检索到的邻居本身就接近答案，\( L_{delta} \) 和 \( L_{small} \) 抑制适配器用大幅修改掩盖差的检索，自由修正半径 \( r_{task} \)（规格原文记为 \( \tau_{task} \)）由冻结的已训练偏置计算。这一目标尚未在 sota_gap 中实现。

### 3.3 NN-kNN 回顾

NN-kNN（Ye X. et al., 2024；2025；2026）把 k-NN 写成网络：特征距离层计算查询与每个案例在每个特征上的差异，特征权重层对差异加权，案例激活层把加权距离和案例偏置合成激活，类别/解激活层按激活对案例的解投票。回归版本（Ye X. et al., 2026）的激活是 \( z_{qi} = b_i - d_{qi} \)，经 softmax 或 sparsemax 归一化后对标签加权平均。先前的分类论文在验证时使用了测试集上的早停，并调过 \( k \) 和 \( w \)（`supporting/T1_PRIOR_RESULTS.md` 的注记）；回归论文的 Table 1 中，每个数据集最好的 NN-kNN 变体在 12 个数据集中 7 个优于 MLP，这是按变体取最好的计数，不是单一配置。

本项目保持 NN-kNN 的输出层，即"激活 → 归一化 → 对案例解投票"，并沿三条轴扩展：表示（ac 的原始输入/MLP → wide2 的数值嵌入宽编码器）、投票内集成（be）和复用（pair-RF、bea）。

### 3.4 检索核心及其变体

#### 3.4.1 ac：全案例 NN-kNN 核心

ac（`nnknn_ac`，类 `AllCaseFix`，经 `model/common/core.py` 的 `build_model` 和 `CoreConfig` 构建）的组成如下。

**表示。** \( E \) 是预处理后的原始输入（恒等映射），或一个隐藏层为 (32, 16)、激活为 ReLU 的 MLP。诊断报告记录 29 个任务中有 19 个选择原始输入。

**每案例特征权重（glocal）。** 设 \( F \in \mathbb{R}^{P \times D} \) 表示 \( P \) 个共享的权重模式，\( G \in \mathbb{R}^{N \times P} \) 表示每个案例对这些模式的混合系数，\( P \in \{1, 4\} \)。案例 \( i \) 的有效权重是
\[
W = \mathrm{leaky\_relu}(G, 0.001)\cdot \mathrm{leaky\_relu}(F, 0.001),
\]
其中 \( W \in \mathbb{R}^{N \times D} \)，第 \( i \) 行 \( W_i \) 是案例 \( i \) 的特征权重。权重可以为负。另一种设置 `glocal_fix` 是 \( W = \mathrm{softmax}(G)\cdot\big(\mathrm{softplus}(F)/\mathrm{mean}_d\,\mathrm{softplus}(F)\big) \)，它非负且均值为 1，用于 acg、acf、acft 家族。

**距离与激活。**
\[
d_i(q) = \sqrt{\mathrm{relu}\Big(\textstyle\sum_{d=1}^{D} W_{id}\,(E(q)_d - E(x_i)_d)^2\Big)},\qquad
z_i(q) = b_i - d_i(q).
\]
所有 \( b_i \) 初始化为同一个常数 \( \bar d_{(5)} \)，即"所有案例的第 5 个非自身近邻学得距离的均值"（`allcase_fix.knn_mean_bias`，`base.biases.fill_(init_bias)`）。由于 softmax 平移不变，这个常数不改变初始注意力；它只决定偏置的初始尺度（与 weight decay 的相互作用），并作为之后新加入案例的默认偏置（`case_default_bias`）。

**注意力与预测。** 注意力是对全部合格案例的 softmax：
\[
w_i(q) = \frac{\exp(z_i(q)/\tau)}{\sum_{j} \exp(z_j(q)/\tau)}.
\]
ac 中不做预先的 top-k 截断，每个案例都投票。分类的类质量是 \( p(q) = \sum_i w_i(q)\, \mathbf{o}(y_i) \)（归一化后作为类分布）；回归预测是 \( \hat y(q) = \sum_i w_i(q)\, y_i \)。两种情况下预测都是存储标签的凸组合。

**留一。** 训练时按 ID 排除查询自身（`loo="id"`）；`id_or_distance` 还排除学得距离小于 \( 10^{-8} \) 的案例。

**损失。** 分类使用 class-mass 损失 \( -\log\big((p_y + 10^{-8})/\sum_c (p_c + 10^{-8})\big) \)，可选对数空间损失 \( -\log \sum_{i: y_i = y} \mathrm{softmax}(z/\tau)_i \)；回归使用 MSE。偏置惩罚 \( \lambda\,\mathrm{mean}(b^2) \) 在所有 T1 网格中 \( \lambda = 0 \)，不起作用。

**优化。** Adam，三个参数组，weight decay 为 \( 10^{-5} \)："case" 组（偏置和每案例混合系数 \( G \)，学习率 `lr_case`）、"glocal" 组（共享模式 \( F \)，学习率同为 `lr_case`）、"feature" 组（MLP，学习率 \( 0.1 \times \) `lr_case`）；批大小 64。这些值来自网格的 `nnknn_core_settings`（`tools/t1_grid_search.py:236-242`），它覆盖了 `CoreConfig` 的默认值；参数组的构造见 `model/common/core.py:180-195`（`make_optimizer`）。全局梯度范数裁剪 0.5。在验证损失上早停，耐心 40，恢复最佳状态。

**网格。** 32 个点：表示 {raw, mlp} × `lr_case` {0.001, 0.01} × \( P \) {1, 4} × \( \tau \) {0.25, 0.5, 1, 2}；`top_k` = 10（用于后续复用阶段的锚点数）。

#### 3.4.2 acd 与 ac_hyg

- **acd** 与 ac 相同，只是使用 `loo=id_or_distance`，使完全重复的行不进入留一邻域。动机是 H11（存在标签冲突的重复行）。
- **ac_hyg** 模型不变，只改训练流程：停止指标 {loss, error}、是否启用案例偏置、是否学习 \( \tau \)、裁剪方式 {全局 0.5, 分组 1.0, 不裁剪}，以及更宽的范围（\( \tau \in [0.0625, 8] \)，`lr_case` \( \in [10^{-3}, 10^{-1}] \)，\( P \in \{1,2,4,8\} \)）。随机抽 100 个配置，前 32 个构成与 ac 等数量的比较集合。学习率调度、Adam \( \beta_2 = 0.95 \) 和每案例参数的 L2 不在其中（DECLARATION §9.2）。

#### 3.4.3 wide 与 wide2：与 ModernNCA 对齐的宽核心

**wide**（S1-1 第一轮；本节只依据 DECLARATION §9.2 描述，源文件未读）：数值列经 PLR-lite 嵌入，接 Linear(·, dim)，再接 n_blocks 个 (BN, Linear, ReLU, Dropout) 块和最终 BN。距离 \( d_i = \lVert E(q) - E(x_i) \rVert_2 \) 由一次矩阵乘法得到，激活 \( z_i = b_i - d_i \)，注意力 \( \mathrm{softmax}(z/\tau) \)，输出 \( \sum_i w_i y_i \)。没有每案例特征权重，最终 BN 的仿射缩放相当于一个全局对角权重。第一轮诊断（DECLARATION §10.1）找到 wide 与 ModernNCA-q 之间的八处差异（输入处理、块结构、采样、\( \tau \) 范围、偏置漂移等），没有硬性错误。

**wide2**（`WideCBR2`、`Encoder2`）把这八处差异都做成开关，默认值（`MNCA_EQUIVALENT`）取 ModernNCA-q 的选择：

- 输入：分位数变换（`QuantileNumeric`）后接 PLR 嵌入；
- 块：`MLP_Block` = BN, Linear(dim, d_block), ReLU, Dropout, Linear(d_block, dim)；最终归一化与 ModernNCA 相同；
- 采样：每个 epoch \( \max(2, \lceil N/1024 \rceil) \) 个批次，候选集合是当前批次加上从其余 \( N - B \) 行中抽取的 \( \lfloor r(N-B) \rfloor \) 行，\( r \) 是 `sample_rate`；
- 查询与案例分别编码；
- 分类损失：\( -\log\big(\sum_{i: y_i = y} w_i + 10^{-7}\big) \)；
- 停止指标为损失。

可选的案例偏置 \( b_i \) 由 `LazyBiasAdam` 更新，它只移动被采样到的候选的偏置；\( \tau \) 可选为可学习。注意力为 \( w = \mathrm{softmax}((b - d)/\tau) \)，在存储案例上计算并屏蔽自身，预测为 \( \hat y = \sum_i w_i y_i \)。编码器使用一个 AdamW 参数组。`parity_params` 加 `copy_from_modernnca` 可以在 \( 10^{-4} \) 容差内复现 ModernNCA-q 的预测、单步损失、梯度和 BN 统计。

**wide2 搜索空间**（32 个随机配置，DECLARATION §10.2）：PLR n_freq \( \in [48, 96] \)，freq_scale \( \in [0.01, 0.2] \)，d_emb \( \in [16, 64] \)；dim \( \in \{128, 256, 512\} \)；n_blocks \( \in \{0,1,2\} \)；d_block \( \in \{256, 512, 1024\} \)；dropout \( \in [0, 0.4] \)；lr \( \in [3\times10^{-4}, 10^{-2}] \)；wd \( \in [10^{-5}, 10^{-3}] \)；\( \tau = 1 \) 的概率为 1/2，否则 \( \tau \in [0.5, 8] \)；案例偏置启用的概率为 1/4；sample_rate \( \in [0.2, 0.8] \)。wide2 没有每案例特征权重。

#### 3.4.4 be：投票内的共享权重集成

be（`nnknn_be`）是 wide2 上的 TabM-mini 风格集成，成员数 \( M \) = 8（配置编号 \( j \) 为偶数）或 16（\( j \) 为奇数）。PLR 之后，编码器输入乘以每个成员自己的符号适配器 \( s_m \)。\( c \) 是符号模式所用的块数，即源列数：每个数值特征的 PLR 输出（d_emb 维）是一块，每个其余列（如 one-hot 列）是一块；同一块内共用一个符号。\( s_m \) 初始化为随机 \( \pm 1 \)（TabM-mini 第一个适配器的初始化）；当 \( 2^{c} \ge M \) 时，各成员的符号模式无放回抽取，互不相同；\( s_m \) 是 `nn.Parameter`，随编码器一起训练（`nnknn_wide2._adapter_signs`、`Encoder2`）。其余层全部共享，BN 把所有成员的行当作一个批次统计。成员 \( m \) 的表示是 \( E_m(x) = B(s_m \odot \mathrm{PLR}(x)) \)，其中 \( B \) 表示共享的编码器主体。成员 \( m \) 的注意力和预测是
\[
w_{mi}(q) = \mathrm{softmax}_i\big((b_i - \lVert E_m(q) - E_m(x_i)\rVert_2)/\tau\big),\qquad
\hat y_m(q) = \sum_i w_{mi}(q)\, y_i .
\]
训练损失是各成员损失的平均。最终预测是
\[
\hat y(q) = \sum_i \bar w_i(q)\, y_i,\qquad \bar w_i(q) = \frac{1}{M}\sum_{m=1}^{M} w_{mi}(q),
\]
它仍然是存储标签的凸组合。检索接口返回 `weights` \( = \bar w \) 和 `scores` \( = \tau \log \bar w \)。be 与 wide2 使用同样的 32 个随机抽样（配置 \( j \) 与 wide2 的配置 \( j \) 配对）。be 没有每案例特征权重，也没有适配器；它可以有案例偏置（以 1/4 概率启用）。案例偏置由所有成员共享（`model/t1/nnknn_wide2.py:313` 建立一个长度为 \( N \) 的偏置向量，第 401 行和训练中的第 501 行对每个成员使用同一个向量），初始化为 0（不同于 ac 的常数热启动），由 `LazyBiasAdam` 更新。

### 3.5 复用阶段

#### 3.5.1 pair random-forest adapter（默认复用阶段）

来源是 Heuzi 的 "local_pair_random_forest"，实现在 `tools/t1_pair_random_forest.py`、`model/t1/pairwise_training.py`（`fit_forest`）和 `model/t1/allcase_pair_adapter.py`。

**上下文。** 冻结检索核心。对每个查询保留注意力最大的 \( K = 10 \) 个案例，记为 \( \mathcal N_K(q) \)。训练查询按留一计算。设 \( u_q \) 和 \( u_i \) 表示核心检索接口返回的查询和案例表示（`query_features`、`case_features`），按训练案例的均值和标准差标准化（`allcase_pair_adapter.build_context`）。各核心的表示是：ac 为其距离所在的表示（raw 配置即预处理后的输入，mlp 配置为 MLP 输出）；wide / wide2 为编码器输出 \( h \)；be 为成员表示的平均 \( \frac{1}{M}\sum_m E_m(x) \)（`nnknn_wide2.retrieve_in` 中的 `q.mean(0)`、`c.mean(0)`）。ac 各配置的确切表示以 `AllCaseFix.retrieve` 为准，本文未逐一核对。

**训练对。** 对每个训练查询 \( q \) 和每个权重大于 0 的检索案例 \( i \in \mathcal N_K(q) \)，对的权重是在 \( \mathcal N_K(q) \) 内重新归一化的注意力，因此每个查询的总质量相同。对权重作为 `sample_weight` 传给森林，两个方向各占一半（`pairwise_training.fit_forest`）。目标在回归中是 \( y_q - y_i \)，在分类中是 \( 1[y_q = y_i] \)。

**森林输入与对称化。** 对特征是 \( \mathrm{pf}(u, v) = [u, v, u - v] \)。训练时同时加入 \( (u_q, u_i) \) 和 \( (u_i, u_q) \) 两个方向，回归中反向对的目标取负。

**模型。** scikit-learn 随机森林，64 棵树，最大深度 12，max_features 0.7，min_samples_leaf \( \in \{5, 20\} \)，bootstrap。

**预测。** 设 \( f \) 表示训练好的森林。

- 回归中，案例 \( i \) 的修正量是 \( \Delta_i = \tfrac12\big(f(\mathrm{pf}(u_q,u_i)) - f(\mathrm{pf}(u_i,u_q))\big) \)，修正后的解是 \( \tilde y_i = y_i + \Delta_i \)。
- 分类中，\( \pi_i = \tfrac12\big(f_1(\mathrm{pf}(u_q,u_i)) + f_1(\mathrm{pf}(u_i,u_q))\big) \) 是两个方向同类概率的平均（\( f_1 \) 表示森林给出的"同类"概率，`forest_pair_predict`）。修正后的解 \( \tilde y_i \) 是一个类分布：在案例 \( i \) 的类别 \( y_i \) 上放质量 \( \pi_i \)，其余类别 \( c \ne y_i \) 得到 \( (1 - \pi_i)\, \mathrm{prior}_c / (1 - \mathrm{prior}_{y_i}) \)，即训练先验在其他类别上重新归一化（`allcase_pair_adapter.per_case_distribution`）。

**两种施加方式。** 设 \( p_0(q) = \sum_{i} w_i(q)\, y_i \)（分类中用 \( \mathbf{o}(y_i) \)）表示全案例检索预测，\( w_i \) 是未重新归一化的全案例注意力，\( \tilde w_i \) 是在 \( \mathcal N_K(q) \) 内重新归一化的注意力。

\[
\text{res:}\quad \hat y(q) = p_0(q) + \sum_{i \in \mathcal N_K(q)} w_i(q)\,\big(\tilde y_i - y_i\big),
\qquad
\text{ren:}\quad \hat y(q) = \sum_{i \in \mathcal N_K(q)} \tilde w_i(q)\, \tilde y_i .
\]

res 模式中如果所有修正为零，就精确回到检索预测。分类的 res 结果在 0 处截断并重新归一化为分布；其中的权重是全案例注意力除以该查询的总权重（`allcase_pair_adapter.py:144-145`）。

**选项选择。** 4 个选项 = 叶子大小 {5, 20} × 模式 {res, ren}，在验证集上按误差、损失、候选编号、"res 先于 ren"的顺序选择。Stage 1 中按交叉 seed 规则在半验证集 B 上选。S0-9 测试过加入"不修正"作为第 5 个选项，结果保留 4 个（§5.6）。

**施加对象。** ac_rf、wide_rf、wide2_rf、be_rf 中，每个开发 seed 按半 B 验证误差取前 3 个核心配置作为该 seed 的决赛者，两个 seed 的决赛者取并集，每个都配上 pair-RF；为 seed \( s \) 计分时，从另一个 seed 的决赛者 × 4 个适配器选项中，在另一个 seed 的半 B 上选出一个（核心配置, 选项）组合，在 seed \( s \) 的半 B 上计分。决赛者不做平均，最终只用选出的一个（DECLARATION §9.1）。

**输入包含 \( u_q \) 本身。** 对特征 \( [u_q, u_i, u_q - u_i] \) 含有查询表示本身，因此森林原则上可以直接预测 \( y_q \)。`tools/t1_allcase_pair_rf.py` 中有一个直接 ExtraTrees 对照（同样的冻结表示，不用案例，叶子 {1, 5, 20} 在验证集上选），用于区分"适配"和"直接预测"。建议的规则（我们的选择，不是 PI 的决定；须在读任何 direct 对照结果之前写入声明文件）：pair-RF 对同表示 ExtraTrees 的 GMR \( \le 0.98 \) 读作适配优于直接预测；\( \ge 1.00 \) 读作适配器不优于直接预测；其间为未定。

#### 3.5.2 bea：联合训练的每案例适配项

bea（`nnknn_bea`，类 `AdaptiveCBR`，DECLARATION §16）在 be 上加一个与编码器在同一个 AdamW 参数组中联合训练的适配网络：
\[
\delta_\theta(q, i) = W_2\,\mathrm{Dropout}\big(\mathrm{ReLU}(W_1[h_q - h_i,\; h_q,\; h_i] + b_1)\big) + b_2 .
\]
\( W_2 \) 的输出维度在回归为 1、在分类为 \( C \)（`nnknn_wide2.AdaptiveCBR.__init__`，`out = labels.shape[1]`）。注意：输入含 \( h_q \)，违反规格的信息流规则（适配器可重建查询并绕过案例：回归中 \( c = y_i + \delta \) 可以学成 \( \delta \approx f(h_q) - y_i \)，这正是 Ye X. et al. (2026) 所说的"嵌入泄漏"）。bea 的结果必须配一个 S0-4 式案例替换检验与一个去掉 \( h_q \) 的变体（输入 \( [h_q-h_i, h_i, y_i] \)）。

成员 \( m \) 中案例 \( i \) 的贡献 \( c_{mi} \) 是：回归中 \( c_{mi} = y_i + \delta_\theta \)；分类中 \( c_{mi} = \mathrm{softmax}(\alpha\, \mathbf{o}(y_i) + \delta_\theta) \)，其中 \( \alpha = -\ln 10^{-7} \approx 16.118 \)。成员预测是 \( \sum_i w_{mi} c_{mi} \)。\( \delta \) 只施加在每个成员注意力最大的 256 个案例上，其余案例的 \( \delta = 0 \)。隐藏宽度 \( H = \mathrm{round}(0.125\cdot d_{block}) \)。\( W_2 \) 零初始化，因此训练第 0 步时 bea 等于 be。第一层按 \( (W_d + W_q)h_q + (W_c - W_d)h_i \) 拆分计算，分块并使用激活检查点。`retrieve(..., contributions=True)` 返回每案例贡献在成员间按注意力加权的平均 \( \bar c_i = \sum_m w_{mi} c_{mi} / \sum_m w_{mi} \)（DECLARATION §16.3，`nnknn_wide2.py:843`），只有这种加权平均满足 \( \hat y = \sum_i \bar w_i \bar c_i \)。

事先声明的弱点：分类中 \( \delta \) 要增长到 \( \alpha \) 的量级才能翻转一票，因此该参数化可能使 \( \delta \) 在分类上几乎不起作用。

bea 检验的是 H12（标签范围假设）：存储标签的凸组合无法离开邻居的标签范围，在小而平滑的回归任务上这会造成偏差；一个可以平移每个案例的解的项应当能修复它。

### 3.6 训练与模型选择

**划分。** 非 TabArena 任务：随机 60/20/20（训练/验证/测试），分类分层。TabArena 任务：测试行取该任务的 OpenML 官方外层划分（fold = seed mod folds，repeat = \( \lfloor \text{seed}/\text{folds} \rfloor \) mod repeats），验证行取外层训练侧的 25%（\( \text{val\_frac}/(1-\text{test\_frac}) \)），9 个迁移任务的剩余训练侧再无放回抽取 3000 行（`random_state = seed + 3`），其余行丢弃（`model/t1/data.py:86-102, 224-247`）。每个验证集再按 50/50（分类分层，`random_state = seed + 20261213`）分为半 A 和半 B。

**早停。** Stage 1 和 Stage 2 的单元在半 A 上早停。预算：评估和 Stage 1 为 300 epoch、耐心 40；早期网格筛选为 150/30，重拟合为 600/60。

**配置选择。** 每个方法有 32 个候选配置。Stage 1 只有两个开发 seed（20、21），交叉 seed 规则中 seed \( s \) 的"另一个 seed" \( s' \) 就是两者中的另一个（20 ↔ 21）。选择规则如下（DECLARATION §11、§12、§14）：

| 规则 | 阶段 | 定义 |
|---|---|---|
| pick-1（交叉 seed） | Stage 1 | 用 \( s' \) 的半 B 选出一个配置，在 \( s \) 的半 B 上计分 |
| top-\( k_{cfg} \) | Stage 1 | 按同一排名取前 \( k_{cfg} \) 个配置的预测平均，\( k_{cfg} \in \{3,5,8\} \)，预先声明 \( k_{cfg} = 5 \) |
| selA | Stage 1 | 按 \( s \) 自己的半 A 排名，取第 1 个 |
| selAB | Stage 1 | \( s \) 半 A 的排名与 \( s' \) 半 B 的排名取均值，取第 1 个 |
| selAB_top5 | Stage 1 | 按 selAB 排名取前 5 个平均 |
| greedy | Stage 1 | 在 \( s \) 的半 A 上做 Caruana et al. (2004) 的贪心集成选择（有放回，最多 10 次） |
| selAB_own | Stage 2 | \( s \) 自己的半 A 排名与 \( s \) 自己的半 B 排名取均值（不读其他 seed，不读测试行）；*_eval_top5 取前 5 个平均，*_eval_pick1 取第 1 个 |

Stage 2 没有交叉 seed 规则，因此 3 个评估 seed 之间不需要配对：每个评估 seed 只读自己的验证行。selA、greedy 和 selAB_own 中的半 A 排名重用了早停所用的行（每个单元都在半 A 上早停），因此偏乐观；DECLARATION §12、§14 已声明这一点，且对本方法和基线相同。

**复用阶段的选择。** pair-RF 的 4 个选项在验证集上选（§3.5.1）。

### 3.7 复杂度

| 组件 | 参数量 | 每个查询的推理代价 | 训练代价 | 记录到的耗时（探索性） |
|---|---|---|---|---|
| ac | \( N(P+1) + PD \) 加可选 MLP | \( O(ND) \)（每案例权重使每个案例的距离单独计算） | 每 epoch \( O(N^2 D) \)，因为每个训练查询对所有案例计算注意力 | acd（ac 的代码路径，`loo=id_or_distance`）在 tabarena_363681（\( N = 3000 \)，\( D = 120 \)）上约 11 秒/epoch（CPU；`stage1/summary.md` 计时表，表中没有 ac 本身的行） |
| wide2 | 编码器参数；存储 \( N \times \) dim 的案例表示 | \( O(N\cdot\mathrm{dim}) \)，一次矩阵乘法 | 每 epoch \( O(r N^2 \cdot \mathrm{dim}) \)，\( r \) 为采样率 | 0.06–1.25 秒/epoch（GPU），显存 0.11–0.12 GB（`stage1/summary.md` 计时表） |
| be | 与 wide2 接近，加 \( M \) 个符号适配器；存储 \( M \times N \times \) dim 的成员案例表示，即 \( O(MN\,\mathrm{dim}) \) | \( O(MN\cdot\mathrm{dim}) \) | 约为 wide2 的 \( M \) 倍 | 0.05–0.86 秒/epoch（GPU），显存 0.9–1.3 GB |
| bea | be 加适配网络（隐藏宽度 \( H \)） | 加 \( O(M \cdot 256 \cdot H \cdot \mathrm{dim}) \) | 同上，加检查点重算 | 显存 1.2–1.6 GB |
| pair-RF | 64 棵深度不超过 12 的树 | 每个查询 10 个案例对、两个方向 | 训练对不超过 \( 2 \cdot 10 \cdot N \) | 单查询附加 5–6 ms，批量 0.03–0.17 ms/查询（12-08 报告 §9，F 核心） |

12-08 报告还记录：F 核心的单查询检索不到 1 ms；最宽任务上批量检索（1.8 ms/查询）慢于单查询（0.75 ms），原因未诊断，这不是可以引用的数字。各基线的耗时尚未测量。

### 3.8 用户可以检查什么

| 量 | ac | wide2 / be | bea | + pair-RF |
|---|---|---|---|---|
| 案例注意力 | \( w_i(q) \)，覆盖全部案例 | \( \bar w_i(q) \)，成员平均 | \( \bar w_i(q) \) | 前 10 个锚点的 \( w_i \) |
| 案例偏置 | \( b_i \) | 可选 \( b_i \) | 可选 \( b_i \) | 来自核心 |
| 特征权重 | 每案例 \( W_i \) | 无（只有 BN 的全局缩放，且作用在嵌入空间） | 无 | 来自核心 |
| 修正后的解 | 无 | 无 | \( \bar c_i \) | \( \tilde y_i \) 和 \( \tilde y_i - y_i \) |
| 修正前预测 | 就是预测 | 就是预测 | \( \sum_i \bar w_i y_i \)（\( \delta = 0 \)） | \( p_0(q) \) |

**特征层解释的含义。** 在 ac 中，\( W_{id} \) 直接作用于第 \( d \) 个原始（标准化）特征，可以读作"对案例 \( i \) 而言特征 \( d \) 的相似度有多重要"。在 wide2 / be 中，距离在 PLR 嵌入和编码器之后的空间里计算，没有每个原始特征的权重，因此特征层的解释需要另外的归因方法；本项目目前只主张案例层的解释。ac 的审计（2026-12-03）还发现约 20% 的特征权重为负、存在零距离塌缩邻居，这削弱了 \( W_i \) 作为相似度权重的读法（§5.7）。

**一个预测如何被解释（以 ac + pair-RF 为例，分类）。** 对查询 \( q \)：

1. 检索：核心对所有案例计算 \( d_i(q) \) 和 \( z_i(q) = b_i - d_i(q) \)，得到注意力 \( w_i(q) \)。展示按注意力排序的前若干个案例，每个附带 ID、类别、距离、偏置和注意力，以及"多少个案例累计占 50% / 90% 的注意力"。
2. 修正前预测：\( p_0(q) = \sum_i w_i \mathbf{o}(y_i) \)，即按类别累加的票数。
3. 复用：对前 10 个锚点案例，展示森林给出的同类概率 \( \pi_i \) 和修正后的分布 \( \tilde y_i \)；在 res 模式中，最终预测是 \( p_0(q) \) 加上 \( \sum_{i \in \mathcal N_K} w_i (\tilde y_i - \mathbf{o}(y_i)) \)（在 0 处截断后重新归一化），每一项都能对应到一个具体案例。
4. 读法：用户可以看到"哪些案例投了票、各自为什么权重高（距离近还是偏置大）、森林认为哪些案例其实不适用于本查询"。

12-08 报告 §11 记录了一个真实例子（F 核心，探索性）：digits、seed 50 的第一个查询中，注意力最大的案例占 0.925，偏置为 2.64，但它的距离（9.18）比第二个案例（9.06）更大，即决定被点名案例的是偏置而不是相似度；body_fat 上前 5 个案例只占 0.157 的注意力。这说明解释的读者必须同时看到距离和偏置，而"最相似的案例"不一定是"被点名的案例"。

对 be，解释的形式相同，只是第 1 步的注意力是成员平均 \( \bar w_i \)，没有偏置以外的每案例参数，也没有第 3 步（除非施加 be_rf）；对 bea，第 3 步换成 \( \bar c_i - y_i \)。

---

## 4. Evaluation 框架

本节只描述设计，不含结果数字。阈值和规则是 DECLARATION 中已声明的探索性规则，论文最终采用的确认性协议取决于 §5.8 中的 owner 决定。

### 4.1 研究问题与假设

| RQ | 问题 | 对应假设（诊断报告 §3 编号；H12 见 §0.5） |
|---|---|---|
| RQ1 | 在对齐的协议下，一个保持显式案例投票的模型能否与 TabPFN v2、CatBoost、TabM、ModernNCA 在精度上相当？分别在分类和回归上如何？按查询新颖度（查询到最近存储案例的距离，按分位数分组）切分时差距如何变化（Ye X. et al., 2021b 发现 CBR 在新颖查询上更有帮助）？ | H4（小数据先验偏向 TabPFN）、H7（调参预算）、H8（选择噪声） |
| RQ2 | 检索核心中哪些组件带来精度：表示容量、数值嵌入、宽度、投票内集成，还是每案例特征权重与偏置？ | H1（表示容量）、H3（无集成）、H5（优化/过拟合）、H9（预处理）、H10（早停指标）、H11（噪声下限与重复行） |
| RQ3 | 复用阶段是否在检索之上增加精度？收益如何随核心强度变化？适配器是在使用案例，还是绕过案例做直接预测？ | H2（局部常数预测规则）、H6（案例旁路）、H6b（适配器选择）、H6c（样本内适配器）、H12（标签范围） |
| RQ4 | 解释是否忠实且紧凑：最终预测能否截断到少数案例？被点名的案例是否比其他案例更重要？ | 见 §4.7 |
| RQ5 | 配置选择和集成规则对结论影响多大？对基线施加同样的处理后结论是否改变？ | H8 |
| RQ6（范围待定） | 在固定记忆预算下维护案例库、以及人工修订，能否保持精度？ | 规格 T1.1 / T1.2；不在 sota_gap 中 |
| RQ7 | 数据效率与案例库规模：本方法与各基线的误差如何随 \( N \) 变化（训练行的 10% / 25% / 50% / 100%，以及取消 3000 行上限）？ | H4；规格之外，未运行 |

### 4.2 任务与数据

29 个任务：14 个分类、15 个回归（`configs/t1/allcase_fix_20261206/`）。12-08 报告把它们描述为 20 个旧任务加 9 个 TabArena 迁移任务。

| 类型 | 任务 |
|---|---|
| 分类 | balance, breast_cancer, digits, iris, wine_cls, zebra, zebra_special, tabarena_363614 (anneal), 363623 (churn), 363626 (credit-g), 363681 (in_vehicle_coupon), 363702 (splice), 363704 (students_dropout), 363711 (MIC) |
| 回归 | abalone, airfoil, body_fat, car, diabetes, energy_efficiency, student_performance, wine_quality_reg, yacht, tabarena_363625 (concrete), 363631 (diamonds), 363675 (healthcare_insurance), 363686 (miami_housing), 363693 (physiochemical_protein), 363705 (superconductivity) |

- 9 个迁移任务的配置带 `max_train: 3000`：分类 363623、363681、363702、363704、363711；回归 363631、363686、363693、363705。car 和 wine_quality_reg 没有上限。（实验负责人的状态记录写的是 10 个上限任务，配置文件显示 9 个；以文件为准，差异待核实。）
- 每个任务的行数和特征数未逐一核实；已知的有：tabarena_363681 上限后 \( N = 3000 \)、\( D = 120 \)；car 3,977 个存储案例；wine_quality_reg 3,897；airfoil / yacht / car 分别有 5 / 6 / 7 列。论文需要一张完整的任务表（表 4.A）。
- TabArena 任务使用 OpenML 官方外层划分（`model/t1/data.py:97-102`，记录的协议为 "OpenML official outer split; train-only inner holdout"）；带 `max_train: 3000` 的 9 个任务就是 `configs/t1/allcase_fix_20261206/` 中的那 9 个。外层 fold 由 seed 决定（fold = seed mod folds），因此评估 seed 与开发 seed 是否落在同一个外层 fold 取决于该任务的 fold 数。
- Stage 1 的 16 个任务：焦点回归 airfoil、yacht、363625、car、363686、363693；焦点分类 363711、363702、363704、363681、363623、363626；守卫任务 digits、363614、wine_quality_reg、abalone。其余 13 个任务没有参与 be 的 Stage 1 设计，但参与过更早的 ac / pair-RF 决定（allcase_fix 网格、12-01 的 pair-RF 默认决定、12-08 研究和十月研究）。

**表 4.A 任务表（骨架）**

| task | type | source | N_train | N_val | N_test | D_num | D_cat | n_classes | capped | duplicate_test_rows | used_in_development |
|---|---|---|---|---|---|---|---|---|---|---|---|

### 4.3 基线及其调参

| 基线 | 原生协议 | like-for-like 协议 |
|---|---|---|
| TabPFN v2 | 8 个估计器，原始列，GPU，不调参；上限 10,000 行 / 500 特征 / 10 类 | 未施加（当前缺口，见 §4.4） |
| CatBoost | 32 点网格，在开发 seed 上筛选，3 个候选重拟合，选出一个，在每个评估 seed 上重拟合（native_baselines_20261208） | 在评估 seed 上跑完整 32 点网格，半 A 早停，同样的 selAB 排名，前 5 平均（catboost_eval） |
| TabM | 同上 | 同上（tabm_eval） |
| ModernNCA-q | 同上；在 363702 上无法运行（没有数值列） | 同上（mnca_eval） |
| 本项目旧线 | ac（allcase_fix_20261206_r760）、ac_rf（insert_clean_20261207_r760）、pairrf_F（handoff_pairrf_r760） | 不适用 |
| 已发表的 NN-kNN（未运行） | Ye X. et al. (2025) 分类版与 Ye X. et al. (2026) 回归版，按其论文设置；与本项目的 ac 不同 | 待定 |
| 加权 k-NN / MLKR（未运行） | 先前 NN-kNN 论文的基线，调 \( k \) 与核宽 | 待定 |
| k-NN + CDH 适配（未运行） | EAR/EAC 式 CDH 或 k-NN + pair-RF，用于区分"学得检索"与"基于案例对的适配" | 待定 |
| TabR（未运行） | §2 中最接近的非 CBR 检索模型 | 待定 |

后四行目前都没有运行。若时间不允许，每一行都要作为效度威胁列出并说明省略原因（§4.9）；没有前三行，CBR 方面的贡献无法定位。

like-for-like 的目的是消除"5 个配置的集成（且每个配置本身是 8/16 成员集成）对比单模型基线"这一不对称。Stage 2 对每个基线逐一核对划分摘要和测试行数（606 项检查）。已知的预算弱点：CatBoost 迭代上限 300/600，TabM 用 Adam、批大小 64、\( k \le 16 \)，ModernNCA 32 个点，旧线中 TabPFN 用 4 个估计器跑在 CPU 上。这些都弱于各方法发表时的推荐设置；按诊断报告的 H7，若改用发表的调参方案，差距只会变大或不变。

**表 4.B 基线配置（骨架）**

| method | version | search_space | n_configs | budget_per_config | early_stopping_rows | selection_rule | ensembling | device |
|---|---|---|---|---|---|---|---|---|

### 4.4 协议

**划分与 seed。** 非 TabArena 任务：随机 60/20/20（分类分层）。TabArena 任务：测试行 = 该任务的 OpenML 外层 fold（fold = seed mod folds），验证行 = 外层训练侧的 25%，9 个迁移任务的训练行上限为 3000（`model/t1/data.py`）。开发 seed 20、21 只使用验证行；评估 seed 50、51、52 使用测试行。没有记录一个未使用的 seed 区间，确认性研究需要新开一个。

**分阶段设计。**

- **Stage 0（开发 seed，验证行）**：诊断探针，每个探针有预先声明的支持/拒绝阈值（S0-2、S0-3、S0-4、S0-6、S0-7、S0-9、S0-10、S0-11、S0-12；S0-1 和 S0-8 未实现，S0-5 并入 S1-4）。
- **Stage 1（开发 seed，16 个任务）**：组件研究和保留/放弃规则，例如 wide_rf 对 ac_rf ≤ 0.95、wide_rf 对 ModernNCA-q ≤ 1.00、因子实验 ≤ 0.97、S1-4 ≤ 0.98 与预算 ≤ 0.97、S1-7 ≤ 0.98、等价性 0.97–1.03、be 对 wide2 ≤ 0.98、be_pfn ≤ 0.98 保留 / ≥ 1.02 放弃、bea 对 be ≤ 0.98。
- **Stage 2（评估 seed，全部 29 个任务）**：只做定位阅读，GMR ≤ 0.98 读作"领先"，≥ 1.02 读作"落后"，其余读作"持平"。
- **计划中的后续阶段（未运行）**：以发表配方做 100 次等预算超参搜索；在新任务上确认。为避免与上面的 Stage 编号混淆，本文把它们记作 P2、P3。诊断报告估计，要以 5% 的差距显著超过 CatBoost，约需 150–170 个任务。

**泄漏控制。**

- 半 A / 半 B 分离：早停用半 A，选择用半 B。
- 交叉 seed 规则：用另一个 seed 的半 B 选择，在本 seed 的半 B 上计分。
- 父臂与子臂从相同数量的候选中选择（32 对 32）。
- 每个基线的划分摘要和测试行数与 be_eval 单元逐一核对。
- 发散的配置以无穷大分数记录，不被静默丢弃。
- 开发污染声明：29 个任务上的任何数字都不能称为胜出。

**已知的泄漏和重叠。** 在随机划分的任务上，约 36% 的后续测试行曾是开发阶段的验证行（12-08 报告 §15，经诊断报告 §4.0）；十月研究中 30 个任务里有 16 个的重叠达 67–81%。确认性研究必须使用与开发完全不重叠的任务或划分。

### 4.5 指标

- **误差。** 分类为 \( 1 - \text{accuracy} \)；回归为按训练集标准化后目标的 RMSE。
- **GMR。** 设 \( \varepsilon_{A,t,s} \) 表示方法 \( A \) 在任务 \( t \)、seed \( s \) 上的误差，\( T \) 表示任务数，\( \mathcal S \) 表示 seed 集合。则
\[
\mathrm{GMR}(A, B) = \exp\Big(\frac{1}{T}\sum_{t=1}^{T} \frac{1}{\lvert \mathcal S \rvert}\sum_{s \in \mathcal S} \log\frac{\varepsilon_{A,t,s} + \eta_{t,s}}{\varepsilon_{B,t,s} + \eta_{t,s}}\Big),
\]
其中分类的偏移量 \( \eta_{t,s} = 0.5/n_{t,s} \)，\( n_{t,s} \) 表示计分行数（Stage 0–1 为半 B 验证行，Stage 2 为测试行），回归的 \( \eta_{t,s} = 0 \)。GMR 小于 1 表示 \( A \) 更好。对数比不是有限值的任务（例如某个单元为无穷大，或回归误差为 0）不计入 GMR（`tools/t1_pair_gate.compare`）。
- **W/T/L。** 在 seed 平均误差上比较。分类中错分数完全相同算平局；回归中 \( |d| \le 10^{-9} \) 算平局（`tools/t1_pair_gate.compare`）。值为无穷大的任务计为负。
- **校准（次要）。** 十月研究用过中位 ECE。是否把 log-loss / AUC 作为主要指标是 owner 决定（§5.8）。
- **适配诊断。** 回归修正的错误方向率（修正使误差变大的比例）、分类中被改坏的预测比例、修正量 \( |\tilde y_i - y_i| \) 相对于检索误差的大小。

### 4.6 消融与组件研究

每项研究对应一个研究问题和一个可证伪的假设。

| 研究 | RQ | 假设 | 比较 | 预先声明的规则 |
|---|---|---|---|---|
| S0-4 案例替换 | RQ3 | H6：适配器绕过案例 | 用随机案例（rand）或错位案例（der）替换锚点后，误差比 | ≤ 1.02 读作旁路，≥ 1.10 读作案例重要 |
| S0-3 局部线性 | RQ3 | H2：局部常数规则是主要误差来源 | 局部线性复用（ll、ll_rf）对局部常数 | ≤ 0.95 支持 / > 0.99 拒绝 |
| S0-9 适配器选项 | RQ3 | H6b：适配器的选项选择有缺陷 | 5 个选项（含"不修正"）对 4 个 | ≤ 0.99 且没有任务变差超过 1 SD |
| S0-10 样本内适配器 | RQ3 | H6c：适配器在样本内拟合，泛化差 | 交叉拟合（cf）、验证集拟合（va_B）对默认 | ≤ 0.97 或错误方向率降 5 个百分点 |
| S0-2 强编码器上的复用 | RQ3 | 复用在强编码器上仍有用 | mnca_pairrf 对 mnca_q | ≤ 0.97 / > 0.99 |
| S0-6 检索给 TabPFN | RQ1 | H4：小数据先验 | pfnret（只给 TabPFN 检索到的案例）对完整 TabPFN | ≤ 1.00 / ≥ 1.05 |
| S0-11 早停指标 | RQ2 | H10 | 误差早停对损失早停 | 3 个任务中至少 2 个 |
| S0-12 噪声下限与偏度 | RQ2 | H11、H9 | 每任务误差对噪声下限；目标偏度与差距的相关 | 下限 ×1.10；\( |\rho| \ge 0.5 \) |
| S1-1 宽核心 | RQ2 | H1 | wide_rf 对 ac_rf；wide_rf 对 ModernNCA-q（S0-2 重拟合；第二轮起另有对 mnca_s1 的孪生行） | ≤ 0.95；≤ 1.00 |
| 因子实验 | RQ2 | H1、H5 | PLR 开/关、宽度 256/32、正则（AdamW + dropout） | ≤ 0.97 |
| S1-4 训练整理 | RQ2 | H5、H10 | ac_hyg 对 ac；100 配置对 32 配置 | ≤ 0.98；预算 ≤ 0.97 |
| S1-7 去重留一 | RQ2 | H11 | acd 对 ac | ≤ 0.98 |
| 等价性 | RQ2 | wide2 实现与 ModernNCA 等价 | wide2_par 对 mnca_s1_w | 0.97–1.03 |
| 投票内集成 | RQ2 | H3 | be 对 wide2 | ≤ 0.98 |
| 混合路线 | RQ1 | TabPFN 在检索到的案例上复用 | be_pfn 对 TabPFN | ≤ 0.98 保留，≥ 1.02 放弃 |
| 联合适配 | RQ3 | H12：标签范围 | bea 对 be | ≤ 0.98 |
| 适配器 × 核心强度 | RQ3 | 适配收益与核心强度无关 | ac_rf/ac、wide_rf/wide、wide2_rf/wide2、be_rf/be | 读趋势 |
| 直接树对照 | RQ3 | 适配器等于"第二个预测器" | pair-RF 对同表示的 ExtraTrees | 建议：≤ 0.98 适配优于直接预测；≥ 1.00 适配器不优于直接预测（§3.5.1；须在读结果前写入声明文件） |
| 适配器旁路（固定投票） | RQ3 | H6 | 固定 \( p_0 \) 和 \( y_i \)，只替换送入森林的 \( u_i \)；在 be_rf 和 bea 上（bea 另加去掉 \( h_q \) 的变体） | 待声明 |
| 训练对来源 | RQ3 | 与检索一致的 CDH 更好 | pair-RF 的训练对来自学得检索 vs 来自普通 k-NN | 待声明 |
| 每案例部件 | RQ2 | 每案例特征权重和偏置有贡献 | 去掉一项或两项（含在 be 上加回 glocal 权重） | 待声明（12-08 §16 已有一次，F 核心） |
| 成员多样性 | RQ2 | H3 的机制 | be 的每成员误差对集成误差；成员间前 10 案例集合的 Jaccard | 描述性 |

**表 4.C 组件消融（骨架）**

| arm | parent | change | RQ | hypothesis | n_tasks | GMR_vs_parent | W | T | L | rule | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|

**表 4.D 适配器与核心强度（骨架）**

| core | core_error_GMR_vs_ac | adapter | GMR_adapted_vs_core | W | T | L | wrong_direction_rate_reg | worsened_rate_cls | mean_abs_correction | top10_attention_mass | ren_selected_share |
|---|---|---|---|---|---|---|---|---|---|---|---|

### 4.7 可解释性与案例质量评估（计划）

| 度量 | 定义 | 用途 |
|---|---|---|
| 注意力集中度 | 累计占 50% / 90% 注意力的案例数（每查询，取中位数） | 解释大小 |
| 截断代价 | 只保留前 \( m \) 个案例（\( m \in \{5, 10\} \)）重新归一化后，相对全部案例的 GMR 和 W/T/L | 解释能否压缩 |
| 删除测试 | 删除前 5 个案例与删除 5 个随机案例 / 5 个学得距离最近的案例，预测变化之差 \( d \) | 被点名案例是否真的重要（忠实性） |
| 偏置主导率 | 注意力最大的案例不是距离最近案例的查询比例 | 偏置与相似度谁决定解释 |
| 适配占比 | \( \lvert \sum_i w_i (\tilde y_i - y_i) \rvert \) 相对 \( \lvert \hat y - p_0 \rvert \) 与 \( \lvert y - p_0 \rvert \) | 解释中"案例"与"平移"各占多少 |
| 核心间一致性 | 同一 seed 下两个核心前 1 个案例的 Jaccard | 解释对模型选择的稳定性 |
| 距离性质 | 负权重比例、非对称性 \( \max\lvert D - D^\top \rvert \)、三角不等式违反比例、零距离塌缩比例 | 距离能否被读作相似度 |
| 被点名案例的标签一致率 | 注意力最大的案例的标签与查询真实标签一致的比例（回归用误差阈值） | 被点名案例是否相关的模拟代理 |
| 已知真值的合成任务 | 在已知相关特征和局部结构的合成任务族上，检查被点名案例与特征层归因是否符合真值（仿 Ye X. et al., 2026） | 无用户研究时的相关性检验 |
| 用户研究（可选） | 人工判断被点名案例是否相关 | 规格 T1.2 的前置；不在当前范围 |

这些度量已经在 ac / acft（F 核心线）上测过，尚未在 be 和 be_rf 上测；若主模型改为 be，需要重新测量。解释度量必须在与本方法预测形式相同的 ModernNCA 上同样计算，否则无法支持"显式投票"是区别点。

**表 4.E 解释质量（骨架）**

| model | cases_50pct_attention | cases_90pct_attention | top10_truncation_GMR | top5_truncation_GMR | delete_top5_vs_random_d | delete_top5_vs_nearest_d | bias_dominated_rate | adaptation_share | top1_label_agreement |
|---|---|---|---|---|---|---|---|---|---|
| be |  |  |  |  |  |  |  |  |  |
| be_rf |  |  |  |  |  |  |  |  |  |
| mnca_s1 |  |  |  |  |  |  |  |  |  |
| twin-kNN（TabM 或 CatBoost 嵌入上的事后 k-NN，Kenny and Keane, 2019） |  |  |  |  |  |  |  |  |  |

### 4.8 统计读法

- sota_gap 中不做显著性检验，只做定位阅读（§4.4 的 0.98 / 1.02 带）。
- 计划中的最终主张使用 Holm (1979) 校正的一族 4 个单侧 Wilcoxon 检验（本方法对四个基线各一个，范围为全部任务），在任务层面配对，按 Demšar (2006) 的多数据集比较做法；分类和回归子集的结果只作描述性报告，不进入 Holm 族。
- 每任务的 seed 间离散度与每任务差距一并报告（表 4.G 的 ours_sd 列）。
- 三种可能的结果定义（owner 待定）：D1 显著胜出；D2 平均排名第 1 且对每个基线非劣；D3 TabPFN 单独报告。
- 非劣界限在十月研究中设为 0.1；本文建议把它定义为"GMR 上界 1.10"，是否采用仍待 PI 决定。

**表 4.F 主结果（骨架）**

| comparison | scope | n_tasks | GMR | W | T | L | Holm_p | reading |
|---|---|---|---|---|---|---|---|---|

**表 4.G 每任务误差（骨架）**

| task | type | ours_mean | ours_sd | TabPFN_v2_mean | CatBoost_mean | TabM_mean | ModernNCA_mean | best |
|---|---|---|---|---|---|---|---|---|

**表 4.H 代价（骨架）**

| method | device | train_time_per_task | predict_time_per_query_single | predict_time_per_query_batch | peak_memory | stored_memory_vs_N | n_parameters |
|---|---|---|---|---|---|---|---|

代价对所有方法（含基线）在同一类 r760 设备上测量：批量与单查询延迟分开记录，并记录存储记忆大小随 \( N \) 的变化（非参数模型的推理记忆随案例库增长）。

### 4.9 效度威胁

- **开发污染。** 29 个任务中 16 个参与了 be 的设计和选择规则；约 36% 的测试行曾是开发验证行（随机划分任务）。在 29 个任务上的结论只能作探索性阅读。
- **基线预算。** 基线的调参预算弱于发表配方；TabPFN v2 没有接受 like-for-like 处理；ModernNCA 在 363702 上无法运行；Stage 2 缺 3 个基线单元。
- **集成不对称。** be_eval_top5 是"5 个配置 × 8/16 成员"的集成；like-for-like 只对 CatBoost、TabM、ModernNCA 消除了这一点。
- **行数上限。** 3000 行上限偏向 TabPFN 类模型（H4），S0-8（取消上限）尚未实现。
- **数据问题。** wine_quality_reg 的测试行中有 282/267/267（共 1,300）条是重复行；tabarena_363705 的 1,212 条测试行中有 1,206 条与训练行重复且标签冲突；Zebra 任务很小（22 和 44 条测试行），全案例核心在其上的训练结果见 §5.7。
- **假设编号与规则冲突。** §16 复用了 H7 编号（本文改为 H12）；Stage 1 中 §11 规则放弃了 be 的 top-5，而 §12 规则（在 wide2 上决定）保留了 selAB_top5（§5.6）。
- **小样本统计。** 每类任务只有 14–15 个，按任务分组的原因分析只能提示方向。
- **新颖性。** wide / wide2 接近 ModernNCA；be 接近"ModernNCA + TabM 式集成"。论文必须把新颖性放在显式投票、复用阶段和评估协议上，并与 PI 和合作者对齐。
- **未核实的修复。** 审计加入的"回归目标形状修复"的机制、影响的研究和修复提交未核实（§5.7）。
- **不可重算的线。** Heuzi 的适配线原始运行只存在于他的 Windows 机器上，无法重算。
- **"未参与设计"的任务并非未触及。** 13 个任务没有参与 be 的 Stage 1 设计，但 allcase_fix 网格、pair-RF 默认决定（12-01）、ac 网格以及 12-08 和十月研究都用过它们。
- **分叉路径。** 约 20 个 Stage 0/1 探针在同样的 16 个任务上运行，规则多次在看过前一轮结果后声明。
- **评估 seed 上的报告选择。** 评估 seed 上同时计算了 pick1 和 top5 等变体；在 §11 与 §12 规则对 be 结论相反时报告 top5，是一个事后选择（§5.6）。
- **基线实现与预处理不对称。** 基线可能与官方实现不同；TabPFN 使用原始列，而本方法使用分位数变换 + PLR。
- **搜索空间在开发任务上设计。** be 的搜索空间和成员数在开发任务上确定。
- **构念效度。** 解释度量是代理指标，没有经过人工验证。
- **外部效度。** 分类部分大量使用很小的 UCI 集合（iris、wine_cls、zebra、balance）。
- **可复现性审计。** 实验由 AI 代理执行，需要一次独立的可复现性审计。
- **省略的基线。** 已发表的 NN-kNN、加权 k-NN / MLKR、k-NN + CDH 适配、TabR 若最终未运行，须在此说明原因（§4.3）。

---

## 5. 分析

本节所有数字均为 **探索性**（3 个 seed）。开发 seed 的数字来自 `results/t1/sota_gap_20261213_r760/stage1/summary.md` 和 `summary.md`（Stage 0），评估 seed 的数字来自 `stage2/summary.md`。

### 5.1 为什么第一次与 ModernNCA 的比较有误导

**结论：最初的 ModernNCA 参考（mnca_q）带有泄漏，使它看起来比公平参考好约 14%；在公平参考下，第一轮的宽核心仍落后约 3%（wide 对 mnca_s1 为 1.0300，7/0/8），修正后的 wide2 持平（0.9832），实现本身等价（wide2_par 对 mnca_s1_w 为 1.0033）；wide_rf 对 mnca_s1 为 0.9568。**

mnca_q 在验证集的半 A 和半 B 上都做早停，并且在计分用的行上做配置选择。用同一协议（只在半 A 早停、交叉 seed 选择）重跑得到 mnca_s1。比较结果：

| 比较 | GMR（探索性，开发 seed） |
|---|---|
| mnca_q 对 mnca_s1 | 0.8601 |
| 泄漏分解：半 A+B 早停 | 0.8830 |
| 泄漏分解：在计分行上选择 | 0.9741 |
| wide 对 mnca_q | 1.1975 |
| wide 对 mnca_s1 | 1.0300（7/0/8） |
| wide2 对 mnca_s1 | 0.9832（7/1/7） |
| wide_rf 对 mnca_s1 | 0.9568（7/0/8） |
| wide2_par 对 mnca_s1_w（等价性） | 1.0033 |
| be 对 mnca_s1 | 0.8743（13/0/2） |

最初看到的"wide 比 ModernNCA 差约 20%"中，大部分来自参考的泄漏，主要是早停用到了计分行。wide2 的等价实现与公平参考持平（落在 0.97–1.03 的等价带内），说明实现本身没有问题。这一修正对论文的意义有两点：第一，所有基线必须在同样的验证行使用规则下运行；第二，"本方法相对 ModernNCA"的比较应当只引用 mnca_s1 和 Stage 2 的 like-for-like 数字（0.9761），不应引用 mnca_q。

### 5.2 哪些组件带来增益

**结论：增益主要与表示（PLR、宽度）和投票内集成相关；每案例特征权重与偏置在 F 核心的回归纯检索中有显著贡献（去掉后 GMR 1.105，Holm 0.008），其余场景未检测到效果；它们在 be 上的作用尚未检验（§5.10 第 8 项）。sota_gap 研究没有单独消融每案例特征权重和偏置：从 ac 到 be 的增益伴随着去掉它们，但 ac → wide 同时改变了表示、编码器、采样和每案例部件，这一比较是混杂的。训练流程整理和去重留一对 ac 有小幅帮助。**

| 比较（开发 seed） | GMR（探索性） | 读法 |
|---|---|---|
| PLR 开 对 关 | 0.8578 | 主要组件 |
| 宽度 256 对 32 | 0.8695 | 主要组件 |
| 正则（AdamW + dropout） | 1.0357 | 不是组件 |
| be 对 wide2 | 0.8686（12/2/2） | 投票内集成有效 |
| wide 对 ac | 0.8942 | 宽核心优于全案例核心 |
| wide_rf 对 ac_rf | 0.9260 | 通过 S1-1(a) 规则 |
| wide2_rf 对 ac_rf | 0.9425 | 保留 |
| be_rf 对 ac_rf | 0.8638 | — |
| ac_hyg 对 ac | 0.9580 | 保留 |
| ac_hyg100 对 ac_hyg | 1.0001 | 预算不重要 |
| acd 对 ac（17 个任务） | 0.9587 | 保留 |

原因的解读（假设，未经检验）：ac 的表示是原始输入或一个很小的 MLP，19/29 个任务选了原始输入，因此相似度只能在原始特征空间里加权；对于需要非线性特征组合或数值特征分段处理的任务，加权欧氏距离可能表达不了。一个可能的解释是：PLR 对每个数值特征单独做非线性映射，这一步与 Stahl and Gabel (2003) 的属性级局部相似度相似；但随后的线性层和 MLP 混合了各特征，最终距离不能分解为属性级相似度之和，因此不保留 local-global 相似度原则。宽度增加了表示能做的区分。ac → be 还放弃了对角加权距离的轴对齐（§2.5），这一归纳偏置的改变尚未单独检验。另一个可能的解释是：投票内集成把多个成员的注意力平均，降低了单个嵌入空间中邻居选择的方差，与 TabM 的经验一致；这一机制没有测量支持（没有报告成员间分歧、成员前 \( K \) 集合的方差或每成员误差），需要一个探针报告每成员误差对集成误差、以及成员间前 10 案例集合的 Jaccard 重叠（表 4.C"成员多样性"行）。

每案例部件：sota_gap 研究没有单独消融每案例特征权重和偏置；从 ac 到 be 的增益伴随着去掉它们，唯一的直接消融（12-08 报告 §16，F 核心）在多数场景下没有检测到效果，但在回归纯检索中去掉两者更差（2/0/13，GMR 1.105，Holm 0.008）。因此"be 没有每案例特征权重仍然最好"不能说明每案例部件没有贡献，因为 be 与 ac 在表示、宽度和集成上都不同。这对"可解释 CBR"的叙事有直接影响（§5.8 决定 2）。

S0-11 的结果使 H5（优化/过拟合）保留、H10（早停指标）不是首要原因；S0-12 显示没有焦点任务接近噪声下限，偏度 \( \rho = 0.186 \)，因此没有加目标变换臂。

### 5.3 为什么适配器的增益随核心变强而缩小

**结论：适配收益随核心变强而单调缩小（4 个点，来自不同的核心家族，是相关而非因果；探索性）。候选解释包括：残差结构被强核心吸收、前 10 个锚点的注意力质量下降（res 模式下修正按质量缩放）、以及错误方向修正；后两者尚未在 wide2/be 上测量。**

| 比较 | GMR（探索性，开发 seed） |
|---|---|
| ac_rf 对 ac | 0.8967 |
| wide_rf 对 wide | 0.9286 |
| wide2_rf 对 wide2 | 0.9788 |
| be_rf 对 be | 1.0329 |
| mnca_pairrf 对 mnca_q（S0-2） | 1.0078 |

可能的机制：

1. **残差结构被强核心吸收（假设）。** 一个可能的读法是：更强的核心留下更少能被案例对特征预测的残差结构（例如 ac 在原始特征空间里选错了邻居，或者局部常数规则在梯度大的区域有偏差）。"残差接近噪声"这一说法没有支持：S0-12 发现没有焦点任务接近其噪声下限，而且那里的"最好开发误差"包含 TabPFN，be 在开发 seed 上并不超过它（be 对 tabpfn8_B 1.0506）。
2. **注意力质量下降（机械性替代解释）。** res 模式下修正按未重新归一化的前 10 个注意力缩放；若强核心（尤其 be 的成员平均注意力）在前 10 个锚点上的质量更分散（F 核心在 body_fat 上前 5 个案例只占 0.157），修正会被缩小，与残差结构无关。前 10 注意力质量尚未按核心报告（表 4.D）。
3. **森林的输入就是核心的表示。** pair-RF 的特征是 \( [u_q, u_i, u_q - u_i] \)，来自核心本身。核心越强，这个表示中能被森林额外利用的信息越少。
4. **修正的方向不可靠。** 回归修正错误方向的比例约 43%（ac 上 43.3%，acft 上 42.8%；S0-10 中 ac 核心的 rf4、cf、va_B 为 39–43%）；分类中 36–40% 被改动的预测变差。错误方向率只在 ac 系核心上测过，没有在 wide2_rf 或 be_rf 上测过，因此它是否解释强核心上的净效果尚不清楚。
5. **S0-4 的含义。** S0-4 保留训练好的森林和注意力权重，把每个验证查询的前 10 个案例换成 10 个随机训练案例（rand）或另一个查询的案例（der），被替换的是整个案例（\( y_i \) 和 \( u_i \) 都换了）。误差变为 3.2274 倍和 3.9525 倍，但只替换检索（不用森林）也变为 3.0291 倍。因此 S0-4 表明预测依赖检索到的案例；适配器本身是否绕过案例需另一检验：固定 \( p_0 \) 和 \( y_i \)，只替换送入森林的 \( u_i \)。该检验应在 be_rf 和 bea 上做（S0-4 只在 ac 核心的 rf4 上做过）。S0-10 的交叉拟合（1.0020）和验证集拟合（1.0543）都没有改善，错误方向率仍为 39–43%，因此 H6c（样本内拟合）不成立。S0-9 中加入"不修正"选项使 GMR 为 0.9894，但 airfoil 变差超过 1 SD，按规则保留 4 个选项。

**对全周期叙事的含义。** 在最强的核心上，复用阶段不能用精度来证明自己的价值。可以考虑的论证路径各有代价：

- 以 ac + pair-RF 为主模型：复用阶段有清楚的精度贡献（0.8967），每案例部件和适配器都在，周期叙事完整；代价是精度明显低于（探索性，未做检验）be（Stage 2 中 be_eval_top5 对 ac_rf 为 0.8658）。
- 以 be 为主模型，复用阶段改由解释价值支撑：12-08 报告（F 核心）显示，加了 pair-RF 后最终预测可以截断到前 10 个案例而不损失精度（0.999），而纯检索截断到前 10 个会变差（1.216）。这一性质只在选中 ren 模式时成立（ren 定义上只用前 10 个案例）；res 模式下 \( p_0 \) 仍依赖全部案例。需要报告 ren 被选中的比例，并在纯检索上对比同样的截断。这一点在 be 上尚未测量。
- 以校准为价值：十月研究中复用使中位 ECE 从 0.0572 降到 0.0343。在 be 上未测。
- 承认复用阶段在强核心上无用，把论文重心放在检索核心和协议上。这弱化了"全周期 CBR"的主张。

### 5.4 相对四个基线的位置（按任务类型）

**结论：分类上 GMR 低于四个基线（对 TabPFN v2 为原生协议）；回归上与 CatBoost、TabM 持平，领先 ModernNCA，落后 TabPFN v2 约 4%。不能称为超过所有 SOTA。**

be_eval_top5 在评估 seed 测试行上的比较（探索性）：

| 对手 | 协议 | 全部 29 | 分类 | 回归 | 未参与 be 设计的 13 个任务 | 读法 |
|---|---|---|---|---|---|---|
| TabPFN v2 | 原生（未做同等处理） | 0.9973（10/2/17） | 0.9550 | 1.0385（4/0/11） | 1.0023 | 总体持平；分类领先；回归落后 |
| CatBoost | 原生 | 0.8189 | 0.6741 | 0.9819 | 0.7567 | 总体领先；分类领先；回归持平 |
| CatBoost | like-for-like | 0.8474 | 0.7048 | 1.0063 | 0.8040 | 分类领先；回归持平 |
| TabM | 原生 | 0.9293 | 0.8499 | 1.0101 | 0.9342 | 总体领先；分类领先；回归持平 |
| TabM | like-for-like | 0.9902 | 0.9664 | 1.0130 | 1.0286 | 总体持平；13 个任务上落后 |
| ModernNCA | 原生（28 个任务） | 0.9509 | 0.9609 | 0.9424 | 1.0103 | 总体领先；13 个任务上持平 |
| ModernNCA | like-for-like（28 个任务） | 0.9761 | 0.9769 | 0.9754 | 1.0041 | 小幅领先；13 个任务上持平 |

"未参与 be 设计的 13 个任务"指未参与 be 的 Stage 1 设计的 13 个任务（它们参与过更早的 ac / pair-RF 决定，§4.9）。

几点读法：

- W/T/L 与 GMR 不一致：对 TabPFN v2 的 GMR 接近 1，但 W/T/L 是 10/2/17。GMR 由分类上少数大比例领先拉低，多数任务上本方法略差。
- 在未参与 be 的 Stage 1 设计的 13 个任务上，与 TabPFN v2（1.0023）、TabM like-for-like（1.0286）和 ModernNCA（like-for-like 1.0041，原生 1.0103）的比较向不利于 be 的方向移动；与 CatBoost 的比较向有利于 be 的方向移动（like-for-like 0.8040，原生 0.7567）。这与开发污染一致，但也可能来自任务构成的差异（类型、规模、上限）；需要按类型分层比较才能区分，13 个任务内按类型的拆分尚未报告。
- 分类上相对 CatBoost 的大幅领先（0.7048）需要谨慎：分类误差在小测试集上离散，GMR 的 \( 0.5/n \) 修正在误差接近 0 的任务上会放大比例，Zebra 等小任务噪声大。
- 本方法旧线的对照：be_eval_top5 对 ac 为 0.7008，对 ac_rf 为 0.8658，对 pairrf_F 为 0.8918。早先的诊断（pairrf_F 对原生基线）是：对 TabPFN 4/3/17、GMR 1.104（Holm 0.016），对 TabM 1.047，对 CatBoost 0.913，对 ModernNCA-q 1.054；即便在 40 个臂中按测试集取最好，也在 24 个任务中的 12 个上输给 TabPFN。十月预注册研究（30 个任务，seed 40–49）中，F 对纯检索为 0.974（Holm 0.29），对 CatBoost 为 1.135，对 TabM 为 0.987（未能显示非劣）。从这些旧线到 be，差距有实质缩小。

### 5.5 为什么回归落后 TabPFN v2

**结论：三条路线在所试的形式下没有缩小回归差距：ac 线上的局部线性修正（S0-3）、在检索到的案例上用 TabPFN（S0-6 显示路线存在；be_pfn 按规则放弃，1.0395）、以及联合训练的每案例项（bea，以这种形式不支持；body_fat 和 energy_efficiency 不在 bea 的检验任务中）。剩余候选是 TabPFN 的小数据先验、凸组合在小而平滑任务上的结构性偏差、以及这些任务上的 seed 噪声。**

回归中相对 TabPFN v2 最差的任务（DECLARATION §16）：yacht 1.44、body_fat 1.13、airfoil 1.11、energy_efficiency 1.08。它们的共同点是样本少（yacht 184 个存储案例）、维度低（airfoil 5 列、yacht 6 列）；"目标是输入的平滑函数"只是假定，没有测量，需要用一个代理量（例如 1-NN 与局部线性拟合的 RMSE 之比，或 GP 长度尺度）来度量。

**已检验的假设：**

| 假设 | 检验 | 结果（探索性） | 结论 |
|---|---|---|---|
| H2：局部常数规则造成偏差 | S0-3，局部线性复用（ac + pair-RF 线，rf4） | ll 1.0540，ll_rf 1.0665（家族 A） | 在家族 A 核心上不支持；在 be 上未检验 |
| TabPFN 在检索到的案例上复用（混合路线，不是候选原因） | S0-6 pfnret 对完整 TabPFN（ac 核心）；Stage 1 be_pfn 对 TabPFN（16 个任务） | 0.9816；1.0395（be_pfn_mix 对 be_pfn 0.9750） | 路线存在，但只忠实于支持集；be_pfn 按 DECLARATION §13 规则 (a) 在全部 16 个任务上放弃，没有作为回归落后的原因检验 |
| H12：标签范围限制 | bea 对 be | 全部 1.0298，回归 1.0719；分类 0.9893（参照） | 以这种形式不支持 |

bea 在回归上反而变差有几种可能：适配项与编码器在同一参数组中联合训练，可能让检索变得不够有选择性（Ye X. et al., 2026 观察到同样的现象并因此改为分阶段训练）；适配网络在小任务上过拟合；只作用于前 256 个案例的设计与全案例注意力不匹配。bea_top5 对 be_top5 为 0.9815（回归 0.9786）；在实际使用的选择规则下，bea_selAB_top5 对 be_selAB_top5 为 0.9961（回归 1.0063）（`stage1/summary.md`）。两者都是 DECLARATION §16.4 预先声明的参照行，没有规则；后者显示没有作用。

**剩余候选：**

1. **H4，小数据先验。** TabPFN v2 的合成数据先验覆盖了大量平滑函数，在几百行的低维平滑任务上，它相当于带有一个很强的平滑先验，而本方法只能从这几百个案例中学习相似度。这与最差任务的特征一致。可检验方式：按 \( N \) 和平滑度分组看差距；取消行数上限（S0-8）看大任务上差距是否反转。
2. **凸组合的结构性偏差。** 即使局部线性没有帮助，Nadaraya-Watson 型估计在目标范围边缘和稀疏区域仍有偏差。DNNR（Nader et al., 2022）式的每邻居梯度修正是一个尚未试过的形式，与 S0-3 的局部线性不同之处在于梯度在每个邻居处估计、并参与特征缩放。
3. **seed 噪声。** 每任务 seed 标准差约 0.05–0.06，yacht 以外的三个任务的差距（8–13%）只有两倍标准差左右。
4. **TabPFN 的处理不对称。** TabPFN v2 用 8 个估计器（内部集成），但没有经过 like-for-like 处理；本方法经过 top-5 选择。这一不对称在方向上有利于本方法，因此不能解释落后，但影响差距的大小。

### 5.6 选择与集成的作用

**结论：配置层面的集成对结论影响很大，足以把"落后"变成"持平"；同等处理也帮助了基线；Stage 1 的两条规则对 be 的 top-5 给出了相反的结论。**

| 比较（评估 seed） | GMR（探索性） |
|---|---|
| be_eval_top5 对 be_eval_pick1 | 0.9725 |
| be_eval_pick1 对 TabPFN v2 | 1.0255（回归 1.0515） |
| be_eval_top5 对 TabPFN v2 | 0.9973（回归 1.0385） |
| tabm_eval_top5 对 TabM 原生 | 0.9385 |
| catboost_eval_top5 对 CatBoost 原生 | 0.9663 |
| mnca_eval_top5 对 ModernNCA 原生 | 0.9742 |
| tabm_eval_top5 对 TabPFN v2 | 1.0072 |
| mnca_eval_top5 对 TabPFN v2 | 1.0194 |
| catboost_eval_top5 对 TabPFN v2 | 1.1770 |

单选一个配置时 be 落后 TabPFN v2（1.0255）；取前 5 平均后持平（0.9973）。同样的处理让 TabM 改善约 6%，使它与 TabPFN v2 也几乎持平（1.0072）。因此对 TabPFN 的"持平"中有一部分来自集成，而 TabPFN 没有接受同样的处理；论文必须把这一点和 like-for-like 结果并列报告。

**规则冲突。** Stage 1 中 be_top5 对 be 为 0.9823，没有达到 §11 的 0.98 阈值，按 §11 规则应放弃 be 的 top-5；§12 规则在 wide2 上比较了各选择规则，选出 selAB_top5（对 pick-1 为 0.9434，守卫 mnca_s1_selAB_top5 为 0.9648），并用于后续各轮。Stage 2 使用的是 §12 的选择。两条规则在 be 上的结论相反，这一点需要在论文中说明，或由 owner 决定以哪条为准。

开发 seed 上的 oracle（每个 seed 在自己的半 B 上取 32 个中最好）对 mnca_q：be 0.8719，wide 0.9966。它给出选择规则能达到的上限；用同一参照，be 的实际选择 be_selAB_top5 对 mnca_q 为 0.9790，而 oracle 为 0.8719（两者都对 mnca_q，15 个任务，`stage1/summary.md`），说明选择噪声（H8）仍有影响。

### 5.7 诚实的限制

- **16/29 个任务参与了设计。** be 的结构和选择规则都在 Stage 1 的 16 个任务上决定；在未参与 be 的 Stage 1 设计的 13 个任务（它们参与过更早的 ac / pair-RF 决定）上，与 TabPFN v2、TabM、ModernNCA 的比较更不利，与 CatBoost 的比较更有利（§5.4）。
- **行数上限。** 9 个迁移任务的训练集被限制在 3000 行，偏向 TabPFN 类模型；car 和 wine_quality_reg 未加上限。
- **只有 TabPFN v2。** TabPFN-2.5、RealMLP、TabR、TabICL、DNNR 不在基线中；审稿人可能要求其中几个。
- **3 个 seed。** 每任务 seed 标准差约 0.05–0.06，与每任务差距的量级相同，因此单任务的胜负不可靠，只读汇总；没有显著性检验。
- **基线预算弱于发表配方**（§4.3）。
- **集成不对称**（§5.6）。
- **数据问题。** 重复行和冲突标签（wine_quality_reg、tabarena_363705）；Zebra 很小且 ac 在其上 3 个 seed 中有 2 个训练失败。12-08 报告确认去掉重复行后所有汇总结论不变，有 4 个单任务结论翻转。
- **核心的几何性质。** 审计（2026-12-03）发现：带掩码的模型约 3% 的查询对真实类别的概率为零，并留下一些从未被检索到的案例；全案例模型保留约 20% 的负特征权重，并有零距离塌缩邻居（12–17% 的回归查询）。学得距离不对称：\( \max\lvert D - D^\top \rvert \) 最大达 219（tabarena_363693）。这些性质限制了"距离即相似度"的读法。acft 修正了大部分（负权重更少 25/29、非对称更小 29/29、三角违反更少 26/29），但与 ac 精度持平，且两者点名的前 1 个案例重叠只有 0.038–0.671。
- **未核实的修复。** 审计加入了一个"回归目标形状修复"（12-08 报告第 100 行），状态记录称之为"共享核心的目标形状错误"；其机制、受影响的研究和修复提交未核实，引用任何早于修复的回归数字前需要先核实。
- **不可重算的旧线。** Heuzi 的适配线（retrieved-only pair RF 把回归 RMSE 从 0.348690 降到 0.314232，7/7 数据集）是在测试均值上选的赢家（验证选择为 0.317036），分类收益主要来自 Zebra，33% 的修正方向错误，原始运行只在他的 Windows 机器上。
- **保留与修订的证据弱。** 11 月的结果：压缩从未超过完整记忆；回归偏置策略在保留 10–50% 时在 11 个任务中的 8–10 个上优于随机；energy_compress 在保留 20% 时优于 provenance_only；\( Q \) 主要反映曝光度（14/18 个任务上 Spearman\( (Q, A) \ge 0.9 \)）；模拟审阅者修订的标记精度为 0.824，但没有精度提升；MCB、EMA 和同步惩罚没有收益。

### 5.8 待 owner 决定的事项

| # | 决定 | 选项 | 各选项的含义 |
|---|---|---|---|
| 1 | 投稿场合 | (a) IJCAI-27（摘要 2027-01-04，全文 2027-01-11，7 页正文 + 2 页参考文献）；(b) ICCBR（9-8 的邮件以它为目标，没有文件记录转向） | (a) 时间紧，需要与 TabPFN v2 等的比较经得起通用 ML 审稿人的检查，开发污染和缺少确认性研究是主要风险；(b) 审稿人更看重 CBR 周期和解释，复用阶段与保留/修订的叙事更有分量，精度门槛相对低 |
| 2 | 主模型 | (a) be；(b) ac + pair-RF；(c) bea | (a) 精度最好，但没有每案例特征权重、没有适配器，全周期 CBR 叙事最弱，且与 ModernNCA + TabM 集成接近；(b) 周期叙事完整、解释度量已有，但 Stage 2 中精度比 be 差约 13%（0.8658）；(c) 有联合适配项，但 Stage 1 中比 be 差（1.0298），回归差 7% |
| 3 | 结果定位 | D1 显著胜出；D2 排名第 1 且非劣；D3 TabPFN 单独报告；以及混合 TabPFN 路线是否算作基于案例 | D1 以当前证据无法达到；D2 需要确定非劣界限和确认性任务；D3 承认 TabPFN 在小数据上的先验优势，主比较对象变为 CatBoost / TabM / ModernNCA；把 TabPFN-on-cases 算作基于案例会削弱"显式投票"的区别点 |
| 4 | 新任务上的确认性研究 | 来源：未用过的 TabArena 任务（约 38 个）、OpenML-CTR23 / CC18、TALENT；数量与预算 | 没有确认性研究，29 个任务上的任何数字都不能称为胜出；约 150–170 个任务才能以 5% 差距显著超过 CatBoost；任务越多，IJCAI-27 时间表越紧 |
| 5 | 取消 3000 行上限（S0-8） | 保持 / 取消 / 只在确认集上取消 | 取消可检验 H4，可能改善相对 TabPFN 的位置，也可能超出 TabPFN v2 的 10,000 行范围；ac 的 \( O(N^2 D) \) 训练代价在大 \( N \) 上很高 |
| 6 | 基线集合与指标 | 是否加入 TabPFN-2.5、RealMLP（以及 TabR、TabICL、DNNR）；准确率还是 log-loss / AUC；是否做 100 次等预算发表配方 HPO | 加入更强的基线会使比较更可信，但可能使位置变差；log-loss 会显露校准差异；发表配方 HPO 按 H7 只会让差距变大或不变 |
| 7 | 叙事（11-30 报告） | S1 分析型论文；S2 pair-forest 方法论文；S3 偏置作为维护信号 | S1 最贴合现有证据（组件分解、协议修正）；S2 需要适配器在强核心上也有作用，目前不成立；S3 依赖保留实验，证据有限 |
| 8 | 核心类型 | 带掩码 / 全案例 | 带掩码的核心有零概率和未达案例问题；全案例核心解释更大但可截断 |
| 9 | seed 数 | 3 / 更多 | 3 个 seed 下单任务结论不可靠；更多 seed 增加时间成本 |
| 10 | MCB | 提及 / 不提及 | MCB 稿件在审；本项目中 MCB 没有收益；提及需与 IU Bloomington 合作者协调 |
| 11 | 十月研究的定性 | 预注册确认性研究（结果为阴性）/ 探索性 | 定为确认性意味着须报告其阴性结论 |
| 12 | 新颖性定位 | 需要 PI 与合作者对齐 | wide/wide2 接近 ModernNCA（诊断报告 §6），新颖性须放在显式投票、复用、协议和解释度量上 |

### 5.9 投稿风险

- **"只是 ModernNCA + TabM"。** 若主模型是 be，审稿人可能认为它是两个已发表方法的组合；需要在相关工作和消融中明确各部件的来源和增量。
- **开发污染与缺少确认性研究。** 没有新任务上的结果，任何"领先"都可以被读作过拟合任务集。
- **基线公平性。** TabPFN 未经同等处理、基线预算弱于发表配方、缺少 TabR / RealMLP / TabPFN-2.5。
- **复用阶段在最强核心上无用。** 若论文主张全周期 CBR，最强模型却不用复用阶段，叙事会自相矛盾。
- **解释度量没有在主模型上测量。** 截断与删除测试只在 F/ac 线上做过。
- **偏置决定被点名案例。** 读者可能质疑"被点名的案例不是最相似的案例"是否仍是 CBR 意义上的解释。
- **数据质量。** 重复行和冲突标签若未在论文中处理，会被审稿人发现。
- **未核实的目标形状修复。** 若早于修复的数字进入论文，可能需要重算。
- **AI 使用披露。** 项目由 AI 代理执行实验；IJCAI-27 的 AI 使用政策要求披露（11-30 状态报告 §1）。
- **时间。** IJCAI-27 全文截止 2027-01-11（四周），摘要截止 2027-01-04（三周）。

### 5.10 下一步实验（按预期价值排序）

标注"需 owner 决定"的项目在决定之前不运行。

1. **新任务上的确认性研究（需 owner 决定：任务来源、数量、预算）。** 冻结主模型、选择规则和基线协议，在未使用过的任务（如约 38 个未用 TabArena 任务）和新 seed 区间上运行。这是把任何数字从探索性变为可引用的唯一途径，价值最高。
2. **对 TabPFN v2 施加 like-for-like 处理，或明确单独报告。** 例如多次随机子采样或多种预处理的 top-5 平均；代价小，直接影响 RQ1 的读法。
3. **在 be / be_rf 上测量解释质量（§4.7 全部度量）。** 不论主模型选哪个，这都是论文的必要内容；也决定复用阶段能否以"把解释压缩到 10 个案例"的理由保留在 be 上。
4. **取消 3000 行上限（S0-8，需 owner 决定）。** 检验 H4，并给出大数据上的位置。
5. **回归小平滑任务的针对性实验。** DNNR 式每邻居梯度修正、分阶段（而非联合）训练的 bea、以及按 \( N \) 和平滑度分组的差距分析；回答 §5.5 的剩余候选。
6. **加强基线（需 owner 决定基线集合）。** TabPFN-2.5、RealMLP、TabR；发表配方的等预算 HPO（P2）。
7. **增加 seed 并做 Holm 检验。** 在确认集上把 seed 数提高到能使单任务标准差明显小于差距的水平。
8. **每案例部件在 be 上的回归测试。** 把 glocal 特征权重或 glocal_fix 加回 be，检验它们在强核心上是否仍无贡献；若有贡献，主模型的可解释性叙事会更完整。
9. **核实目标形状修复。** 找到修复提交，列出受影响的研究，决定是否重算。

---

## 6. 参考文献

条目后的"待核实"表示该项信息在文献图中未经确认，引用前需要核对。

**A. CBR 基础**

- Aamodt, A., Plaza, E. (1994). Case-Based Reasoning: Foundational Issues, Methodological Variations, and System Approaches. *AI Communications* 7(1):39–59. DOI 10.3233/AIC-1994-7104. https://www.doi.org/10.3233/AIC-1994-7104
- Aha, D. W., Kibler, D., Albert, M. K. (1991). Instance-Based Learning Algorithms. *Machine Learning* 6:37–66. DOI 10.1007/BF00153759.
- Bonzano, A., Cunningham, P., Smyth, B. (1997). Using Introspective Learning to Improve Retrieval in CBR: A Case Study in Air Traffic Control. *ICCBR 1997*, LNCS 1266, pp. 291–302. DOI 10.1007/3-540-63233-6_500.
- Cover, T., Hart, P. (1967). Nearest Neighbor Pattern Classification. *IEEE Transactions on Information Theory* 13(1):21–27. DOI 10.1109/TIT.1967.1053964.
- Leake, D. B., Kinley, A., Wilson, D. C. (1997). Learning to Integrate Multiple Knowledge Sources for Case-Based Reasoning. *IJCAI 1997*, pp. 246–250. https://ijcai.org/proceedings/1997/37
- Mathisen, B. M., Aamodt, A., Bach, K., Langseth, H. (2020). Learning Similarity Measures from Data. *Progress in Artificial Intelligence* 9(2):129–143. DOI 10.1007/s13748-019-00201-2.
- Ricci, F., Avesani, P. (1995). Learning a Local Similarity Metric for Case-Based Reasoning. *ICCBR 1995*, LNCS 1010.（页码待核实。）
- Richter, M. M. (1995). The Knowledge Contained in Similarity Measures. Invited talk, *ICCBR-95*, Sesimbra, Portugal.
- Richter, M. M., Aamodt, A. (2005). Case-Based Reasoning Foundations. *The Knowledge Engineering Review* 20(3):203–207.
- Richter, M. M., Weber, R. O. (2013). *Case-Based Reasoning: A Textbook*. Springer. DOI 10.1007/978-3-642-40167-1.（含知识容器一章。）
- Stahl, A., Gabel, T. (2003). Using Evolution Programs to Learn Local Similarity Measures. *ICCBR 2003*, pp. 537–551. DOI 10.1007/3-540-45006-8_41.
- Wettschereck, D., Aha, D. W., Mohri, T. (1997). A Review and Empirical Evaluation of Feature Weighting Methods for a Class of Lazy Learning Algorithms. *Artificial Intelligence Review* 11:273–314. DOI 10.1023/A:1006593614256.

**B. 案例适配学习**

- Craw, S., Wiratunga, N., Rowe, R. C. (2006). Learning Adaptation Knowledge to Improve Case-Based Reasoning. *Artificial Intelligence* 170(16–17):1175–1192. DOI 10.1016/j.artint.2006.09.001.
- Hanney, K., Keane, M. T. (1996). Learning Adaptation Rules from a Case-Base. *EWCBR 1996*, LNCS 1168, pp. 179–192. DOI 10.1007/BFb0020610.
- Jalali, V., Leake, D. (2013). Extending Case Adaptation with Automatically-Generated Ensembles of Adaptation Rules. *ICCBR 2013*, LNCS 7969, pp. 188–202. DOI 10.1007/978-3-642-39056-2_14.
- Jalali, V., Leake, D. (2016). Enhancing Case-Based Regression with Automatically-Generated Ensembles of Adaptations. *Journal of Intelligent Information Systems* 46(2):237–258. DOI 10.1007/s10844-015-0377-0.
- Jalali, V., Leake, D. (2017). EAC 的期刊版本，*AI Communications* 30(3–4):193–205.（题目及是否为 EAC 的期刊版本待核实。）
- Jalali, V., Leake, D., Forouzandehmehr, N. (2017). Learning and Applying Case Adaptation Rules for Classification: An Ensemble Approach. *IJCAI 2017*（Sister Conferences Best Papers track）, pp. 4874–4878. DOI 10.24963/ijcai.2017/685.
- Leake, D., Ye, X. (2021). Harmonizing Case Retrieval and Adaptation with Alternating Optimization. *ICCBR 2021*, LNCS 12877, pp. 125–139. DOI 10.1007/978-3-030-86957-1_9.
- Leake, D., Ye, X., Crandall, D. (2021). Supporting Case-Based Reasoning with Neural Networks: An Illustration for Case Adaptation. *AAAI Spring Symposium (AAAI-MAKE) 2021*. https://iucvl.github.io/paperhtmls/supportingcbr2021make.html
- Liao, C., Liu, A., Chao, Y. (2018). A Machine Learning Approach to Case Adaptation. *2018 IEEE First International Conference on Artificial Intelligence and Knowledge Engineering (AIKE)*, pp. 106–109. DOI 10.1109/AIKE.2018.00023.（原文尚未打开，作者列表依据二手引用；投稿前下载全文核对。）
- McSherry, D. (1998). An Adaptation Heuristic for Case-Based Estimation. *EWCBR 1998*, LNCS 1488, pp. 184–195. DOI 10.1007/BFb0056332.
- Patterson, D., Rooney, N., Galushka, M. (2002). A Regression Based Adaptation Strategy for Case-Based Reasoning. *AAAI 2002*, pp. 87–92. https://mlanthology.org/aaai/2002/patterson2002aaai-regression
- Smyth, B., Keane, M. T. (1998). Adaptation-Guided Retrieval: Questioning the Similarity Assumption in Reasoning. *Artificial Intelligence* 102(2):249–293. DOI 10.1016/S0004-3702(98)00059-9.
- Ye, X., Leake, D., Jalali, V., Crandall, D. J. (2021a). Learning Adaptations for Case-Based Classification: A Neural Network Approach. *ICCBR 2021*, LNCS 12877. DOI 10.1007/978-3-030-86957-1_19.
- Ye, X., Zhao, Z., Leake, D., Wang, X., Crandall, D. (2021b). Applying the Case Difference Heuristic to Learn Adaptations from Deep Network Features. *IJCAI-21 Workshop on Deep Learning, Case-Based Reasoning, and AutoML: Present and Future Synergies*. arXiv 2107.07095. https://arxiv.org/abs/2107.07095
- Ye, X., Leake, D., Crandall, D. (2022). Case Adaptation with Neural Networks: Capabilities and Limitations. *ICCBR 2022*, LNCS 13405, pp. 143–158. DOI 10.1007/978-3-031-14923-8_10.

**C. 神经 CBR 与基于案例的解释**

- Chen, C., Li, O., Tao, C., Barnett, A. J., Su, J., Rudin, C. (2019). This Looks Like That: Deep Learning for Interpretable Image Recognition. *NeurIPS 2019*. arXiv 1806.10574.
- Keane, M. T., Kenny, E. M. (2019). How Case-Based Reasoning Explains Neural Networks: A Theoretical Analysis of XAI Using Post-Hoc Explanation-by-Example from a Survey of ANN-CBR Twin-Systems. *ICCBR 2019*, LNCS 11680, pp. 155–171. DOI 10.1007/978-3-030-29249-2_11.
- Kenny, E. M., Keane, M. T. (2019). Twin-Systems to Explain Artificial Neural Networks using Case-Based Reasoning: Comparative Tests of Feature-Weighting Methods in ANN-CBR Twins for XAI. *IJCAI 2019*, pp. 2708–2715. DOI 10.24963/ijcai.2019/376.
- Leake, D., Crandall, D. (2020). On Bringing Case-Based Reasoning Methodology to Deep Learning. *ICCBR 2020*, LNCS 12311. DOI 10.1007/978-3-030-58342-2_22.
- Leake, D., Wilkerson, Z., Ye, X., Crandall, D. J. (2023). Enhancing Case-Based Reasoning with Neural Networks. In *Compendium of Neurosymbolic Artificial Intelligence*, Frontiers in AI and Applications vol. 369, IOS Press, pp. 387–409.
- Li, O., Liu, H., Chen, C., Rudin, C. (2018). Deep Learning for Case-Based Reasoning through Prototypes: A Neural Network that Explains Its Predictions. *AAAI 2018*, pp. 3530–3537. DOI 10.1609/aaai.v32i1.11771.
- Papernot, N., McDaniel, P. (2018). Deep k-Nearest Neighbors: Towards Confident, Interpretable and Robust Deep Learning. arXiv 1803.04765.
- Ye, X., Leake, D., Wang, Y., Zhao, Z., Crandall, D. (2024). Towards Network Implementation of CBR: Case Study of a Neural Network K-NN Algorithm. *ICCBR 2024*, LNCS 14775, pp. 354–370. DOI 10.1007/978-3-031-63646-2_23.
- Ye, X., Leake, D., Wang, Y., Crandall, D. (2025). Run Like a Neural Network, Explain Like k-Nearest Neighbor. *IJCAI 2025*, pp. 6857–6865. DOI 10.24963/ijcai.2025/763.
- Ye, X., Wang, Y., Leake, D., Crandall, D., Abhieyighan, G., McGowan, M. (2026). NN-kNN for Regression: Accurate Prediction from Interpretable Retrieval. *IJCAI 2026*, pp. 826–834. DOI 10.24963/ijcai.2026/93.

**D. 基于检索的深度表格模型**

- Goldberger, J., Roweis, S., Hinton, G., Salakhutdinov, R. (2004). Neighbourhood Components Analysis. *NIPS 2004*, pp. 513–520.
- Gorishniy, Y., Rubachev, I., Kartashev, N., Shlenskii, D., Kotelnikov, A., Babenko, A. (2024). TabR: Tabular Deep Learning Meets Nearest Neighbors. *ICLR 2024*. arXiv 2307.14338.
- Kossen, J., Band, N., Lyle, C., Gomez, A. N., Rainforth, T., Gal, Y. (2021). Self-Attention Between Datapoints: Going Beyond Individual Input-Output Pairs in Deep Learning. *NeurIPS 2021*. arXiv 2106.02584.
- Nadaraya, E. A. (1964). On Estimating Regression. *Theory of Probability and Its Applications* 9(1):141–142. DOI 10.1137/1109020.
- Plötz, T., Roth, S. (2018). Neural Nearest Neighbors Networks. *NeurIPS 2018*. arXiv 1810.12575.
- Salakhutdinov, R., Hinton, G. (2007). Learning a Nonlinear Embedding by Preserving Class Neighbourhood Structure. *AISTATS 2007*, PMLR 2:412–419.
- Schäfl, B., Gruber, L., Bitto-Nemling, A., Hochreiter, S. (2022). Hopular: Modern Hopfield Networks for Tabular Data. arXiv preprint 2206.00664.
- Somepalli, G., Goldblum, M., Schwarzschild, A., Bruss, C. B., Goldstein, T. (2021). SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training. arXiv preprint 2106.01342.
- Tsai, Y.-H. H., Bai, S., Yamada, M., Morency, L.-P., Salakhutdinov, R. (2019). Transformer Dissection: An Unified Understanding for Transformer's Attention via the Lens of Kernel. *EMNLP-IJCNLP 2019*, pp. 4344–4353. DOI 10.18653/v1/D19-1443.
- Watson, G. S. (1964). Smooth Regression Analysis. *Sankhyā A* 26(4):359–372.
- Weinberger, K. Q., Tesauro, G. (2007). Metric Learning for Kernel Regression. *AISTATS 2007*, PMLR 2:612–619.
- Ye, H.-J., Yin, H.-H., Zhan, D.-C., Chao, W.-L. (2025). Revisiting Nearest Neighbor for Tabular Data: A Deep Tabular Baseline Two Decades Later. *ICLR 2025*. arXiv 2407.03257.

**E. 表格 SOTA 基线与基准**

- Erickson, N., Purucker, L., Tschalzev, A., Holzmüller, D., Desai, P., Salinas, D., Hutter, F. (2025). TabArena: A Living Benchmark for Machine Learning on Tabular Data. *NeurIPS 2025 Datasets and Benchmarks*. arXiv 2506.16791.
- Gorishniy, Y., Rubachev, I., Babenko, A. (2022). On Embeddings for Numerical Features in Tabular Deep Learning. *NeurIPS 2022*. arXiv 2203.05556.
- Gorishniy, Y., Kotelnikov, A., Babenko, A. (2025). TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling. *ICLR 2025*. arXiv 2410.24210.
- Grinsztajn, L., Oyallon, E., Varoquaux, G. (2022). Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data? *NeurIPS 2022 Datasets and Benchmarks*. arXiv 2207.08815.
- Hollmann, N., Müller, S., Eggensperger, K., Hutter, F. (2023). TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second. *ICLR 2023*. arXiv 2207.01848.
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., Hutter, F. (2025). Accurate Predictions on Small Data with a Tabular Foundation Model. *Nature* 637:319–326. DOI 10.1038/s41586-024-08328-6.
- Holzmüller, D., Grinsztajn, L., Steinwart, I. (2024). Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data. *NeurIPS 2024*. arXiv 2407.04491.
- McElfresh, D., et al. (2023). When Do Neural Nets Outperform Boosted Trees on Tabular Data? *NeurIPS 2023 Datasets and Benchmarks*. arXiv 2305.02997.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). CatBoost: Unbiased Boosting with Categorical Features. *NeurIPS 2018*, pp. 6638–6648. arXiv 1706.09516.
- Qu, J., Holzmüller, D., Varoquaux, G., Le Morvan, M. (2025). TabICL: A Tabular Foundation Model for In-Context Learning on Large Data. *ICML 2025*, PMLR 267:50817–50847. arXiv 2502.05564.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data. *NeurIPS 2021*. arXiv 2106.11959.
- Liu, S.-Y., Cai, H.-R., Zhou, Q.-L., Ye, H.-J. (2024). TALENT: A Tabular Analytics and Learning Toolbox. arXiv 2407.04057.
- Ma, J., Thomas, V., Hosseinzadeh, R., Kamkari, H., Labach, A., Cresswell, J. C., Golestan, K., Yu, G., Volkovs, M., Caterini, A. L. (2025). TabDPT: Scaling Tabular Foundation Models on Real Data. *NeurIPS 2025*. arXiv 2410.18164.
- Thomas, V., Ma, J., Hosseinzadeh, R., Golestan, K., Yu, G., Volkovs, M., Caterini, A. (2024). Retrieval & Fine-Tuning for In-Context Tabular Models. *NeurIPS 2024*. arXiv 2406.05207.
- Wen, Y., Tran, D., Ba, J. (2020). BatchEnsemble: An Alternative Approach to Efficient Ensemble and Lifelong Learning. *ICLR 2020*. arXiv 2002.06715.
- Ye, H.-J., Liu, S.-Y., Cai, H.-R., Zhou, Q.-L., Zhan, D.-C. (2024). A Closer Look at Deep Learning Methods on Tabular Datasets. arXiv 2407.00956.

**F. 局部回归**

- Atkeson, C. G., Moore, A. W., Schaal, S. (1997). Locally Weighted Learning. *Artificial Intelligence Review* 11:11–73. DOI 10.1023/A:1006559212014.
- Cleveland, W. S. (1979). Robust Locally Weighted Regression and Smoothing Scatterplots. *Journal of the American Statistical Association* 74:829–836.（只见于 Atkeson et al. 的参考文献，待核实。）
- Nader, Y., Sixt, L., Landgraf, T. (2022). DNNR: Differential Nearest Neighbors Regression. *ICML 2022*, PMLR 162:16296–16317. arXiv 2205.08434.

**G. 案例库维护**

- Smyth, B., Keane, M. T. (1995). Remembering to Forget: A Competence-Preserving Case Deletion Policy for Case-Based Reasoning Systems. *IJCAI 1995*, pp. 377–382.
- Smyth, B., McKenna, E. (2001). Competence Models and the Maintenance Problem. *Computational Intelligence* 17(2):235–249.
- Wilson, D. R., Martinez, T. R. (2000). Reduction Techniques for Instance-Based Learning Algorithms. *Machine Learning* 38(3):257–286.

**H. 基于案例的解释与解释评估**

- Cunningham, P., Doyle, D., Loughrey, J. (2003). An Evaluation of the Usefulness of Case-Based Explanation. *ICCBR 2003*, LNCS 2689, pp. 122–130.
- DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., Wallace, B. C. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. *ACL 2020*, pp. 4443–4458.
- Doyle, D., Cunningham, P., Bridge, D., Rahman, Y. (2004). Explanation Oriented Retrieval. *ECCBR 2004*, LNCS 3155, pp. 157–168.
- Hooker, S., Erhan, D., Kindermans, P.-J., Kim, B. (2019). A Benchmark for Interpretability Methods in Deep Neural Networks. *NeurIPS 2019*.
- Jain, S., Wallace, B. C. (2019). Attention is not Explanation. *NAACL 2019*, pp. 3543–3556.
- Nugent, C., Cunningham, P. (2005). A Case-Based Explanation System for Black-Box Systems. *Artificial Intelligence Review* 24(2):163–178.
- Rudin, C. (2019). Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead. *Nature Machine Intelligence* 1(5):206–215.
- Sørmo, F., Cassens, J., Aamodt, A. (2005). Explanation in Case-Based Reasoning: Perspectives and Goals. *Artificial Intelligence Review* 24(2):109–143.

**I. 集成选择与统计比较**

- Caruana, R., Niculescu-Mizil, A., Crew, G., Ksikes, A. (2004). Ensemble Selection from Libraries of Models. *ICML 2004*.
- Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning Research* 7:1–30.
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics* 6(2):65–70.

**本文引用的项目内文件**

- `neural-cbr/docs/t1_spec/T1_FULL_CYCLE_IMPLEMENTATION_PLAN.md`、`T1_COMPLETE_HANDOFF_README.md`、`supporting/T1_PRIOR_RESULTS.md`
- `neural-cbr/configs/t1/sota_gap_20261213/DECLARATION.md`
- `neural-cbr/results/t1/sota_gap_20261213_r760/summary.md`、`stage1/summary.md`、`stage2/summary.md`
- `neural-cbr/reports/NEURAL_CBR_REPORT_2026-12-08.md`
- `reports/2026-11-30-neural-cbr-ijcai27-status.md`、`reports/2026-12-13-nnknn-vs-sota-diagnosis.md`（hub 侧）
- 代码：`model/t1/allcase_fix.py`、`allcase_hyg.py`、`nnknn_wide.py`、`nnknn_wide2.py`、`allcase_pair_adapter.py`、`pairwise_training.py`、`pairwise_adaptation.py`、`data.py`；`model/common/core.py`；`tools/t1_sota_stage1.py`、`t1_sota_stage2.py`、`t1_pair_random_forest.py`、`t1_allcase_pair_rf.py`、`t1_grid_search.py`、`t1_pair_gate.py`
