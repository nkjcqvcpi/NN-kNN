# Case-based CDH with two NN-kNN tiers

The first NN-kNN retrieves solved cases. The second NN-kNN retrieves examples of how a solution changed when one solved problem changed into another. It uses those examples to correct each retrieved solution. This implements a case difference heuristic (CDH) with a searchable memory of past adaptations. The second tier returns a correction directly, so the process ends after two tiers.

## What the two tiers store

The first case base stores a problem and its solution. An example from the second case base is an **ordered pair** of solved training cases, from source $s$ to destination $d$. Its search key is the signed problem difference $z_d-z_s$, where $z$ is the first tier's feature representation. Its stored value is the signed solution difference $y_d-y_s$. Reversing the pair reverses both differences.

We build the pair bank from high-scoring training neighbors and include the reverse of each stored pair. We also tested adding randomly sampled training pairs. Choosing a few neighbors at this step controls how many pairs we store. At prediction time, both NN-kNNs apply softmax over **all eligible cases** with `pre_topk_mask=False`.

## How a prediction is made

1. The first NN-kNN scores the solved cases for a query $q$. Each eligible case $a$ acts as an anchor, with first-tier weight $w_a(q)$.
2. For each anchor, the second NN-kNN searches its pair bank with $z_q-z_a$. It gives higher weight to stored pairs whose problem difference matches that change. The newer variants can also include the pair midpoint in the search key. This helps distinguish similar changes that occur in different parts of feature space.
3. The second tier forms a correction $\widehat{\Delta y}_a$ by averaging the retrieved solution differences with the pair weights. The first-tier weights then combine the corrected anchor predictions.

$$
\hat y(q)=\sum_a w_a(q)\bigl(y_a + \alpha\,\widehat{\Delta y}_a\bigr).
$$

The prediction trace records each anchor's weight and the identities and weights of the pairs that contributed to its correction.

In **regression**, the stored differences are numeric. If an anchor's target is 10 and two adaptation pairs receive weights 0.75 and 0.25 for differences of +2 and +4, the estimate for that anchor becomes 12.5 at full correction.

In **classification**, the stored differences are between one-hot class vectors. A pair can adapt an anchor when its source class matches the anchor's class. Adding the pair's difference then transfers mass from the anchor class to the pair's destination class. Averaging those transfers produces a class distribution. If an anchor has no eligible pairs, it contributes its original prediction.

For supervised adapter training, we exclude a query's own case from first-tier retrieval and exclude any pair that contains a query from the current minibatch. Validation and test queries use pairs built from the training split.

## Sharing weights and choosing the correction

- **Fixed** scores pairs with unweighted Euclidean distance. The later experiments also tried scaling features using the frozen first tier's learned weights.
- **Shared** reuses the first tier's frozen global feature weights. Each adaptation pair learns its own bias and local distance weights.
- **Independent** starts with a copy of the same global weights and trains that copy along with the adaptation pairs' biases and local distance weights.

The **full-correction** variant sets $\alpha=1$. The **calibrated** variant lets validation choose one correction strength from 0, 0.25, 0.5, 0.75, and 1 for each split. The **local-linear** regression variant uses the second tier's pair weights to fit a local ridge model of the target difference at each anchor. These experiments freeze the first tier while fitting or selecting the second tier. Jointly training shared weights is an open question.

## Early results

We evaluated eight datasets on three splits each. The table shows test error or RMSE averaged over the three splits. NN-CDH and the pairwise random forest (RF) were refitted on the same frozen full-softmax retriever used by case-based CDH.

| Dataset | Retrieval only | NN-CDH | Pairwise RF | Case-based CDH, calibrated |
| --- | ---: | ---: | ---: | ---: |
| Yacht RMSE | 0.0903 | 0.0917 | 0.1860 | 0.0699 |
| Diabetes RMSE | 0.7367 | 0.7412 | 0.7474 | 0.7390 |
| Iris error | 6.67% | 6.67% | 6.67% | 5.56% |
| Zebra Special error | 39.39% | 40.91% | 0.00% | 5.30% |

Yacht and Iris improved over retrieval alone and both refitted adapters. On Diabetes, retrieval alone had the lowest RMSE. The pairwise RF led on Zebra Special, where case-based CDH substantially improved over retrieval. On Wine, Balance Scale, Body Fat, and Energy Efficiency, at least one refitted adapter matched or beat case-based CDH. The strongest archived RF still scored better on Yacht and Zebra Special, at 0.0506 RMSE and 1.52% error, respectively. The results are exploratory and use previously studied splits.

[Full experiment comparison](CASE_BASED_CDH_PILOT_2026-12-05.md) · [Implementation](../model/t1/case_based_cdh.py)
