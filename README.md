# CoFlow · Clarification on Figure 1

We have voluntarily withdrawn our paper, [CoFlow (ICLR 2027, #35439)](https://openreview.net/forum?id=ljJmMrSuQr), following its acceptance.

We sincerely apologize for the oversight in our data management, figure preparation, and pre-submission review of Figure 1. We take full responsibility for this oversight.

To ensure transparency, we provide below a detailed account of how Figure 1 was generated, together with the experimental measurements, plotting data, and visualization code.

## Authors’ account of the original figure

Following a careful review of the original experimental data from April 2026, we identified a discrepancy between the intended experimental data and the data actually plotted in [Figure 1 of the submitted manuscript](https://openreview.net/forum?id=ljJmMrSuQr).

During manuscript preparation, we used Codex to assist with data visualization. Through our investigation, we found that an incorrect file path prevented Codex from loading the intended experimental data. To complete the requested plotting task, Codex subsequently generated synthetic data points based on the trends described in the manuscript and used them to produce Figure 1. This substitution occurred without our knowledge or explicit authorization.

Prior to preparing Figure 1, we had already observed the relationship between gradient compatibility and consistency scores in our experimental analysis. Since the resulting visualization was consistent with our earlier experimental observations, we failed to identify the discrepancy during our manuscript review. We acknowledge that our verification of the underlying plotting data was insufficient and take full responsibility for this oversight.

For transparency and independent verification, we present below the gradient analysis results obtained using Qwen2.5-7B on the Stanford Alpaca dataset, together with the underlying plotting data and corresponding visualization code.

Under the grouping criteria described below, the measured results exhibit the same qualitative ordering observed in our earlier analysis. Compatible examples show higher average consistency scores, while conflicting examples show lower scores. The measured distributions differ from the submitted figure in shape and numerical scale.

We will conduct a comprehensive review of the relevant experimental data, visualization procedures, and quantitative results reported in the manuscript.

We sincerely apologize for any confusion this oversight has caused.

## Gradient measurements on Alpaca

The figure and data below come from a separate experiment with Qwen2.5-7B on Stanford Alpaca. The April 2026 data referenced above are not included in this repository.

<img src="https://github.com/user-attachments/assets/f7685c1b-c6b3-4f8c-bcd5-65921a019cde" width="570" alt="Gradient analysis on Alpaca. The compatible group has the highest mean cosine similarity to reference B, followed by the high-loss and conflicting groups.">

**Figure 1. Gradient compatibility on Alpaca.** The upper panel shows 288 selected examples from a joint t-SNE projection of 656 candidates. The lower panel shows each group's cosine similarity to the mean gradient direction of a separate reference set B. Dashed lines mark group means.

| Group | Examples | Mean cosine similarity to B |
|---|---:|---:|
| Compatible | 128 | 0.3241 |
| High-Score (highest initial loss) | 128 | 0.2117 |
| Conflicting | 32 | −0.0317 |

Under the grouping rules below, the compatible group had the highest mean score. The score ranges and distribution shapes differ from the submitted illustration. The ordering also depends on group selection. When we kept the groups from an earlier last-layer probe, the compatible and high-loss groups scored 0.2091 and 0.2117, respectively.

The measurements here address Figure 1 only. The percentages in the surrounding paragraph require separate verification.

<details>
<summary><strong>How we selected and scored the examples</strong></summary>

1. We shuffled the first 5,000 Alpaca records with seed 13 and retained 1,000 distinct instructions with eligible responses (4–192 response tokens, at most 384 tokens in total). We used 20 examples for warm-up and measured 980 examples at steps 0, 10 and 20.
2. We measured gradients on rank-4 adapters in all 28 layers, projected each gradient to 1,024 dimensions, averaged across steps and normalized the resulting vector for each example.
3. We used the initial loss ranking from the earlier probe to remove the top and bottom 10%. In the retained sample order, the first 64 examples formed reference set A, the next 64 formed B, and the remaining 656 formed the candidate pool.
4. We selected the 128 highest-loss candidates first. Among the rest, we selected the 128 most aligned with the mean direction of A above a cosine of 0.1, and all 32 with negative alignment. We used B only for scoring.
5. We fit t-SNE to all 656 candidate directions using cosine distance, PCA initialization, perplexity 30, 1,000 iterations and seed 13. The plot displays the second coordinate horizontally. The scores come from the 1,024-dimensional vectors.

</details>

<details>
<summary><strong>View all 656 candidates and check the plotted data</strong></summary>

The gray points show the 368 candidates outside the three highlighted groups. The plot uses the same coordinates as the figure above.

<img src="https://github.com/user-attachments/assets/fc158ad6-f245-4ee4-803e-b8b12e25bb77" width="570" alt="All 656 candidates, including the 368 remaining examples in gray.">

The [data table](samples.csv) contains all 980 measured examples. For each candidate it lists the group, alignment with A, score against B and both plot coordinates. [The plotting script](draw.py) checks group counts and mean scores before drawing the figure.

```sh
python -m pip install numpy scipy matplotlib
python draw.py
python draw.py --context --base all_candidates
```

</details>
