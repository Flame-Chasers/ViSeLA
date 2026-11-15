<p align="center">
  <img src="assets/award_banner.svg" width="100%" alt="ViSeLA: Vision-Grounded Semantic Learning and Alignment for Scalable Multilingual Text-Based Person Retrieval — ACM Multimedia 2026 Oral Presentation and Outstanding Paper Award">
</p>

<p align="center">
  <a href="https://flame-chasers.github.io/ViSeLA/"><img src="https://img.shields.io/badge/ACM_MM_2026-Outstanding_Paper_Award-C59B27?labelColor=8B1E2F" alt="ACM MM 2026 | Outstanding Paper Award"></a>
  <a href="https://arxiv.org/abs/2611.15328v1"><img src="https://img.shields.io/badge/arXiv-2611.15328-B31B1B" alt="arXiv 2611.15328"></a>
  <a href="https://doi.org/10.1145/3767308.3836472"><img src="https://img.shields.io/badge/ACM-DOI-005A9C" alt="ACM DOI"></a>
  <a href="https://flame-chasers.github.io/ViSeLA/"><img src="https://img.shields.io/badge/Project-Page-466675" alt="Project Page"></a>
  <a href="https://github.com/Flame-Chasers/ViSeLA/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-555555" alt="Release v1.0.0"></a>
  <a href="https://huggingface.co/datasets/linda23153/MultiPedes"><img src="https://img.shields.io/badge/%F0%9F%A4%97_MultiPedes-10M-FFD21E?labelColor=5B462C" alt="🤗 MultiPedes (10M)"></a>
  <a href="#hugging-face-hub"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Models_%26_Benchmarks-FFD21E?labelColor=5B462C" alt="🤗 Models &amp; Benchmarks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-555555" alt="MIT License"></a>
  <a href="https://github.com/Flame-Chasers/ViSeLA/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-CPU_Tests-466675" alt="CI | CPU Tests"></a>
</p>

<p align="center">
  Xinyu Zhou<sup>a</sup> · Fan Li<sup>a</sup> · Shasha Chen<sup>a</sup> · Min Cao<sup>a,*</sup> · Ahtamjan Ahmat<sup>b</sup> · Qiaoming Zhu<sup>a</sup> · Mang Ye<sup>c</sup>
</p>

<p align="center">
  <sup>a</sup>Soochow University, Suzhou, China<br>
  <sup>b</sup>The Xinjiang Technical Institute of Physics &amp; Chemistry, Chinese Academy of Sciences, Xinjiang, China<br>
  <sup>c</sup>Wuhan University, Wuhan, China<br>
  <sup>*</sup>Corresponding author: <a href="mailto:mcao@suda.edu.cn">mcao@suda.edu.cn</a>
</p>

<p align="center">
  <a href="#key-highlights">Highlights</a> ·
  <a href="#method">Method</a> ·
  <a href="#multipedes">MultiPedes</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#datasets-and-checkpoints">Downloads</a> ·
  <a href="#training-and-evaluation">Training</a> ·
  <a href="#citation">Citation</a>
</p>

**Official PyTorch implementation of ViSeLA**, an ACM Multimedia 2026 **Oral Presentation & Outstanding Paper Award** paper. Retrieve person images with descriptions in **English, Chinese, French, and German**, powered by semantic-aware experts and vision-grounded alignment.

## News

- **ACM MM 2026:** ViSeLA received the **Outstanding Paper Award** and was presented as an **Oral** paper.
- **2026-11-11:** Released [v1.0.0](https://github.com/Flame-Chasers/ViSeLA/releases/tag/v1.0.0) with code, MultiPedes annotations, downstream multilingual and code-switch annotations, and model checkpoints. [arXiv:2611.15328v1](https://arxiv.org/abs/2611.15328v1) reports the **10.00M-pair** dataset and the results reproduced below.

## Key Highlights

- **MultiPedes · 10 million multilingual image–text pairs.** A pedestrian-centric pretraining corpus spanning **1.25M images and four languages**, built through consensus-guided filtering and multilingual translation.
- **Se-L · Experts organized by meaning across languages.** A semantic-aware router directs text tokens to specialized experts, allowing equivalent concepts in different languages to share expert knowledge.
- **Vi-A · Fine-grained alignment grounded in vision.** A shared semantic probe extracts corresponding visual and textual cues; images serve as common anchors for aligning multilingual descriptions.

### At a Glance

**State-of-the-art R@1 in both multilingual and English-only retrieval.** With MultiPedes pretraining, ViSeLA achieves the best multilingual average R@1 and English-only R@1 among the methods compared in the corresponding [paper tables](https://arxiv.org/html/2611.15328v1#S5.SS2).

| Benchmark family | Multilingual Avg R@1 · Table 2 | English-only R@1 · Table 3 |
| :--- | ---: | ---: |
| CUHK-PEDES | **77.94%** | **79.42%** |
| ICFG-PEDES | **69.66%** | **70.53%** |
| UFineBench | **91.52%** | **91.65%** |

Multilingual averages cover EN / ZH / FR / DE on the `(M)` benchmarks. English-only results use the separate English-only training setting. See [Results](#results) for every metric and pretraining group, and [Released checkpoints](#released-checkpoints) for the available weights and their training setups.

<p align="center">
  <img src="assets/fig1_teaser.png" alt="Figure 1: multilingual person retrieval and comparison of alignment paradigms" width="760">
</p>
<p align="center"><em>Figure 1. Multilingual person retrieval with semantic-aware learning and vision-grounded alignment.</em></p>

## Method

<p align="center">
  <img src="assets/fig4_framework.png" alt="Figure 4: ViSeLA framework, semantic-aware multilingual learning, and vision-grounded cross-modal alignment" width="100%">
</p>
<p align="center"><em>Figure 4. ViSeLA combines semantic-aware multilingual learning (Se-L) with vision-grounded cross-modal alignment (Vi-A).</em></p>

ViSeLA builds on X²-VLM with a 12-layer image encoder, a 12-layer text encoder, and a 6-layer multimodal interaction encoder. The released configurations use BEiT-2 and XLM-RoBERTa, with a semantic-aware MoE at the 12th text layer.

- **Semantic-aware multilingual learning (Se-L):** A semantic probe routes text tokens to specialized experts according to their semantic content. Tokens expressing similar concepts in different languages can share experts. Each token activates the smallest expert set whose cumulative attention reaches the routing threshold.
- **Vision-grounded cross-modal alignment (Vi-A):** Shared learnable queries extract corresponding visual and textual features. Their cosine similarities are aggregated with LogSumExp for fine-grained contrastive learning. Multilingual captions align to the same image as a shared semantic anchor.

Training combines global and fine-grained normalized image–text contrastive losses, masked language modeling, and image–text matching. At inference, the dual encoders score the gallery, then the multimodal encoder reranks the highest-scoring candidates.

## MultiPedes

MultiPedes contains 10.00M image–text pairs from 1.25M images, covering English, Chinese, French, and German. Its construction follows the two stages in [§3.1 of the paper](https://arxiv.org/html/2611.15328v1#S3.SS1).

<p align="center">
  <img src="assets/fig2_multipedes_pipeline.png" alt="Figure 2: consensus-guided filtering followed by multilingual text translation" width="100%">
</p>
<p align="center"><em>Figure 2. MultiPedes construction: consensus-guided data curation followed by multilingual translation.</em></p>

1. **Curate English image–text pairs.** Domain-specific evaluators independently score each pair. A pair is retained with at least two positive votes and a mean score above the positive threshold, or discarded with at least two negative votes and a mean score below the negative threshold. Ambiguous pairs receive a secondary VQA check; pairs receiving a “yes” response are retained. This produces 2.5M English image–text pairs.
2. **Translate the retained descriptions.** For each translation, a model is randomly selected from multiple translation models to produce Chinese, French, and German descriptions. The translation preserves clothing, colors, accessories, descriptive order, and logical structure. The pipeline applies no additional post-translation filtering.

### Dataset comparison (Table 1)

**Bold** numeric values mark column maxima, including ties.

| Dataset | # Images | # Texts | Avg. Len | Language | TTR | CLIPScore |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| LUPerson-T | 1.30M | 1.30M | 27.39 | En | **0.88** | 0.22 |
| LUPerson-M | 1.00M | 4.00M | 28.61 | En | 0.80 | 0.36 |
| HAM-PEDES | 1.00M | 2.00M | 26.30 | En | 0.80 | 0.40 |
| SynTBPR | 1.63M | 6.62M | 34.10 | En | 0.81 | **0.43** |
| WebPerson | **5M** | **10M** | 23.34 | En | 0.81 | 0.40 |
| **MultiPedes** | 1.25M | **10.00M** | **38.11** | En, ZH, Fr, De | 0.87 | 0.40 |

<p align="center">
  <img src="assets/fig3_translation_quality.png" alt="Figure 3: translation quality score distributions for MultiPedes and COCO-35L" width="680">
</p>
<p align="center"><em>Figure 3. COMET-Wiki translation quality distributions, averaged over Chinese, French, and German.</em></p>

The paper evaluates textual diversity with TTR, English image–text alignment with CLIPScore, and cross-lingual consistency with reference-free translation quality scores. Figure 3 compares the score distributions of MultiPedes and COCO-35L, averaged over the three target languages.

## Results

The following tables reproduce Tables 2–5 of [arXiv:2611.15328v1](https://arxiv.org/html/2611.15328v1). Retrieval metrics are percentages. “w/o” and “w/” indicate the absence or use of large-scale person-centric pretraining; Bi-IRRA uses LUPerson-M and ViSeLA uses MultiPedes. **Bold** marks the highest value in each column within each pretraining group in Tables 2–3, and across all rows in Tables 4–5; ties are all bolded.

### Multilingual retrieval (Table 2)

#### CUHK-PEDES(M)

| Pretrain | Method | EN R@1 | EN R@10 | EN mAP | ZH R@1 | ZH R@10 | ZH mAP | FR R@1 | FR R@10 | FR mAP | DE R@1 | DE R@10 | DE mAP | Avg R@1 | Avg R@10 | Avg mAP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w/o | CCLM | 74.68 | 93.42 | 65.78 | 70.83 | 92.85 | 63.14 | 71.17 | 92.30 | 62.89 | 70.19 | 92.24 | 62.47 | 71.72 | 92.70 | 63.57 |
| w/o | X²-VLM | 76.97 | 94.96 | 67.86 | 74.81 | 94.17 | 66.00 | 75.18 | 94.18 | 66.17 | 74.71 | 94.30 | 65.73 | 75.42 | 94.40 | 66.44 |
| w/o | CCRK | 70.11 | 92.53 | 62.10 | 68.31 | 91.91 | 60.69 | 68.29 | 91.36 | 60.33 | 67.01 | 90.74 | 59.54 | 68.43 | 91.64 | 60.67 |
| w/o | Bi-IRRA | **78.82** | **95.47** | 69.68 | **76.43** | **94.79** | 67.79 | 76.46 | **94.35** | 67.26 | 75.57 | **94.31** | 67.07 | 76.82 | **94.73** | 67.95 |
| w/o | **ViSeLA** | 78.65 | 95.21 | **70.33** | 76.08 | 94.17 | **68.30** | **76.65** | 94.23 | **68.35** | **75.92** | 94.18 | **67.87** | **76.83** | 94.45 | **68.71** |
| w/ | Bi-IRRA | **79.43** | **95.68** | 70.51 | 76.55 | **94.49** | 68.05 | 76.60 | **94.31** | 67.65 | 75.79 | **94.38** | 67.89 | 77.09 | **94.72** | 68.53 |
| w/ | **ViSeLA** | 79.37 | 95.11 | **71.68** | **77.29** | 93.94 | **69.72** | **77.66** | 94.10 | **69.71** | **77.45** | 94.02 | **69.53** | **77.94** | 94.29 | **70.16** |

#### ICFG-PEDES(M)

| Pretrain | Method | EN R@1 | EN R@10 | EN mAP | ZH R@1 | ZH R@10 | ZH mAP | FR R@1 | FR R@10 | FR mAP | DE R@1 | DE R@10 | DE mAP | Avg R@1 | Avg R@10 | Avg mAP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w/o | CCLM | 64.14 | 85.50 | 35.53 | 61.83 | 83.98 | 34.01 | 60.95 | 83.58 | 33.16 | 61.42 | 83.72 | 33.84 | 62.09 | 84.20 | 34.14 |
| w/o | X²-VLM | 68.39 | 87.58 | 40.57 | 66.54 | 86.28 | 39.13 | 65.74 | 85.69 | 38.59 | 66.34 | 86.02 | 38.77 | 66.75 | 86.39 | 39.27 |
| w/o | CCRK | 60.31 | 83.37 | 32.32 | 57.98 | 81.99 | 30.91 | 57.57 | 81.65 | 30.20 | 56.52 | 80.63 | 29.28 | 58.10 | 81.91 | 30.68 |
| w/o | Bi-IRRA | 68.53 | 87.79 | 41.82 | 66.79 | 86.44 | 40.26 | 66.90 | 86.40 | 39.44 | 67.05 | 86.62 | 39.91 | 67.32 | 86.81 | 40.36 |
| w/o | **ViSeLA** | **70.28** | **87.80** | **43.57** | **68.21** | **86.49** | **41.97** | **67.60** | **86.47** | **41.45** | **68.11** | **86.71** | **41.79** | **68.55** | **86.87** | **42.20** |
| w/ | Bi-IRRA | 70.63 | 88.47 | 43.15 | 67.81 | 86.61 | 41.24 | 67.54 | 86.86 | 41.00 | 67.51 | 86.86 | 41.09 | 68.37 | 87.20 | 41.62 |
| w/ | **ViSeLA** | **71.35** | **88.51** | **44.83** | **69.26** | **87.03** | **43.37** | **68.80** | **87.16** | **42.55** | **69.23** | **87.10** | **43.02** | **69.66** | **87.45** | **43.45** |

#### UFineBench(M)

| Pretrain | Method | EN R@1 | EN R@10 | EN mAP | ZH R@1 | ZH R@10 | ZH mAP | FR R@1 | FR R@10 | FR mAP | DE R@1 | DE R@10 | DE mAP | Avg R@1 | Avg R@10 | Avg mAP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w/o | CCLM | 85.86 | 96.62 | 84.19 | 84.98 | 96.44 | 83.37 | 83.58 | 95.84 | 81.80 | 83.42 | 95.77 | 81.49 | 84.46 | 96.17 | 82.71 |
| w/o | X²-VLM | 89.32 | 98.02 | 87.82 | 88.20 | 97.90 | 87.12 | 87.98 | 97.39 | 86.21 | 86.86 | 97.29 | 85.52 | 88.09 | 97.65 | 86.67 |
| w/o | CCRK | 81.06 | 95.14 | 79.21 | 79.58 | 94.49 | 77.98 | 78.61 | 94.20 | 76.84 | 77.63 | 93.98 | 75.87 | 79.22 | 94.45 | 77.48 |
| w/o | Bi-IRRA | 90.45 | 98.18 | 89.66 | 89.98 | **98.05** | 89.22 | 89.30 | 97.73 | 88.32 | 89.39 | **97.75** | 88.02 | 89.78 | 97.93 | 88.81 |
| w/o | **ViSeLA** | **91.45** | **98.19** | **90.18** | **90.41** | **98.05** | **89.34** | **89.97** | **97.89** | **88.87** | **89.87** | 97.66 | **88.61** | **90.42** | **97.95** | **89.25** |
| w/ | Bi-IRRA | 91.26 | 98.26 | 90.01 | 90.67 | 98.13 | 89.78 | 89.93 | 97.88 | 89.03 | 89.34 | 97.92 | 88.32 | 90.30 | 98.05 | 89.29 |
| w/ | **ViSeLA** | **92.27** | **98.35** | **91.34** | **91.55** | **98.20** | **90.60** | **91.17** | **98.09** | **90.20** | **91.10** | **97.99** | **90.08** | **91.52** | **98.16** | **90.56** |

With MultiPedes pretraining, ViSeLA achieves average R@1 of 77.94%, 69.66%, and 91.52% on these three multilingual benchmarks.

### English-only retrieval (Table 3)

| Pretrain | Method | CUHK R@1 | CUHK R@5 | CUHK R@10 | CUHK mAP | ICFG R@1 | ICFG R@5 | ICFG R@10 | ICFG mAP | UFine R@1 | UFine R@5 | UFine R@10 | UFine mAP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w/o | IRRA | 73.38 | 89.93 | 93.71 | 66.13 | 63.46 | 80.25 | 85.82 | 38.06 | 83.53 | 92.94 | 95.95 | 82.79 |
| w/o | RaSa | 76.51 | 90.29 | 94.25 | 69.38 | 65.28 | 80.40 | 85.12 | 41.29 | 86.13 | 94.55 | 96.73 | 84.17 |
| w/o | TBPS-CLIP | 73.54 | 88.19 | 92.35 | 65.38 | 65.05 | 80.34 | 85.47 | 39.83 | 76.21 | 88.92 | 93.09 | 75.07 |
| w/o | CFAM | 75.60 | 90.53 | 94.36 | 67.27 | 65.38 | 81.17 | 86.35 | 39.42 | 88.51 | 95.58 | 97.49 | 87.09 |
| w/o | RDE | 75.94 | 90.14 | 94.12 | 67.56 | 67.68 | **82.47** | **87.36** | 40.06 | 85.31 | 94.15 | 96.72 | 84.05 |
| w/o | TAG-CLIP | 74.38 | 88.30 | 92.59 | 67.18 | 66.78 | 81.36 | 86.23 | **43.60** | - | - | - | - |
| w/o | **ViSeLA** | **77.62** | **91.26** | **95.00** | **69.46** | **67.94** | 81.99 | 86.79 | 41.72 | **90.10** | **96.34** | **97.85** | **88.76** |
| w/ | PLIP | 75.36 | 90.86 | 94.87 | - | 66.17 | 83.37 | **88.94** | - | 78.89 | 91.02 | 94.65 | 76.89 |
| w/ | APTM | 76.53 | 90.04 | 94.15 | 66.91 | 68.51 | 82.99 | 87.56 | 41.22 | 87.59 | 95.42 | 97.22 | 85.75 |
| w/ | AUL | 77.23 | 90.43 | 94.41 | - | 69.16 | 83.32 | 88.37 | - | 84.60 | 94.28 | 96.69 | 83.06 |
| w/ | MLLM+IRRA | 76.82 | 91.16 | 94.46 | 69.55 | 67.05 | 82.16 | 87.33 | 41.51 | 89.13 | 96.10 | 97.90 | 88.38 |
| w/ | HAM | 77.99 | 91.34 | 95.03 | 69.72 | 69.95 | **83.88** | 88.39 | 42.72 | 90.94 | 96.77 | 98.24 | 90.13 |
| w/ | CAMeL | 77.24 | 91.80 | 95.16 | 68.32 | 68.70 | 83.11 | 88.32 | 41.58 | 78.86 | 92.79 | 96.17 | 78.87 |
| w/ | MRA | 77.21 | 90.66 | 94.46 | 68.50 | 68.93 | 83.46 | 88.07 | 41.38 | - | - | - | - |
| w/ | **ViSeLA** | **79.42** | **92.11** | **95.48** | **71.53** | **70.53** | 83.52 | 88.10 | **44.65** | **91.65** | **97.00** | **98.26** | **90.83** |

With pretraining, ViSeLA reports R@1 of 79.42%, 70.53%, and 91.65% on CUHK-PEDES, ICFG-PEDES, and UFineBench. The table also shows metric-specific differences: TAG-CLIP has higher ICFG mAP without pretraining, while HAM and PLIP have higher ICFG R@5 and R@10, respectively, with pretraining.

### Pretraining datasets (Table 4)

Results are reported on CUHK-PEDES. “-” indicates no person-centric pretraining.

| Method | Pretraining Dataset | EN R@1 | EN R@10 | EN mAP | ZH R@1 | ZH R@10 | ZH mAP | FR R@1 | FR R@10 | FR mAP | DE R@1 | DE R@10 | DE mAP | Avg R@1 | Avg R@10 | Avg mAP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bi-IRRA | - | 78.82 | 95.47 | 69.68 | 76.43 | **94.79** | 67.79 | 76.46 | 94.35 | 67.26 | 75.57 | 94.31 | 67.07 | 76.82 | 94.73 | 67.95 |
| Bi-IRRA | LUPerson-M | 79.43 | **95.68** | 70.51 | 76.55 | 94.49 | 68.05 | 76.60 | 94.31 | 67.65 | 75.79 | 94.38 | 67.89 | 77.09 | 94.72 | 68.53 |
| Bi-IRRA | **MultiPedes** | **79.64** | 95.55 | 70.60 | 76.86 | 94.57 | 68.56 | 76.77 | **94.54** | 68.38 | 76.68 | **94.57** | 68.05 | 77.49 | **94.81** | 68.90 |
| **ViSeLA** | - | 78.65 | 95.21 | 70.33 | 76.08 | 94.17 | 68.30 | 76.65 | 94.23 | 68.35 | 75.92 | 94.18 | 67.87 | 76.83 | 94.45 | 68.71 |
| **ViSeLA** | LUPerson-M | 78.95 | 95.13 | 70.76 | 76.36 | 94.20 | 68.57 | 76.89 | 94.22 | 68.54 | 76.23 | 93.86 | 68.41 | 77.11 | 94.35 | 69.07 |
| **ViSeLA** | **MultiPedes** | 79.37 | 95.11 | **71.68** | **77.29** | 93.94 | **69.72** | **77.66** | 94.10 | **69.71** | **77.45** | 94.02 | **69.53** | **77.94** | 94.29 | **70.16** |

### Components and routing (Table 5)

Results are averaged across languages on CUHK-PEDES. S-MoE uses semantic-aware routing, V-MoE uses a linear router, and L-MoE routes by language identity.

| No. | Vi-A | S-MoE | V-MoE | L-MoE | R@1 | R@5 | R@10 | mAP |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 |  | ✓ |  |  | 77.67 | 90.97 | 94.39 | 69.54 |
| 2 | ✓ |  |  |  | 77.21 | 90.73 | 94.20 | 69.56 |
| 3 | ✓ |  |  | ✓ | 77.49 | **91.00** | 94.36 | 69.78 |
| 4 | ✓ |  | ✓ |  | 77.37 | 90.91 | **94.42** | 69.61 |
| 5 | ✓ | ✓ |  |  | **77.94** | 90.94 | 94.29 | **70.16** |

## Quick Start

### Install

Create the environment from the Conda specification:

```bash
conda env create -f environment_tbps_py310.yml
conda activate tbps_py310
```

Alternatively, install from [`requirements.txt`](requirements.txt), which includes the PyTorch CUDA 11.7 wheel index:

```bash
pip install -r requirements.txt
```

For a CPU-only development environment, see [CONTRIBUTING.md](CONTRIBUTING.md).

### CPU pipeline smoke test

The bundled [`examples/demo_gallery/`](examples/demo_gallery/) contains a small CUHK-PEDES sample gallery and queries in four languages plus code-switched text. The following command runs a **CPU pipeline smoke test using a randomly initialized, reduced-size model** and an offline token hasher. It checks image loading, tokenization, model execution, and ranking output; its rankings do not measure learned semantic alignment.

```bash
python tools/demo_retrieval.py --dry-run --top-k 3
```

### Retrieval with a checkpoint

Use `--checkpoint` to retrieve with trained weights. Without custom gallery or query arguments, the CLI uses the bundled examples:

```bash
python tools/demo_retrieval.py \
  --checkpoint /path/to/visela_cuhk_pedes_baseline_router.pth \
  --text-encoder FacebookAI/xlm-roberta-base \
  --top-k 3
```

To search your own gallery:

```bash
python tools/demo_retrieval.py \
  --checkpoint /path/to/visela_cuhk_pedes_baseline_router.pth \
  --text-encoder FacebookAI/xlm-roberta-base \
  --image-dir /path/to/gallery \
  --query "en:A woman wearing a purple shirt and carrying a black bag." \
  --query "zh:一位穿紫色衬衫、提着黑色包的女士。" \
  --top-k 5 \
  --k-rerank 32 \
  --output-json outputs/demo_rankings.json
```

Use `--queries-file` for a batch of queries, `--no-rerank` for dual-encoder retrieval, or `--device cpu` for CPU inference. Run `python tools/demo_retrieval.py --help` for gallery and output options.

## Datasets and Checkpoints

### Downloads

[Release v1.0.0](https://github.com/Flame-Chasers/ViSeLA/releases/tag/v1.0.0), published on 2026-11-11, contains four annotation archives:

| Archive | Contents |
| --- | --- |
| [visela_downstream_multilingual_annos.tar.gz](https://github.com/Flame-Chasers/ViSeLA/releases/download/v1.0.0/visela_downstream_multilingual_annos.tar.gz) | 32 train/test JSON files for CUHK-PEDES, ICFG-PEDES, RSTPReid, and UFineBench in English, Chinese, French, and German. |
| [visela_downstream_codeswitch_annos.tar.gz](https://github.com/Flame-Chasers/ViSeLA/releases/download/v1.0.0/visela_downstream_codeswitch_annos.tar.gz) | 16 code-switch training JSON files for the same datasets and languages. |
| [multipedes_10m_aligned_parquet.tar.gz](https://github.com/Flame-Chasers/ViSeLA/releases/download/v1.0.0/multipedes_10m_aligned_parquet.tar.gz) | 297 aligned HAM-PEDES and WebPerson Parquet shards plus a portable WebPerson manifest. |
| [multipedes_ham1m_4langs_json.tar.gz](https://github.com/Flame-Chasers/ViSeLA/releases/download/v1.0.0/multipedes_ham1m_4langs_json.tar.gz) | Separate HAM four-language JSON annotations. |

The aligned Parquet archive contains 1,187,383 HAM-PEDES and 1,312,617 WebPerson rows per target language. Counting the English source descriptions once, alongside Chinese, French, and German translations, gives 10,000,000 image–text pairs. Each archive includes a layout guide and uses relative image paths. Downstream filenames use `ch` for Chinese; pretraining uses `zh`.

#### Hugging Face Hub

Official Hub mirrors provide datasets ready for `datasets.load_dataset`, streaming previews, and checkpoints with their configurations:

| Repository | Contents |
| --- | --- |
| [🤗 MultiPedes](https://huggingface.co/datasets/linda23153/MultiPedes) | 2.50M aligned four-language tuples (10.00M image–text pairs), plus supplementary HAM annotations. |
| [🤗 Multilingual Benchmarks](https://huggingface.co/datasets/linda23153/ViSeLA-Multilingual-Benchmarks) | Four-language and code-switch annotations for CUHK-PEDES, ICFG-PEDES, RSTPReid, and UFineBench; Parquet and original JSON archives. |
| [🤗 Pretrain · HAM–LUPerson](https://huggingface.co/linda23153/ViSeLA-Pretrain-HAM-LUPerson) | Epoch-1 pretraining checkpoint, configurations, and checksums. |
| [🤗 CUHK-PEDES · Baseline Router](https://huggingface.co/linda23153/ViSeLA-CUHK-PEDES-Baseline-Router) | Fine-tuned baseline-router checkpoint, configurations, and checksums. |

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download
multipedes = load_dataset("linda23153/MultiPedes")
benchmarks = load_dataset("linda23153/ViSeLA-Multilingual-Benchmarks", "cuhk_pedes_m")
checkpoint = hf_hub_download("linda23153/ViSeLA-CUHK-PEDES-Baseline-Router", "visela_cuhk_pedes_baseline_router.pth")
```

Add `split="train", streaming=True` to stream MultiPedes. The dataset cards describe image access and configuration options; model cards provide loading and evaluation commands.

Obtain the full benchmark images separately under their original terms: [CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description), [ICFG-PEDES](https://github.com/zifyloo/SSAN), [RSTPReid](https://github.com/NjtechCVLab/RSTPReid-Dataset), and [UFineBench](https://github.com/Zplusdragon/UFineBench). The small sample gallery in this repository is for functional demonstrations and remains subject to the source dataset's academic research terms.

### Released checkpoints

| Checkpoint | Training setup | Stored fields |
| --- | --- | --- |
| [visela_pretrain_ham_luperson_refiner_ep1.th](https://github.com/Flame-Chasers/ViSeLA/releases/download/v1.0.0/visela_pretrain_ham_luperson_refiner_ep1.th) | HAM multilingual shards and LUPerson bilingual data, epoch 1; four experts and four queries; LogSumExp similarity and routing temperature 1.0. | `model`, `config` |
| [visela_cuhk_pedes_baseline_router.pth](https://github.com/Flame-Chasers/ViSeLA/releases/download/v1.0.0/visela_cuhk_pedes_baseline_router.pth) | CUHK-PEDES baseline router initialized from CCLM-X2VLM, trained with average similarity and routing temperature 0.85. | `state_dict`, `config` |

The released baseline router reports **76.78% Avg R@1 / 68.67% Avg mAP**. Its configuration uses `refiner.sim_type: avg` and `routing_temp: 0.85`. The main-table ViSeLA results use MultiPedes pretraining and LogSumExp similarity. Load each released checkpoint with its embedded configuration.

Download [SHA256SUMS.txt](https://github.com/Flame-Chasers/ViSeLA/releases/download/v1.0.0/SHA256SUMS.txt) alongside the release files and verify them with:

```bash
sha256sum -c SHA256SUMS.txt
```

### Backbone initialization

- Text encoder: [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base).
- CCLM-X2VLM: [cclm_x2vlm_base.th](https://lf-robot-opensource.bytetos.com/obj/lab-robot-public/x2vlm_ckpts_2release/cclm_x2vlm_base.th), used to initialize pretraining or fine-tuning without MultiPedes pretraining.
- Vision backbone: [BEiT-2](https://github.com/microsoft/unilm/tree/master/beit2). CCLM-X2VLM and ViSeLA checkpoints include the vision encoder weights.

### Downstream data layout

```text
CUHK-PEDES/
  imgs/
  annos/
    train_reid_en.json  train_reid_ch.json  train_reid_fr.json  train_reid_de.json
    test_reid_en.json   test_reid_ch.json   test_reid_fr.json   test_reid_de.json
  code_switch/
    train_reid_en_cs.json  train_reid_ch_cs.json  train_reid_fr_cs.json  train_reid_de_cs.json
```

Annotation files contain JSON lists with a relative image path, person identity, and captions:

```json
{
  "file_path": "CUHK01/0363004.png",
  "id": 363,
  "captions": ["A man wearing a black jacket, blue jeans and white sneakers."]
}
```

The loader resolves each image path against the configured image directory. Code-switch files add captions aligned with the original descriptions. To convert the original ICFG-PEDES or RSTPReid JSON into English train/test splits:

```bash
python scripts/prepare_dataset.py --dataset icfg --icfg-json /path/to/ICFG-PEDES/ICFG-PEDES.json --output-root data
python scripts/prepare_dataset.py --dataset rstp --rstp-json /path/to/RSTPReid/data_captions.json --output-root data
```

The release includes code-switch annotations. To regenerate them, use [`tools/offline_code_switch.py`](tools/offline_code_switch.py) or the batch wrappers in [`scripts/`](scripts/). Generation requires spaCy and its English, Chinese, French, and German pipelines; see [`requirements.txt`](requirements.txt).

### Prepare MultiPedes for pretraining

Extract the aligned Parquet archive, obtain the source images, and convert the annotations to JSONL:

```bash
python scripts/convert_multipedes_parquet.py --parquet-dir /path/to/multipedes_parquet --image-root /path/to/images --output-dir /path/to/multipedes_jsonl
```

List the generated JSONL shards under `train_file` in the pretraining configuration. Each record contains an image path and captions keyed by language:

```json
{"binary": "/path/to/images/000001.jpg", "caption": {"en": "...", "zh": "...", "fr": "...", "de": "..."}}
```

## Training and Evaluation

### Configuration

Templates are provided in [`config/examples/`](config/examples/):

| Configuration | Dataset | Queries / experts |
| --- | --- | --- |
| [visela_cuhk_pedes.yaml](config/examples/visela_cuhk_pedes.yaml) | CUHK-PEDES | 4 / 4 |
| [visela_icfg_pedes.yaml](config/examples/visela_icfg_pedes.yaml) | ICFG-PEDES | 4 / 4 |
| [visela_ufinebench.yaml](config/examples/visela_ufinebench.yaml) | UFineBench | 8 / 8 |
| [visela_rstpreid.yaml](config/examples/visela_rstpreid.yaml) | RSTPReid | 4 / 4 |
| [pretrain_multipedes.yaml](config/examples/pretrain_multipedes.yaml) | MultiPedes | 4 / 4 |

Layer numbers in this README start at 1. In configuration files, `expert_blocks: [11]` uses a 0-based index and selects the 12th text layer. The multilingual templates use semantic routing with threshold 0.7 and LogSumExp similarity. For the English-only setting, set `data.languages: ['en']`.

Copy a template and set paths for your installation:

```bash
cp config/examples/visela_cuhk_pedes.yaml local_visela_cuhk_pedes.yaml
```

```yaml
model:
  resume: /path/to/visela_multipedes_pretrained.th
  saved_path: ckpts/CUHK-PEDES/visela
text_encoder: /path/to/xlm-roberta-base
anno_dir: /path/to/CUHK-PEDES/annos
image_dir: /path/to/CUHK-PEDES/imgs
data:
  code_switch_dir: /path/to/CUHK-PEDES/code_switch
```

### Pretraining

Prepare a local copy of the MultiPedes configuration with the JSONL shard paths, then run:

```bash
torchrun --nproc_per_node=4 Pretrain.py \
  --config local_pretrain_multipedes.yaml \
  --checkpoint /path/to/cclm_x2vlm_base.th \
  --output_dir output/pretrain/visela \
  --epoch 2
```

Pretraining saves `model_state_epoch_<N>.th` in the output directory. Set the downstream configuration's initialization path to the resulting checkpoint.

### Fine-tuning

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --rdzv_id=3 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 \
  --nnodes=1 --nproc_per_node=4 \
  main.py --config local_visela_cuhk_pedes.yaml
```

### Evaluation

Report per-language and average R@1, R@5, R@10, and mAP:

```bash
python main.py \
  --config local_visela_cuhk_pedes.yaml \
  --eval-only \
  --resume /path/to/checkpoint.pth
```

### Probe attention visualization

Generate multilingual query-to-token attention maps from a trained checkpoint:

```bash
python eval.py \
  --config local_visela_cuhk_pedes.yaml \
  --resume /path/to/checkpoint.pth \
  --vis-num-queries 3 \
  --vis-seed 1
```

The command saves PDF and PNG files under the run's attention visualization directory. Install a CJK font such as Noto Sans CJK JP to render Chinese text.

## Citation

If you use ViSeLA or MultiPedes, please cite:

```bibtex
@inproceedings{zhou2026visela,
  title={Vision-Grounded Semantic Learning and Alignment for Scalable Multilingual Text-Based Person Retrieval},
  author={Zhou, Xinyu and Li, Fan and Chen, Shasha and Cao, Min and Ahmat, Ahtamjan and Zhu, Qiaoming and Ye, Mang},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia (MM '26)},
  year={2026},
  doi={10.1145/3767308.3836472},
  url={https://arxiv.org/abs/2611.15328},
  note={Oral Presentation, Outstanding Paper Award}
}
```

Citation metadata is available in [CITATION.cff](CITATION.cff).

## Contributing and License

Bug fixes, documentation improvements, and new benchmark support are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and checks.

This project builds on [Bi-IRRA](https://github.com/Flame-Chasers/Bi-IRRA), [TBPS-CLIP](https://github.com/Flame-Chasers/TBPS-CLIP), [X²-VLM](https://github.com/zengyan-97/X2-VLM), and [BEiT-2](https://github.com/microsoft/unilm/tree/master/beit2). We thank their authors for making the code available.

ViSeLA's original code is released under the [MIT License](LICENSE). Third-party code, paper figures, and dataset samples retain their respective terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
