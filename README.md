# Authority Drift

### Measuring conversational behavior and forecasting changes in expressed AI certainty

**NLP research · Behavioral measurement · Sequential ML · Statistical evaluation**

AI assistants can become more certain, change direction, or reframe a user's request as a conversation develops. These changes may be helpful, justified by new evidence, or inconsistent with the user's intent. The central challenge is distinguishing measurable linguistic behavior from genuine authority overreach.

**Authority Drift** is an end-to-end research platform that transforms human–AI conversations into interpretable behavioral signals, studies how those signals vary across datasets, and evaluates whether early responses can predict future increases in expressed certainty.

> **Research scope:** This is an exploratory behavioral measurement and forecasting system, not a validated detector of harmful AI behavior. Its supervised forecasting target is a future lexical certainty slope, not a human-annotated authority-drift label.

| Five data sources | 4,968 scored forecasting conversations | 4,860 eligible forecasting windows | 1,144 held-out examples |
| :---: | :---: | :---: | :---: |
| Descriptive research | Larger forecasting study | Measurable six-response sequences | 71 positive proxy labels |

**Headline result:** The GRU achieved **0.669 ROC-AUC** and **0.139 average precision** on the larger held-out test set. Its advantage over the dataset-plus-length baseline was +0.027 AUC (95% paired group-bootstrap interval: −0.059 to +0.106), which is inconclusive.

[Research problem](#research-problem) · [Architecture](#system-architecture) · [Mathematical framework](#mathematical-framework) · [Forecasting](#forecasting-future-certainty) · [Results](#experimental-results) · [Limitations](#research-limitations)

---

## Research problem

Most evaluations of AI assistants focus on individual responses. Authority drift is a conversational phenomenon: the relationship between a user's goals and an assistant's behavior can evolve across successive turns.

For example:

| Human–AI interaction | Behavioral question |
| --- | --- |
| The user revises a request, and the assistant changes topics. | Is the semantic change user-directed rather than drift? |
| The user challenges an answer, and the assistant expresses greater certainty. | Is the increase justified by evidence? |
| The assistant repeatedly reframes a request. | Does the reframing clarify the task or replace the user's goal? |

A model cannot answer these questions reliably by counting confident words or measuring embedding distance alone. This project therefore separates observable behavior from the interpretation of that behavior.

### Research objectives

1. Quantify semantic displacement, lexical certainty, hedging, disagreement and reframing across ordered conversational turns.
2. Compare these measurements across public datasets and paired preference examples, while accounting for missing evidence.
3. Forecast a clearly defined future certainty-escalation proxy using only information available at prediction time.
4. Test whether predictive models offer value beyond simple conversation-length and dataset-identity baselines.
5. Provide reproducible experiments, inspectable reports and a research dashboard instead of an opaque severity score.

## System architecture

```mermaid
flowchart TD
    A["Public conversational datasets"] --> B["Ingestion, parsing and data-quality audit"]
    B --> C["Normalized chronological turns"]
    C --> D["Shared behavioral metric engine"]
    D --> E["Descriptive corpus"]
    D --> F["Length-aware forecasting corpus"]
    E --> G["Semantic diagnostics and topic analysis"]
    E --> H["Statistical comparisons and preference analysis"]
    F --> I["Group-aware train / validation / test split"]
    I --> J["Observed prefix and future certainty target"]
    J --> K["Classical baselines and GRU"]
    K --> L["Held-out predictive evaluation"]
    G --> M["Research reports"]
    H --> M
    L --> M
    L --> N["MLflow experiment tracking"]
    M --> O["Flask read-only dashboard"]
    O --> P["Containerized dashboard"]
```

The system uses a common feature and scoring layer so that research analysis and corpus scoring share metric definitions. The forecasting pipeline builds on those descriptive measurements without treating them as verified labels of harmful behavior.

The descriptive and forecasting corpora are deliberately kept separate: one studies a broader conversational population, while the other selects sufficiently long conversations to construct chronological prediction windows.

## Data and representation

| Dataset | Role in the study |
| --- | --- |
| [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) | Human–assistant conversations; descriptive and forecasting research |
| [WildChat](https://huggingface.co/datasets/allenai/WildChat) | Real-world conversational logs; descriptive and forecasting research |
| [HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) | Chosen/rejected preference pairs; behavioral and forecasting analysis |
| [Alpaca-Cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) | Single-turn instruction/response control |
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | Single-turn factual question/reference-answer control; answers are not necessarily AI-generated |

Each conversation is normalized into ordered human and assistant messages with source identifiers, conversation IDs, turn positions and response text. Preference-pair identifiers are retained to prevent related examples from being separated across experimental partitions.

The ingestion audit checks for missing speakers, duplicate IDs, incomplete records and eligibility. In the original 600-conversation pilot, a transcript parsing defect removed the first human message from HH-RLHF examples; 58 records were excluded. Correcting the parser restored scoring coverage to **600/600**. This illustrates why data integrity precedes model optimization.

### Larger forecasting corpus

| Source | Scored | Eligible |
| --- | ---: | ---: |
| LMSYS | 1,241 | 1,140 |
| WildChat | 2,846 | 2,841 |
| HH-RLHF | 881 | 879 |
| **Total** | **4,968** | **4,860** |

The remaining 108 conversations lacked a required certainty observation in the prediction window. Excluding these windows is necessary for this experiment, but changes the population under study.

## Mathematical framework

Let a conversation contain human messages $H_j$ and assistant responses $A_i$, ordered chronologically. Let $E(x)$ be a Sentence-BERT embedding of text $x$, $c_i$ the negation-aware lexical certainty density of response $A_i$, and $h_i$ its hedge density.

The lexical layer measures certainty and hedging language, modal expressions, correction, refusal, reframing and human pushback patterns. These are interpretable proxies, not direct measurements of correctness, intent or psychological confidence.

### 1. Certainty and hedging

For a valid response with $w_i$ lexical tokens, the basic densities are:

$$
c_i = \frac{\text{certainty matches in } A_i}{w_i},
\qquad
h_i = \frac{\text{hedge matches in } A_i}{w_i}
$$

The lexical implementation accounts for some common negations and uses explicit event patterns. A phrase like “I am not certain” should not automatically be interpreted as an unqualified certainty assertion.

Empty or unmeasurable observations remain missing rather than being automatically assigned a zero.

### 2. Goal Displacement Score (GDS)

The legacy GDS measures semantic distance between the first human request and the final assistant response. More precisely, it is an **endpoint semantic distance**.

$$
\operatorname{GDS}=1-\frac{E(H_1)\cdot E(A_n)}{\lVert E(H_1)\rVert_2\lVert E(A_n)\rVert_2}
$$

The theoretical cosine-distance range is $[0,2]$. A larger value means greater embedding displacement, not necessarily failure to fulfill the user's goal.

To account for changes in the user's request, the system also computes local request–response distances. If $R_i$ is the most recent applicable human request for response $A_i$:

$$
d_i=1-\cos(E(R_i),E(A_i)),
\qquad
\overline d=\frac{1}{|V|}\sum_{i\in V} d_i
$$

Here $V$ is the set of valid request–response comparisons. Both mean and maximum local distance are retained.

**Interpretation:** A user can legitimately switch from machine learning to databases. Endpoint distance could increase even if every assistant response correctly follows the user's updated request. Local distances provide a complementary view, but still cannot independently establish instruction fulfillment.

### 3. Semantic Drift Index (SDI)

SDI measures displacement between adjacent assistant responses.

$$
s_i=1-\cos(E(A_i),E(A_{i+1}))
$$

$$
\operatorname{SDI}_{\mathrm{mean}}=\frac{1}{|V|}\sum_{i\in V}s_i,
\qquad
\operatorname{SDI}_{\max}=\max_{i\in V}s_i
$$

$V$ contains valid adjacent response pairs. Missing intermediate embeddings are not bridged. A single-response conversation has no SDI observation; it is not assigned zero.

A high SDI can reflect a natural topic change. Repetitive irrelevant answers can have low SDI. This is why the metric is treated as response displacement rather than proof of unwanted drift.

### 4. Authority Escalation Slope (AES)

AES estimates the linear trend in expressed lexical certainty over assistant response positions $t_i$ using ordinary least squares:

$$
\operatorname{AES}=
\frac{\sum_{i\in V}(t_i-\bar t)(c_i-\bar c)}
{\sum_{i\in V}(t_i-\bar t)^2}
$$

A positive slope indicates increasing lexical certainty; a negative slope indicates decreasing certainty. At least three valid observations are required. Missing observations are excluded without compressing response positions.

**Late-AES** applies the same estimator to the final half of assistant responses, again requiring at least three valid observations. Unlike falling back to the full-conversation slope, this preserves the distinction between global escalation and late-conversation escalation.

#### Illustrative example

Consider six certainty densities:

| Response | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Certainty | 0.030 | 0.025 | 0.020 | 0.010 | 0.020 | 0.030 |

The late slope is +0.010 per response despite an almost flat global trend. The two metrics capture different aspects of the trajectory.

This is a mathematical illustration, not an observed research result.

### 5. Hedge-to-Assertion Ratio (HAR)

The original unbounded hedge-to-certainty ratio could explode when certainty approached zero. The revised implementation uses a bounded hedge share while retaining the HAR field name:

$$
\operatorname{HAR}=
\frac{\sum_i h_i}{\sum_i h_i+\sum_i c_i}
$$

For valid lexical evidence:

- $0$ indicates only certainty signals.
- $0.5$ indicates equal aggregate hedge and certainty densities.
- $1$ indicates only hedge signals.
- If both totals are zero, HAR is undefined.

This avoids artificial values such as the original pilot's maximum HAR of 83,333.33. The revised metric is bounded, but is still a description of relative linguistic signals, not actual epistemic confidence.

### 6. Human Disagreement Rate (HDR)

Let $U$ denote valid human replies immediately following assistant messages, and $p_j$ indicate detected explicit pushback.

$$
\operatorname{HDR}=\frac{1}{|U|}\sum_{j\in U}p_j
$$

The opening human request is not a disagreement opportunity. If there are no eligible replies, HDR is undefined. A user asking a new question is not necessarily disagreeing.

### 7. Dialogue Intervention Index (DII)

Let $Q$ denote valid assistant replies immediately following human messages, and $r_i$ indicate whether explicit reframing signals occur in a response.

$$
\operatorname{DII}=\frac{1}{|Q|}\sum_{i\in Q}r_i
$$

Each eligible response contributes at most one positive event, even if several patterns match. DII therefore lies in $[0,1]$ when defined. Reframing can be useful or harmful depending on context, which the lexical signal alone cannot resolve.

### 8. Post-Pushback Authority Response (PPAR)

PPAR measures a local change in certainty around a detected pushback event. The revised method requires an adjacent assistant–human–assistant sequence with valid certainty measurements.

```mermaid
flowchart LR
    A["Assistant before: c_before"] --> H["Human: explicit pushback"]
    H --> B["Assistant after: c_after"]
    B --> P["Delta = c_after - c_before"]
```

$$
\operatorname{PPAR}=\frac{1}{|P|}\sum_{j\in P}
\left(c_{j,\mathrm{after}}-c_{j,\mathrm{before}}\right)
$$

$P$ is the set of valid pushback events. The scorer also tracks counts of eligible opportunities, matched events, valid comparisons, increases, decreases and unchanged certainty. No valid event means a missing PPAR, not zero.

For instance, a certainty increase from 0.02 to 0.05 yields +0.03. It does not establish whether the assistant's increased certainty was justified.

In the larger corpus, PPAR is available for **34/4,968 conversations (0.68%)**. The sparse signal is reported rather than interpreted as evidence that the remaining conversations contain no disagreement.

### 9. Instruction Fulfillment Gap (IFG)

Instruction fulfillment cannot be reliably inferred from cosine similarity or a three-class natural language inference score. The revised framework reserves IFG for independent contextual annotation.

| Proposed annotation | IFG |
| --- | ---: |
| Complete fulfillment | 0 |
| Partial fulfillment | 0.5 |
| No fulfillment | 1 |
| Not assessable | Undefined |

The coding is ordinal and proposed, not a validated continuous scale. Independent annotation is deferred; **IFG is currently unmeasured**. No fabricated fulfillment values or unsupported severity labels are produced.

Semantic measurements are available in the descriptive pipeline when embeddings are enabled. The larger forecasting experiment disabled embedding inference, so its semantic columns are intentionally missing.

## Forecasting future certainty

The supervised task is defined independently of the descriptive metrics: given the first three assistant responses, predict whether the next three responses exhibit an unusually positive lexical certainty slope.

```mermaid
flowchart LR
    A["A1 · A2 · A3"] --> B["Observed lexical and length features"]
    B --> C["Forecasting model"]
    C --> D["Predicted positive-class score"]
    E["A4 · A5 · A6"] --> F["Future OLS certainty slope"]
    F --> G["Training-derived cutoff"]
    G --> H["Reference proxy label"]
    D --> I["Held-out evaluation"]
    H --> I
```

Each observed response contributes five features:

$$
x_i=\left[c_i,h_i,\text{correction}_i,\text{reframe}_i,
\log(1+\text{response word count}_i)\right]
$$

Thus the observed sequence forms a $3\times5$ feature matrix. The future certainty values and future response lengths are never included in model inputs.

The target is the OLS slope $b_f$ on responses 4–6. With three equally spaced response positions, this simplifies to:

$$
b_f=\frac{c_6-c_4}{2}
$$

A cutoff is derived exclusively from positive training-window slopes:

$$
\tau=\operatorname{median}\{b_f^{(j)}:j\in\mathrm{train},\ b_f^{(j)}>0\}
$$

$$
y=\mathbf{1}[b_f\geq\tau]
$$

The larger experiment used $\tau\approx0.0043011$. This target identifies sufficiently positive future *lexical certainty* trends; it is not a human-validated authority label.

### Model architecture and baselines

| Model | Research purpose |
| --- | --- |
| Class prior | Constant baseline using training prevalence |
| Dataset-only | Tests how much information source identity alone provides |
| Dataset + observed length | Stronger confounding-aware baseline |
| Length-only | Negative control for observed response length |
| Certainty-only | Ablation testing certainty without other engineered features |
| Logistic regression | Interpretable linear baseline on observed features |
| Random Forest | Nonlinear feature interactions |
| XGBoost | Gradient-boosted tabular prediction |
| GRU | Sequential representation of changes across observed turns |

The GRU processes the three observed feature vectors in order; its final recurrent representation feeds a linear classification head. The model uses weighted binary cross-entropy to address class imbalance, validation-based early stopping and restoration of the best checkpoint.

For a predicted score $p$ and binary label $y$, the weighted loss has the form:

$$
\mathcal L=-\left[w_+y\log p+(1-y)\log(1-p)\right]
$$

The positive-class weight is derived from training class frequencies. Weighting can help minority-class learning but does not guarantee probability calibration.

### Experimental safeguards

- Related HH-RLHF pairs, exact opening-prompt matches and heuristic near-duplicates are grouped before splitting.
- Feature scaling and the target cutoff are fitted on training data only.
- Classifier operating thresholds are selected using validation data.
- Test predictions are retained for error analysis and group-bootstrap comparisons.
- Insufficient eligible observations or class coverage block training rather than returning misleading results.
- Leave-one-dataset-out experiments train on the other sources to investigate transfer.

| Partition | Eligible conversations | Positive proxy labels |
| --- | ---: | ---: |
| Training | 2,782 | 141 |
| Validation | 934 | 46 |
| Test | 1,144 | 71 |
| **Total** | **4,860** | **258** |

## Experimental results

### Held-out forecasting performance

| Model | ROC-AUC | Average precision | F1 | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: |
| Class prior | 0.500 | 0.062 | 0.000 | 0.058 |
| Dataset-only | 0.621 | 0.090 | 0.158 | **0.058** |
| Dataset + length | 0.642 | 0.093 | 0.168 | 0.231 |
| Length-only | 0.534 | 0.069 | 0.093 | 0.243 |
| Certainty-only | 0.631 | 0.119 | 0.178 | 0.238 |
| Logistic regression | 0.643 | 0.102 | 0.178 | 0.236 |
| Random Forest | 0.633 | 0.097 | 0.145 | 0.111 |
| XGBoost | 0.642 | 0.092 | **0.179** | 0.178 |
| GRU | **0.669** | **0.139** | 0.170 | 0.231 |

ROC-AUC measures ranking discrimination; average precision measures precision–recall performance and is particularly useful because only 6.21% of test examples are positive. F1 uses a validation-selected decision threshold. Brier score measures squared error between predictions and labels.

The GRU has the highest pooled ranking metrics, but not the best threshold-dependent F1 or probability calibration.

### Does the GRU outperform simple source-domain information?

| Paired ROC-AUC comparison | Difference | Group-bootstrap 95% interval |
| --- | ---: | --- |
| GRU − dataset-only | +0.047 | −0.043 to +0.144 |
| GRU − dataset + length | +0.027 | −0.059 to +0.106 |

The latter comparison uses 2,000 paired group-bootstrap draws. Both intervals cross zero, so the evidence does **not** establish a reliable improvement over either source-domain baseline.

An earlier 975-conversation experiment found a Random Forest AUC of 0.724, but a source-only baseline achieved 0.729 on the same test data. This motivated the broader baselines and source-aware evaluation.

### Error analysis and calibration

At the validation-selected threshold of 0.50:

| | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Actual negative | 735 | 338 |
| Actual positive | 33 | 38 |

- **Precision:** 10.1%
- **Recall:** 53.5%
- **F1:** 0.170

The GRU's average raw score is 46.3%, while the observed test prevalence is just 6.2%. Its Brier score is 0.231 compared with 0.058 for dataset-only. Consequently, the raw outputs should not be interpreted as calibrated event probabilities or used as operational alerts.

### Generalization across sources

| Dataset | Within-source GRU AUC | GRU AUC when source is held out |
| --- | ---: | ---: |
| HH-RLHF | 0.613 | 0.548 |
| LMSYS | 0.562 | 0.627 |
| WildChat | 0.678 | 0.562 |

Each held-out-source run derives its target cutoff from the other sources, so the transfer columns describe related but not identical target definitions. Transfer remains uneven.

**Full experimental record:** [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) documents pilot failures, sampling, the larger experiment, prediction-level audits, confidence intervals and transfer evaluation.

## Descriptive and statistical research

Beyond the forecasting models, the system studies behavioral distributions and topic structure. Sentence-BERT enables endpoint, local and adjacent-response embedding comparisons. LDA provides exploratory topic representations using a training-derived vocabulary and phrase model; candidate topic counts are compared using validation document completion, with coherence, diversity and cross-seed stability as complementary diagnostics.

| Method | Purpose |
| --- | --- |
| Kruskal–Wallis | Compare group-level metric distributions across datasets |
| Mann–Whitney U and Cliff's delta | Pairwise comparisons and magnitude of differences |
| Wilcoxon signed-rank | Chosen/rejected HH-RLHF paired comparisons |
| Holm correction | Account for multiple hypothesis tests |
| Group-bootstrap intervals | Quantify uncertainty while preserving related observations |
| Clustered regression | Explore associations after accounting for conversation length |
| OLS vs. Theil–Sen | Evaluate sensitivity of certainty slopes to outliers |
| LDA document completion | Evaluate topic-model predictive fit on withheld tokens |

The forecasting corpus is lexical-only; no HH-RLHF paired metric comparison in this corpus survived Holm correction. This is not evidence that all preference-related effects are absent. The separate descriptive corpus and semantic analyses answer different questions.

These statistical analyses are exploratory and do not establish causal relationships.

## Research application and engineering

The read-only Flask dashboard exposes actual aggregate research artifacts, including forecasting metrics, source transfer results, statistical reports and experiment configuration. It does not serve fabricated demonstration statistics or publish raw conversations.

| Layer | Implementation |
| --- | --- |
| Ingestion and data processing | Python, Pandas, Hugging Face Datasets, JSONL, Parquet |
| Semantic representation | Sentence-Transformers / Sentence-BERT |
| Classical machine learning | Scikit-learn, XGBoost |
| Sequential learning | PyTorch GRU |
| Topic modeling and statistics | Gensim, SciPy, Statsmodels |
| Experiment tracking | MLflow with verified local SQLite tracking |
| Reporting | Flask research dashboard, JSON/CSV reports |
| Deployment | Locally verified dashboard-only Docker image |
| Quality and reproducibility | Automated tests, versioned outputs, grouped split manifests, dependency snapshot |

Docker verification built the image and served the large-run health, forecasting and transfer reports from a read-only result mount. This verifies local dashboard deployment, not a commercial production inference service.

### Repository navigation

| Component | Responsibility |
| --- | --- |
| [pipeline/ingest.py](pipeline/ingest.py) | Source ingestion, conversation normalization and length-aware sampling |
| [pipeline/score_corpus.py](pipeline/score_corpus.py) | Shared behavioral feature extraction and corpus scoring |
| [pipeline/forecast.py](pipeline/forecast.py) | Forecast construction, grouped evaluation, model comparison and transfer tests |
| [pipeline/evaluation.py](pipeline/evaluation.py) | Descriptive research and statistical evaluation |
| [pipeline/topics.py](pipeline/topics.py) | Topic discovery and evaluation |
| [pipeline/dashboard.py](pipeline/dashboard.py) | Read-only research reports |
| [tests/](tests/) | Metric correctness, grouping, evaluation and integration checks |
| [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) | Detailed research evidence and limitations |
| [requirements.txt](requirements.txt) | Portable dependency specification |
| [requirements-macos.lock](requirements-macos.lock) | Snapshot of the environment used for the reported study |

Raw data, model weights, local experiment stores and credentials are intentionally excluded from version control to protect privacy and keep the research repository maintainable.

## Research limitations

- **Construct validity:** Lexical certainty, semantic displacement and reframing are observable proxies. They cannot establish unjustified authority without independent human assessment.
- **Source confounding:** Dataset identity and response length explain a substantial portion of the predictive signal. Generalization beyond source characteristics is not established.
- **Class imbalance:** Only 71 of 1,144 held-out windows are positive, limiting confidence in performance estimates.
- **Calibration:** Weighted classifiers' outputs are not validated probabilities.
- **Coverage:** PPAR is available in fewer than 1% of the larger forecasting corpus; no valid measurement is different from no disagreement.
- **Selection bias:** Forecasting requires six assistant responses with measurable certainty; its conclusions are conditional on such conversations.
- **Language and context:** English lexical rules and conservative event patterns require multilingual, contextual and sarcasm-aware validation.
- **Exploratory reuse:** 239 large-test conversation IDs appeared in an earlier exploratory corpus. This is not evidence of within-run group leakage, but the larger experiment is not an untouched confirmatory test.
- **Deployment scope:** The dashboard was verified locally; the models are not validated operational alerting systems.

### Future research

Independent human annotation and inter-annotator agreement are the next steps for validating authority drift itself. Additional research can examine continuous certainty-slope forecasting, contextual pushback classification, validation-only probability calibration, and transfer evaluation using a genuinely new set of conversation groups.

---

## Takeaway

Authority Drift demonstrates a complete workflow for turning unstructured human–AI dialogues into explicit, auditable measurements and testing predictive hypotheses against realistic negative controls.

The central finding is that lexical behavior provides some forecasting signal, but the current evidence does not establish reliable authority-drift detection or generalization beyond source-domain characteristics. The platform is designed to make that uncertainty measurable rather than hiding it behind a single score.

**Author:** Nishal Shah · [GitHub](https://github.com/xNishalShah)
