# Of Binary and Verse

**A Bayesian study of transformer representations during preparation for English-to-French poetry translation.**

This project extracts internal representations from **Qwen2.5-3B-Instruct** and models their progression across transformer blocks using a Bayesian Gaussian hidden Markov model (HMM). It asks whether recurring activation regimes can summarize that progression, how many states predict unseen activation sequences best, and how stable the inferred structure is across sampling seeds.

The implementation covers activation extraction, checkpoint reuse, training-only PCA, blocked Gibbs sampling, validation-based state-count selection, and Gaussian baselines.

**Scope:** Qwen's weights remain frozen. Measurements are taken at the final prompt-token position **before the first output token is generated**. The project models activation sequences, not French translation quality, and does not establish that hidden states correspond to linguistic operations.

## Implementation highlights

- Record the post-block residual-stream vector from all 36 Qwen transformer blocks: **36 × 2,048 coordinates per poem**.

- Process full prompts with cached, chunked prefill to reduce peak GPU memory.

- Save completed-poem checkpoints atomically and reuse matching checkpoints on restart.

- Skip and report malformed/empty records and, optionally, prompts exceeding the model context limit.

- Preserve whole-poem partitions, keeping exact duplicate texts together.

- Fit eight-dimensional PCA and scaling using training activations only.

- Load existing activations through an uncompressed, memory-mapped disk cache; compute PCA statistics in batches.

- Sample complete hidden paths with batched forward-filtering backward-sampling (FFBS), followed by conjugate parameter updates.

- Use a direct conjugate posterior sampler for the single-state baseline.

- Compare candidate state counts using posterior predictive validation scores and evaluate a separate-Gaussian-per-layer baseline.

## Setup

The main script is `qwen_hmm_memory_safe.py`. Commands below assume it is in the current directory. If it has been renamed, substitute its filename in the commands.

Create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy torch 'transformers>=4.45,<5' accelerate
```

The script's runtime components are:

| Component | Libraries / device |
| - | - |
| Qwen loading and extraction | PyTorch, Transformers; CUDA, MPS, or CPU |
| PCA and HMM inference | NumPy and SciPy; CPU |
| Predictive evaluation | NumPy and SciPy; CPU |

A CUDA GPU is recommended for full-corpus extraction. `--device cuda` does **not** move PCA or Gibbs sampling to the GPU. Model downloads require network access on the first run.

For notebook commands in Colab, prefix shell commands with `!`. Use `%cd` to change the notebook's working directory persistently.

## Input data

Provide poem JSON files in author directories:

```text
poetry_collection/collection/Author One/poem_a.json
poetry_collection/collection/Author One/poem_b.json
poetry_collection/collection/Author Two/poem_c.json
```

Example record:

```json
{
  "author": "Example Author",
  "title": "Example Poem",
  "classification": "Free Verse",
  "text": [
    "The moon rests above the sea,",
    "And leaves its silver light with me."
  ]
}
```

The required `text` field is a nonempty list of strings. Lines are joined with newline characters, preserving blank lines, punctuation, and spacing while removing stray byte-order marks. Other fields are retained as source metadata; titles and author fields are not separately added to the model prompt.

Author directories and filenames are read in sorted order. `--limit` counts valid loaded poems in that order; it is **not random subsampling**. Invalid records are skipped and reported by default; `--strict-collection` makes them fatal errors.

Every poem uses the same instruction:

> Translate this English poem into French. Preserve its line breaks. Output only the French translation, without an introduction.

The tokenizer applies the model's chat template, including the generation prompt. Extraction records activations without generating a full translation.

## Workflow

### 1. Check the sampler with synthetic data

This runs a small two-state experiment without loading Qwen or requiring a GPU:

```bash
python -u qwen_hmm_memory_safe.py \
  --demo \
  --states 2 \
  --iterations 200 \
  --burn 100 \
  --thin 5 \
  --seed 0 \
  --out runs/synthetic
```

The script saves the known synthetic states and prints final state-recovery accuracy allowing for a swap of the two state labels. This is a smoke test, not a general convergence diagnostic.

### 2. Extract activations and reserve the data split

```bash
python -u qwen_hmm_memory_safe.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --device cuda \
  --collection poetry_collection/collection \
  --extract-only \
  --prefill-chunk-size 64 \
  --skip-overlong \
  --test-fraction 0.15 \
  --validation-fraction 0.2 \
  --split-seed 42 \
  --out extraction
```

For an initial extraction smoke test, add `--limit 8` and use a separate output directory. CPU and supported Apple Silicon extraction can be requested with `--device cpu` or `--device mps`.

`--skip-overlong` omits entire prompts exceeding the configured context limit; it does not truncate poems or automatically skip GPU out-of-memory failures. Smaller prefill chunks reduce temporary memory use but do not remove the growing KV cache.

The split reserves 15% of poem groups for test, then assigns 20% of the remaining development groups to validation: approximately **68% training, 17% validation, and 15% test**. Actual poem counts can differ slightly because duplicate texts stay together. Related variants require explicit group IDs through `--groups`; author-level grouping is not automatic.

Extraction is complete when the script prints:

```text
Extraction-only complete. No PCA or HMM fitting was performed.
```

Per-poem checkpoints are reusable before the combined archive has finished saving. To resume extraction, rerun the same command with the same output/checkpoint directory and matching inputs, model, and environment. Checkpoint signatures are validated; mismatches raise an error instead of silently reusing incompatible data.

### 3. Create a split from existing activations, if needed

If `activations.npz` already exists but the split was never saved:

```bash
python -u qwen_hmm_memory_safe.py \
  --activations extraction/activations.npz \
  --extract-only \
  --test-fraction 0.15 \
  --validation-fraction 0.2 \
  --split-seed 42 \
  --out extraction
```

This reads metadata and the activation-array header without loading the full activation array or running Qwen. If a split already exists, keep using that manifest for comparable experiments rather than creating a new partition.

### 4. Fit HMMs and compare state counts

```bash
python -u qwen_hmm_memory_safe.py \
  --activations extraction/activations.npz \
  --split-file extraction/data_split.json \
  --select-k 1 2 3 4 5 6 8 \
  --pca-dim 8 \
  --batch-poems 32 \
  --iterations 600 \
  --burn 300 \
  --thin 5 \
  --seed 0 \
  --out runs/k_selection_seed0
```

PCA and scaling are fitted on training observations, then reused for validation. One transformation is shared by all candidate state counts within the run. The highest mean validation log posterior predictive density selects the candidate.

Repeat with `--seed 1` and `--out runs/k_selection_seed1`, then seed 2 with its own output directory. Keep the split, PCA dimension, candidate set, and sampling schedule unchanged for seed comparisons.

**Only the selected candidate's parameter/path samples are saved.** Validation scores for all candidates are included in `k_selection.json`. Restarting fitting begins a new fit; it does not resume an interrupted Gibbs chain. The activation disk cache is reused, but PCA is recomputed.

### 5. Run the layer-specific Gaussian baseline

```bash
python -u qwen_hmm_memory_safe.py \
  --activations extraction/activations.npz \
  --split-file extraction/data_split.json \
  --layer-baseline \
  --pca-dim 8 \
  --batch-poems 32 \
  --out runs/layer_baseline
```

This fits one diagonal Gaussian per known layer, sharing each layer's distribution across training poems. It has no hidden state assignments or transition matrix and uses analytic conjugate posterior predictive evaluation rather than Gibbs sampling.

### 6. Optional fixed-state-count fit

Replace `--select-k ...` with `--states 8` and use a new output directory to fit a fixed-size HMM. With a saved split, **this mode fits PCA and the HMM on the whole development set (training plus validation)**, excluding test. It does not produce the same training-only fit used during state-count selection.

The current CLI reserves test observations but does not provide a dedicated final test-scoring command. The reported experiments below are validation-only.

## Model and inference

For poem `n` and layer `l`, the observation `x[n,l]` is a PCA-transformed, scaled activation vector. Its hidden state `z[n,l]` takes one of `K` labels. The model uses:

- An initial-state probability vector `pi` with a unit-concentration Dirichlet prior.

- One shared `K × K` transition matrix, with an independent unit-concentration Dirichlet prior on each row.

- One `D`-dimensional Gaussian emission per hidden state, shared across poems and layers assigned to that state.

- Diagonal emission covariances: `Sigma[k] = diag(var[k])`.

- Independent state-coordinate prior pairs: `var[k,j] ~ InverseGamma(3, 2)` and `mu[k,j] | var[k,j] ~ Normal(0, var[k,j] / 0.1)`.

For `K > 1`, each blocked Gibbs iteration:

1. Samples every poem's complete hidden path using FFBS.

2. Updates `pi` from first-state counts.

3. Updates transition rows from within-poem transition counts.

4. Updates each variance with its mean integrated out, then samples the mean conditional on that variance.

FFBS uses batches of up to **256 poems**, with shared parameters held fixed until all paths have been sampled. This preserves the conditional updates while reducing Python overhead. The CLI's `--batch-poems` option controls PCA/projection and predictive-scoring batches, **not this internal FFBS batch size**.

For `K = 1`, paths are fixed to zero and `pi = T = 1`. The script computes emission sufficient statistics once and draws directly from the conjugate posterior. These are independent joint emission-parameter draws.

With 600 iterations, burn-in 300, and thinning 5, the script retains **60 draws**. Every iteration updates the unknowns; thinning controls retention only. Burn-in and thinning do not establish convergence.

## Evaluation

For each validation activation sequence, the forward algorithm sums over possible hidden paths. Sequence densities are averaged across retained parameter draws, then logged; these log scores are averaged across validation poems. This is **log of the mean predictive density**, rather than mean log likelihood across parameter draws.

Higher scores are better. Negative and positive values are both valid for continuous log densities. Compare scores only with matching observations, splits, and PCA/scaling coordinates. Scores for different PCA dimensions are not directly comparable on the same density scale.

Evaluation considers:

1. Predictive performance against the global and layer-specific Gaussian baselines.

2. Sensitivity of scores and selected `K` to the sampling seed.

3. Within-layer modal-state agreement and the prevalence of complete inferred paths.

State-assignment agreement is descriptive, not translation accuracy. State labels are arbitrary; align labels before combining state-specific parameter summaries across chains. Do not average numerical state IDs.

## Reported results

The recorded corpus contains **12,526 poems** after skipping two overlong prompts. Its fixed split contains **8,519 training, 2,129 validation, and 1,878 test poems**.

| Model | Selected K | Mean validation log predictive density |
| - | -: | -: |
| Single Gaussian, seed 0 | 1 | -408.08 |
| HMM, seed 0 | 6 | 91.14 |
| HMM, seed 1 | 8 | 118.65 |
| HMM, seed 2 | 8 | 117.67 |
| Gaussian per layer | Not applicable | **517.05** |

Within-layer modal-state agreement in each selected model's final training-path draw was **99.92%, 99.15%, and 99.39%**, respectively. Complete-path agreement with the most common sequence was **97.56%, 72.73%, and 81.24%**.

The HMM improves on one global Gaussian but underperforms layer-specific distributions. Its inferred states closely track transformer depth, while the preferred state count and some candidate scores depend on sampling initialization. These results support a compact statistical description of depth-associated activation regimes, not an identification of linguistic operations. The reserved test set has not been evaluated.

## Output files

| File | Contents |
| - | - |
| `extraction/activations.npz` | Raw activation array and extraction metadata |
| `extraction/checkpoints/*.npz` | Completed-poem activations, metadata, and reuse signatures |
| `collection_report.json` | Loaded/skipped collection records and reasons |
| `extraction_report.json` | Completed and overlong-skipped extraction records for the current scan |
| `data_split.json` | Fixed train/validation/test indices, split settings, and dataset signature |
| `extraction/activations_cache/activations.npy` | Reusable uncompressed, memory-mapped activation cache |
| `projection.npz` | Training-fitted center, PCA components, and coordinate scales |
| `k_selection.json` | Scores for every candidate and selected state count |
| `posterior_samples.npz` | Retained draws of `Z`, `pi`, `A`, `mu`, and `var` for the selected fit |
| `final_sample.npz` | One final joint draw of the same quantities |
| `metadata.json` | Extraction information, or fitting settings and source metadata |
| `layer_posterior.npz` | Conjugate posterior parameters for the layer baseline |
| `layer_baseline.json` | Baseline validation score, per-poem scores, and split indices |

Files are written beneath the corresponding `--out` directory unless a cache/checkpoint path is overridden. `--states` with a split also saves `fit_indices.json` for the development rows used. Selection does not automatically refit the winner on development data.

In posterior files, **`A` means the transition matrix** (written `T` in the report); it does not mean the observed activation dataset. With `S` retained draws, posterior array shapes are:

| Key | Shape |
| - | - |
| `Z` | `(S, N_fit, L)` |
| `pi` | `(S, K)` |
| `A` | `(S, K, K)` |
| `mu` | `(S, K, D)` |
| `var` | `(S, K, D)` |

Inspect a completed fit:

```python
import json
import numpy as np

with open("runs/k_selection_seed0/k_selection.json") as handle:
    report = json.load(handle)
print("Selected K:", report["best_k"])
for row in report["comparison"]:
    print(row["K"], row["mean_log_predictive"])

with np.load("runs/k_selection_seed0/final_sample.npz") as draw:
    print("Transition matrix:", draw["A"])
    print("Emission means:", draw["mu"])
    print("Emission variances:", draw["var"])
    print("Training path shape:", draw["Z"].shape)
```

The final draw is not a posterior average. Selection-mode `Z` rows follow `train_indices` in `k_selection.json`, rather than the full corpus order.

## Resource use and reproducibility

- **CPU fitting:** a GPU runtime does not accelerate the current NumPy/SciPy implementation. FFBS prints progress after the first iteration and every ten iterations thereafter.

- **Disk cache:** the first fitting run streams activations to an uncompressed `.npy` file. For this corpus, the activation values occupy approximately **3.44 GiB**; allow additional disk space for the archive, metadata, checkpoints, and results.

- **Memory:** batched PCA and memory mapping reduce fitting peaks, but metadata, covariance calculations, and posterior samples still use RAM. Full extraction still accumulates CPU activation arrays and stacks them at completion, so its final saving stage can require substantial RAM.

- **Batch controls:** lower `--batch-poems` for smaller PCA/projection/scoring workspaces. Lower `--prefill-chunk-size` for smaller extraction chunks. Neither flag reduces the number of poems used in a Gibbs iteration.

- **Colab:** copy small-file collections to local runtime storage for processing when possible, and back up activations/checkpoints/results to persistent storage before the runtime ends.

- **Stable extraction:** preserve input order and matching source metadata, model revision, library versions, and dtype when reusing checkpoints. `--revision` can pin a model commit; extraction metadata records the resolved revision.

- **Stable evaluation:** reuse the saved split, keep PCA settings fixed, vary `--seed`, and use a separate output directory for each experiment. Existing output files can be overwritten.

- **Split limitations:** only exact duplicate text is grouped automatically. Distinct poems by the same author can occur in different partitions; related variants need explicit grouping.

- **Corpus distribution:** poem files and model weights must be obtained separately. Check the original sources' usage terms before redistributing text or archives containing poem metadata.

## Limitations and future work

The model assumes one shared transition matrix, diagonal Gaussian emissions, and first-order hidden-state dependence. Eight PCA coordinates may discard translation-relevant features. Block-level observations do not isolate attention heads or circuits, and one prompt position does not describe the full generation process.

Next steps include longer/additional chains with convergence diagnostics, validation of larger candidate state counts, final evaluation on the reserved test set, condition- or layer-dependent transition models, and measurements at additional generated-token positions. Matched prompt/poem controls and targeted interventions are needed before assigning linguistic meanings to the inferred states.
