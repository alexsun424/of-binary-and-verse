"""Qwen activations -> Bayesian Gaussian HMM (one shared transition matrix).

Install: pip install numpy scipy torch 'transformers>=4.45,<5' accelerate
Sampler-only demo: python qwen_hmm.py --demo --out demo_run
Actual input: python qwen_hmm.py --poem 'The moon rests / Above the sea.'
Dataset: python qwen_hmm.py --poems poems.json --states 3 --out experiment
Author folders: python qwen_hmm.py --collection poetry_collection/collection --limit 10
Apple Silicon: add --device mps. CPU fallback: --device cpu.
With no input option, read poetry_collection/collection next to this script.
Reuse saved activations: python qwen_hmm.py --activations experiment/activations.npz
Select K: python qwen_hmm.py --activations experiment/activations.npz --select-k 1 2 3 4
Related poem variants: add --groups groups.json (one source-poem ID per input).
Extract only and reserve test poems: add --extract-only --test-fraction 0.15
Later fitting: --activations run/activations.npz --split-file run/data_split.json
Layer baseline: --activations run/activations.npz --split-file run/data_split.json --layer-baseline
CUDA memory: --prefill-chunk-size 256 (default); lower to 64 for long prompts.
Completed poems are checkpointed under <out>/checkpoints and reused on rerun.
To omit whole poems exceeding model context (without truncation): --skip-overlong
PCA uses up to 8 coordinates by default. Change with --pca-dim.

poems.json must be a JSON array of poem strings. Use actual newlines for lines.
The --poem option can be repeated. No LLM training is performed.

Model (after training-only PCA and scaling):
  pi ~ Dirichlet(ones(K)); A[k,:] ~ Dirichlet(ones(K))
  z[n,0] ~ Categorical(pi); z[n,l] ~ Categorical(A[z[n,l-1],:])
  x[n,l] | z[n,l]=k ~ Normal(mu[k], diag(var[k]))
  var[k,j] ~ InverseGamma(a0=3, b0=2)
  mu[k,j] | var[k,j] ~ Normal(0, var[k,j]/kappa0), kappa0=0.1
There are no experimental-condition-specific matrices in this baseline.
Layer index is the sequence index, NOT generation time.
"""

import argparse
import hashlib
import json
import os
import shutil
import zipfile
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp


def load_poetry_collection(collection_dir=None, limit=None, report_path=None,
                           strict=False, progress_every=100):
    """Read collection/author/*.json in a deterministic order.

    Defaults to <this script's directory>/poetry_collection/collection, NOT
    the process working directory. Explicit paths are relative to cwd.
    Join each JSON text list with newlines, keeping blank lines, punctuation,
    and spacing. Remove stray U+FEFF byte-order marks from text.
    Return (poem_strings, aligned_source_metadata). No title/author is added
    to the model prompt. Empty/malformed records are skipped and reported;
    strict=True restores fail-fast behavior. Actual filesystem I/O failures
    still raise errors, so Drive failures do not silently discard the corpus.
    limit counts VALID poems. report_path saves counts and skipped file reasons.
    """
    root = (Path(collection_dir).expanduser() if collection_dir is not None
            else Path(__file__).resolve().parent / "poetry_collection" / "collection")
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Poem collection directory not found: {root}")
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer or None")
    poems, metadata, skipped = [], [], []
    processed = 0
    print(f"Reading poetry collection: {root}", flush=True)

    def write_report():
        if report_path is not None:
            destination = Path(report_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps({
                "collection_root": str(root), "files_examined": processed,
                "valid_poems_loaded": len(poems), "skipped_count": len(skipped),
                "limit": limit, "skipped": skipped,
                "loaded": [{"source_id": item["source_id"],
                            "source_path": item["source_path"],
                            "author": item.get("author") or item["author_directory"],
                            "title": item.get("title") or Path(item["source_path"]).stem}
                           for item in metadata],
            }, indent=2, ensure_ascii=False), encoding="utf-8")

    def print_summary():
        print(f"Collection summary: {processed} JSON files examined; "
              f"{len(poems)} valid poems loaded for Qwen; {len(skipped)} files skipped.",
              flush=True)
        if limit is not None and len(poems) >= limit:
            print("Stopped at --limit; remaining files were not examined.", flush=True)
        if report_path is not None:
            print(f"Collection report: {report_path}", flush=True)

    def reject(path, reason):
        skipped.append({"source_path": str(path), "reason": reason})
        if strict:
            write_report()
            raise ValueError(f"{reason}: {path}")
        print(f"Skipping {path}: {reason}", flush=True)

    authors = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name)
    for author_dir in authors:
        files = sorted((p for p in author_dir.iterdir()
                        if p.is_file() and p.suffix.lower() == ".json"),
                       key=lambda p: p.name)
        for path in files:
            processed += 1
            if progress_every and processed % progress_every == 0:
                print(f"Examined {processed} files; loaded {len(poems)} valid poems; "
                      f"skipped {len(skipped)}", flush=True)
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except OSError as error:
                write_report()
                raise OSError(f"Could not access poem file {path}: {error}") from error
            except (UnicodeError, json.JSONDecodeError) as error:
                reject(path, f"Invalid JSON or text encoding ({error})")
                continue
            if not isinstance(data, dict):
                reject(path, "Expected a JSON object")
                continue
            lines = data.get("text")
            if (not isinstance(lines, list) or not lines
                    or any(not isinstance(line, str) for line in lines)):
                reject(path, "Expected a nonempty list of strings in 'text'")
                continue
            poem = "\n".join(line.replace("\ufeff", "") for line in lines)
            if not poem.strip():
                reject(path, "Poem text is empty or whitespace-only")
                continue
            source = {key: value for key, value in data.items() if key != "text"}
            source.update({"source_path": str(path),
                           "source_id": path.relative_to(root).as_posix(),
                           "author_directory": author_dir.name})
            poems.append(poem)
            metadata.append(source)
            author_label = str(source.get("author") or author_dir.name).replace("\n", " ")
            title_label = str(source.get("title") or path.stem).replace("\n", " ")
            print(f"Loaded poem {len(poems)}: {author_label} — {title_label}", flush=True)
            if limit is not None and len(poems) >= limit:
                write_report()
                print_summary()
                return poems, metadata
    write_report()
    print_summary()
    if not poems:
        raise ValueError(f"No valid nonempty poem JSONs found under {root}/<author>/*.json")
    return poems, metadata


def capture_prompt_activations(model, inputs, chunk_size=256):
    """Record final-prompt-position block outputs without full-sequence logits.

    Process the ENTIRE causal prompt in chunks with a fresh per-poem KV cache.
    Chunks retain earlier context through the cache; this is not truncation.
    Only hooks from the final chunk are copied to CPU. Compute vocabulary
    logits only for the final position. chunk_size=0 runs one uncached pass
    for equivalence checks. Chunking may introduce floating-point differences.
    """
    import torch
    if chunk_size < 0:
        raise ValueError("chunk_size must be nonnegative")
    blocks = model.model.layers
    length = inputs["input_ids"].shape[1]
    if length < 1:
        raise ValueError("Cannot record an empty token sequence")
    captured = [None] * len(blocks)
    collect_final = False

    def make_hook(index):
        def hook(module, args, output):
            if collect_final:
                hidden = output[0] if isinstance(output, tuple) else output
                captured[index] = hidden[0, -1, :].detach().float().cpu().numpy().copy()
        return hook

    handles, past = [], None
    step = chunk_size or length
    try:
        for index, block in enumerate(blocks):
            handles.append(block.register_forward_hook(make_hook(index)))
        with torch.inference_mode():
            for start in range(0, length, step):
                end = min(start + step, length)
                collect_final = end == length
                kwargs = {"input_ids": inputs["input_ids"][:, start:end],
                          "past_key_values": past, "use_cache": chunk_size > 0,
                          "return_dict": True, "output_attentions": False,
                          "output_hidden_states": False}
                if "attention_mask" in inputs:
                    # Mask covers all cached tokens plus the current chunk.
                    kwargs["attention_mask"] = inputs["attention_mask"][:, :end]
                outputs = model.model(**kwargs)
                if collect_final:
                    logits = model.lm_head(outputs.last_hidden_state[:, -1:, :])
                    next_id = int(logits[0, -1].argmax())
                    del logits
                past = outputs.past_key_values if chunk_size > 0 else None
                del outputs
    finally:
        for handle in handles:
            handle.remove()
        past = None
    if any(vector is None for vector in captured):
        raise RuntimeError("A decoder block hook did not run")
    return np.stack(captured), next_id


def save_poem_checkpoint(path, activations, metadata, signature):
    """Atomically save one completed poem. Never store a partial forward pass."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, activations=activations,
                        metadata=json.dumps(metadata, ensure_ascii=False), signature=signature)
    temporary.replace(path)


def load_poem_checkpoint(path, signature):
    """Reuse a completed poem only if its input/model signature matches."""
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["signature"]) != signature:
            raise ValueError(f"Checkpoint input/model mismatch: {path}. Use a new --out directory.")
        vector = saved["activations"]
        if vector.ndim != 2 or not np.isfinite(vector).all():
            raise ValueError(f"Invalid activation checkpoint: {path}")
        metadata = json.loads(str(saved["metadata"]))
    return vector, metadata


def record_qwen(poems=None, model_id="Qwen/Qwen2.5-3B-Instruct", revision="main",
                poem_metadata=None, collection_dir=None, limit=None, device="auto",
                prefill_chunk_size=256, checkpoint_dir=None, skip_overlong=False,
                extraction_report_path=None):
    """Exact post-block residuals at the last prompt token, before token 1.

    Hooks avoid mixing the final normalized representation into the last block.
    One unpadded prompt at a time, chunked with KV caching to lower peak memory.
    If poems is omitted, load author-folder JSONs via load_poetry_collection.
    Metadata is saved separately; only joined poem text enters the prompt.
    Load onto one explicit device; do not use Accelerate automatic offloading.
    The complete model must fit in that device's available memory.
    """
    if poems is None:
        if poem_metadata is not None:
            raise ValueError("poem_metadata must accompany explicit poems")
        poems, poem_metadata = load_poetry_collection(collection_dir, limit)
    elif collection_dir is not None or limit is not None:
        raise ValueError("collection_dir/limit apply only when poems is omitted")
    if (not isinstance(poems, list) or not poems
            or any(not isinstance(poem, str) or not poem.strip() for poem in poems)):
        raise ValueError("poems must be a nonempty list of nonempty strings")
    if poem_metadata is not None and len(poem_metadata) != len(poems):
        raise ValueError("Need one source metadata record per poem")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device = torch.device(device)
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("Choose cpu, mps, cuda, or cuda:<index>; meta is not a data device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu or --device mps")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise ValueError("MPS is unavailable in this PyTorch install; use --device cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device.type == "mps":
        dtype = torch.float16
    print(f"Loading {model_id} on {device} ({dtype}); automatic offloading disabled.",
          flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype,
        device_map=None, low_cpu_mem_usage=False, attn_implementation="sdpa"
    )
    meta_names = [name for name, tensor in model.named_parameters() if tensor.is_meta]
    meta_names += [name for name, tensor in model.named_buffers() if tensor.is_meta]
    if meta_names:
        raise RuntimeError(
            "Model loading left tensors on the meta device: " + ", ".join(meta_names[:5])
            + ". Restart Python and reload the pretrained checkpoint; "
            "to_empty() would not restore pretrained weights."
        )
    model = model.to(device).eval()
    model.requires_grad_(False)
    blocks = model.model.layers  # Qwen2/Qwen2.5 decoder blocks
    # Never infer the input device from an embedding that could be offloaded/meta.
    sequences, metadata, skipped_examples = [], [], []

    def write_extraction_report():
        if extraction_report_path is not None:
            destination = Path(extraction_report_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp.json")
            temporary.write_text(json.dumps({
                "input_poems_count": len(poems), "completed_count": len(sequences),
                "skipped_count": len(skipped_examples), "skip_overlong": skip_overlong,
                "skipped": skipped_examples,
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            temporary.replace(destination)

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"Completed-poem checkpoints: {checkpoint_dir}", flush=True)
    for n, poem in enumerate(poems):
        messages = [{"role": "user", "content": (
            "Translate this English poem into French. Preserve its line breaks. "
            "Output only the French translation, without an introduction.\n\n" + poem
        )}]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        length = inputs["input_ids"].shape[1]
        context_limit = getattr(model.config, "max_position_embeddings", None)
        source = poem_metadata[n] if poem_metadata is not None else {}
        label = source.get("title") or source.get("source_id") or f"poem {n + 1}"
        if context_limit and length > context_limit:
            if skip_overlong:
                skipped_examples.append({
                    "collection_index": n, "source_metadata": source,
                    "label": label, "reason": "model_context_limit_exceeded",
                    "token_count": length, "context_limit": context_limit,
                })
                write_extraction_report()
                print(f"Skipping overlong prompt {n + 1}/{len(poems)}: {label}; "
                      f"{length} tokens > {context_limit}. No truncation.", flush=True)
                del inputs
                continue
            write_extraction_report()
            raise ValueError(f"Prompt {n + 1} has {length} tokens, exceeding model context "
                             f"{context_limit}. No truncation was performed; prior checkpoints are retained. "
                             "Add --skip-overlong to omit and report such whole poems.")
        print(f"Processing prompt {n + 1}/{len(poems)}: {length} tokens; {label}", flush=True)
        token_ids = inputs["input_ids"][0].tolist()
        signature_data = {"model": model_id, "revision": revision,
                          "resolved_revision": getattr(model.config, "_commit_hash", None),
                          "transformers_version": transformers.__version__,
                          "torch_version": torch.__version__, "dtype": str(dtype),
                          "measurement": "post-decoder-block residual, last prompt position",
                          "token_ids": token_ids, "source_metadata": source}
        signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True,
                                              ensure_ascii=False).encode("utf-8")).hexdigest()
        checkpoint = checkpoint_dir / f"{n:06d}.npz" if checkpoint_dir is not None else None
        if checkpoint is not None and checkpoint.exists():
            captured, saved_metadata = load_poem_checkpoint(checkpoint, signature)
            if captured.shape[0] != len(blocks):
                raise ValueError(f"Checkpoint layer count mismatch: {checkpoint}")
            sequences.append(captured)
            saved_metadata.setdefault("collection_index", n)
            metadata.append(saved_metadata)
            print(f"Reused completed prompt {n + 1}/{len(poems)}", flush=True)
            del inputs
            continue
        inputs = {key: value.to(device) for key, value in inputs.items()}
        try:
            captured, next_id = capture_prompt_activations(model, inputs, prefill_chunk_size)
        except torch.cuda.OutOfMemoryError as error:
            raise RuntimeError(
                f"CUDA OOM for prompt {n + 1} ({length} tokens; {label}). "
                "Completed poems are checkpointed if a checkpoint directory is enabled. "
                "Rerun with the SAME --out and --prefill-chunk-size 64 (or smaller). "
                "The whole poem is retained. If it still does not fit, use a GPU with more memory."
            ) from error
        example_metadata = {
            "poem": poem, "rendered_prompt": rendered,
            "collection_index": n,
            "source_metadata": source, "token_ids": token_ids,
            "token_count": length, "prefill_chunk_size": prefill_chunk_size,
            "recorded_position_zero_based": length - 1,
            "recorded_token": tokenizer.convert_ids_to_tokens(
                int(inputs["input_ids"][0, -1])
            ),
            "greedy_first_token": tokenizer.decode([next_id]),
        }
        if checkpoint is not None:
            save_poem_checkpoint(checkpoint, captured, example_metadata, signature)
        sequences.append(captured)
        metadata.append(example_metadata)
        if len(sequences) % 100 == 0:
            write_extraction_report()
        print(f"Recorded prompt {n + 1}/{len(poems)}: {len(blocks)} layers", flush=True)
        del inputs
    write_extraction_report()
    print(f"Extraction summary: {len(sequences)} poems recorded/reused; "
          f"{len(skipped_examples)} overlong poems skipped.", flush=True)
    if not sequences:
        raise ValueError("No activations collected; all inputs exceeded model context.")
    info = {"model_id": model_id, "requested_revision": revision,
            "resolved_revision": getattr(model.config, "_commit_hash", None),
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__, "dtype": str(dtype),
            "device": str(device), "automatic_offloading": False,
            "measurement": "post-decoder-block residual, last prompt position",
            "input_poems_count": len(poems), "skip_overlong": skip_overlong,
            "skipped_examples": skipped_examples,
            "examples": metadata}
    return np.stack(sequences), info


class ActivationDimensions:
    """Dataset identity for split-only commands; holds no activation values."""
    def __init__(self, shape):
        self.shape = tuple(shape)

    def __len__(self):
        return self.shape[0]


def load_saved_activations(path, metadata_only=False, cache_dir=None):
    """Read metadata/header only, or stream NPY to disk and memory-map it.

    mmap_mode cannot memory-map an array inside a compressed NPZ. The cache
    is an uncompressed NPY, written atomically and reused while the source
    archive identity is unchanged. Keep the archive as the authoritative data.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo("activations.npy")
        with archive.open(member) as stream:
            version = np.lib.format.read_magic(stream)
            readers = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}
            if version not in readers:
                raise ValueError(f"Unsupported activation NPY header: {version}")
            shape, _, dtype = readers[version](stream)
        if len(shape) != 3 or min(shape) < 1 or dtype.hasobject:
            raise ValueError("Expected numeric, nonempty (N,L,D) activations")
        with archive.open("metadata.npy") as stream:
            info = json.loads(str(np.lib.format.read_array(stream, allow_pickle=False)))
        print(f"Activation shape: {shape}; dtype: {dtype}", flush=True)
        if metadata_only:
            print("Split-only: activation values will not be loaded.", flush=True)
            return ActivationDimensions(shape), info
        cache_dir = Path(cache_dir) if cache_dir else path.parent / (path.stem + "_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / "activations.npy"
        stamp = cache_dir / "source.json"
        stat = path.stat()
        identity = {"path": str(path.resolve()), "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns, "crc": member.CRC,
                    "member_size": member.file_size}
        valid = False
        if cache.exists() and stamp.exists():
            try:
                valid = (json.loads(stamp.read_text()) == identity
                         and cache.stat().st_size == member.file_size)
            except (OSError, ValueError):
                pass
        if not valid:
            required = member.file_size
            if shutil.disk_usage(cache_dir).free < required + 64 * 1024**2:
                raise OSError(f"Need at least {required / 1024**3:.2f} GiB free for NPY cache")
            temporary = cache.with_suffix(".npy.partial")
            print(f"Streaming {required / 1024**3:.2f} GiB to disk cache: {cache}", flush=True)
            try:
                with archive.open(member) as source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target, length=8 * 1024**2)
                os.replace(temporary, cache)
                stamp.write_text(json.dumps(identity, indent=2), encoding="utf-8")
            finally:
                temporary.unlink(missing_ok=True)
        else:
            print(f"Reusing disk cache: {cache}", flush=True)
    raw = np.load(cache, mmap_mode="r", allow_pickle=False)
    if raw.shape != tuple(shape) or raw.dtype != dtype:
        raise ValueError("Cache shape/dtype mismatch; remove cache directory and retry")
    return raw, info


def activation_batches(raw, indices=None, batch_poems=64):
    """Copy/convert only a small batch, including for arbitrary split indices."""
    if batch_poems < 1:
        raise ValueError("batch_poems must be positive")
    indices = np.arange(len(raw)) if indices is None else np.asarray(indices, dtype=int)
    for offset in range(0, len(indices), batch_poems):
        batch = np.asarray(raw[indices[offset:offset + batch_poems]], dtype=np.float64)
        if batch.ndim != 3 or not np.isfinite(batch).all():
            raise ValueError("Activations must be finite (N,L,D) arrays")
        yield offset, batch


def fit_projection(raw, dimensions=8, indices=None, batch_poems=64):
    """Exact covariance PCA using bounded batches, fitted on training only.

    Uses O(D**2 + batch_poems*L*D) workspace instead of a full centered
    corpus and full SVD output. This changes numerical implementation, not
    the Gaussian HMM or the train/validation rules. PCA signs may differ.
    """
    selected = np.arange(len(raw)) if indices is None else np.asarray(indices, dtype=int)
    if len(raw.shape) != 3 or len(selected) == 0:
        raise ValueError("Expected nonempty (N,L,D) training data")
    d = raw.shape[-1]
    count, center = 0, np.zeros(d)
    scatter = np.zeros((d, d)) if dimensions is not None else np.zeros(d)
    print(f"Fitting training-only PCA/scaling: {len(selected)} poems, batches of {batch_poems}", flush=True)
    for offset, batch in activation_batches(raw, selected, batch_poems):
        flat = batch.reshape(-1, d)
        n = len(flat)
        mean = flat.mean(axis=0)
        centered = flat - mean
        delta = mean - center
        within = centered.T @ centered if dimensions is not None else (centered**2).sum(axis=0)
        between = np.outer(delta, delta) if dimensions is not None else delta**2
        scatter += within + between * (count * n / (count + n))
        center += delta * (n / (count + n))
        count += n
        if offset == 0 or (offset // batch_poems + 1) % 20 == 0:
            print(f"PCA statistics: {min(offset + batch_poems, len(selected))}/{len(selected)} poems", flush=True)
    if min(count, d) < 2:
        raise ValueError("Need at least two observations and coordinates")
    if dimensions is None:
        projection = {"center": center, "components": np.empty((0, d)),
                      "scale": np.maximum(np.sqrt(np.maximum(scatter / count, 0)), 1e-8),
                      "method": np.asarray("standardize")}
    else:
        if not isinstance(dimensions, (int, np.integer)) or dimensions < 1:
            raise ValueError("dimensions must be a positive integer or None")
        print(f"Diagonalizing {d} x {d} PCA covariance matrix", flush=True)
        eigenvalues, eigenvectors = np.linalg.eigh(scatter / count)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        rank = np.count_nonzero(eigenvalues > max(eigenvalues[0] * 1e-12, 1e-24))
        if rank == 0:
            raise ValueError("All activations are identical")
        keep = min(dimensions, rank)
        projection = {"center": center, "components": eigenvectors[:, :keep].T,
                      "scale": np.maximum(np.sqrt(eigenvalues[:keep]), 1e-8),
                      "method": np.asarray("pca_then_standardize")}
    return apply_projection(raw, projection, selected, batch_poems), projection


def emission_logpdf(x, mu, var):
    """Return (N,L,K) log densities for diagonal Gaussian emissions."""
    delta = x[:, :, None, :] - mu[None, None, :, :]
    return -0.5 * (np.log(2 * np.pi * var)[None, None, :, :]
                   + delta ** 2 / var[None, None, :, :]).sum(axis=-1)


def apply_projection(raw, projection, indices=None, batch_poems=64):
    """Project held-out data in batches with the fixed training transform."""
    selected = np.arange(len(raw)) if indices is None else np.asarray(indices, dtype=int)
    if raw.shape[-1] != len(projection["center"]):
        raise ValueError("Activation dimensions do not match projection")
    components = projection["components"]
    d = components.shape[0] if len(components) else raw.shape[-1]
    result = np.empty((len(selected), raw.shape[1], d), dtype=np.float64)
    for offset, batch in activation_batches(raw, selected, batch_poems):
        centered = batch - projection["center"]
        values = centered @ components.T if len(components) else centered
        result[offset:offset + len(batch)] = values / projection["scale"]
    return result


def sequence_loglikelihood(x, pi, transition, mu, var):
    """Forward algorithm: sum out ALL state paths, giving one log density/poem.

    Unlike ffbs(), retain the total probability mass rather than sampling Z.
    The held-out observations never update pi, A, mu or var.
    """
    logs = emission_logpdf(x, mu, var)
    log_a = np.log(np.maximum(transition, np.finfo(float).tiny))
    forward = np.log(np.maximum(pi, np.finfo(float).tiny))[None, :] + logs[:, 0]
    for layer in range(1, x.shape[1]):
        forward = logs[:, layer] + logsumexp(
            forward[:, :, None] + log_a[None, :, :], axis=1)
    return logsumexp(forward, axis=1)


def posterior_predictive_scores(x, samples, batch_poems=64):
    """Log posterior mean density, batched and accumulated in log space."""
    scores = np.empty(len(x))
    for offset in range(0, len(x), batch_poems):
        batch = x[offset:offset + batch_poems]
        total = np.full(len(batch), -np.inf)
        for draw in range(len(samples["pi"])):
            logs = sequence_loglikelihood(batch, samples["pi"][draw], samples["A"][draw],
                                          samples["mu"][draw], samples["var"][draw])
            total = np.logaddexp(total, logs)
        scores[offset:offset + len(batch)] = total - np.log(len(samples["pi"]))
    return scores


def fit_layer_baseline(x, kappa0=0.1, a0=3.0, b0=2.0):
    """One diagonal Gaussian per known layer, with the same NIG priors as HMM.

    Fit across training poems, separately for each layer and coordinate.
    Gaussian parameters are integrated out for scoring; no Gibbs is required.
    All parameter means/rates have shape (L,D), not (K,D).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite training data of shape (N,L,D)")
    count = len(x)
    average = x.mean(axis=0)
    scatter = ((x - average) ** 2).sum(axis=0)
    kappa = kappa0 + count
    mean = count * average / kappa
    shape = a0 + count / 2
    rate = b0 + 0.5 * scatter + kappa0 * count * average ** 2 / (2 * kappa)
    return {"mean": mean, "kappa": np.asarray(kappa),
            "shape": np.asarray(shape), "rate": rate}


def layer_predictive_scores(x, posterior):
    """Exact per-poem log posterior predictive for the layer Gaussian baseline.

    Integrating unknown mean/variance gives a Student-t for each coordinate.
    Sum log densities across coordinates/layers; do not average parameters.
    This measures the same per-poem predictive quantity as HMM scoring.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[1:] != posterior["mean"].shape or not np.isfinite(x).all():
        raise ValueError("Scoring data must match baseline layer/coordinate dimensions")
    kappa, shape, rate = posterior["kappa"], posterior["shape"], posterior["rate"]
    degrees = 2 * shape
    scale = np.sqrt(rate * (kappa + 1) / (shape * kappa))
    standardized = (x - posterior["mean"]) / scale
    logs = (gammaln((degrees + 1) / 2) - gammaln(degrees / 2)
            - 0.5 * np.log(degrees * np.pi) - np.log(scale)
            - (degrees + 1) / 2 * np.log1p(standardized ** 2 / degrees))
    return logs.sum(axis=(1, 2))


def compact_group_ids(groups, count):
    """Encode group labels without NumPy's fixed-width string padding.

    Poem texts may have very different lengths. np.asarray(texts) allocates
    count * longest_text_length Unicode characters, potentially tens of GiB.
    Sort Python labels first to preserve the previous np.unique ordering and
    seeded partitions for homogeneous string/integer group IDs.
    """
    if groups is None:
        return np.arange(count, dtype=np.int64)
    if isinstance(groups, (str, bytes)) or len(groups) != count:
        raise ValueError("Need exactly one group ID per poem")
    if isinstance(groups, np.ndarray) and groups.ndim != 1:
        raise ValueError("Group IDs must be one-dimensional")
    try:
        unique = sorted(set(groups))
        lookup = {label: index for index, label in enumerate(unique)}
        return np.fromiter((lookup[label] for label in groups),
                           dtype=np.int64, count=count)
    except TypeError as error:
        raise ValueError("Group IDs must be comparable, hashable strings or integers") from error


def split_poems(count, validation_fraction=0.2, seed=0, groups=None):
    """Split WHOLE poems, keeping each source-poem group's variants together.

    groups is one string/integer source ID per input. Supply it for variants,
    duplicates, or otherwise related inputs; never split individual layers.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    groups = compact_group_ids(groups, count)
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("Need at least two distinct poem groups for a split.")
    shuffled = np.random.default_rng(seed).permutation(unique)
    n_validation = min(len(unique) - 1, max(1, int(np.ceil(
        validation_fraction * len(unique)))))
    heldout = np.isin(groups, shuffled[:n_validation])
    return np.flatnonzero(~heldout), np.flatnonzero(heldout)


def dataset_signature(raw, info):
    """Bind a saved split to the ordered extraction metadata and array shape.

    This checks dataset identity/order, not a checksum of every activation.
    """
    payload = json.dumps({"shape": list(raw.shape), "metadata": info},
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_data_split(raw, info, test_fraction=0.15, validation_fraction=0.2,
                    seed=0, groups=None):
    """Reserve test groups, then validation groups from remaining development.

    Default fractions are approximately 68% train, 17% validation, 15% test.
    Unequal group sizes may change poem-level percentages. No arrays are copied.
    """
    groups = compact_group_ids(groups, len(raw))
    development, test = split_poems(len(raw), test_fraction, seed, groups)
    local_train, local_val = split_poems(len(development), validation_fraction,
                                       seed + 1, groups[development])
    return {"dataset_signature": dataset_signature(raw, info),
            "split_seed": seed, "test_fraction": test_fraction,
            "validation_fraction_of_development": validation_fraction,
            "development_indices": development.tolist(),
            "train_indices": development[local_train].tolist(),
            "validation_indices": development[local_val].tolist(),
            "test_indices": test.tolist()}


def read_data_split(path, raw, info):
    """Load and validate a previously reserved train/validation/test partition."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    if split.get("dataset_signature") != dataset_signature(raw, info):
        raise ValueError("Split file does not match this activation dataset/order.")
    parts = []
    for key in ("train_indices", "validation_indices", "test_indices"):
        values = split.get(key)
        if (not isinstance(values, list) or not values
                or any(type(i) is not int or not 0 <= i < len(raw) for i in values)):
            raise ValueError(f"Invalid {key} in split file")
        parts.extend(values)
    if sorted(parts) != list(range(len(raw))):
        raise ValueError("Split must cover every poem exactly once without overlap.")
    if sorted(split.get("development_indices", [])) != sorted(
        split["train_indices"] + split["validation_indices"]
    ):
        raise ValueError("Development indices must equal train plus validation.")
    return split


def select_k(raw_train, raw_heldout, k_values=(1, 2, 3, 4), dimensions=8,
             iterations=600, burn=300, thin=5, seed=0,
             train_indices=None, heldout_indices=None, batch_poems=64):
    """Choose K maximizing mean held-out log posterior predictive density.

    Use training-only PCA and scaling by default (dimensions=None skips PCA
    when called from Python). Use one identical transform/split for
    every candidate. All Gibbs fitting uses training observations only.
    This estimates best predictive K among the candidates, not a true count
    of LLM operations. Use another untouched TEST set for final reporting.
    Repeat with other chain seeds/splits to assess selection stability.
    Returns best training fit and a comparison table; does NOT refit on holdout.
    """
    train = raw_train
    heldout = raw_heldout
    if (train.ndim != 3 or heldout.ndim != 3 or len(train) == 0
            or len(heldout) == 0 or train.shape[1:] != heldout.shape[1:]):
        raise ValueError("Train/heldout must be nonempty compatible (N,L,d) arrays.")
    candidates = sorted(set(k_values))
    if not candidates or any(not isinstance(k, (int, np.integer)) or k < 1
                             or k > (len(train_indices) if train_indices is not None else len(train)) * train.shape[1] for k in candidates):
        raise ValueError("Candidate K values must be valid positive integers.")
    x_train, projection = fit_projection(train, dimensions, train_indices, batch_poems)
    x_heldout = apply_projection(heldout, projection, heldout_indices, batch_poems)
    table, best = [], None
    for k in candidates:
        print(f"\nFitting K={k} on {len(x_train)} training poems", flush=True)
        samples, final = gibbs(x_train, k, iterations, burn, thin, seed)
        per_poem = posterior_predictive_scores(x_heldout, samples, batch_poems)
        entry = {"K": int(k), "mean_log_predictive": float(per_poem.mean()),
                 "per_poem_log_predictive": per_poem.tolist()}
        table.append(entry)
        print(f"K={k}: mean held-out log predictive = {per_poem.mean():.4f}")
        if best is None or entry["mean_log_predictive"] > best["score"]:
            best = {"best_k": int(k), "score": entry["mean_log_predictive"],
                    "samples": samples, "final": final}
    best.update({"comparison": table, "projection": projection,
                 "x_train": x_train})
    return best


def draw_log_categorical(log_weights, rng):
    probabilities = np.exp(log_weights - logsumexp(log_weights))
    return rng.choice(len(probabilities), p=probabilities)


def ffbs(log_emissions, pi, transition, rng):
    """Sample one entire hidden-state sequence given all observations."""
    length, states = log_emissions.shape
    log_a = np.log(np.maximum(transition, np.finfo(float).tiny))
    forward = np.empty((length, states))
    forward[0] = np.log(np.maximum(pi, np.finfo(float).tiny)) + log_emissions[0]
    forward[0] -= logsumexp(forward[0])
    for layer in range(1, length):
        forward[layer] = log_emissions[layer] + logsumexp(
            forward[layer - 1, :, None] + log_a, axis=0
        )
        forward[layer] -= logsumexp(forward[layer])
    z = np.empty(length, dtype=int)
    z[-1] = draw_log_categorical(forward[-1], rng)
    for layer in range(length - 2, -1, -1):
        z[layer] = draw_log_categorical(
            forward[layer] + log_a[:, z[layer + 1]], rng
        )
    return z


def draw_log_categorical_rows(log_weights, rng):
    """Independent categorical draws for rows; no Python loop over poems."""
    probabilities = np.exp(log_weights - logsumexp(log_weights, axis=1, keepdims=True))
    cumulative = np.cumsum(probabilities, axis=1)
    uniforms = rng.random((len(log_weights), 1))
    return np.minimum((uniforms > cumulative).sum(axis=1), log_weights.shape[1] - 1)


def ffbs_batch(log_emissions, pi, transition, rng):
    """Exact FFBS for independent poem paths in parallel NumPy operations.

    Only the loop over ordered layers remains. Paths are still sampled
    jointly within each poem, conditional on the shared current parameters.
    """
    poems, length, states = log_emissions.shape
    log_a = np.log(np.maximum(transition, np.finfo(float).tiny))
    forward = np.empty_like(log_emissions)
    forward[:, 0] = np.log(np.maximum(pi, np.finfo(float).tiny)) + log_emissions[:, 0]
    forward[:, 0] -= logsumexp(forward[:, 0], axis=1, keepdims=True)
    for layer in range(1, length):
        forward[:, layer] = log_emissions[:, layer] + logsumexp(
            forward[:, layer - 1, :, None] + log_a[None, :, :], axis=1)
        forward[:, layer] -= logsumexp(forward[:, layer], axis=1, keepdims=True)
    z = np.empty((poems, length), dtype=int)
    z[:, -1] = draw_log_categorical_rows(forward[:, -1], rng)
    for layer in range(length - 2, -1, -1):
        z[:, layer] = draw_log_categorical_rows(
            forward[:, layer] + log_a[:, z[:, layer + 1]].T, rng)
    return z


def sample_single_state(x, iterations, burn, thin, seed):
    """Exact independent emission-posterior draws for K=1; no path sampling.

    All state assignments are zero and pi=A=1 deterministically. Emission
    sufficient statistics are computed once, with the SAME NIG priors.
    Retain the usual burn/thin schedule for compatible output files.
    """
    rng = np.random.default_rng(seed)
    flat = x.reshape(-1, x.shape[-1])
    count = len(flat)
    mean = flat.mean(axis=0)
    scatter = ((flat - mean)**2).sum(axis=0)
    kappa = 0.1 + count
    posterior_mean = count * mean / kappa
    shape = 3.0 + count / 2
    rate = 2.0 + 0.5 * scatter + 0.1 * count * mean**2 / (2 * kappa)
    retained = len(range(burn, iterations, thin))
    saved = {"Z": np.zeros((retained, *x.shape[:2]), dtype=np.uint8),
             "pi": np.ones((retained, 1)), "A": np.ones((retained, 1, 1)),
             "mu": np.empty((retained, 1, x.shape[-1])),
             "var": np.empty((retained, 1, x.shape[-1]))}
    index = 0
    print("K=1: exact independent Gaussian-parameter posterior draws; no hidden-path sampling.", flush=True)
    for step in range(iterations):
        var = 1.0 / rng.gamma(shape, scale=1.0 / rate, size=x.shape[-1])
        mu = rng.normal(posterior_mean, np.sqrt(var / kappa))
        if step >= burn and (step - burn) % thin == 0:
            saved["mu"][index, 0] = mu
            saved["var"][index, 0] = var
            index += 1
    final = {"Z": np.zeros(x.shape[:2], dtype=np.uint8), "pi": np.ones(1),
             "A": np.ones((1, 1)), "mu": mu[None, :], "var": var[None, :]}
    return saved, final


def sample_emissions(x, z, states, rng, kappa0=0.1, a0=3.0, b0=2.0):
    """Normal-inverse-gamma posterior draw, independent for each coordinate.

    Draw variances first, then means CONDITIONAL on those new variances.
    Empty states receive valid prior draws.
    """
    dimensions = x.shape[-1]
    mu, var = np.empty((states, dimensions)), np.empty((states, dimensions))
    for k in range(states):
        values = x[z == k]
        count = len(values)
        mean = values.mean(axis=0) if count else np.zeros(dimensions)
        scatter = ((values - mean) ** 2).sum(axis=0)
        kappa = kappa0 + count
        posterior_mean = count * mean / kappa  # prior mean = 0
        shape = a0 + count / 2
        rate = b0 + 0.5 * scatter + kappa0 * count * mean ** 2 / (2 * kappa)
        var[k] = 1.0 / rng.gamma(shape, scale=1.0 / rate, size=dimensions)
        mu[k] = rng.normal(posterior_mean, np.sqrt(var[k] / kappa))
    return mu, var


def gibbs(x, states=3, iterations=600, burn=300, thin=5, seed=0):
    """Blocked Gibbs. Return retained draws and the final JOINT sample.

    State IDs are arbitrary. Do not average state IDs or combine parameter
    draws across chains without label alignment. This code prints a final
    draw, not a claim of convergence or an identified semantic interpretation.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or not np.isfinite(x).all() or min(x.shape) < 1:
        raise ValueError("x must be a nonempty finite (N,L,d) array.")
    if not 1 <= states <= x.shape[0] * x.shape[1]:
        raise ValueError("Invalid number of states.")
    if not 0 <= burn < iterations or thin < 1:
        raise ValueError("Require 0 <= burn < iterations and thin >= 1.")
    if states == 1:
        return sample_single_state(x, iterations, burn, thin, seed)
    rng = np.random.default_rng(seed)
    z = rng.integers(states, size=x.shape[:2])
    pi = rng.dirichlet(np.ones(states))
    transition = rng.dirichlet(np.ones(states), size=states)
    mu, var = sample_emissions(x, z, states, rng)
    retained = len(range(burn, iterations, thin))
    saved = {key: np.empty((retained, *value.shape),
                           dtype=np.min_scalar_type(states - 1) if key == "Z" else value.dtype)
             for key, value in zip(("Z", "pi", "A", "mu", "var"), (z, pi, transition, mu, var))}
    saved_index = 0
    started = time.monotonic()
    for step in range(iterations):
        # Bound the temporary forward messages and K-by-K transition tensors.
        for offset in range(0, len(x), 256):
            batch = x[offset:offset + 256]
            logs = emission_logpdf(batch, mu, var)
            z[offset:offset + len(batch)] = ffbs_batch(logs, pi, transition, rng)
        pi = rng.dirichlet(1.0 + np.bincount(z[:, 0], minlength=states))
        counts = np.zeros((states, states), dtype=int)
        np.add.at(counts, (z[:, :-1].ravel(), z[:, 1:].ravel()), 1)
        transition = np.stack([rng.dirichlet(1.0 + row) for row in counts])
        mu, var = sample_emissions(x, z, states, rng)
        if step >= burn and (step - burn) % thin == 0:
            for key, value in zip(saved, (z, pi, transition, mu, var)):
                saved[key][saved_index] = value
            saved_index += 1
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == iterations:
            elapsed = time.monotonic() - started
            remaining = elapsed / (step + 1) * (iterations - step - 1)
            print(f"Gibbs iteration {step + 1}/{iterations}; elapsed {elapsed:.1f}s; "
                  f"estimated remaining {remaining / 60:.1f} min", flush=True)
    final = dict(zip(saved, (z, pi, transition, mu, var)))
    return saved, final


def synthetic(seed=42, n=40, length=24):
    """Two-state example with known parameters for a sampler smoke test."""
    rng = np.random.default_rng(seed)
    pi = np.array([0.6, 0.4])
    transition = np.array([[0.9, 0.1], [0.15, 0.85]])
    mu = np.array([[-3., -2.], [3., 2.]])
    var = np.full((2, 2), 0.4)
    z = np.empty((n, length), dtype=int)
    x = np.empty((n, length, 2))
    for i in range(n):
        z[i, 0] = rng.choice(2, p=pi)
        for layer in range(1, length):
            z[i, layer] = rng.choice(2, p=transition[z[i, layer - 1]])
        x[i] = rng.normal(mu[z[i]], np.sqrt(var[z[i]]))
    return x, z


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--demo", action="store_true")
    source.add_argument("--poem", action="append", help="Repeat for multiple poems")
    source.add_argument("--poems", type=Path, help="JSON array of poem strings")
    source.add_argument("--collection", type=Path,
                        help="Collection root containing author directories of poem JSONs")
    source.add_argument("--activations", type=Path, help="Previously saved activations.npz")
    parser.add_argument("--limit", type=int,
                        help="Read at most this many collection poems (sorted author/file order)")
    parser.add_argument("--strict-collection", action="store_true",
                        help="Stop on empty/malformed poems instead of skipping and reporting")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--device", default="auto",
                        help="auto selects CUDA, then MPS, then CPU; or specify cpu/mps/cuda")
    parser.add_argument("--prefill-chunk-size", type=int, default=256,
                        help="Prompt tokens per cached forward chunk; smaller lowers peak memory")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Completed-poem checkpoints; default <out>/checkpoints; reused automatically")
    parser.add_argument("--skip-overlong", action="store_true",
                        help="Skip/report whole poems exceeding model context; never truncate")
    parser.add_argument("--revision", default="main", help="Use a commit hash for reproducibility")
    parser.add_argument("--states", type=int, default=None)
    parser.add_argument("--select-k", type=int, nargs="+", help="Candidate K values")
    parser.add_argument("--layer-baseline", action="store_true",
                        help="Fit one Gaussian per layer and score validation; no HMM or Gibbs")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--groups", type=Path, help="JSON array of source-poem IDs")
    parser.add_argument("--extract-only", action="store_true",
                        help="Save/load raw activations and optionally a split; do not fit PCA/HMM")
    split_source = parser.add_mutually_exclusive_group()
    split_source.add_argument("--test-fraction", type=float,
                              help="Reserve this fraction for test, and save data_split.json")
    split_source.add_argument("--split-file", type=Path,
                              help="Reuse data_split.json; exclude test poems from all fitting")
    parser.add_argument("--split-seed", type=int, default=0,
                        help="Data split randomness, independent of Gibbs --seed")
    parser.add_argument("--batch-poems", type=int, default=64,
                        help="Poems per PCA/projection/predictive batch; lower for less RAM")
    parser.add_argument("--activation-cache", type=Path,
                        help="Uncompressed NPY disk cache (default next to activation NPZ)")
    parser.add_argument("--pca-dim", type=int, default=8,
                        help="Maximum PCA coordinates (default: 8)")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--burn", type=int, default=300)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0, help="Gibbs sampler randomness only")
    parser.add_argument("--out", type=Path, default=Path("qwen_hmm_run"))
    args = parser.parse_args()
    if args.batch_poems < 1:
        parser.error("--batch-poems must be positive")
    if args.pca_dim is not None and args.pca_dim < 1:
        parser.error("--pca-dim must be positive")
    if args.prefill_chunk_size < 0:
        parser.error("--prefill-chunk-size must be nonnegative")
    if not 0 <= args.burn < args.iterations or args.thin < 1:
        parser.error("Require 0 <= burn < iterations and thin >= 1")
    if args.select_k is not None and args.states is not None:
        parser.error("Use either --states or --select-k")
    if args.extract_only and (args.demo or args.select_k is not None or args.states is not None):
        parser.error("--extract-only cannot be combined with --demo, --states or --select-k")
    if args.layer_baseline and (args.extract_only or args.select_k is not None or args.states is not None):
        parser.error("--layer-baseline cannot be combined with --extract-only, --select-k or --states")
    if args.test_fraction is not None and not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        if args.demo or args.poem is not None or args.poems or args.activations:
            parser.error("--limit applies only to collection input")
    args.out.mkdir(parents=True, exist_ok=True)
    truth = None
    if args.demo:
        x, truth = synthetic()
        raw = x
        info = {"synthetic": True}
        projection = {}
        np.savez_compressed(args.out / "synthetic_truth.npz", x=x, Z=truth)
    else:
        if args.activations:
            raw, info = load_saved_activations(
                args.activations, metadata_only=args.extract_only,
                cache_dir=args.activation_cache)
        else:
            poems = args.poem
            poem_metadata = None
            if args.poems:
                poems = json.loads(args.poems.read_text(encoding="utf-8"))
            if poems is None:
                poems, poem_metadata = load_poetry_collection(
                    args.collection, args.limit,
                    report_path=args.out / "collection_report.json",
                    strict=args.strict_collection)
            if (not isinstance(poems, list) or not poems
                    or any(not isinstance(p, str) or not p.strip() for p in poems)):
                parser.error("Provide a nonempty list of nonempty poem strings.")
            raw, info = record_qwen(poems, args.model, args.revision,
                                    poem_metadata=poem_metadata, device=args.device,
                                    prefill_chunk_size=args.prefill_chunk_size,
                                    checkpoint_dir=(args.checkpoint_dir
                                                    or args.out / "checkpoints"),
                                    skip_overlong=args.skip_overlong,
                                    extraction_report_path=args.out / "extraction_report.json")
        if not args.activations:
            np.savez_compressed(args.out / "activations.npz", activations=raw,
                                metadata=json.dumps(info, ensure_ascii=False))
            print(f"Saved raw activations to {args.out / 'activations.npz'}", flush=True)
        if len(raw) < 10:
            print("Few prompts: suitable for a code smoke test, not research conclusions.")
    groups = None
    if args.groups:
        groups = json.loads(args.groups.read_text(encoding="utf-8"))
    elif "examples" in info:
        # Exact duplicate text stays together. Variants need explicit --groups.
        groups = [example["poem"] for example in info["examples"]]
    partition = None
    if args.split_file:
        partition = read_data_split(args.split_file, raw, info)
    elif args.test_fraction is not None:
        partition = make_data_split(raw, info, args.test_fraction,
                                    args.validation_fraction, args.split_seed, groups)
    if partition is not None:
        (args.out / "data_split.json").write_text(json.dumps(partition, indent=2),
                                                  encoding="utf-8")
        print("Fixed partition:", ", ".join(
            f"{len(partition[key + '_indices'])} {key}"
            for key in ("train", "validation", "test")))
        print("Test poems are excluded from PCA fitting, Gibbs fitting and K selection.")
    if args.extract_only:
        (args.out / "metadata.json").write_text(json.dumps(info, indent=2,
                                                           ensure_ascii=False), encoding="utf-8")
        print("Extraction-only complete. No PCA or HMM fitting was performed.")
        if partition is not None:
            print("Reuse --split-file with the saved activations in every development run.")
        return
    if args.layer_baseline:
        if partition is not None:
            train_idx = np.asarray(partition["train_indices"], dtype=int)
            val_idx = np.asarray(partition["validation_indices"], dtype=int)
        else:
            train_idx, val_idx = split_poems(len(raw), args.validation_fraction,
                                            args.split_seed, groups)
        x_train, projection = fit_projection(raw, args.pca_dim, train_idx, args.batch_poems)
        x_val = apply_projection(raw, projection, val_idx, args.batch_poems)
        posterior = fit_layer_baseline(x_train)
        scores = layer_predictive_scores(x_val, posterior)
        np.savez_compressed(args.out / "projection.npz", **projection)
        np.savez_compressed(args.out / "layer_posterior.npz", **posterior)
        report = {"model": "one_diagonal_gaussian_per_layer",
                  "criterion": "mean per-poem log posterior predictive",
                  "mean_log_predictive": float(scores.mean()),
                  "per_poem_log_predictive": scores.tolist(),
                  "train_indices": train_idx.tolist(),
                  "validation_indices": val_idx.tolist(),
                  "parameter_shape_layers_coordinates": list(posterior["mean"].shape),
                  "parameter_uncertainty": "exact normal-inverse-gamma integration",
                  "test_scored": False}
        (args.out / "layer_baseline.json").write_text(json.dumps(report, indent=2),
                                                      encoding="utf-8")
        (args.out / "metadata.json").write_text(
            json.dumps({"settings": {k: str(v) if isinstance(v, Path) else v
                                      for k, v in vars(args).items()}, "data": info},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Layer baseline validation mean log predictive: {scores.mean():.6f}")
        print("Compare with HMM scores using the same split and --pca-dim.")
        print("Test poems were not used for fitting or scoring.")
        return
    if args.select_k is not None:
        if partition is not None:
            train_idx = np.asarray(partition["train_indices"], dtype=int)
            val_idx = np.asarray(partition["validation_indices"], dtype=int)
        else:
            train_idx, val_idx = split_poems(len(raw), args.validation_fraction,
                                            args.split_seed, groups)
        selection = select_k(raw, raw, args.select_k,
                             args.pca_dim, args.iterations, args.burn,
                             args.thin, args.seed, train_indices=train_idx,
                             heldout_indices=val_idx, batch_poems=args.batch_poems)
        states, samples, final = (selection["best_k"], selection["samples"],
                                  selection["final"])
        projection, x = selection["projection"], selection["x_train"]
        report = {"best_k": states, "comparison": selection["comparison"],
                  "train_indices": train_idx.tolist(),
                  "validation_indices": val_idx.tolist(),
                  "criterion": "mean per-poem log posterior predictive",
                  "coordinates": "PCA" if args.pca_dim is not None else "full scaled activations",
                  "final_Z_rows": "training poems in train_indices order"}
        (args.out / "k_selection.json").write_text(json.dumps(report, indent=2))
        print(f"\nSelected K={states}; final Z contains TRAINING poems only.")
        truth = truth[train_idx] if truth is not None else None
    else:
        fit_indices = (np.asarray(partition["development_indices"], dtype=int)
                       if partition is not None else np.arange(len(raw)))
        if not args.demo or partition is not None:
            x, projection = fit_projection(raw, args.pca_dim, fit_indices,
                                           args.batch_poems)
        if partition is not None:
            print("Fixed-K fit uses development poems (train + validation); test excluded.")
            (args.out / "fit_indices.json").write_text(json.dumps(fit_indices.tolist()))
            if truth is not None:
                truth = truth[fit_indices]
        states = args.states if args.states is not None else (2 if args.demo else 3)
        samples, final = gibbs(x, states, args.iterations, args.burn, args.thin, args.seed)
    if projection:
        np.savez_compressed(args.out / "projection.npz", **projection)
    print(f"HMM training shape (prompts, layers, coordinates): {x.shape}")
    np.savez_compressed(args.out / "posterior_samples.npz", **samples)
    np.savez_compressed(args.out / "final_sample.npz", **final)
    settings = vars(args).copy()
    settings = {key: str(v) if isinstance(v, Path) else v for key, v in settings.items()}
    (args.out / "metadata.json").write_text(
        json.dumps({"settings": settings, "data": info}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    np.set_printoptions(precision=5, suppress=True, threshold=np.inf)
    print("\nFINAL JOINT POSTERIOR DRAW (not a posterior average)")
    print("State labels are zero-based and have no assigned semantic meaning.")
    for key in ("pi", "A", "Z", "mu", "var"):
        print(f"\n{key}:\n{final[key]}")
    print("\nEach emission covariance is diag(var[k]).")
    print("Emission coordinates:", "PCA" if args.pca_dim is not None
          else ("synthetic" if args.demo and not args.select_k else "full scaled activations"))
    if truth is not None and states == 2:
        accuracy = max(np.mean(final["Z"] == truth), np.mean(1 - final["Z"] == truth))
        print(f"Synthetic state accuracy allowing label swap: {accuracy:.3f}")
    print(f"\nSaved activations (if real), transform, retained draws and metadata to {args.out}")
    print("Run multiple seeds and assess mixing before interpreting results.")


if __name__ == "__main__":
    main()
