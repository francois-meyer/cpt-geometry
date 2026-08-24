"""
Script for extracting model representations and computing geometric metrics (cosine similarity and 
IsoScore) across all model layers. We use reservoir sampling to do this in a memory-efficient way.
"""

import os
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GemmaForCausalLM, GemmaTokenizer
from transformers import Gemma3ForConditionalGeneration, AutoProcessor
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging

from isotropy.isoscore import IsoScore

logger = logging.getLogger()
logging.basicConfig(level=logging.INFO)

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

ACCESS_TOKEN = os.environ.get("HF_TOKEN", None)

def load_model(model_id):
    logger.info(f"Loading model {model_id}")

    if model_id.startswith("google/gemma-3-4b"):
        processor = AutoProcessor.from_pretrained(model_id, token=ACCESS_TOKEN)
        model = Gemma3ForConditionalGeneration.from_pretrained(
            model_id,
            device_map="auto",
            torch_dtype=torch.float32,
            token=ACCESS_TOKEN
        )
        logger.info(f"Model {model_id} loaded")
        return model.to(DEVICE), processor

    if model_id.startswith("google/gemma-3"):
        tokenizer = GemmaTokenizer.from_pretrained(model_id, token=ACCESS_TOKEN)
        model = GemmaForCausalLM.from_pretrained(
            model_id,
            output_hidden_states=True,
            device_map="auto",
            torch_dtype=torch.float32,
            token=ACCESS_TOKEN
        )

    if "gemma-3" in model_id:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,               # your local dir
            use_fast=True,          # force fast tokenizer
            local_files_only=True,  # don’t hit the Hub
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            output_hidden_states=True,
            device_map="auto",
            torch_dtype=torch.float32,
        )

    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=ACCESS_TOKEN)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            output_hidden_states=True,  # Enable hidden states extraction
            device_map="auto",
            torch_dtype=torch.float16,
            token=ACCESS_TOKEN
        )
    logger.info(f"Model {model_id} loaded")
    return model.to(DEVICE), tokenizer

def load_sentences(input_file_path):
    with open(input_file_path, "r") as f:
        sentences = f.readlines()
    logger.info(f"Loaded {len(sentences)} sentences from {input_file_path}")
    logger.info(f"First five sentences: {sentences[:5]}")
    return sentences


def _reservoir_update_all_layers(reservoir, token_vecs_by_layer, seen_count, filled, k):
    """
    Reservoir sampling over token positions. When a token is selected, store that token's vector
    for all layers in the corresponding slot.

    reservoir: dict[layer_idx] -> torch.Tensor[k, H]
    token_vecs_by_layer: list[torch.Tensor[H]]
    seen_count: total tokens seen so far (int)
    filled: number filled so far (int)
    k: reservoir size (int)

    Returns: (seen_count, filled)
    """
    seen_count += 1

    if filled < k:
        slot = filled
        filled += 1
    else:
        # replace with prob k/seen_count
        j = torch.randint(low=0, high=seen_count, size=(1,), device=token_vecs_by_layer[0].device).item()
        if j >= k:
            return seen_count, filled
        slot = j

    # Copy vectors for all layers to CPU reservoir
    for layer_idx, vec in enumerate(token_vecs_by_layer):
        reservoir[layer_idx][slot].copy_(vec.to(device="cpu"), non_blocking=False)

    return seen_count, filled


def compute_cosine_similarity(layer_embeddings: dict, lang_code: str, num_pairs: int = 1000):

    # assume all layers have same N
    first_layer = next(iter(layer_embeddings.values()))
    total_tokens = first_layer.shape[0]
    if total_tokens < 2 * num_pairs:
        raise ValueError(f"Need at least {2*num_pairs} sampled tokens, got {total_tokens}")

    perm = torch.randperm(total_tokens)
    indices = torch.stack([perm[:num_pairs], perm[num_pairs:2*num_pairs]], dim=1)

    cosine_similarities = {}
    for layer_idx, emb in layer_embeddings.items():
        
        emb_f = emb.to(torch.float32)
        sims = []
        for i, j in indices.tolist():
            vi = emb_f[i].unsqueeze(0)
            vj = emb_f[j].unsqueeze(0)
            sims.append(torch.nn.functional.cosine_similarity(vi, vj, dim=-1).item())
        cosine_similarities[layer_idx] = float(sum(sims) / len(sims))

    return pd.DataFrame(cosine_similarities, index=[lang_code])


def compute_isoscore(layer_embeddings: dict, lang_code: str, num_points: int = 5000):
    """
    Compute IsoScore using up to num_points points already sampled per layer.
    layer_embeddings: dict[layer_idx] -> Tensor [N, H]
    """
    first_layer = next(iter(layer_embeddings.values()))
    total_tokens = first_layer.shape[0]
    n = min(num_points, total_tokens)
    idx = torch.randperm(total_tokens)[:n]

    isoscores = {}
    for layer_idx, emb in layer_embeddings.items():
        sampled = emb[idx].to(torch.float32)  # IsoScore implementation expects float32
        # Transpose to [n_dims, n_points]
        sampled = sampled.T.contiguous()
        layer_isoscore = IsoScore(sampled)
        isoscores[layer_idx] = float(layer_isoscore)

    return pd.DataFrame(isoscores, index=[lang_code])


def run_language(model_id, model, tokenizer, dataset_dir, lang_code, max_length: int, sample_k: int, embedding_output_dir: str = None):
    logger.info(f"Processing language {lang_code}")

    dataset_path = f"{dataset_dir}/{lang_code}.devtest"
    test_sentences = load_sentences(dataset_path)

    if hasattr(model.config, "num_hidden_layers"):
        num_layers = int(model.config.num_hidden_layers) + 1
    elif hasattr(model.config, "text_config") and hasattr(model.config.text_config, "num_hidden_layers"):
        num_layers = int(model.config.text_config.num_hidden_layers) + 1
    else:
        raise RuntimeError("Could not determine number of layers")

    reservoir = None
    seen = 0
    filled = 0

    base_model = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base_model is None:
        base_model = model  # fallback

    base_model.eval()

    with torch.no_grad():
        logger.info("Processing sentences (streaming reservoir; no full embedding storage)")
        for sentence in tqdm(test_sentences):

            if model_id.startswith("google/gemma-3-4b"):
                inputs = tokenizer(text=sentence, return_tensors="pt", max_length=max_length, truncation=True)
            else:
                inputs = tokenizer(sentence, return_tensors="pt", max_length=max_length, truncation=True)

            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            outputs = base_model(**inputs, output_hidden_states=True, return_dict=True, use_cache=False)

            hidden_states = outputs.hidden_states
            if hidden_states is None and hasattr(outputs, "decoder_hidden_states"):
                hidden_states = outputs.decoder_hidden_states
            if hidden_states is None:
                raise RuntimeError("No hidden states returned; cannot compute layer-wise metrics")

            if reservoir is None:
                H = hidden_states[0].shape[-1]
                reservoir = {
                    layer_idx: torch.empty((sample_k, H), device="cpu")
                    for layer_idx in range(len(hidden_states))
                }
                logger.info(f"Initialized reservoir: layers={len(hidden_states)}, k={sample_k}, H={H}")

            hs_squeezed = [hs.squeeze(0) for hs in hidden_states]
            T = hs_squeezed[0].shape[0]

            for t in range(T):
                token_vecs = [hs_squeezed[layer_idx][t] for layer_idx in range(len(hs_squeezed))]
                seen, filled = _reservoir_update_all_layers(
                    reservoir=reservoir,
                    token_vecs_by_layer=token_vecs,
                    seen_count=seen,
                    filled=filled,
                    k=sample_k,
                )

            # Free GPU memory
            del outputs, hidden_states, hs_squeezed
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Use only the filled portion if dataset has fewer tokens than k
    layer_embeddings = {layer_idx: emb[:filled].contiguous() for layer_idx, emb in reservoir.items()}

    cosine_similarity_df = compute_cosine_similarity(layer_embeddings, lang_code)
    iso_scores_df = compute_isoscore(layer_embeddings, lang_code)

    return cosine_similarity_df, iso_scores_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, required=True, help="Path or HF id of the model.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Directory containing <lang>.devtest files.")
    parser.add_argument("--lang_codes_path", type=str, required=True, help="Text file listing language codes.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for cosine.csv and iso.csv")
    parser.add_argument("--max_length", type=int, default=512, help="Tokenizer max_length for truncation.")
    parser.add_argument("--sample_k", type=int, default=5000, help="Number of token positions to reservoir-sample.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    model, tokenizer = load_model(args.model_id)

    with open(args.lang_codes_path, "r") as f:
        lang_codes = [x.strip() for x in f.readlines() if x.strip()]
    logger.info(f"Loaded {len(lang_codes)} language codes from {args.lang_codes_path}")
    logger.info(f"Language codes: {lang_codes}")

    cosine_dfs = []
    iso_dfs = []
    for lang_code in lang_codes:
        lang_cos_df, lang_iso_df = run_language(
            args.model_id, model, tokenizer, args.dataset_dir, lang_code,
            max_length=args.max_length,
            sample_k=args.sample_k,
            embedding_output_dir=args.output_dir
        )
        cosine_dfs.append(lang_cos_df)
        iso_dfs.append(lang_iso_df)

    cosine_results_df = pd.concat(cosine_dfs, axis=0)
    iso_results_df = pd.concat(iso_dfs, axis=0)

    cosine_results_df.to_csv(os.path.join(args.output_dir, "cosine.csv"))
    iso_results_df.to_csv(os.path.join(args.output_dir, "iso.csv"))

    logger.info(f"Results saved in {args.output_dir}")


if __name__ == "__main__":
    main()
