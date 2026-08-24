"""
Utilities for computing the shrinkage covariance matrix (C0) used by I-STAR
regularisation during continued pretraining. Originally based on the upstream
p_eickhoff_isoscore/istar/training_utils.py (bcbi-edu/p_eickhoff_isoscore), but
these two functions were rewritten substantially (bilingual point extraction,
multi-layer sampling, multimodal model navigation) and no longer share
meaningful code with the rest of that file, so they live here as project code
rather than a vendored-and-patched upstream file.
"""

import torch
import numpy as np


def extract_points(outputs, languages, bilingual, layer, hidden_size, num_all_samples=None):
    """
    Extract points from model hidden states.

    - If bilingual: returns (points_tgt, points_eng)
    - Else: returns points

    For layer == "all", a random subset of size num_all_samples is drawn
    uniformly over (layer, batch, token) to keep things memory-feasible.
    """

    hidden_states = outputs.hidden_states  # tuple of [B, T, H]
    # helper: sample uniformly over (layer, batch, token)
    def _sample_points_from_layers(hidden_states, layers_idx, num_samples, batch_indices=None):
        """
        hidden_states: tuple of [B, T, H]
        layers_idx: list of indices into hidden_states (can be positive or negative)
        num_samples: desired number of points
        batch_indices: optional LongTensor of batch indices to restrict to
        """
        assert len(layers_idx) > 0, "layers_idx must be non-empty"

        ref = hidden_states[layers_idx[0]]  # [B, T, H]
        device = ref.device
        dtype = ref.dtype
        B, T, H = ref.shape

        if batch_indices is None:
            batch_indices = torch.arange(B, device=device)
        else:
            batch_indices = batch_indices.to(device)

        B_sub = batch_indices.shape[0]
        total_positions = len(layers_idx) * B_sub * T
        if total_positions == 0:
            # No points to sample from
            return torch.empty(0, H, device=device, dtype=dtype)

        if num_samples is None:
            n = total_positions
        else:
            n = min(num_samples, total_positions)

        # Sample flat indices in [0, total_positions)
        flat_idx = torch.randint(0, total_positions, (n,), device=device)

        # Decode into (which-layer-in-list, local_batch_idx, token_idx)
        layer_index_idx = flat_idx // (B_sub * T)
        rem = flat_idx % (B_sub * T)
        local_b_idx = rem // T
        t_idx = rem % T

        # Map local batch idx → actual batch idx
        b_idx = batch_indices[local_b_idx]

        # Gather per unique layer to avoid giant stacks
        points_list = []
        unique_layer_ix = torch.unique(layer_index_idx)
        for li in unique_layer_ix:
            mask = (layer_index_idx == li)
            actual_layer_idx = layers_idx[int(li)]
            hs = hidden_states[actual_layer_idx]  # [B, T, H]
            b_sel = b_idx[mask]
            t_sel = t_idx[mask]
            points_list.append(hs[b_sel, t_sel, :])  # [n_li, H]

        points = torch.cat(points_list, dim=0)  # [n, H]
        return points

    # ----------------- MAIN LOGIC -----------------
    if bilingual:
        # make sure indices live on same device as hidden states
        device = hidden_states[1].device
        indices_eng = torch.tensor(
            [i for i, lang in enumerate(languages) if lang == "eng"],
            dtype=torch.long,
            device=device,
        )
        indices_tgt = torch.tensor(
            [i for i, lang in enumerate(languages) if lang != "eng"],
            dtype=torch.long,
            device=device,
        )

        if layer == "all":
            if num_all_samples is None:
                raise ValueError("num_all_samples must be set when layer == 'all'.")

            # use all non-embedding layers
            layers_to_use = list(range(1, len(hidden_states)))
            n_each = max(1, num_all_samples // 2)

            print(f"[Regularization] Sampling {n_each} points for tgt and {n_each} for eng across layers×tokens...")

            points_tgt = _sample_points_from_layers(
                hidden_states=hidden_states,
                layers_idx=layers_to_use,
                num_samples=n_each,
                batch_indices=indices_tgt,
            )

            points_eng = _sample_points_from_layers(
                hidden_states=hidden_states,
                layers_idx=layers_to_use,
                num_samples=n_each,
                batch_indices=indices_eng,
            )

            points = (points_tgt, points_eng)

        else:
            # Get activations from the hidden layer(s) we specify (no sampling).
            print(f"[Regularization] Using layers {layer}.")
            outputs_layer = torch.stack([outputs.hidden_states[i] for i in layer])

            outputs_eng = torch.index_select(outputs_layer, 1, indices_eng)
            outputs_tgt = torch.index_select(outputs_layer, 1, indices_tgt)

            print("Reshaping outputs to get points...")
            points_eng = torch.reshape(outputs_eng, (-1, hidden_size))
            points_tgt = torch.reshape(outputs_tgt, (-1, hidden_size))
            print("Points reshaped.")

            points = (points_tgt, points_eng)

    else:
        if layer == "all":
            if num_all_samples is None:
                raise ValueError("num_all_samples must be set when layer == 'all'.")

            layers_to_use = list(range(1, len(hidden_states)))  # skip embedding layer
            print(f"[Regularization] Sampling {num_all_samples} points across layers×tokens (mono)...")

            points = _sample_points_from_layers(
                hidden_states=hidden_states,
                layers_idx=layers_to_use,
                num_samples=num_all_samples,
                batch_indices=None,
            )

        else:
            print("Output shape:", outputs.hidden_states[0].shape)
            print("Samples: ", len(outputs.hidden_states))
            print("Hidden size: ", hidden_size)
            # Get activations from the hidden layer(s) we specify (no sampling).
            print(f"[Regularization] Using layers {layer}.")
            outputs_layer = torch.stack([outputs.hidden_states[i] for i in layer])
            print("Reshaping outputs to get points...")
            points = torch.reshape(outputs_layer, (-1, hidden_size))
            print("Points reshaped to shape:", points.shape)

    return points


def get_ci(config, data, model, max_points, bilingual, gpu_id=None):
    """
    Estimate the shrinkage covariance matrix (C0) used to stabilise IsoScore*
    across mini-batches, by running the model over `data` until `max_points`
    representations have been collected.
    """
    # Pick the base transformer to skip lm_head/logits
    base_model = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base_model is None:
        # Fallback: if model has no .model/.transformer, use itself (older archs)
        base_model = model
    # For multimodal wrappers (e.g. Gemma3ForConditionalGeneration),
    # navigate to the text backbone
    if hasattr(base_model, 'language_model'):
        base_model = getattr(base_model.language_model, 'model', base_model.language_model)

    wanted = {"input_ids", "attention_mask", "position_ids", "language"}  # filter out labels etc.

    model.eval()
    print("About to start looping through batches...")

    # Optional: enable TF32 where available to reduce mem pressure a bit
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    with torch.inference_mode():
        if bilingual:
            points_tgt_list = []
            points_eng_list = []
            num_points_tgt = 0
            num_points_eng = 0

            for idx, batch in enumerate(data):
                print("Sending batch to device...")
                batch = {k: v for k, v in batch.items() if k in wanted}

                # Extract language per sample
                print("Processing batch", idx)
                # Call base model to avoid logits
                outputs = base_model(
                    **batch,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=False,  # avoids large KV cache alloc
                )
                print("Batch processed")

                languages = batch["language"]
                points_tgt, points_eng = extract_points(
                    outputs,
                    languages,
                    bilingual,
                    config.layer,
                    config.hidden_size,
                    config.num_all_samples
                )

                # Move to CPU immediately
                num_points_tgt += points_tgt.shape[0]
                points_tgt_list.append(points_tgt.detach().to(torch.float32).cpu().numpy())
                num_points_eng += points_eng.shape[0]
                points_eng_list.append(points_eng.detach().to(torch.float32).cpu().numpy())

                # Free GPU asap
                del points_tgt, points_eng, outputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if num_points_tgt + num_points_eng >= max_points:
                    break

            print("Total number of points collected:", num_points_tgt + num_points_eng)
            print("Target language points:", num_points_tgt)
            print("English points:", num_points_eng)
            model.train()

            tgt_sample = np.vstack(points_tgt_list)
            print("Calculating target covariance matrix")
            tgt_C0 = np.cov(tgt_sample.T)
            print("target covariance matrix calculated")

            eng_sample = np.vstack(points_eng_list)
            print("Calculating English covariance matrix")
            eng_C0 = np.cov(eng_sample.T)
            print("English covariance matrix calculated")

            return {"tgt": torch.tensor(tgt_C0), "eng": torch.tensor(eng_C0)}

        else:
            num_points = 0
            points_list = []

            for idx, batch in enumerate(data):
                print("Processing batch", idx)
                batch = {k: v for k, v in batch.items() if k in wanted}

                outputs = base_model(
                    **batch,
                    output_hidden_states=False,  # CRITICAL
                    return_dict=True,
                    use_cache=False,
                )

                final_hidden = outputs.last_hidden_state  # [B, T, H]

                pts = final_hidden.reshape(-1, config.hidden_size)

                num_points += pts.shape[0]
                points_list.append(
                    pts.detach().to(torch.float32).cpu().numpy()
                )

                del pts, final_hidden, outputs
                torch.cuda.empty_cache()

                if num_points >= max_points:
                    break

            print("Number of points collected:", num_points)
            model.train()

            sample = np.vstack(points_list)
            print("Calculating covariance matrix")
            C0 = np.cov(sample.T)
            print("Covariance matrix calculated")
            return torch.tensor(C0)
