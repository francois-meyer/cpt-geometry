# Geometry of Low-Resource Language Representations

Code for the paper *The Geometry of Low-Resource Language Representations*, Francois Meyer and Jan Buys, to be published at EMNLP Main 2026.

This repo contains two components:
1. **Geometric interpretability analysis** (`compute_geometric_metrics.py`): measures cosine similarity and IsoScore (a measure of isotropy) across all layers of an LLM, for a given set of languages.
2. **Geometrically-regularised continued pretraining** (`geo_reg_cpt.py`): continues pretraining a base LLM on a target language while applying geometric regularisation (I-STAR or cosine-similarity) to penalise representational degeneration.

Both scripts depend on `isotropy/regularizers.py` (I-STAR / cosine-similarity regularisers) and `isotropy/isoscore.py`, adapted from [bcbi-edu/p_eickhoff_isoscore](https://github.com/bcbi-edu/p_eickhoff_isoscore) (MIT licensed) and modified for use here. They implement IsoScore ([Rudman et al., 2022](https://aclanthology.org/2022.findings-acl.262/)) and I-STAR regularisation ([Rudman et al., 2024](https://arxiv.org/pdf/2305.19358)).

## Dependencies
* python 3
* torch
* transformers
* datasets
* trl (for `SFTTrainer`/`SFTConfig`)
* pandas
* numpy
* scikit-learn
* tqdm

## Usage for geometric analysis

1. Clone this repo.

2. Compute geometric metrics (cosine similarity + IsoScore per layer) for a model across a set of languages. `--dataset_dir` should contain one `<lang_code>.devtest` file per language (e.g. [FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) devtest), and `--lang_codes_path` a text file listing one language code per line.

```shell
python compute_geometric_metrics.py \
    --model_id google/gemma-3-1b-pt \
    --dataset_dir flores200_dataset/devtest \
    --lang_codes_path lang_codes.txt \
    --output_dir results/gemma-3-1b-pt \
    --sample_k 5000
```

This writes layer-wise metrics to `cosine.csv` and `iso.csv` in `--output_dir`.

## Usage for CPT

Continue pretraining a base LLM on a target language with geometric regularisation, on the [WURA](https://huggingface.co/datasets/castorini/wura) dataset (modify the code to train on different datasets):

```shell
python geo_reg_cpt.py \
    --model_name google/gemma-3-4b-pt \
    --output_dir output/xho-gemma-3-4b-pt-istar \
    --lang_code xho \
    --batch_size 256 --max_seq_len 512 --epochs 1 --lr 1e-5 \
    --regularizer istar --layer -1 --zeta 0.2 --tuning_param 1.0 \
    --num_all_samples 250000 --max_ci_points 250000
```

`--regularizer` accepts `none`, `cos_sim`, `istar`, or `joint` (combines `cos_sim` and `istar`). `--layer` takes one or more layer indices (e.g. `--layer -1` for final layer or `--layer 3 4 5` for hidden layers 3, 4, and 5) or `all` to regularise on the union of all layers. `--zeta` and `--max_ci_points` (I-STAR-only) control the shrinkage covariance matrix used to stabilise the IsoScore* estimate across mini-batches and `--tuning_param` scales the regularisation term. Pass `--include_english` to additionally include English WURA data in training/validation (bilingual CPT).
