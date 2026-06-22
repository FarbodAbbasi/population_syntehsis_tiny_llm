# Synthetic Population Generation: GAN, Diffusion, and LLM+LoRA

This project compares three generative approaches for synthesizing a travel-survey population (trip records with rider attributes and trip sequences), all trained on the same **5% sample** (`frac=0.05`, `seed=42`) of a real dataset and scaled up to the full population size (162,588 rows) for evaluation.

| Method | Stage 1 (tabular attributes) | Stage 2 (trip sequences) | Output file |
|---|---|---|---|
| GAN | vanilla WGAN-GP | LSTM + causal self-attention | `GAN_TRB.csv` |
| Diffusion | plain DDPM | LSTM + causal self-attention | `Diffusion_TRB.csv` |
| LLM + LoRA | DistilGPT2 fine-tuned with LoRA | (generated jointly as text) | `LLM_LoRA_TRB.csv` |

## Notebooks

- **`generate_gan_diffusion_trb.ipynb`** — Trains the vanilla WGAN-GP and plain DDPM tabular models on the 5% sample, then generates trip sequences with an LSTM+attention model. Produces `GAN_TRB.csv` and `Diffusion_TRB.csv`.
- **`generate_llm_lora_trb.ipynb`** — Fine-tunes DistilGPT2 with LoRA (r=16, alpha=32) on the same 5% sample, formatted as `<PERSON>/<CONDITION>/<OUTPUT>` text records, then generates and scales up to the full population size. Produces `LLM_LoRA_TRB.csv`.

Both notebooks score their output with the same paper-equation metrics (feasibility, diversity, diversity_weighted, novelty, novelty_weighted — eq. 22–26) so the three methods are directly comparable.

## Evaluation

`evaluation_figures/` contains the comparison outputs:

- `srmse_summary.csv` / `srmse_detail.csv` — Standardized Root Mean Squared Error (SRMSE) between each synthetic population and the real data, broken out by marginal (1-way) through four-way attribute combinations. Lower is better.
- `evaluation_GAN_Diffusion_TRB.xlsx` — combined evaluation workbook.
- `marginal_real_vs_*.png` — per-attribute marginal distribution comparisons (real vs. GAN / Diffusion / LLM).
- `trip_length_real_vs_*.png` — trip length distribution comparisons.

### SRMSE summary (lower is better)

| Order | GAN | Diffusion | LLM+LoRA |
|---|---|---|---|
| Marginal (1-way) | 0.105 | 0.194 | 0.137 |
| Bivariate (2-way) | 0.231 | 0.402 | 0.271 |
| Trivariate (3-way) | 0.433 | 0.707 | 0.487 |
| Four-way | 0.767 | 1.189 | 0.860 |

GAN scores best overall on this sample, with LLM+LoRA second and Diffusion third.

## Requirements

GPU recommended. Key packages: `torch`, `transformers`, `peft`, `datasets`, `accelerate`, `scipy`, `scikit-learn`, `matplotlib`, `pandas`.

## Repo layout

```
.
├── generate_gan_diffusion_trb.ipynb
├── generate_llm_lora_trb.ipynb
├── GAN_TRB.csv
├── Diffusion_TRB.csv
├── LLM_LoRA_TRB.csv
└── evaluation_figures/
    ├── srmse_summary.csv
    ├── srmse_detail.csv
    ├── evaluation_GAN_Diffusion_TRB.xlsx
    ├── marginal_real_vs_GAN.png
    ├── marginal_real_vs_Diffusion.png
    ├── marginal_real_vs_LLM.png
    ├── trip_length_real_vs_GAN.png
    ├── trip_length_real_vs_Diffusion.png
    └── trip_length_real_vs_LLM.png
```
