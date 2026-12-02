# Homework 1: GPU Media Worker

**Creative idea:** Product marketing images for a fictional sustainable lifestyle brand's reusable stainless-steel water bottle (Instagram-style visuals). A realistic business use case where a brand needs many consistent, on-style images, so cost per asset and reproducibility matter.

## Setup
- **Model:** Sana 1.6B (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`), course image `sana-serve:660347b`
- **Modality:** Image
- **Run mode:** Nebius Serverless AI Endpoint, called from my laptop (lesson 02 local notebook)
- **GPU:** NVIDIA L40S (`gpu-l40s-a`, preset 1gpu-8vcpu-32gb), preemptible, eu-north1
- **Settings:** 512x512, 20 steps, guidance 4.5, same prompt, seeds 1-10 (10 variations), one warm-up image before the measured run

## Results (my run, 2 Dec 2026)
| Metric | Value |
|---|---|
| Median generation time per asset | **2.03 s** (10 requests, client-side, network included) |
| t_start (container start) | 43.1 s (from Endpoint logs) |
| t_ready (model load) | 48.3 s (from Endpoint logs: "ready in 48.3s") |
| Rate | $0.7492/h = GPU $0.65 + 8 x vCPU $0.006 + 32 x RAM $0.0016 (Nebius Compute pricing, preemptible) |
| Marginal cost per asset c | $0.00042 |
| Fixed cost per run F | $0.0190 |
| Projected cost per asset at N = 1000 | **$0.000441** |
| Benchmark API | fal.ai Sana: $0.001/MP x 0.262 MP = **$0.000262 per asset** ([link](https://fal.ai/models/fal-ai/sana)) |
| Self-host breakeven N | **0 (never)**: API price p < marginal cost c |

## Notes
- Projection only; container disk (500 GiB), retries and idle time are left out.
- Before the container started, the Endpoint waited ~23.5 min for preemptible L40S capacity (not included in t_start).
- The fal API is cheaper per image than my single-request Endpoint, so self-hosting does not break even at these settings.

## Files
- `nb-first-generation-local.py`: generation code (exported from the lesson 02 notebook; step 4 changed to 10 seeds)
- `nb-measuring-costs.ipynb`: cost calculation, section 5 filled with my run
- `results/metrics.json`: the 10 measured latencies and asset hashes
