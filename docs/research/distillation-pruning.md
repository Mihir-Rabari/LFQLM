# Distillation and pruning

| Topic | Source | Note |
|---|---|---|
| Knowledge distillation | [Hinton et al. 2015, arXiv:1503.02531](https://arxiv.org/abs/1503.02531) | Soft-target training of a smaller student |
| Pruning + distillation (Minitron) | [arXiv:2407.14679](https://arxiv.org/abs/2407.14679) | Compact LMs from a larger one via structured pruning and distillation |
| Sheared LLaMA | [arXiv:2310.06694](https://arxiv.org/abs/2310.06694) | Targeted structured pruning plus continued pre-training |
| Qwen3 report | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | Describes the Qwen3 family and its own strong-to-weak distillation; read it for details |

## Use in LFQLM

1. **Task distillation (highest value)**: fine-tune Qwen3-4B-Instruct-2507 (Apache-2.0) on agent traces in the compact action format so the model emits short actions natively. This directly cuts output tokens (see action-format.md).
2. **Draft model distillation**: train a small draft or EAGLE head on target outputs for higher acceptance.
3. **Pruning below 4B** (layers/width) for a faster "fast path" model: higher risk, later.
4. Licence: teacher outputs from Gemma make the student a Gemma Model Derivative (see `../licenses/MODELS.md`). Use Qwen or permissively licensed teachers for the Apache line. Check teacher terms of any other model used (not verified here).
