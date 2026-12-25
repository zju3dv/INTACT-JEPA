# Reproducibility Contract

INTACT results are released only when the model, data, planner, and evaluator
identities are all explicit. This document is the contract that released code,
configurations, checkpoints, and result manifests must satisfy.

## Required Identity Fields

Every reported cell must record:

- task and dataset identifier;
- dataset revision, split, and episode-subset hash;
- training objective and all loss weights;
- model architecture and parameter-sharing pattern;
- optimizer, learning rate, batch size, precision, and epoch;
- training seed and checkpoint SHA256;
- inference interface and planner hyperparameters;
- evaluator version, evaluation seed, and episode count;
- software revision and environment lockfile hash.

## Headline Protocol

| Field | Task-specific result | Shared-encoder E5 result |
|---|---|---|
| Domains | PushT, Cube, Reacher, TwoRoom | same four domains |
| Data | full official task data | full official task data |
| Encoder | one per task | one shared encoder |
| Control heads | task-specific | task-specific |
| Training seeds | 3 per task | 3 joint runs |
| Evaluation seeds | `0`, `1`, `42` | `0`, `1`, `42` |
| Episodes | 100 per checkpoint/seed | 100 per checkpoint/seed |
| Primary interface | Direct | Direct |
| Verification | Guarded A 128x3 | Guarded A 128x3 |
| Representation control | actor-disabled CEM | actor-disabled CEM |

## Inference Budgets

- **Direct:** zero candidate sequences and no terminal latent-cost call.
- **Guarded A:** `H=5`, `RH=5`, 128 samples for 3 CEM iterations, raw-action
  initialization `sigma=0.25`, and top-k 16. This is 384 sampled candidate
  sequences (1,920 candidate action steps) per planning solve, centered on the
  Direct plan. One deterministic final-mean rescore is recorded separately and
  is not counted as a sampled candidate.
- **Matched broad CEM:** 300 samples for 30 iterations, 9,000 candidate
  sequences per planning solve.

Planner-side latency excludes environment rendering, observation transport,
and unrelated simulator overhead. It must not be presented as end-to-end robot
latency.

## Statistical Reporting

1. Average evaluation seeds within each independently trained checkpoint.
2. Report the mean and sample standard deviation across training seeds.
3. Keep task-specific and shared-encoder cohorts separate.
4. Keep official and CLEAR-LeWM evaluators separate.
5. Mark unavailable or intentionally stopped cells with `--`, never `0`.
6. Label post-selection studies and historical pilots; do not mix them into
   controlled objective rankings.

## Held-Out Demonstrations

The official tasks start and end on recorded training episodes. To test on
demonstrations that a model has not seen, hold out demonstrations, not
episodes. PushT has 18,685 episodes, but they are 185 demonstrations with 101
noisy replays each. Splitting it episode by episode leaves about 80 replays of
every test episode in training.

```bash
"$INTACT_PYTHON" scripts/make_episode_split.py \
  pusht_expert_train.lance splits/pusht_demonstrations_s0.json --seed 0
bash scripts/train.sh goal pusht --run-name intact_goal_pusht_heldout_s3072 \
  episode_manifest="$PWD/splits/pusht_demonstrations_s0.json"
bash scripts/eval.sh direct pusht \
  intact_goal_pusht_heldout_s3072/weights_epoch_1.pt 42 100 \
  eval.episode_manifest="$PWD/splits/pusht_demonstrations_s0.json"
```

The split has 148 demonstrations for training, 18 for validation and 19 for
testing. Tasks from one demonstration are not independent, so average within
demonstrations first, and use several split seeds.

## Release Gates

Before a configuration or checkpoint is published, verify:

- [ ] exact objective and gradient routing match the paper definition;
- [ ] training/evaluation seeds and episode counts match the manifest;
- [ ] model hash matches every referenced result row;
- [ ] no internal path, host, token, or private dataset URI is present;
- [ ] third-party source and dataset licenses permit redistribution;
- [ ] commands run from a clean environment using documented dependencies;
- [ ] aggregate tables regenerate from machine-readable per-episode results;

## Public Implementation Artifacts

The public source release contains:

```text
config/           exact task-specific and shared-encoder recipes
*.py              model, losses, Direct controller, and local verifier
scripts/          train, evaluate, aggregate, and audit entry points
checkpoints/      paper checkpoint manifests (weights are separate assets)
paper_runtime/    frozen compatibility runtime for paper checkpoints
requirements-*.lock
                  resolved environment lock
```

Model weights are publicly hosted at
[`INTACT-JEPA/INTACT`](https://huggingface.co/INTACT-JEPA/INTACT/tree/paper-e5-goal-v1).
The downloader pins that revision and verifies both the archive checksums and
the extracted checkpoint hashes. The status table in the root README is
authoritative.
