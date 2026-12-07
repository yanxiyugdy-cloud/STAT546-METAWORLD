# Review of Junhyung Ahn’s SAC experiments

**December 6, 2026 · STAT 546 MetaWorld project**

The four runs support a clear validation result. With 100,000 new training steps per policy, residual SAC opened 40 and 50 doors across its two seeds. Direct SAC opened zero at either seed. The frozen HW3 waypoint controller opened all 50 doors and earned a higher mean return than either residual model. The four model files are referenced by checksum in Junhyung’s handoff and were unavailable for an independent policy replay during this review. [SAC results commit](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/tree/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac)

## Verification from the episode records

I recomputed this table from the episode logs. Each of the two files has 150 records covering HW3, direct SAC and residual SAC on the same 50 unique validation task IDs. Every episode ran for 200 steps. Both copies of the HW3 records match Yan’s archived HW3 records on every task, including cumulative reward and first-success step. For direct SAC, an opening-time median cannot be computed because there were no successes. [Seed 1001 records](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac/validation/1001/episodes.csv) · [Seed 1002 records](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac/validation/1002/episodes.csv)

| Policy | Seed | Mean return | Open by step 200 | Open by step 150 | Median first-success step among successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| HW3 waypoint | — | 1,080.97 | 50/50 | 47/50 | 124 |
| Direct SAC | 1001 | 353.10 | 0/50 | 0/50 | — |
| Residual SAC | 1001 | 969.35 | 40/50 | 33/50 | 132.5 |
| Direct SAC | 1002 | 493.92 | 0/50 | 0/50 | — |
| Residual SAC | 1002 | 1,007.62 | 50/50 | 50/50 | 131 |

Pairing the records by door position gives residual-minus-direct return gains of 616.25 points at seed 1001 and 513.69 at seed 1002. Against HW3, the same residual checkpoints lost 111.62 and 73.35 points. Residual seed 1002 brought the three late HW3 openings within 150 steps. Across all 50 paired positions it opened earlier on 12, later on 37 and at the same step on one. This accounts for its larger step-150 count alongside its slower median. [Published paired differences](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac/paired_comparisons.csv)

## Training, cost and media checks

- The four resolved configurations identify direct and residual SAC at matched seeds 1001 and 1002. All used the CPU. Residual SAC used the frozen HW3 policy and a correction scale of 0.25. Each run’s checks record 98,000 gradient updates, changed actor parameters and identical saved/reloaded actions on 11 probes. The published metadata, resolved configurations, task protocol, base manifest and four checkpoint manifests match their recorded hashes. The recorded model hashes also match the model entries in those manifests. [Training records](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/tree/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac/training) · [Freeze record](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac/sac_checkpoint_freeze.json)
- Each run used 100,000 new training steps and 12,000 monitoring steps. Residual SAC additionally inherited 1,224,000 steps from the shared HW3 base. Total cost through monitoring was 112,000 steps for a direct policy and 1,336,000 for a residual policy. The full validation evaluation adds 10,000 steps per policy. The published CSV field `total_training_steps` excludes SAC monitoring. [Training cost breakdown](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac/results.md)
- The selected policy was always the final checkpoint after the last update. Recomputing mean return and success from the ten monitored IDs within each final 50-position log reproduces the final monitoring measurement for all four models. At 20k, 40k, 60k, 80k and 100k steps, the two direct policies scored 0/10 throughout. Residual seed 1001 scored 9, 10, 6, 8 and 7 out of ten. Seed 1002 scored 10, 10, 10, 8 and 10. [Learning curves](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac/learning_curves.png)
- The H.264 comparison clip decoded successfully, spans 9.04 seconds, and matches the video embedded in Junhyung’s PowerPoint byte for byte. The recording’s claims agree with the first validation task at seed 1001. Direct SAC ran to step 200 without success, residual SAC first opened at step 138, and HW3 first opened at step 124. This is one illustrated episode. The project’s 29 unit tests also passed locally. [Rollout clip](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/35e60a56effa0840910980a4c596d3f49cbdc8cc/reports/junhyung_sac/door_opening_comparison.mp4)

## What to say in the presentation

1. Scope “HW3 had the highest mean return” to the table comparing HW3 with the four SAC checkpoints. Yan’s CEM results include controllers with higher returns.
2. Describe the methods as matched on **additional SAC training**. Show the inherited HW3 cost with residual SAC. Keep both training seeds visible. Two seeds give limited evidence about the distribution of future training runs.
3. Label these numbers **validation**. Ten of the 50 positions were used for monitoring, and both seeds faced the same 50 positions. The separately reserved 200-position final comparison is pending. Independent recalculation from logged episodes establishes the reported statistics. Independent simulator replay requires the original model binaries.

## Repository and model handoff

On December 7, the team merged the reviewed results into `main`. The merged files match the December 6 review. [Merged PR](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/pull/1) · [SAC results and media on the main branch](../reports/junhyung_sac/results.md)

At the time of the December 6 review, the default branch at `4b33f80` included Junhyung’s four-slide PowerPoint. The raw episode data, curves, video, freeze record and configurations were on branch `junhyung/sac-results` at `35e60a5`. Pull request #1 was open on December 6. The results commit and PR mention a separate team archive. The public PR and releases provided no download link at the time of review. [PowerPoint on main](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/4b33f809b8570fc6be2c5e98ec012e06a86d9b5f/reports/junhyung_sac/junhyung_sac_slides.pptx) · [Pull request #1](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/pull/1)

For a full replay, obtain the four recorded final-checkpoint directories, verify every member against its manifest and the manifest against the freeze record, then rerun the existing evaluator on validation and compare by task ID. Once the team agrees on all formal CEM and SAC checkpoint identities, use those exact checkpoints for the shared final test. The review used recorded validation data and left the reserved test positions unevaluated.
