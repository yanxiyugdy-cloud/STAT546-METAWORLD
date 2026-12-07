# Direct and residual SAC validation results

Residual SAC opened more doors than direct SAC at the same additional training budget. Direct SAC opened 0 of 50 doors in both runs. Residual SAC opened 40 and 50. The original HW3 controller had higher mean return and a lower median opening time than either residual model. Residual seed 1002 improved one measure of speed. It opened all 50 doors by step 150, including three that HW3 opened later.

## What we compared

Soft actor-critic (SAC) learns a controller from simulator rewards. Direct SAC learns the four movement and grip commands. Residual SAC keeps the HW3 controller fixed and adds a learned correction scaled by 0.25 to each command. The simulator clips the resulting command to its allowed range. Each method got 100,000 new simulator steps at each of the two training seeds. Every episode ran for 200 steps, including steps after the door opened. The two documented GPU profiles ran on the same Apple Silicon CPU with one PyTorch thread per run. The reward, task splits, model settings, and training budgets came from the original profiles. [Team protocol](../../docs/junhyung-sac.md) · [Compute and package versions](setup/preflight.json)

## What the final checkpoints did

All four checkpoints were recorded after the last gradient update and before the full 50-position evaluation. Every policy faced the same starting positions. Mean return is the average sum of rewards over all 200 steps. The median opening step uses only positions where the door opened. The HW3 row matched the team's archived data on all 50 task IDs, cumulative returns, and first opening steps. [Checkpoint identities](sac_checkpoint_freeze.json) · [Episode data for seed 1001](validation/1001/episodes.csv) · [Episode data for seed 1002](validation/1002/episodes.csv)

| Policy | Training seed | Mean return | Open by 200 | Open by 150 | Median opening step |
| --- | ---: | ---: | ---: | ---: | ---: |
| HW3 waypoint | — | 1,081.0 | 50/50 | 47/50 | 124 |
| Direct SAC | 1001 | 353.1 | 0/50 | 0/50 | — |
| Residual SAC | 1001 | 969.4 | 40/50 | 33/50 | 132.5 |
| Direct SAC | 1002 | 493.9 | 0/50 | 0/50 | — |
| Residual SAC | 1002 | 1,007.6 | 50/50 | 50/50 | 131 |

Compared on the same positions, the residual policies improved mean return over direct SAC by 616.3 and 513.7 points. Compared with HW3, their mean returns fell by 111.6 and 73.4 points. Seed 1002 brought three late HW3 successes under the 150-step threshold. It opened later than HW3 at 37 of the 50 positions, which explains how it reached that threshold more often while taking more steps at the median. Seed 1001 dropped ten of HW3's 50 successes. The two runs give a limited view of variation across training seeds. [Paired differences](paired_comparisons.csv) · [Across-seed summaries](across_training_seeds.csv)

![Validation return and fraction of ten monitored positions opened, against additional SAC training steps](learning_curves.png)

The curves use the same ten development positions at each checkpoint. These ten positions are part of the 50-position validation set. Both direct policies had zero successes on these ten positions throughout the plotted period. At the 100,000-step mark, the figure shows the evaluation after the final update. [Vector figure](learning_curves.pdf)

## Training cost per model

| Policy | Additional SAC training steps | SAC monitoring steps | Inherited HW3 steps | Total through training and monitoring |
| --- | ---: | ---: | ---: | ---: |
| Direct SAC | 100,000 | 12,000 | 0 | 112,000 |
| Residual SAC | 100,000 | 12,000 | 1,224,000 | 1,336,000 |

Each full validation pass adds 10,000 evaluation steps per policy. The separate HW3 cost is shared by both residual runs. It is shown per policy to make each controller's training history explicit.

## Video, model files, and joint evaluation

The video uses seed 1001, the first validation position, and camera `corner4` for both policies. Direct SAC reached step 200 with the door closed. Residual SAC first opened the door at step 138. HW3 first opened the same door at step 124 in the episode data. The opening image is the shared start frame for Yasong's slide. [Side-by-side video](door_opening_comparison.mp4) · [Opening image](opening_position.png)

The separate team handoff archive contains the complete `checkpoints/final/` directories and replay buffers under `runs/`. The two residual checkpoints include their frozen HW3 policy. Extract the archive at the repository root to regenerate the video with those checkpoints. The learning curves can be regenerated directly from the checked-in logs under `training/` by running `python scripts/plot_junhyung_sac.py` from the repository root. [Training code version](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/commit/c9d140a70338298f7d5b36038570fcebfd7c6698) · [Video script](../../scripts/render_junhyung_rollout.py)

The 200-position test set remains reserved for the joint CEM/SAC comparison. The proposed SAC freeze uses both final pairs in the checksum file. The team protocol calls for agreeing on the budget, seeds, and checkpoint identities before opening that set. [Joint evaluation procedure](../../docs/junhyung-sac.md) · [SAC PowerPoint](junhyung_sac_slides.pptx) · [SAC presentation notes](junhyung_talk.md)
