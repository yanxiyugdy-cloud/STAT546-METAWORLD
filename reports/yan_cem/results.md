# CEM validation results

Can a fixed training budget buy faster door opening? Splitting the search into three shorter runs helped the weakest of three training seeds. For the original HW3 seed, the robot still opened all 50 doors and its median first-success time fell from 124 steps to 69. For the two other seeds, the original search achieved higher mean return.

Each variant used 48 candidates per round, four training positions per candidate, ten elites, and 30 rounds in total. Every run used 1,152,000 candidate steps and 60,000 monitoring steps. The shared seeds were 5461, 5462, and 5463. Each of the nine final policies was evaluated on the same 50 positions. The frozen HW3 policy also ran as a reproduction check and exactly matched A at seed 5461. [Experiment protocol](protocol.md)

| Variant | Checkpoint rule | Mean return | SD of the three seed means | Open by step 200 | Open by step 150 |
| --- | --- | ---: | ---: | ---: | ---: |
| A · Original | Last round of one 30-round search | 1,390.7 | 268.4 | 150/150 | 147/150 |
| B · Validation selection | Best monitored round of the same search | 1,386.0 | 264.2 | 149/150 | 146/150 |
| C · Three restarts | Best monitored round across three 10-round searches | 1,471.8 | 64.7 | 149/150 | 149/150 |

Each denominator of 150 counts three policies evaluated on the same 50 positions. The selection criterion for B and C was mean cumulative return on ten validation positions. Those ten also appear in this 50-position development set. The separate 200-position evaluation will follow the SAC freeze.

| Training seed | A mean return | B mean return | C mean return | C minus B |
| --- | ---: | ---: | ---: | ---: |
| 5461 (HW3) | 1,081.0 | 1,081.0 | 1,531.9 | +450.9 |
| 5462 | 1,553.7 | 1,539.7 | 1,480.2 | −59.5 |
| 5463 | 1,537.5 | 1,537.5 | 1,403.3 | −134.2 |

Validation selection chose rounds 30, 29, and 30, respectively. B matched A on two seeds and lost 14.0 points on the third. C changes both the length of each search and how often the exploration schedule resets. Its smaller observed spread describes these three seeds. [Per-policy metrics and elapsed time](main_results.csv) · [Paired differences by seed](paired_contrasts.csv) · [Seed-level aggregates](across_training_seeds.csv)

### How training progressed

The top row shows mean candidate return. In the bottom row, A monitors training positions and B and C monitor validation positions. Dots mark the selected round, and dotted lines mark the boundaries between searches. [Per-round histories and final policies](../../runs/yan_cem)

![CEM training histories with selected rounds and search boundaries](01_training_progress.png)

### How each frozen policy performed

Each line follows one training seed. Return sums rewards over the full 200 steps, including steps after opening. Success by step 150 uses all attempts as its denominator. Median first-success time in the per-policy table uses successful episodes only. [Episode-level data](validation/episodes.csv) · [Model and split checksums](cem_freeze.json)

![Paired mean returns and success by step 150](02_paired_outcomes.png)
