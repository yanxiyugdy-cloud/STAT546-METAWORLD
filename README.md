# Learning to Open a Door Faster in MetaWorld

Our STAT 546 project builds on the HW3 waypoint controller for `door-open-v3`. On 50 validation tasks, the controller opened the door every time, with a median of 124 steps to first success. We investigated whether the robot could open the door earlier while maintaining reliability across positions and training seeds. Both experiments used the original reward function and a 200-step episode limit.

## Team presentation

Download the [10-slide PowerPoint with embedded video](presentation/STAT546_MetaWorld.pptx). The [presentation folder](presentation/README.md) has the suggested speaking order, scripts for all three presenters, the closing remarks, and Yan’s illustrated English–Chinese guide.

## Team responsibilities

| Team member | Responsibilities | Deliverables |
| --- | --- | --- |
| Yan Xiyu | Lead the HW3 baseline and cross-entropy method (CEM) experiments. Compare the original training procedure, checkpoint selection on validation tasks, and independent restarts under a fixed interaction budget. | Nine trained policies across three variants and three seeds, learning curves, and a comparison of return, opening speed, and training cost. |
| Junhyung Ahn | Lead the soft actor-critic (SAC) experiments. Compare learning actions directly with learning corrections to the frozen HW3 controller. Analyze when the corrections help and how much additional training they require. | Direct and residual SAC models, validation curves, a training-cost comparison, and a side-by-side rollout video. |
| Yasong Qin | Prepare and deliver the two-minute introduction using a baseline table supplied by Yan and a rollout image supplied by Junhyung. | Two opening slides. The first introduces the door-opening task. The second uses the HW3 results to explain why opening speed matters. |

## Evaluation

Yan and Junhyung will freeze their policies before evaluating them on the same 200 held-out tasks. They will jointly report mean cumulative return, success rate, the fraction of episodes that succeed by step 150, and variability across training seeds. Each will present the results for their own method.

## Where to start

| Team member | Start here |
| --- | --- |
| Junhyung | [SAC validation results and presentation](reports/junhyung_sac/results.md) · [Run direct and residual SAC](docs/junhyung-sac.md) |
| Yasong | [Two-minute opening script](presentation/Yasong_opening.md) · [Opening images and baseline materials](docs/yasong-opening-slides.md) |
| Yan | [CEM validation results and figures](reports/yan_cem/results.md) · [中文版实验结果](reports/yan_cem/results.zh.md) · [Experiment and reproduction instructions](reports/yan_cem/protocol.md) · [Bilingual presentation notes](presentation/Yan_script_EN_ZH.md) |

## What the CEM experiments found

All nine CEM runs are complete. Each trained controller faced the same 50 validation positions. At the original HW3 seed, three shorter searches reduced the median time to open the door from 124 steps to 69, with 50 successes in both cases. Across all three seeds, the shorter searches earned the highest average return, but improved on the original method for only one seed. [Per-seed results](reports/yan_cem/main_results.csv)

![Mean return and the fraction of doors opened by step 150 for each training seed on validation](reports/yan_cem/02_paired_outcomes.png)

## What the SAC pilot found

At 100,000 additional training steps per model, direct SAC opened 0 of 50 doors in both runs. Residual SAC opened 40 and 50. The original HW3 waypoint controller retained the highest mean return and the fastest median opening time among these five policies. The shared 200-position evaluation awaits agreement on the formal checkpoints. [Per-seed results](reports/junhyung_sac/main_results.csv) · [SAC presentation](reports/junhyung_sac/junhyung_sac_slides.pptx)

The repository includes the [training code](src/stat546_rl/train_cem.py), [SAC trainer](src/stat546_rl/train_sac.py), [nine CEM runs and policy weights](runs/yan_cem), [frozen HW3 waypoint policy](artifacts/baselines/hw3/waypoint), and [shared evaluator](src/stat546_rl/evaluate.py).
