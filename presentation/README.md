# Team presentation and speaker notes

Download the [10-slide team PowerPoint](STAT546_MetaWorld.pptx) and open it in PowerPoint to play the comparison video on slide 9. The same clip is available [as a separate MP4](../reports/junhyung_sac/door_opening_comparison.mp4).

| Slides | Suggested speaker | Materials |
| --- | --- | --- |
| 1–2 | Yasong Qin | Introduce the door-opening task and explain why speed matters after HW3 opens all 50 doors. [English opening notes](Yasong_opening.md) · [Word copy](Yasong_opening.docx) · [Baseline table](../reports/yan_cem/baseline_for_yasong.csv) |
| 3–5 | Yan Xiyu | Explain the matched CEM budgets, read the training curves, and follow each seed across the three searches. [Four-minute bilingual script](Yan_script_EN_ZH.md) · [Word copy](Yan_script_EN_ZH.docx) · [Illustrated bilingual study guide and Q&A](Yan_project_explained_EN_ZH.docx) |
| 6–9 | Junhyung Ahn | Compare direct and residual SAC, then show both policies on the same door. [Junhyung’s original four-slide deck](../reports/junhyung_sac/junhyung_sac_slides.pptx) · [English speaker notes](../reports/junhyung_sac/junhyung_talk.md) · [Independent check of the reported results](Junhyung_SAC_review.md) |
| 10 | Junhyung Ahn, suggested | Close after the video with the two validation findings and the open evaluation question below. |

## Suggested close for slide 10

“On the original homework seed, restarting CEM cut the median opening time by 55 steps. The other two seeds did better with the original search. In our SAC experiments, learning a correction helped the robot open more doors than learning from scratch, but the homework controller still earned a higher average return. Our next step is to compare the frozen policies on the same 200 new door positions. Thank you.”

The reported results use 50 validation positions. The team reserved another 200 positions for the joint evaluation. [CEM results](../reports/yan_cem/results.md) · [CEM results in Chinese](../reports/yan_cem/results.zh.md) · [SAC results](../reports/junhyung_sac/results.md) · [HW3 and project baseline data](../reports/hw3_baselines/)

The [original bilingual team plan](../docs/STAT546_Project_Team_Plan.docx) records the November proposal and its planned schedule.
