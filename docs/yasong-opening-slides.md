# Yasong’s two opening slides

**Prepare two slides for a two-minute opening.** The image and the numbers below are ready to paste into PowerPoint. All results on these slides come from the HW3 baseline on 50 validation positions.

## Slide 1 · Can a robot learn to open a door faster?

**Use this image across the slide.** It shows one real simulation episode under the frozen HW3 waypoint controller. The three frames show the same door before movement, during the approach, and when the simulator first recorded success. [Download the rollout image](../reports/yan_cem/opening_rollout.png?raw=1)

![The robot at steps 0, 60 and 124 of one validation episode](../reports/yan_cem/opening_rollout.png)

**Suggested caption**

“MetaWorld door-opening task. One validation run with the HW3 controller, from the starting pose to first success at step 124.”

**Say, about 50 seconds.** “Our robot sees the state of a simulated arm and door. At every step it chooses how to move the gripper and how tightly to grip. The pictures follow a single attempt. We allow up to 200 steps, and the simulator records the first step when the door opens. Each new door position gives us another attempt under the same rules. We wanted to know how much sooner the robot could open the door while keeping its success rate high.”

## Slide 2 · HW3 opened all 50 doors. How quickly?

**Use this table.** “Open by 150” includes every attempt. The median uses successful attempts only. Random actions never succeeded, so that median is undefined. [Baseline CSV](../reports/yan_cem/baseline_for_yasong.csv) · [Underlying validation statistics](../reports/baseline_validation.json)

| HW3 baseline | Open by step 200 | Open by step 150 | Median first-success step |
| --- | ---: | ---: | ---: |
| Random actions | 0/50 | 0/50 | — |
| Linear controller | 43/50 | 43/50 | 119 |
| Waypoint controller | **50/50** | **47/50** | **124** |

**Say, about 60 seconds.** “All three policies tried the same fifty starting positions. Random actions never opened the door. The linear controller succeeded on forty-three. Its median of 119 steps covers only those successes. The waypoint controller opened all fifty, but three took more than 150 steps. That gives us room to improve speed. We also measure cumulative reward because it tracks what the robot does throughout the attempt, including its approach to the handle.”

**Hand off to Yan, about 10 seconds.** “Yan will show what happened when we gave the waypoint controller the same training budget and changed how it searched for better parameters.”
