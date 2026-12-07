# Yasong Qin | Opening the door

**Slides 1–2 · Two minutes · English**

## Slide 1 · Can the robot open the door sooner?

**On the slide**

- MetaWorld door-opening task · Yasong Qin, Yan Xiyu, Junhyung Ahn
- Start · Step 0 | Moving toward the handle · Step 60 | First success · Step 124
- One validation episode with the HW3 waypoint controller.

**Say · 0:00–0:55**

How long should it take a robot to open a door? These three pictures follow one attempt. On the left, the arm is at its starting position. After sixty steps, it has moved toward the handle. In the last frame, at step 124, the simulator records that the door is open.

We then change the door’s starting position and try again. Each attempt lasts two hundred steps, so we can ask two questions. Does the robot ever open the door? And if it does, how early does that happen?

## Slide 2 · All 50 doors opened. Three took more than 150 steps.

**On the slide**

| HW3 policy | Open by step 200 | Open by step 150 | Median first opening |
| --- | ---: | ---: | ---: |
| Random actions | 0/50 | 0/50 | — |
| Linear controller | 43/50 | 43/50 | 119 steps |
| Waypoint controller | 50/50 | 47/50 | 124 steps |

All policies faced the same 50 validation positions. The median includes successful attempts only.

**Say · 0:55–2:00**

The simulator gives the controller 39 state values. The four action values control movement in three directions and grip. Each step earns a reward for approaching the handle and opening the door. For the counts on this slide, the simulator marks success once the handle is within eight centimeters of its target along the x-axis.

All three policies tried the same fifty positions. Random actions never opened a door. The linear controller succeeded forty-three times. Its median of 119 steps includes only those successes.

The waypoint controller opened all fifty doors, but only forty-seven by step 150. So even a controller with fifty successes has room to open the door sooner.

Yan will show what happened when we kept that controller and changed how we searched for its parameters.

**Presentation assets** · [Three-frame image](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/c9d140a70338298f7d5b36038570fcebfd7c6698/reports/yan_cem/opening_rollout.png) · [Baseline table](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/c9d140a70338298f7d5b36038570fcebfd7c6698/reports/yan_cem/baseline_for_yasong.csv)
