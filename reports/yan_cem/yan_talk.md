# Can the HW3 controller open the door sooner?

**0:00–0:40 · Start from Yasong’s baseline slide**

The HW3 robot opened the door at all fifty validation positions. Why spend more training time on a task it can already solve? Watch the clock. The robot took a median of 124 steps to open the door, and three doors were still closed at step 150. We let every episode run to step 200. The reward also reflects how the arm approaches and moves the handle, so we recorded both cumulative reward and the first step at which the door opened.

**0:40–1:40 · Figure 1, how the searches work**

We kept the same thirteen parameters that guide the arm through its waypoints. In each round, the cross-entropy method samples forty-eight candidate controllers. Each candidate tries the same four training positions for that round. The ten highest-scoring candidates determine where we sample next.

In Figure 1, each column spends the same budget. A runs one search for thirty rounds and keeps the last controller. B follows exactly the same search, but checks each round on ten validation positions and keeps the highest-scoring controller. C divides the budget into three ten-round searches. Each starts fresh and resets the exploration schedule. C uses the same selection rule as B. We trained all three variants with the same three random seeds. Each run cost just over 1.2 million simulation steps, including the monitoring episodes.

**1:40–3:05 · Figure 2, follow one seed at a time**

Each line in Figure 2 follows one training seed. First look at A and B. For two seeds, validation picked the final round anyway. For the third, it picked round twenty-nine. That change cost about fourteen return points on the full set of fifty positions.

Now follow the blue line to C. This is the seed from the original homework. All fifty doors still opened, and the median opening time fell from 124 steps to 69. Mean return rose by about 451 points. The other two lines slope down. Compared with B, the three-search schedule lost about 59 points on one seed and 134 on the other.

**3:05–4:00 · Interpretation and handoff to Junhyung**

Averaging the three seeds, C scored 1,472 against 1,391 for A. It also opened the door by step 150 in 149 of 150 attempts, compared with 147 for A. The gain came mainly from improving the weakest run. With only three training seeds, we have limited evidence about how often that will happen again.

Ten of the fifty positions also helped us select checkpoints. For the final comparison, we reserved another two hundred starting positions. Once Junhyung’s policies are fixed, every controller will face those same doors. Junhyung will explain how SAC learns actions directly or learns corrections to the HW3 controller.
