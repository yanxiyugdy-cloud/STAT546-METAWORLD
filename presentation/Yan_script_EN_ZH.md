# Yan Xiyu | Can the HW3 controller open the door sooner?

**Slides 3–5 · Four minutes in either language.** The times below start at Yan’s first slide. Use the English version for the class presentation and the Chinese version to rehearse the same argument.

## Slide 3 · Three ways to spend the same training budget

**0:00–1:15 · English**

Yasong showed that our homework controller already opens all fifty doors. I kept the controller and changed the way we train it. It has thirteen parameters. Some tell the gripper where to aim relative to the handle. Others determine when it changes targets and how strongly it moves or grips.

We used the cross-entropy method, or CEM, to tune those numbers. In each round, forty-eight candidate controllers try the same four training positions. We take the ten with the highest returns and use their parameters to decide where to sample in the next round.

A runs thirty rounds and keeps the last controller. B runs the same search, then picks the round with the best score on ten validation positions. C spends its thirty rounds on three fresh searches of ten rounds each. I repeated each method with the same three training seeds. Each run cost just over 1.2 million simulator steps, including monitoring.

**中文讲稿**

刚才 Yasong 讲到，作业里的控制器已经能打开全部 50 扇门。我保留了这个控制器，想看看只改变训练方法，能不能让它早点开门。这个控制器有 13 个参数。有些决定夹爪要瞄准门把手附近的哪个位置，有些决定什么时候切换目标，以及移动和抓握的力度。

我用交叉熵方法，也就是 CEM，来调这些参数。每一轮先抽取 48 组候选参数，让它们在同样的 4 个训练门位上开门。然后取累计回报最高的 10 组，用它们的参数来更新下一轮的抽样分布。

A 连续搜索 30 轮，使用最后一轮的控制器。B 的搜索过程完全一样，但用 10 个验证门位评估每轮的结果，再选得分最高的一轮。C 把 30 轮拆成 3 次独立搜索，每次 10 轮。每种方法我都用相同的 3 个随机种子各跑一遍。算上训练过程中检查表现的开销，每次训练都用了大约 121 万个模拟步。

## Slide 4 · What the training curves tell us

**1:15–2:30 · English**

Look at the candidate returns for A and B. For any given seed the curves match, because both runs sampled and scored the same candidates. We can therefore ask exactly what we gained by choosing a different round. For two seeds, B chose round thirty anyway. For the remaining seed it chose round twenty-nine. That controller scored about fourteen points lower on the full set of fifty validation positions.

Now look at C. After ten rounds, the search starts again from the original distribution. It does so again after round twenty. The search can explore a different region, but it also has fewer rounds to refine a promising solution. And the exploration schedule restarts each time. With that in mind, let’s see what happened when we took the controller each run selected and gave it the same fifty doors.

**中文讲稿**

先看 A 和 B 的候选控制器回报曲线。同一个种子下，两条曲线完全重合，因为它们抽到的候选参数一样，打分用的门位也一样。这样就可以单独看选轮规则带来的差别。对其中两个种子，B 最后还是选了第 30 轮。对剩下那个种子，它选了第 29 轮。结果在完整的 50 个验证门位上，这次提前一轮选择，平均回报反而低了大约 14 分。

再看 C。第 10 轮结束后，搜索回到最初的分布，重新抽样。第 20 轮结束后再来一次。重启给了它探索其他参数区域的机会，但一次搜索里能用来细调参数的轮数也少了，每次重启还会重置探索强度。接下来我们把每次训练选出的控制器放回同样的 50 个门位，看这整套安排实际带来了什么变化。

## Slide 5 · One seed accounts for the gain from restarting

**2:30–4:00 · English**

Follow the seed from the original homework first. All fifty doors still opened, and the median first opening moved from step 124 to step 69. Mean return rose by about 451 points compared with B. For the other two seeds, C went the other way, losing about 59 and 134 points. A restart helped most when the original search had a weak run.

Across the three seeds, C had the highest average return, about 1,472 compared with 1,391 for A. It also opened the door by step 150 in 149 of 150 attempts. A did so in 147, and eventually opened all 150. Those totals come from three trained controllers trying the same fifty positions. With just three seeds, it’s hard to say how often restarting will help a new run.

Ten of those fifty positions were also used to select controllers for B and C, so these are validation results. Junhyung will take up a different question. What happens if the robot learns its actions directly, or learns a correction to the homework controller? That’s where SAC comes in.

**中文讲稿**

先看作业里用的那个随机种子。50 扇门还是全部打开了，但首次开门的中位数从第 124 步提前到了第 69 步。和 B 相比，C 的平均回报提高了大约 451 分。换另外两个种子，方向就反了，分别下降大约 59 分和 134 分。在这三次实验里，重启帮助最大的是原本表现最弱的那一次。

把三个种子等权平均，C 的平均回报最高，大约 1,472 分，A 大约是 1,391 分。如果要求在 150 步内开门，C 的 150 次尝试里有 149 次达到，A 有 147 次达到。跑到最后，A 的 150 次全都成功了。这里的 150 次尝试，是三个种子各自训练出的控制器，都去做同样的 50 个门位。只有三个种子，我们还很难说下一次训练重启有多大机会带来提升。

还有一点，这 50 个门位里有 10 个也用来给 B 和 C 选过模型，所以这里报告的是验证结果。下面请 Junhyung 接着讲另一个问题。如果让机械臂直接学动作，或者在原有控制器给出的动作上学一个修正，表现会怎么样？这就是 SAC 部分要比较的两种做法。

**Figure and data references** · [Training curves](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/c9d140a70338298f7d5b36038570fcebfd7c6698/reports/yan_cem/01_training_progress.png) · [Validation figure](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/c9d140a70338298f7d5b36038570fcebfd7c6698/reports/yan_cem/02_paired_outcomes.png) · [Per-policy results](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/c9d140a70338298f7d5b36038570fcebfd7c6698/reports/yan_cem/main_results.csv) · [Paired differences](https://github.com/yanxiyugdy-cloud/STAT546-METAWORLD/blob/c9d140a70338298f7d5b36038570fcebfd7c6698/reports/yan_cem/paired_contrasts.csv)
