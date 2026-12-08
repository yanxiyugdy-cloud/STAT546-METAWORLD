# Does learning a correction help the robot open the door sooner?

**Slide 6 · Setup.** We gave each model a hundred thousand more simulator steps. Direct SAC had to learn every movement and grip command. Residual SAC started with the fixed HW3 controller and learned a small correction to each command. We ran both methods with the same two training seeds. The residual models also inherited about 1.2 million simulator steps from HW3.

**Slide 7 · Full validation.** On fifty starting positions, the two residual models opened forty and fifty doors. Both direct models opened zero. The original HW3 controller opened all fifty and earned the highest mean return. One residual model opened all fifty by step 150, up from forty-seven for HW3, but its median opening time was seven steps slower.

**Slide 8 · Video.** In the video, both arms start at the same position. The residual arm opens the door at step 138. The direct arm reaches step 200 with the door still closed.

**Slide 9 · Closing.** The team has reserved two hundred other positions for the final comparison.
