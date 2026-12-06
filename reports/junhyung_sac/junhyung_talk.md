# Does learning a correction help the robot open the door sooner?

**Setup.** We gave each model a hundred thousand more simulator steps. Direct SAC had to learn every movement and grip command. Residual SAC started with the fixed HW3 controller and learned a small correction to each command. We ran both methods with the same two training seeds.

**Learning curves and video.** Neither direct model opened the door on the monitored positions. The residual models could open it early in training, but their success rates moved up and down. In the video, both arms start at the same position. The residual arm opens the door at step 138. The direct arm reaches step 200 with the door still closed.

**Full validation.** On fifty starting positions, the two residual models opened forty and fifty doors. Both direct models opened zero. The original HW3 controller opened all fifty. One residual model opened all fifty by step 150, up from forty-seven for HW3, but its median opening time was seven steps slower.

**Cost and conclusion.** Both methods used the same number of new training steps. The residual models also inherited about 1.2 million simulator steps from HW3. The correction gave SAC a better starting point, and the original controller still had the highest mean return. The team has reserved two hundred other positions for the final comparison.
