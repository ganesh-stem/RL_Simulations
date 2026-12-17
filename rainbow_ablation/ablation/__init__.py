"""What makes Rainbow better than DQN? Rainbow's pieces added to DQN one at a time.

Modules, one job each:
    config    - the six variants, the budget and the task
    envs      - building environments and agents
    training  - training one variant, tested on unseen mazes as it learns
    evaluate  - success on unseen mazes
    record    - running an agent and keeping every step for replay
    theme     - colours of the look
    scene     - the arena background (floor, glowing walls)
    draw      - rovers, their LiDAR view, tracks and goals on a panel
    animate   - the GIF preview
    video     - the full-HD MP4 video
    plots     - the ladder, outcomes, cost and learning-curve charts
"""
