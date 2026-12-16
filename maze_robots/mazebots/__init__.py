"""Robots with LiDAR learning to cross mazes: train several reinforcement-learning algorithms on the same task,
compare them, and render their runs as animations.

Modules, one job each:
    config    - the algorithms, their budgets, and the environment settings
    envs      - building the maze environments
    training  - training an agent, with a learning curve
    evaluate  - success rate and path length on unseen mazes
    record    - running trained agents and keeping every step for replay
    theme     - colours and sizes of the look
    scene     - the arena background (floor, glowing walls)
    draw      - drawing rovers, their LiDAR view, tracks and goals on a panel
    animate   - writing GIF animations
    plots     - learning curves and result charts
"""
