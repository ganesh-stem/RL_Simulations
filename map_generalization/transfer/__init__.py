"""Do robots learn to navigate, or only the kind of map they trained on?

Modules, one job each:
    config    - map types, training sets, budgets and the task
    envs      - building environments and the agent
    training  - training on one or several map types, tested as it learns
    evaluate  - success on unseen maps of every type
    record    - running an agent and keeping every step for replay
    theme     - colours of the look
    scene     - the arena background (floor, glowing walls)
    draw      - rovers, their LiDAR view, tracks and goals on a panel
    animate   - the GIF preview
    video     - the full-HD MP4 videos
    plots     - the transfer matrix and the own-versus-other chart
"""
