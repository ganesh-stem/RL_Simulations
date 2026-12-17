"""Running a traffic light with reinforcement learning, against a fixed timer and a queue rule.

Modules, one job each:
    config        - the intersection, traffic patterns, light rules, budgets
    intersection  - the batched four-way intersection (cars on cells, two-phase lights)
    controllers   - the fixed timer and the queue rule
    training      - training the PPO controller
    evaluate      - average wait per car over many episodes
    record        - one episode kept step by step for the video
    iso           - isometric projection and 3D boxes
    scene         - the still scene: roads, buildings, a parking lot
    draw          - cars, lights and the heads-up line on a panel
    video         - MP4, GIF and still, with a live chart
    plots         - result charts
"""
