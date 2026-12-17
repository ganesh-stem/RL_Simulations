"""Risk-averse versus risk-taking agents on a windy cliff: a short route next to lava, or a long safe detour.

Modules, one job each:
    config    - the layout, the wind, the rewards and the agents compared
    cliff     - the windy cliff as a batched environment
    training  - training with act / observe, tested as it learns
    evaluate  - route choice, lava falls, average and worst-case returns
    record    - many episodes at once, kept step by step for the video
    theme     - colours of the look
    board     - the 2.5D board: raised walls, glowing lava, wind
    animate   - the GIF preview
    video     - the full-HD MP4 video
    plots     - route choice and return-distribution charts
"""
