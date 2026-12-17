"""Three chasers learn to catch an evader that is faster than any of them.

Modules, one job each:
    config    - the arena, speeds, rewards and training budget
    arena     - the batched pursuit-evasion environment
    evader    - the scripted evader (runs where the chasers are not)
    baseline  - the naive team: everyone runs straight at the evader
    training  - training the chasers' shared PPO policy
    evaluate  - capture rate and time to capture
    record    - episodes kept step by step for the video
    theme     - colours of the look
    draw      - the arena, chasers, evader and trails on a panel
    video     - the GIF preview and full-HD MP4 video
    plots     - learning curve and capture charts
"""
