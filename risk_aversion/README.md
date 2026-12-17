# Risk-taking versus risk-averse agents: the windy cliff

![Four agents, 32 walkers each: the risk-takers run along the lava, the risk-averse go the long way](media/preview.gif)

There are two ways to the goal. The **short way** runs along the edge of a lava pit, and gusts of wind sometimes
push walkers into it. The **long way** climbs over a wall: slower, but nothing can go wrong. Which one is better
depends on what you care about: the average outcome, or the bad days.

Most reinforcement-learning agents maximize the **average** return. Distributional agents such as QR-DQN learn the
whole spread of returns, so they can instead maximize the average of the **worst** outcomes (the CVaR). This
experiment trains both kinds on the same windy cliff and watches which way each one goes.

Built with [fosvirta](https://github.com/ganesh-stem/fosvirta): its DQN and QR-DQN agents (with the `cvar` option),
trained on a batched grid written in NumPy.

## Results

First, what each route is worth, measured by walking it with a scripted policy (4,096 episodes each):

| Route | Average return | Mean of the worst 25% | Mean of the worst 50% | Falls into the lava |
|---|---|---|---|---|
| Edge (13 steps) | **−17.1** | −27.4 | −21.1 | 31% |
| Safe (19 steps) | −19.1 | **−19.6** | **−19.3** | 0% |

So an agent that maximizes the average should take the edge, and one that cares about its worst quarter or worst
half should take the safe route. What the trained agents did (5 training seeds each, 2,000 test episodes per seed):

| Agent | Optimizes | Seeds on the edge | Seeds on the safe route | Falls into the lava (mean) | Average return | Mean of the worst 25% |
|---|---|---|---|---|---|---|
| DQN | the average | 4 | 1 | 24% | −17.3 | −25.4 |
| QR-DQN | the average | 5 | 0 | 30% | −16.9 | −26.9 |
| QR-DQN, CVaR 50% | the worst half | 1 | 4 | 6% | −18.6 | −20.9 |
| QR-DQN, CVaR 25% | the worst quarter | 0 | 4 (1 seed jumps in at the start) | 20% | −19.6 | −20.0 |

![Route choice per agent](results/routes.png)

![Average outcome versus bad-day outcome](results/risk_return.png)

**What the run shows**

- **Changing one setting changes the behaviour.** The same QR-DQN, told to maximize the average, takes the edge in
  all 5 seeds; told to maximize the worst quarter (`cvar=0.25`) or worst half (`cvar=0.5`), it takes the safe route
  in 8 of 10 seeds.
- **Each kind of agent wins on its own measure.** The average-maximizers have the best average return (about −17,
  the value of the edge), the CVaR agents the best bad days (about −20 against −26 to −27).
- **Seeds disagree sometimes, and that is worth showing.** One DQN seed settled on the safe route, one CVaR 50% seed
  on the edge, and one CVaR 25% seed learned to **jump into the lava at the start**: a sure −22, better than
  wandering until time runs out (−60). Several runs pass through that stage early in training before they find a
  route; this one never left it. Over 5 seeds the pattern is clear; any single seed can mislead.

## Videos

The GIF above is a short preview. The [**full-HD video**](media/windy_cliff.mp4) (1920 × 1080) shows the most
typical seed of each agent with 32 walkers at once, each starting again when it arrives or falls.

The board is drawn in 2.5D: raised walls, glowing lava, wind streaks drifting down. Each walker is a glowing dot,
and the floor lights up in the agent's colour wherever its walkers have been, so each agent's route stands out.
A small arrow marks a gust, a splash marks a fall, and the counters show arrivals and falls.

## The task

| | |
|---|---|
| **Grid** | 14 × 6: start and goal at either end of a 12-cell lava pit; a wall of 10 × 2 cells between the edge row and the safe row |
| **Moves** | up, down, left, right; walls block |
| **Wind** | each step, a 3% chance that a gust pushes the walker one cell down (into the lava, from the edge row) |
| **Reward** | −1 per step; falling in the lava −20 more and the episode ends; at most 60 steps |
| **Agents see** | their cell (one-hot) |
| **Training** | 600,000 steps, 32 walkers at once, 5 seeds; 4 gradient steps per update, target network copied every 500 updates |

## Run it

```bash
pip install -r requirements.txt

python run_experiment.py                  # 4 agents x 5 seeds (about 40 minutes, plus the video)
python run_experiment.py --quick          # half the budget, 1 seed
python run_experiment.py --replay-only    # redraw the GIF and video from the saved models
```

To try other risks, edit `risk/config.py`: the layout, the wind, the lava penalty, or the agents (any `cvar`).

## What is in this folder

| Path | |
|---|---|
| `run_experiment.py` | train, test, plot, animate |
| `risk/config.py` | the layout, wind, rewards and agents |
| `risk/cliff.py` | the windy cliff as a batched environment |
| `risk/baselines.py` | the scripted edge and safe routes |
| `risk/training.py`, `evaluate.py` | training with act / observe; route choice and returns |
| `risk/record.py`, `theme.py`, `board.py`, `video.py` | recording walkers, the 2.5D board, the GIF and video |
| `risk/plots.py` | the charts |
| `results/` | `results.json` (every checkpoint of every seed), `scripted_routes.json` and the charts |
| `models/` | the most typical seed of each agent (`fosvirta.rl.load(path)`) |
| `media/` | the GIF preview, a still and the full-HD video |

## Acknowledgments

This project is built on **[fosvirta](https://github.com/ganesh-stem/fosvirta)**, an analytics and machine-learning engine.

## License

The code is under the [MIT License](LICENSE). The videos, GIFs, charts, results and text are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them freely, crediting
"Risk-taking versus risk-averse agents, by Ganesh Sharma". fosvirta itself has
[its own license](https://github.com/ganesh-stem/fosvirta).
