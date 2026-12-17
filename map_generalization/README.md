# Generalization across map types: do robots learn to navigate, or only one kind of map?

![The maze-trained agent (top) and the agent trained on all four map types (bottom), on unseen maps of every type](media/preview.gif)

An agent trained in mazes is good in mazes. But has it learned to *navigate*, or only to handle mazes? This
experiment trains five PPO agents with the same budget: one on each of four map types, and one on all four in turn.
Then it drops every agent into **unseen maps of every type**.

Built with [fosvirta](https://github.com/ganesh-stem/fosvirta): its batched map environment, LiDAR ray casting and
PPO.

## Results

Robots reaching their goal on unseen maps (64 runs per cell: 16 robots on each of 4 maps), at the end of training;
mean of 3 seeds. Each agent trained for 6 million steps, about 2.3 minutes.

![Transfer matrix](results/transfer_matrix.png)

| Trained on ↓ / tested on → | Obstacles | Rooms | Caves | Maze | Mean |
|---|---|---|---|---|---|
| Obstacles | **92%** | 4% | 90% | 14% | 50% |
| Rooms | 87% | **31%** | 83% | 17% | **54%** |
| Caves | 93% | 1% | **93%** | 20% | 52% |
| Maze | 84% | 0% | 78% | **28%** | 48% |
| All four | 84% | 19% | 85% | 15% | 51% |

![Own map type versus the others](results/own_vs_other.png)

**What the run shows**

- **Open worlds are easy, and the skill transfers.** Every agent reaches 78–93% of its goals on obstacle fields
  and caves, wherever it was trained.
- **Narrow worlds need their own practice.** In rooms, only the agent that trained there gets far (31%); agents
  from caves and mazes reach 0–1%. In mazes, the maze agent is best (28%), the others reach 14–20%.
- **Skills learned in hard maps carry over to easy ones, not the other way round.** The rooms agent is the best
  all-rounder (54% on average): what it learned in tight doorways still works in open caves. The obstacle and cave
  agents never needed that care, and it shows in rooms and mazes.
- **Training on everything is not a free lunch.** The generalist sees each map type a quarter of the time. It is
  never the best on any map type (51% on average), and it is clearly behind each specialist on that specialist's
  own map type.
- **Rooms and mazes stay hard for everyone** in this budget: 31% and 28% at best. These numbers say what each
  agent learned in about 2.3 minutes, not where the methods top out.

## Videos

The GIF above is a short preview. The full-HD videos play every step:

- [**Side by side**](media/comparison.mp4): the maze-trained agent and the all-four agent on three sets of unseen
  maps of every type (1920 × 1080)
- Each agent on its own, touring one unseen map of each type: [obstacles](media/obstacles.mp4),
  [rooms](media/rooms.mp4), [caves](media/caves.mp4), [maze](media/maze.mp4), [all four](media/all_four.mp4)

Each robot is an arrow in its own colour; its goal is the diamond of the same colour, filled in when reached. The
shaded area is what its LiDAR sees, the dotted line its route, and a red cross a crash.

## The task

| | |
|---|---|
| **Map types** | fosvirta's `GridNavigation` generators: `obstacles` (scattered blocks), `rooms` (rooms joined by doors), `caves` (organic open space), `maze` (corridors), all at `size=40` |
| **Robots** | 16 at once, radius 0.3 cells, 16 LiDAR rays (range 8 cells), 5 moves |
| **Goal** | at least 8 cells away; reward for progress along the shortest path, +10 at the goal, −5 for a crash |
| **Training** | PPO, 6M steps per agent, a new map every episode; the all-four agent switches type every 200,000 steps |
| **Testing** | 4 unseen maps of each type × 16 robots, greedy actions |

**Why radius 0.3?** The robots of [maze_robots](../maze_robots) have radius 0.5, a full cell across. fosvirta's
rooms generator makes doors one cell wide, so those robots cannot pass between rooms at all: every agent scored 0%
in rooms in a first run. With radius 0.3 the doors are passable. All map types use the same robot.

## Run it

```bash
pip install -r requirements.txt

python run_experiment.py                  # 5 agents x 3 seeds (about 45 minutes, plus the videos)
python run_experiment.py --quick          # a tenth of the budget, 1 seed
python run_experiment.py --replay-only    # redraw the GIF and videos from the saved models
```

To change the experiment, edit `transfer/config.py`: the map types, the training sets, the budget, the robot.

## What is in this folder

| Path | |
|---|---|
| `run_experiment.py` | train, test on every map type, plot, animate |
| `transfer/config.py` | map types, training sets, budget, the task |
| `transfer/envs.py`, `training.py`, `evaluate.py` | environments and agent; training with rotation; tests on every type |
| `transfer/record.py` | running an agent and recording every step |
| `transfer/theme.py`, `scene.py`, `draw.py`, `animate.py`, `video.py` | the look, the GIF and the videos |
| `transfer/plots.py` | the transfer matrix and the own-versus-other chart |
| `results/` | `results.json` (every checkpoint of every run) and the charts |
| `models/` | the best seed of each agent (`fosvirta.rl.load(path)`) |
| `media/` | the GIF preview and the full-HD videos |

## Acknowledgments

This project is built on **[fosvirta](https://github.com/ganesh-stem/fosvirta)**, an analytics and machine-learning engine.

## License

The code is under the [MIT License](LICENSE). The videos, GIFs, charts, results and text are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them freely, crediting
"Generalization across map types, by Ganesh Sharma". fosvirta itself has
[its own license](https://github.com/ganesh-stem/fosvirta).
