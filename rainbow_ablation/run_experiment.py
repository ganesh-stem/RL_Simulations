"""What makes Rainbow better than DQN? Start from plain DQN, add Rainbow's pieces one at a time, and train every
variant for the same number of steps on the maze task of maze_robots.

    python run_experiment.py                  # 6 variants x 3 seeds (about 20 minutes with the video)
    python run_experiment.py --quick          # a 10x smaller budget, 1 seed
    python run_experiment.py --replay-only    # only redraw the GIF and video from the saved models

Writes results/results.json, results/*.png, models/<variant>.fvrl (the best seed of each), media/preview.gif and
media/ladder.mp4 (full HD).
"""
import argparse
import json
import os

import fosvirta as fv

from ablation import animate, config, plots, record
from ablation.training import train

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the training budget by this")
    ap.add_argument("--quick", action="store_true", help="--scale 0.1 --seeds 0")
    ap.add_argument("--replay-only", action="store_true", help="skip training; animate the saved models")
    ap.add_argument("--no-videos", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.scale, args.seeds = 0.1, [0]
    return args


def path(*parts):
    p = os.path.join(HERE, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def model_path(variant):
    slug = variant.label.lower().replace("+ ", "").replace("-", "").replace(" ", "_")
    return path("models", f"{config.VARIANTS.index(variant) + 1}_{slug}.fvrl")


def train_all(seeds, scale):
    results = {}
    for v in config.VARIANTS:
        print(f"{v.label}: {v.added}")
        results[v.label], best = {}, None
        for seed in seeds:
            agent, curve = train(v, seed, steps=int(config.STEPS * scale))
            results[v.label][str(seed)] = curve
            if best is None or curve[-1]["success"] > best[1]:
                best = (agent, curve[-1]["success"])
        best[0].save(model_path(v))
    with open(path("results", "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return results


def render(videos):
    agents = [fv.rl.load(model_path(v)) for v in config.VARIANTS]
    scenes = []
    for seed in config.VIDEO_MAP_SEEDS:
        recs = [record.run(a, "maze", seed, label=v.label) for a, v in zip(agents, config.VARIANTS)]
        print(f"replay maze {seed}: " + "  ".join(f"{r.label} {r.outcome()['reached']}/16" for r in recs))
        scenes.append(recs)
    animate.save_gif(scenes[0], path("media", "preview.gif"), columns=3, panel_inches=3.0, every=3,
                     title="From DQN (1) to Rainbow (6), one piece at a time")
    if videos:
        from ablation import video
        video.ladder_video(scenes, path("media", "ladder.mp4"))


def main():
    args = parse()
    if not args.replay_only:
        results = train_all(args.seeds, args.scale)
        plots.ladder(results, path("results", "ladder.png"))
        plots.outcomes(results, path("results", "outcomes.png"))
        plots.cost(results, path("results", "cost.png"))
        plots.learning_curves(results, path("results", "learning_curves.png"))
    render(not args.no_videos)


if __name__ == "__main__":
    main()
