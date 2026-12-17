"""Do robots learn to navigate, or only the kind of map they trained on? Train a PPO agent on each map type and one
on all four, then test every agent on unseen maps of every type.

    python run_experiment.py                  # 5 agents x 3 seeds (about 45 minutes)
    python run_experiment.py --quick          # a 10x smaller budget, 1 seed: a few minutes
    python run_experiment.py --replay-only    # only redraw the GIF and videos from the saved models

Writes results/results.json, results/*.png, models/<agent>.fvrl (the best seed of each), media/preview.gif and
media/*.mp4 (full-HD videos).
"""
import argparse
import json
import os

import fosvirta as fv

from transfer import animate, config, plots, record
from transfer.training import train

HERE = os.path.dirname(os.path.abspath(__file__))
SHOWN = ["Maze", "All four"]           # the two agents compared side by side in the videos


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", nargs="+", default=list(config.TRAINING_SETS))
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


def model_path(name):
    return path("models", name.lower().replace(" ", "_") + ".fvrl")


def train_all(names, seeds, scale):
    results = {}
    for name in names:
        print(f"{name}: trains on {', '.join(config.TRAINING_SETS[name])}; {int(config.STEPS * scale):,} steps "
              f"x {len(seeds)} seeds")
        results[name], best = {}, None
        for seed in seeds:
            agent, curve = train(name, seed, steps=int(config.STEPS * scale))
            results[name][str(seed)] = curve
            mean = sum(t["success"] for t in curve[-1]["tests"].values()) / len(config.MAP_TYPES)
            if best is None or mean > best[1]:
                best = (agent, mean)
        best[0].save(model_path(name))
    with open(path("results", "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return results


def replays(names):
    """Each shown agent on one unseen map of every type (the same maps for every agent)."""
    out = {}
    for name in names:
        agent = fv.rl.load(model_path(name))
        out[name] = [record.run(agent, m, config.VIDEO_MAP_SEED, label=config.MAP_TITLES[m])
                     for m in config.MAP_TYPES]
        print(f"replay {name:9s} " + "  ".join(f"{m} {r.outcome()['reached']}/16"
                                                for m, r in zip(config.MAP_TYPES, out[name])))
    return out


def render(names, videos):
    recs = replays(names)
    shown = [n for n in SHOWN if n in recs]
    rows = [recs[n] for n in shown]
    titles = [f"Trained on {n.lower()}" for n in shown]
    animate.save_gif([r for row in rows for r in row], path("media", "preview.gif"), columns=4, panel_inches=2.6,
                     every=3, title="Trained on mazes only (top) or on all four map types (bottom)")
    if videos:
        from transfer import video
        scenes = [rows]
        for seed in config.VIDEO_MAP_SEEDS[1:]:
            agents = {n: fv.rl.load(model_path(n)) for n in shown}
            scenes.append([[record.run(agents[n], m, seed, label=config.MAP_TITLES[m]) for m in config.MAP_TYPES]
                           for n in shown])
        video.grid_video(scenes, titles, path("media", "comparison.mp4"))
        for n in names:
            video.tour_video(recs[n], path("media", n.lower().replace(" ", "_") + ".mp4"))


def main():
    args = parse()
    if not args.replay_only:
        results = train_all(args.agents, args.seeds, args.scale)
        plots.heatmap(results, path("results", "transfer_matrix.png"))
        plots.home_vs_away(results, path("results", "own_vs_other.png"))
    render(args.agents, not args.no_videos)


if __name__ == "__main__":
    main()
