"""Risk-taking versus risk-averse agents on a windy cliff. DQN and QR-DQN maximize the average return; QR-DQN with
CVaR maximizes the average of the worst outcomes. Which route does each choose?

    python run_experiment.py                  # 4 agents x 5 seeds (about 40 minutes with the video)
    python run_experiment.py --quick          # a smaller budget, 1 seed
    python run_experiment.py --replay-only    # only redraw the GIF and video from the saved models

Writes results/results.json, results/*.png, models/<agent>.fvrl (the most typical seed of each), media/preview.gif
and media/windy_cliff.mp4 (full HD).
"""
import argparse
import json
import os

import numpy as np
import fosvirta as fv

from risk import baselines, config, plots, record
from risk.training import train

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the training budget by this")
    ap.add_argument("--quick", action="store_true", help="--scale 0.5 --seeds 0")
    ap.add_argument("--replay-only", action="store_true", help="skip training; animate the saved models")
    ap.add_argument("--no-videos", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.scale, args.seeds = 0.5, [0]
    return args


def path(*parts):
    p = os.path.join(HERE, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def model_path(spec):
    return path("models", spec.label.lower().replace(",", "").replace("%", "").replace(" ", "_") + ".fvrl")


def train_all(seeds, scale):
    results = {}
    for spec in config.AGENTS:
        print(f"{spec.label}: {spec.note}")
        results[spec.label], agents = {}, []
        for seed in seeds:
            agent, curve = train(spec, seed, steps=int(config.STEPS * scale))
            results[spec.label][str(seed)] = curve
            agents.append((agent, curve[-1]["edge"]))
        # keep the seed whose route choice is closest to the agent's typical (median) behaviour
        median = float(np.median([e for _, e in agents]))
        min(agents, key=lambda a: abs(a[1] - median))[0].save(model_path(spec))
    with open(path("results", "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return results


def main():
    args = parse()
    if not args.replay_only:
        results = train_all(args.seeds, args.scale)
        reference = {r: baselines.measure(r) for r in ("edge", "safe")}
        with open(path("results", "scripted_routes.json"), "w") as f:
            json.dump(reference, f, indent=1)
        plots.routes(results, path("results", "routes.png"))
        plots.risk_return(results, reference, path("results", "risk_return.png"))
    recs = [record.run(fv.rl.load(model_path(s)), s.label) for s in config.AGENTS]
    for r in recs:
        print(f"replay {r.label:17s} reached {int(r.reached.sum())}  fell {int(r.fell.sum())}")
    from risk import video
    video.save_gif(recs, path("media", "preview.gif"))
    video.still(recs, path("media", "windy_cliff.png"), frame=480)
    if not args.no_videos:
        video.save_mp4(recs, path("media", "windy_cliff.mp4"))


if __name__ == "__main__":
    main()
