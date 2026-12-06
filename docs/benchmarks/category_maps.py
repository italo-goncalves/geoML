"""Category maps on the synthetic section (docs/category-maps.md, stage 5).

Fits the synthetic section of `geoml.datasets.contact_section` with
`CategoryMapIndicator` under several category maps, and with
`CategoricalGaussianIndicator(bias=True)`, which has no contact control,
and scores each on the 2 m grid: accuracy of the most probable category,
mean log probability of the true one (lpd), the share of forbidden contacts
between 4-neighbours in the realizations, and each category's share of
latent space under the prior, through the hard rule, against the
proportions.

Usage:
    python docs/benchmarks/category_maps.py MODEL [--seed S] [--iter N]
        [--sims N] [--out FILE]

MODEL is `categorical`, `built` (the builder's map: the tree on this
section), `flat` (one simplex branch over the four categories) or `mixed`
(a simplex root over A, B and a threshold branch C | D).

Network (as the research note's): one BasicInput on a 14 x 8 inducing grid,
Isotropic(50 m), one BasicGP of size 1 per latent column, concatenated.
"""
import argparse
import itertools
import json
import time

import numpy as np

import geoml
import geoml.latent as latent
import geoml.likelihood as lk
import geoml.transform as tr

LABELS = list("ABCD")
MAPS = {
    "flat": {"kind": "simplex", "latents": 2, "groups": LABELS,
             "contacts": [[0, 1], [1, 2], [1, 3], [2, 3]]},
    "mixed": {"kind": "simplex", "latents": 2,
              "groups": ["A", "B", {"kind": "threshold",
                                    "groups": ["C", "D"]}],
              "contacts": [[0, 1], [1, 2]]},
}


def forbidden(realization, allowed):
    """Share of 4-neighbour category changes that the graph forbids."""
    pairs = np.concatenate([
        np.stack([realization[:, 1:].ravel(), realization[:, :-1].ravel()],
                 1),
        np.stack([realization[1:].ravel(), realization[:-1].ravel()], 1)])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    bad = sum(1 for i, j in pairs
              if frozenset((LABELS[i], LABELS[j])) not in allowed)
    return bad / max(len(pairs), 1)


def build(model, data, graph):
    if model == "categorical":
        return lk.CategoricalGaussianIndicator(4, bias=True)
    spec = graph.category_map() if model == "built" else MAPS[model]
    return lk.CategoryMapIndicator(spec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--start", type=int, default=7,
                        help="geoml.set_seed before the model is built")
    parser.add_argument("--iter", type=int, default=3000)
    parser.add_argument("--sims", type=int, default=50)
    parser.add_argument("--out")
    args = parser.parse_args()

    data, grid = geoml.datasets.contact_section(args.seed)
    graph = geoml.data.ContactGraph.from_points(data, "rock", hole="HOLEID")
    allowed = set(map(frozenset, graph.contacts))

    geoml.set_seed(args.start)
    likelihood = build(args.model, data, graph)
    inducing = geoml.data.Grid2D(start=[0.0, 0.0], n=[14, 8],
                                 end=[200.0, 100.0])
    root = latent.BasicInput(inducing, transform=tr.Isotropic(50.0))
    leaves = [latent.BasicGP(root, size=1) for _ in range(likelihood.size)]
    leaf = leaves[0] if len(leaves) == 1 else latent.Concatenate(*leaves)
    model = geoml.models.VGPNetwork(
        data, "rock", likelihood, leaf,
        options=geoml.models.GPOptions(verbose=False))
    start = time.perf_counter()
    model.train_full(max_iter=args.iter)
    seconds = time.perf_counter() - start

    truth = grid.variables["rock"].measurements_a.to_numpy()
    truth = np.array([LABELS.index(x) for x in truth])
    target = geoml.data.Grid2D(start=[0.0, 0.0], n=[101, 51],
                               step=[2.0, 2.0])
    model.predict(target, n_sim=args.sims)
    rock = target.variables["rock"]
    prob = np.stack([np.asarray(rock.components[x].probability.values,
                                float) for x in LABELS], 1)
    sims = np.stack([np.asarray(rock.components[x].simulations[:, :],
                                float) for x in LABELS], 1)
    shape = (51, 101)
    realizations = sims.argmax(1).T.reshape(args.sims, *shape)
    out = {
        "model": args.model, "seed": args.seed, "start": args.start,
        "iterations": args.iter,
        "seconds": round(seconds, 1),
        "bound": float(np.ravel(model.training_log[-1])[0])
        if model.training_log else None,
        "accuracy": float((prob.argmax(1) == truth).mean()),
        "lpd": float(np.mean(np.log(prob[np.arange(len(truth)), truth]
                                    + 1e-12))),
        "forbidden": float(np.mean([forbidden(r, allowed)
                                    for r in realizations])),
        "nan": bool(np.isnan(prob).any()),
    }
    if args.model != "categorical":
        out["map"] = geoml.data.describe_map(likelihood.category_map)
        prior = model.likelihoods[0]
        # each category's share of latent space under N(0, I), read
        # through the hard rule the realizations use
        f = np.random.default_rng(0).normal(size=(200_000, prior.size, 1))
        won = prior._category_draws(f).numpy()[:, :, 0].argmax(1)
        out["shares"] = np.round(np.bincount(won, minlength=4) / len(won),
                                 4).tolist()
        out["proportions"] = np.round(prior.proportions, 4).tolist()
        out["sharpness"] = [
            float(np.exp(p.get_value().numpy()))
            for n, p in prior.parameters.items() if n.endswith("sharpness")]
    print(json.dumps(out))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
