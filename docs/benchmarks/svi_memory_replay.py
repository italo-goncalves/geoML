# geoML - machine learning models for geospatial data
# Copyright (C) 2026  Ítalo Gomes Gonçalves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""What a minibatch training step holds on the GPU, batch by batch.

Replays the fit of a GeoScape Script (its ``fit()`` Step, read from the
Exchange folder and never written into) with `train_svi` instrumented: after
every batch, TensorFlow's peak and current GPU memory, reset before the next,
beside what the batch held -- the rows of each composition by how many parts
they hide, how concentrated the hidden parts are on one column, its zeros.
Then the heaviest and the lightest batch are stepped again a few times each,
which tells a peak set by the batch's content (the same every time) from one
set by the order the executor runs the graph in (different every time).

The GPU is capped below the card, so running out raises
``ResourceExhaustedError`` (recorded, and the run ends) instead of
aborting the process.

Usage::

    python svi_memory_replay.py EXCHANGE_FOLDER OUT.jsonl [CAP_MB] [EPOCHS]

Made for the 2026-12 investigation of a fatal out-of-memory in one
deposit's fit (`docs/censoring-and-em.md`).
"""

import importlib.util
import json
import sys
import time

import numpy as np


def main(folder, out, cap_mb=12288, epochs_cap=100):
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.set_logical_device_configuration(
            gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=cap_mb)])
    print("GPUs:", gpus, "cap MB:", cap_mb, flush=True)

    import geoml
    import geoml.models
    import geoml.likelihood

    spec = importlib.util.spec_from_file_location("exchange_script",
                                                  folder + "/script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.geoml = geoml

    log = open(out, "w")

    def write(record):
        log.write(json.dumps(record) + "\n")
        log.flush()

    def memory():
        if not gpus:
            return {}
        info = tf.config.experimental.get_memory_info("GPU:0")
        return {"peak": info["peak"], "current": info["current"]}

    def reset():
        if gpus:
            tf.config.experimental.reset_memory_stats("GPU:0")

    original = geoml.models.VGPNetwork.train_svi

    def instrumented(self, epochs=100):
        # where each likelihood's columns sit in the stacked measurements
        offsets = np.cumsum([0] + list(self.var_lengths))
        simplex = [(self.variables[i], slice(offsets[i], offsets[i + 1]))
                   for i, lik in enumerate(self.likelihoods)
                   if isinstance(lik, geoml.likelihood.CensoredSimplex)]

        def contents(idx):
            report = {"rows": int(len(idx))}
            for name, cols in simplex:
                held = self.has_value[idx][:, cols] > 0.5
                y = self.y[idx][:, cols]
                holding = held.any(axis=1)
                hidden = (~held).sum(axis=1) * holding
                remainder = 1.0 - np.where(held & (y > 0), y, 0.0).sum(axis=1)
                # a hidden part with nothing left for it is a zero (patterns)
                hidden = np.where(remainder <= 1e-10, 0, hidden)
                part = {"zeros": int((held & (y <= 0)).sum())}
                for m in (1, 2, 3):
                    rows = hidden == m
                    part["r%d" % m] = int(rows.sum())
                    if rows.any():
                        per_column = (~held[rows]).sum(axis=0)
                        part["concentration%d" % m] = float(
                            per_column.max() / rows.sum())
                part["beyond"] = int((hidden > 3).sum())
                report[name] = part
            return report

        seen = []
        data = self.data
        batched_variance = data.get_batched_variance

        def recording(idx=None):
            seen.append(np.asarray(idx))
            return batched_variance(idx)

        data.get_batched_variance = recording
        batches = []
        clock = [time.perf_counter()]

        def callback(p):
            if p.task != "train":
                return
            idx = seen[-1]
            now = time.perf_counter()
            record = {"batch": p.done, "seconds": now - clock[0],
                      "bound": p.bound, **memory(), **contents(idx)}
            write(record)
            print(json.dumps(record), flush=True)
            batches.append((record.get("peak", 0), idx))
            reset()
            clock[0] = time.perf_counter()

        reset()
        try:
            with geoml.progress(callback):
                original(self, min(epochs, epochs_cap))
        except tf.errors.ResourceExhaustedError as error:
            write({"out_of_memory": True, "batch": len(batches) + 1,
                   "message": str(error)[:2000],
                   **(contents(seen[-1]) if seen else {})})
            print("out of memory at batch", len(batches) + 1, flush=True)
            data.get_batched_variance = batched_variance
            raise SystemExit(0)

        # the same batch again: a peak set by content repeats
        # the traced step train_svi used: (variables, optimizer, rule, step)
        step = self._step[3] if self._step is not None else None
        if step is not None and batches:
            order = sorted(batches, key=lambda b: b[0])
            for label, (_, idx) in (("heaviest", order[-1]),
                                    ("lightest", order[0])):
                for repeat in range(3):
                    reset()
                    step(tf.constant(data.coordinates[idx], tf.float64),
                         tf.constant(self.y[idx], tf.float64),
                         tf.constant(self.has_value[idx], tf.float64),
                         tf.constant(self.censoring[idx], tf.float64),
                         tf.constant(batched_variance(idx)[0], tf.float64),
                         self._batch_support(idx))
                    record = {"replay": label, "repeat": repeat, **memory(),
                              **contents(idx)}
                    write(record)
                    print(json.dumps(record), flush=True)
        data.get_batched_variance = batched_variance
        raise SystemExit(0)

    geoml.models.VGPNetwork.train_svi = instrumented
    script.fit()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2],
         int(sys.argv[3]) if len(sys.argv) > 3 else 12288,
         int(sys.argv[4]) if len(sys.argv) > 4 else 100)
