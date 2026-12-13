"""Verify the frozen inputs without materializing any candidate responses."""
import numpy as np
import pandas as pd

from . import protocol as p


def candidate_commands(path, test_ids):
    columns = ["row_id", *p.INPUTS]
    commands = pd.read_csv(path, usecols=columns).set_index("row_id", verify_integrity=True)
    return commands.loc[test_ids, p.INPUTS].to_numpy(float)


def prepared_targets():
    # Byte digests still cover the complete files. Only scoring parses measured XYZ.
    archive = p.v2.DEFAULT_OUTPUT / "random/provenance.json"
    source = p.v2.DEFAULT_DATA / "Dataset-Actions-Positions.txt"
    flagged = p.v2.DEFAULT_DATA / "real_dataset_flagged.csv"
    hashes = dict(source_sha256=p.digest(source), flagged_sha256=p.digest(flagged),
                  split_sha256=p.digest(p.SPLIT), archive_sha256=p.digest(archive),
                  hash_policy=p.POLICY, index_file=p.SPLIT.relative_to(p.ROOT).as_posix())
    # frozen() checks these exact hashes against the sealed quality and validation runs.
    choice = p.frozen(hashes)
    split = p.load(p.SPLIT)
    groups = tuple(np.asarray(split[k], dtype=int) for k in ("train", "validation", "test"))
    p.require(tuple(map(len, groups)) == p.SIZES and split["seed"] == p.SEED, "Unexpected split")
    p.require(p.sealed(p.OUT / "corrected", p.completed(choice)), "Missing corrected protocols")
    context = dict(**choice, **hashes, seed=p.SEED, n=p.N, sampling=p.SAMPLE, units=p.UNITS,
                   models_sha256=p.verify_run("random", choice, hashes, groups))
    folder = p.OUT / "targets"
    p.require(p.sealed(folder, context), "Prepare targets first")
    targets = pd.read_csv(folder / "targets.csv", float_precision="round_trip")
    p.require(np.array_equal(targets.target_index, np.arange(p.N))
              and np.array_equal(targets.target_id, p.sample_ids(groups[2])), "Wrong target order")
    context["targets_sha256"] = p.digest(folder / "targets.csv")
    return targets, groups[2], choice, context
