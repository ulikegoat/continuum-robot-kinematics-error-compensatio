"""Run one manual stage at a time: python -m continuum_robot.phase7 --help."""
import argparse

from . import protocol as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("quality", "compare", "freeze", "rebuild", "targets", "select-a",
                                         "score-a", "train-s", "test-s", "select-b", "score-b", "report", "smoke",
                                         "pcc-checks", "select-b-v2", "score-b-v2", "compare-b", "report-v2"))
    parser.add_argument("--variant", choices=("A", "B"))
    parser.add_argument("--rationale")
    parser.add_argument("--repeat", type=int, help="Re-score saved commands to a separate numbered directory")
    args = parser.parse_args()
    stage = args.stage
    if stage == "freeze" and not (args.variant and args.rationale and args.rationale.strip()):
        parser.error("freeze requires --variant and --rationale")
    if stage != "freeze" and (args.variant or args.rationale):
        parser.error("Only freeze accepts geometry settings")
    if args.repeat is not None and (not stage.startswith("score-") or args.repeat < 1):
        parser.error("--repeat is a positive number for score-a or score-b")
    if stage == "pcc-checks":
        from . import pcc_checks
        return pcc_checks.write()
    if stage in ("quality", "compare", "rebuild"):
        return getattr(p, stage)()
    from . import experiments as e
    if stage.startswith("select-") or stage == "smoke":
        from .selection_inputs import candidate_commands, prepared_targets
        targets, test_ids, choice, context = prepared_targets()
        if stage == "select-b-v2":
            from . import diagnostics
            return diagnostics.select(targets[e.TARGET].to_numpy(float), choice, context)
        smoke = stage == "smoke"
        if smoke or stage == "select-b":
            p.require(p.sealed(e.S_EVAL, e.s_lineage(context)), "Complete test-s first")
        if smoke:
            targets = targets.iloc[:3]
        for kind in (("A", "B") if smoke else (stage[-1].upper(),)):
            if smoke:
                e.freeze_plan(kind, context, True)
            raw = (candidate_commands(p.v2.DEFAULT_DATA / "real_dataset_flagged.csv", test_ids)
                   if kind == "A" else None)
            e.select_stage(kind, raw, targets[e.TARGET], choice, context, smoke)
        if not smoke:
            return

    # Even the optional smoke run finishes and seals both selections before scoring.
    frame, groups, hashes = p.checked_inputs()
    choice = p.frozen(hashes, args.variant, args.rationale)
    if stage == "freeze":
        print(choice)
        return
    targets, context = p.targets(frame, groups, hashes, choice, create=stage == "targets")
    if stage == "targets":
        e.check_predictors(choice)
        for kind in ("A", "B"):
            e.freeze_plan(kind, context, False)
        print(len(targets), "targets:", context["targets_sha256"])
        return
    if stage == "train-s":
        return e.train_s(frame, groups, context)
    if stage == "test-s":
        return e.test_s(frame, groups, context)
    if stage in ("score-b-v2", "compare-b"):
        from . import diagnostics
        if stage == "compare-b":
            return diagnostics.compare(context)
        return diagnostics.score(targets, context, args.repeat)
    if stage in ("report", "report-v2"):
        from .report import write_report
        return write_report(context, diagnostic=stage == "report-v2")

    smoke = stage == "smoke"
    if smoke:
        targets = targets.iloc[:3]
    for kind in (("A", "B") if smoke else (stage[-1].upper(),)):
        test = frame.loc[groups[2]] if kind == "A" else None
        e.score_stage(kind, targets, test, context, smoke, args.repeat)


if __name__ == "__main__":
    main()
