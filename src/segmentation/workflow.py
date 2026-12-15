"""Route development study requests through the locked benchmark and review checks."""


def benchmark_task(args):
    root = args.root
    from . import protocols
    from .cohort import cohort, fetch_sam

    if args.operation == "candidates":
        from .candidates import generate

        return generate(root, args.role, args.device, args.dry_run)
    if args.dry_run:
        return {"operation": args.operation, "tuning": 80, "verification": 120, "writes": False}
    if args.operation == "fetch-large":
        from .candidates import fetch_large

        return fetch_large(root)
    if args.operation == "fetch-sam":
        return fetch_sam(root)
    if args.operation == "annotate":
        from .review import serve

        return serve(root, args.port, verification=args.verification)
    if args.operation in ("prepare", "status"):
        _, index, base = cohort(root)
        status = {
            "directory": str(base),
            "cohort": index["fingerprint"],
            "reviewed": {
                role: sum(
                    (base / "references" / c["id"] / "review.json").is_file()
                    for c in index["cases"]
                    if c["role"] == role
                )
                for role in ("tune", "verify")
            },
            "required": {"tune": 80, "verify": 120},
        }
        if (base / protocols.MANIFEST).exists():
            protocol = protocols.locked_protocol(root, index, base)
            status["verification_protocols"] = protocols.progress(base, protocol)
        return status
    from .benchmark import evaluate, failure_report, preview, run, select

    if args.operation == "predict":
        return run(root, args.device)
    if args.operation == "preview":
        return preview(root)
    if args.operation == "optimize":
        score = evaluate(root, "tune")
        return {k: score[k] for k in ("plan", "ranking", "summary")}
    if args.operation == "score":
        if args.role == "verify":
            _, index, base = cohort(root)
            protocol = protocols.locked_protocol(root, index, base)
            protocols.require_complete(base, protocol)
        report = evaluate(root, args.role)
        result = {k: v for k, v in report.items() if k not in ("cases", "references")}
        if args.role == "verify":
            result["verification_protocols"] = protocols.breakdown(report, protocol)
        return result
    if args.operation == "select":
        return select(root)
    return failure_report(root, args.role)
