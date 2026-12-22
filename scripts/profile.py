"""Profile synthetic tensors or explicitly request bounded development cache checks."""

# Direct script execution puts scripts/ ahead of the standard library. When
# cProfile imports "profile", let the interpreter load its own module here.
if __name__ == "profile":
    import sys
    import sysconfig
    from importlib.machinery import PathFinder

    spec = PathFinder.find_spec("profile", [sysconfig.get_path("stdlib")])
    spec.loader.exec_module(sys.modules[__name__])
else:
    from seedra.arguments import configuration, configured, preview, run

    def measure(args):
        cfg = configuration(args)
        if args.allow_weights and not args.scratch_recovery:
            raise ValueError("--allow-weights is only for --scratch-recovery")
        if args.loader_batches is not None and not 1 <= args.loader_batches <= 50:
            raise ValueError("choose 1–50 timed batches")
        if args.dry_run:
            return {
                "configuration": cfg.model_dump(),
                "training": args.training,
                "loader_batches": args.loader_batches,
                "scratch_recovery": args.scratch_recovery,
                "writes": False,
            }
        from seedra.models.profile import (
            development_loader,
            scratch_recovery,
            synthetic_profile,
            training_profile,
        )

        if args.loader_batches is not None:
            return development_loader(args.root, cfg, args.loader_batches)
        if args.scratch_recovery:
            return scratch_recovery(args.root, cfg, args.allow_weights)

        return training_profile(cfg) if args.training else synthetic_profile(cfg)

    def main(argv=None):
        parser = configured(__doc__)
        modes = parser.add_mutually_exclusive_group()
        modes.add_argument(
            "--loader-batches", type=int, help="Time 1–50 development training batches"
        )
        modes.add_argument(
            "--scratch-recovery",
            action="store_true",
            help="One train update and validation replay in temporary storage",
        )
        parser.add_argument("--allow-weights", action="store_true")
        modes.add_argument(
            "--training", action="store_true", help="Profile synthetic training updates"
        )
        preview(parser)
        return run(parser, measure, argv)

    if __name__ == "__main__":
        raise SystemExit(main())
