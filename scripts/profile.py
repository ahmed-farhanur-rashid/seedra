"""Profile one model using synthetic tensors, optionally including optimizer updates."""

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
        if args.dry_run:
            return {"configuration": cfg.model_dump(), "training": args.training, "writes": False}
        from seedra.models.profile import synthetic_profile, training_profile

        return training_profile(cfg) if args.training else synthetic_profile(cfg)

    def main(argv=None):
        parser = configured(__doc__)
        parser.add_argument(
            "--training", action="store_true", help="Profile synthetic training updates"
        )
        preview(parser)
        return run(parser, measure, argv)

    if __name__ == "__main__":
        raise SystemExit(main())
