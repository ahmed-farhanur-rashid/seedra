"""Audit the inventory, verify its location, or publish a partition bundle."""

from seedra.arguments import configuration, configured, preview, run
from seedra.data.manifest import audit_task


def main(argv=None):
    parser = configured(__doc__)
    parser.add_argument(
        "operation",
        nargs="?",
        choices=("audit", "migration", "contact-sheet", "split", "freeze"),
        default="audit",
    )
    preview(parser)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Reconcile raw hashes with the audited inventory",
    )
    parser.add_argument(
        "--exact-bytes", action="store_true", help="Hash size collisions during audit preview"
    )
    return run(parser, lambda args: audit_task(args.root, configuration(args), args), argv)


if __name__ == "__main__":
    raise SystemExit(main())
