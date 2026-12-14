import logging


def main() -> None:
    """Outer CLI entry point.

    Note that we scope the ``matplotlib`` backend selection here to avoid GUI
    complications alongside live console refreshes. Implicit backend selection
    can end up with some odd garbage collection clashes between when the CLI
    wants to sync state for a refresh and threads that are handling plot
    artifacts; ``tkinter`` complains and the console routinely freezes if this
    isn't set. This may very well be a fine permanent solution, but we might
    end up removing this explicit backend later if GUI states and console syncs
    end up being easier to coordinate.
    """
    import matplotlib

    matplotlib.use("Agg")
    from trainlib.cli import create_parser

    parser = create_parser()
    args = parser.parse_args()

    # skim off log level to handle higher-level option
    if hasattr(args, "log_level") and args.log_level is not None:
        logging.basicConfig(level=args.log_level)

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
