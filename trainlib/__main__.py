import logging

from trainlib.cli import create_parser


def main() -> None:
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
