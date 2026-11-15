from ..shared.cli import parse_arguments


def main():
    args = parse_arguments("Evaluate a frozen expert on raw and translated test frames", __file__)
    from .benchmark import run

    run(args.config, args.output)


if __name__ == "__main__":
    main()
