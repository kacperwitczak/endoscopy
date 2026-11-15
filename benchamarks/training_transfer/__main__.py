from ..shared.cli import parse_arguments


def main():
    args = parse_arguments("Compare three ways of training a target-domain expert", __file__)
    from .benchmark import run

    run(args.config, args.output)


if __name__ == "__main__":
    main()
