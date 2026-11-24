from ..shared.cli import parse_arguments


def main():
    args = parse_arguments("Compare three ways of training a target-domain expert", __file__, allow_resume=True)
    from .benchmark import run

    run(args.config, args.output, resume=args.resume)


if __name__ == "__main__":
    main()
