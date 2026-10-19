"""Discoverable command groups; heavy model imports happen only after dispatch."""

import argparse
import runpy
import sys

ROUTES = {
    "prepare_data": (
        "--action",
        "audit",
        {
            "cycle_latents": (
                "data_cycle_latents",
                "One-time frozen GastroNet latent cache for CycleDiff",
            ),
            "audit": ("data_audit", "Audit images and create shared splits"),
            "splits": ("data_splits", "Rebuild splits from the existing audit"),
            "pilot": ("data_pilot", "Prepare a small training-only sample"),
            "reconstruction": (
                "data_reconstruction",
                "Group-aware decoder splits, original test held fixed",
            ),
            "diversity": (
                "data_diversity",
                "One-time diverse train selection; held-out splits unchanged",
            ),
            "preprocess": (
                "data_preprocess",
                "One-time full-frame RGB cache for decoder training",
            ),
        },
    ),
    "setup": (
        "--component",
        "upstream",
        {
            "cyclediff": (
                "setup_cycle",
                "Pinned CycleDiff reference sources and dependencies",
            ),
            "upstream": ("setup_upstream", "Pinned CUT/FastCUT/CycleGAN sources"),
            "rae": ("setup_rae", "Official RAE decoder and its isolated runtime"),
            "encoder": (
                "setup_encoder",
                "Export local ResNet weights for feature loss",
            ),
            "segmentation": (
                "setup_segmentation",
                "Frozen SSL4GIE polyp evaluator and authors weights",
            ),
        },
    ),
    "check": (
        "--kind",
        "batch",
        {
            "cycle": (
                "check_cycle",
                "Bounded CycleDiff pretrain/joint smoke and memory test",
            ),
            "batch": ("check_batch", "Measure GAN/decoder batch memory and throughput"),
            "gan": ("check_gan", "Synthetic CUT/FastCUT/CycleGAN save/load/step test"),
            "gastronet": (
                "check_gastronet",
                "RAE FastCUT gradients and checkpoint replay",
            ),
            "trainer": (
                "check_trainer",
                "Synthetic full trainer and exact resume test",
            ),
            "rae": ("check_rae", "Frozen official RAE reconstruction examples"),
        },
    ),
    "notebook": (
        "--action",
        "validate",
        {
            "build": ("notebook_build", "Build the GastroNet exploration notebook"),
            "validate": (
                "notebook_validate",
                "Check or execute the GastroNet notebook",
            ),
        },
    ),
}


def dispatch(group, argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    option, default, choices = ROUTES[group]
    parser = argparse.ArgumentParser(
        description=f"{group}: choose a task; pass --help after the task to see its options.",
        add_help=False,
    )
    parser.add_argument(option, choices=choices, default=default)
    if not argv or argv == ["--help"] or argv == ["-h"]:
        parser.print_help()
        for name, (_, description) in choices.items():
            print(f"  {name:12} {description}")
        print(f"Example: python scripts/{group}.py {option} {default} --help")
        return
    args, remainder = parser.parse_known_args(argv)
    selected = getattr(args, option[2:].replace("-", "_"))
    previous = sys.argv
    sys.argv = [f"scripts/{group}.py {option} {selected}", *remainder]
    try:
        runpy.run_module(
            "src.cli.commands." + choices[selected][0], run_name="__main__"
        )
    finally:
        sys.argv = previous
