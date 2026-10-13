import argparse
import importlib
import json
import sys
from contextlib import contextmanager

import torch

from src.utils.config import PROJECT_ROOT
from src.utils.dependencies import prepend_import_path, verify_repository

_ACTIVE = None


@contextmanager
def arguments(argv):
    previous = sys.argv
    sys.argv = ["upstream"] + argv
    try:
        yield
    finally:
        sys.argv = previous


def activate(family):
    global _ACTIVE
    if family not in ("cut", "fastcut", "cyclegan"):
        raise ValueError("Supported GAN models: cut, fastcut, cyclegan")
    name = "cyclegan" if family == "cyclegan" else "cut"
    if _ACTIVE and _ACTIVE != name:
        raise RuntimeError(
            "Use a separate process per upstream repository (models/util namespaces collide)"
        )
    root = PROJECT_ROOT / "third_party" / name
    if not root.is_dir():
        raise RuntimeError("Run python scripts/setup.py --component upstream first")
    lock = json.loads(
        (PROJECT_ROOT / "third_party.lock.json").read_text(encoding="utf-8")
    )
    commit = verify_repository(root, lock[name]["commit"], allow_bytecode=False)
    prepend_import_path(root)
    _ACTIVE = name
    return commit


def build_model(config, device, training=True):
    if (
        training
        and "batch_size" in config
        and config.get("upstream", {}).get("batch_size", config["batch_size"])
        != config["batch_size"]
    ):
        raise ValueError("batch_size and upstream.batch_size must match for PatchNCE")
    family = config["model"]
    activate(family)
    argv = ["--model", "cycle_gan" if family == "cyclegan" else "cut"]
    if family != "cyclegan":
        argv += ["--CUT_mode", "FastCUT" if family == "fastcut" else "CUT"]
    options_module = importlib.import_module("options.train_options")
    author_class = importlib.import_module(
        "models.cycle_gan_model" if family == "cyclegan" else "models.cut_model"
    )
    cls = author_class.CycleGANModel if family == "cyclegan" else author_class.CUTModel
    # Author CUT has a string rather than a sequence in argparse choices.
    # Normalize the parser in the adapter, leaving upstream source untouched.
    with arguments([]):
        parser = options_module.TrainOptions().initialize(argparse.ArgumentParser())
        parser = cls.modify_commandline_options(parser, True)
    if family != "cyclegan":
        next(a for a in parser._actions if a.dest == "CUT_mode").choices = (
            "CUT",
            "cut",
            "FastCUT",
            "fastcut",
        )
        if family == "fastcut":
            parser.set_defaults(
                nce_idt=False,
                lambda_NCE=10.0,
                flip_equivariance=True,
                n_epochs=150,
                n_epochs_decay=50,
            )
    options = parser.parse_args(argv + ["--dataroot", str(PROJECT_ROOT / "data")])
    options.isTrain = training
    options.device = torch.device(device)
    if options.device.type not in ("cpu", "cuda"):
        raise ValueError("Official GAN adapters support cpu or cuda")
    options.gpu_ids = (
        []
        if options.device.type == "cpu"
        else [
            options.device.index
            if options.device.index is not None
            else torch.cuda.current_device()
        ]
    )
    options.checkpoints_dir = str(PROJECT_ROOT / "outputs/checkpoints")
    options.name = config.get("name", family)
    options.preprocess = "none"
    options.direction = "AtoB"
    options.continue_train = False
    options.batch_size = config.get("batch_size", options.batch_size)
    for key, value in config.get("upstream", {}).items():
        if not hasattr(options, key):
            raise ValueError(f"Unknown upstream option: {key}")
        if key in {
            "isTrain",
            "device",
            "gpu_ids",
            "direction",
            "continue_train",
            "checkpoints_dir",
            "model",
            "CUT_mode",
        }:
            raise ValueError(f"Protected adapter option: {key}")
        setattr(options, key, value)
    losses = config.get("losses", {})
    generator_spec = config.get("generator")
    if generator_spec is not None:
        from src.models.generators.factory import validate_generator_spec

        validate_generator_spec(generator_spec)
        if family == "cyclegan":
            raise ValueError(
                "DINO generator integration currently supports CUT/FastCUT"
            )
        if config.get("upstream", {}).get("netG"):
            raise ValueError("Set generator.type instead of upstream.netG for DINO")
        if options.netF != "mlp_sample" or options.lambda_NCE <= 0:
            raise ValueError(
                "DINO CUT/FastCUT requires mlp_sample and positive lambda_NCE"
            )
        options.netG = generator_spec["type"]
        if (
            options.netG == "gastronet_rae"
            and training
            and not generator_spec.get("decoder_checkpoint")
        ):
            raise ValueError(
                "FastCUT RAE requires a decoder_checkpoint from stage-1 reconstruction training"
            )
        if "nce_layers" not in config.get("upstream", {}):
            options.nce_layers = ",".join(map(str, generator_spec.get("layers", [11])))
        nce_layers = [int(i) for i in options.nce_layers.split(",")]
        if (
            not nce_layers
            or nce_layers != sorted(set(nce_layers))
            or any(i not in range(12) for i in nce_layers)
        ):
            raise ValueError(
                "DINO nce_layers must be distinct increasing block indices 0..11"
            )
    if set(losses) - {"lambda_edge", "lambda_identity", "lambda_feature"}:
        raise ValueError("Unsupported loss weight")
    from src.utils.validation import finite_number

    for key, value in losses.items():
        finite_number(value, key, minimum=0)
    if family == "cyclegan" and any(losses.values()):
        raise ValueError("Custom CUT losses cannot be applied to CycleGAN")
    if family != "cyclegan" and any(losses.values()):
        from src.losses.edge_loss import EdgeLoss
        from src.losses.feature_loss import FrozenFeatureLoss
        from src.losses.identity_loss import identity_loss

        encoder_path = config.get("feature_encoder")
        if losses.get("lambda_feature") and not encoder_path:
            raise ValueError("Feature loss requires a documented frozen encoder")

        class PreservingCUT(cls):
            def __init__(self, opt):
                super().__init__(opt)
                self.edge = EdgeLoss().to(self.device)
                self.feature = (
                    FrozenFeatureLoss(
                        torch.jit.load(
                            str(PROJECT_ROOT / encoder_path), map_location=self.device
                        )
                    ).to(self.device)
                    if losses.get("lambda_feature")
                    else None
                )
                self.loss_names += ["edge", "identity", "feature"]

            def compute_G_loss(self):
                base = super().compute_G_loss()
                # Align source coordinates if the author FastCUT flips its input.
                generated = self.fake_B
                if self.opt.flip_equivariance and self.flipped_for_equivariance:
                    generated = torch.flip(generated, [3])
                self.loss_edge = (
                    self.edge(self.real_A, generated) * losses["lambda_edge"]
                    if losses.get("lambda_edge")
                    else base.new_zeros(())
                )
                self.loss_identity = base.new_zeros(())
                if losses.get("lambda_identity"):
                    self.loss_identity = (
                        identity_loss(self.real_B, self.netG(self.real_B))
                        * losses["lambda_identity"]
                    )
                self.loss_feature = (
                    self.feature(self.real_A, generated) * losses["lambda_feature"]
                    if self.feature
                    else base.new_zeros(())
                )
                self.loss_G = (
                    base + self.loss_edge + self.loss_identity + self.loss_feature
                )
                return self.loss_G

        cls = PreservingCUT
    if generator_spec is not None:
        base_class = cls

        class DinoCUT(base_class):
            def __init__(self, opt):
                from src.models.generators.factory import generator_factory

                networks = importlib.import_module("models.networks")
                with generator_factory(
                    networks, generator_spec, opt.device, initialize_decoder=training
                ):
                    super().__init__(opt)
                if self.isTrain:
                    # Original constructor includes frozen parameters; exclude them explicitly.
                    old_optimizer = self.optimizer_G
                    self.optimizer_G = torch.optim.Adam(
                        [p for p in self.netG.parameters() if p.requires_grad],
                        lr=opt.lr,
                        betas=(opt.beta1, opt.beta2),
                        **(
                            {"foreach": False}
                            if generator_spec["type"] == "gastronet_rae"
                            else {}
                        ),
                    )
                    self.optimizers[self.optimizers.index(old_optimizer)] = (
                        self.optimizer_G
                    )

        cls = DinoCUT
    return cls(options)


def initialize(model, batch):
    # Disable author-enabled autotuning before the lazy CUT feature pass as well.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(model, "data_dependent_initialize"):
        model.data_dependent_initialize(batch)
    model.setup(model.opt)
    # Author BaseModel enables benchmark: restore deterministic pipeline policy.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def generator(model):
    return model.netG_A if hasattr(model, "netG_A") else model.netG


def author_batch(batch, device=None):
    def transfer(image):
        return image if device is None else image.to(device, non_blocking=True)

    return {
        "A": transfer(batch["A"]["image"]),
        "B": transfer(batch["B"]["image"]),
        "A_paths": [r["path"] for r in batch["A"]["metadata"]],
        "B_paths": [r["path"] for r in batch["B"]["metadata"]],
    }
