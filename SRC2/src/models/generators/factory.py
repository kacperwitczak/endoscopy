"""Construction and author-factory integration of supported image generators."""

from contextlib import contextmanager
from pathlib import Path

from src.utils.config import PROJECT_ROOT


def validate_generator_spec(spec):
    if isinstance(spec, dict) and spec.get("type") == "gastronet_rae":
        from src.models.generators.gastronet_rae import validate_rae_spec

        return validate_rae_spec(spec)
    from src.models.generators.dino import validate_dino_spec

    return validate_dino_spec(spec)


def create_generator(spec, device, init_gain=0.02, initialize_decoder=True):
    validate_generator_spec(spec)
    if spec["type"] == "gastronet_rae":
        from src.models.generators.gastronet_rae import create_gastronet_rae

        return create_gastronet_rae(spec, device, initialize_decoder)
    from src.models.encoders.gastronet import load_gastronet_dinov2

    path = PROJECT_ROOT / Path(spec["weights"])
    encoder, provenance = load_gastronet_dinov2(path, device=device)
    if (
        spec.get("weights_sha256")
        and provenance["weights_sha256"] != spec["weights_sha256"]
    ):
        raise ValueError("GastroNet weights differ from generator.weights_sha256")
    from src.models.generators.dino import DinoGenerator

    return DinoGenerator(encoder, spec, provenance, init_gain).to(device)


@contextmanager
def generator_factory(networks, spec, device, initialize_decoder=True, creator=None):
    """Replace the runtime factory during construction, restore even on failure.

    No upstream file changes, and baseline calls retain the original factory.
    """
    creator = creator or create_generator
    previous = networks.define_G

    def factory(input_nc, output_nc, ngf, netG, *args, **kwargs):
        if netG not in ("gastronet_dinov2", "gastronet_rae"):
            return previous(input_nc, output_nc, ngf, netG, *args, **kwargs)
        if input_nc != 3 or output_nc != 3:
            raise ValueError("GastroNet generator requires RGB source and target")
        # Positional arguments after netG: norm, dropout, init_type, init_gain, ...
        gain = args[3] if len(args) > 3 else kwargs.get("init_gain", 0.02)
        if spec["type"] == "gastronet_rae":
            return creator(spec, device, gain, initialize_decoder)
        return creator(spec, device, gain)

    networks.define_G = factory
    try:
        yield
    finally:
        networks.define_G = previous
