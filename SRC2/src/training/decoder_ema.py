"""CPU EMA keeps the second ViTXL weight copy out of GPU memory."""

from contextlib import contextmanager

import torch


class DecoderEMA:
    def __init__(self, module, decay):
        self.decay = decay
        self.weights = {
            k: v.detach().cpu().clone() for k, v in module.state_dict().items()
        }
        self._staging = {}

    @torch.no_grad()
    def update(self, module):
        values = {k: v.detach() for k, v in module.state_dict().items()}
        cuda_devices = set()
        for key, value in values.items():
            if value.is_cuda:
                if key not in self._staging:
                    self._staging[key] = torch.empty_like(
                        value, device="cpu", pin_memory=True
                    )
                self._staging[key].copy_(value, non_blocking=True)
                cuda_devices.add(value.device)
        # Queue all device-to-host copies before waiting; the CPU must not read
        # pinned staging memory until its producing stream has finished.
        for device in cuda_devices:
            torch.cuda.current_stream(device).synchronize()
        for key, value in values.items():
            value = self._staging[key] if value.is_cuda else value.cpu()
            if self.weights[key].is_floating_point() and key != "decoder_pos_embed":
                self.weights[key].lerp_(value, 1 - self.decay)
            else:
                self.weights[key].copy_(value)

    def state_dict(self):
        return self.weights

    def load_state_dict(self, state):
        if set(state) != set(self.weights):
            raise ValueError("Decoder EMA keys changed")
        for key, value in state.items():
            self.weights[key].copy_(value)

    @contextmanager
    def apply(self, module):
        weights = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
        module.load_state_dict(self.weights, strict=True)
        try:
            yield
        finally:
            module.load_state_dict(weights, strict=True)
