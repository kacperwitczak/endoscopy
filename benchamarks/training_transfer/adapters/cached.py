"""Frozen, precomputed CycleDiff outputs; retain each original's label and geometry."""
import hashlib
import json

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from ...shared.tasks import resize


def build_translator(*, source, destination, reference, device, config_dir, options):
    if (source, destination) != ('classic', 'capsule'):
        raise ValueError('This cache is classic_to_capsule only')
    path = (config_dir / options['mapping']).resolve()
    mapping = json.loads(path.read_text())
    if mapping['direction'] != 'ENDO_TO_CE' or not mapping['complete']:
        raise ValueError('Incomplete or wrong-direction translation cache')
    if mapping['checkpoint_sha256'] != options['checkpoint_sha256']:
        raise ValueError('Translation cache checkpoint mismatch')
    indexed = {r['rgb_sha256']: r for r in mapping['records']}

    def translate(image):
        rgb = image[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()
        row = indexed[hashlib.sha256(rgb.tobytes()).hexdigest()]
        with Image.open(path.parent / row['file']) as im:
            generated = to_tensor(im.convert('RGB'))[None].to(device)
        g = row['geometry']
        x, y = g['offset']
        w, h = g['resized']
        left, top, right, bottom = g['field_bbox']
        # endo_clean records rounded bounds BEFORE NumPy clips its source crop.
        # Reconstruct that actual crop, including a possible one-pixel overflow.
        height, width = image.shape[-2:]
        if min(left, top) < 0 or right <= left or bottom <= top:
            raise ValueError(f"Invalid cached field bounds: {row['sample_id']}")
        right, bottom = min(right, width), min(bottom, height)
        if right <= left or bottom <= top:
            raise ValueError(f"Cached field outside image: {row['sample_id']}")
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > generated.shape[-1] or y+h > generated.shape[-2]:
            raise ValueError(f"Invalid cached padding: {row['sample_id']}")
        result = torch.zeros_like(image)
        result[:,:,top:bottom,left:right] = resize(generated[:,:,y:y+h,x:x+w], (bottom-top,right-left))
        return result
    return translate
