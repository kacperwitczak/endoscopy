import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor

from ..shared.tasks import resize
from ..training_transfer.adapters.cached import build_translator


class CachedGeometryTests(unittest.TestCase):
    def test_rounded_crop_matches_numpy_clipping(self):
        torch.set_num_threads(2)
        rgb = np.zeros((5, 7, 3), dtype=np.uint8)
        generated = np.arange(8*8*3, dtype=np.uint8).reshape(8,8,3)
        image = to_tensor(rgb)[None]
        for bounds in ([1,1,7,6], [1,1,8,5], [1,1,8,6], [1,1,6,4]):
            with self.subTest(bounds=bounds), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                Image.fromarray(generated).save(root/'output.png')
                row = dict(sample_id='regression', rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                           file='output.png', geometry=dict(offset=[1,1], resized=[6,6], field_bbox=bounds))
                (root/'mapping.json').write_text(json.dumps(dict(direction='ENDO_TO_CE',complete=True,
                                                                  checkpoint_sha256='weights', records=[row])))
                translate = build_translator(source='classic',destination='capsule',reference=[],
                                             device=torch.device('cpu'),config_dir=root,
                                             options=dict(mapping='mapping.json',checkpoint_sha256='weights'))
                result = translate(image)
                left, top, right, bottom = bounds
                # The actual source crop was a NumPy slice, which clips rounded bounds.
                cropped = rgb[top:bottom,left:right]
                h, w = cropped.shape[:2]
                expected = torch.zeros_like(image)
                expected[:,:,top:top+h,left:left+w] = resize(to_tensor(generated)[None,:,1:7,1:7], (h,w))
                torch.testing.assert_close(result, expected)


if __name__ == '__main__':
    unittest.main()
