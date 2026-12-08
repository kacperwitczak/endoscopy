"""Translate donor training frames once using the pinned branch implementation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..shared.manifest import read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--inference-batch-size', type=int, default=1)
    args = parser.parse_args()
    if args.inference_batch_size < 1:
        parser.error('--inference-batch-size must be positive')
    from src.evaluation.cyclediff import load_cycle, translate
    from src.data.cycle_latents import freeze_foundation, original_tensor
    from src.utils.images import image_from_tensor
    torch.set_num_threads(args.threads)
    rows = [r for r in read_manifest(args.manifest) if r['domain']=='classic' and r['split']=='expert_train']
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    print(f'Loading CycleDiff D checkpoint {digest}', flush=True)
    networks, config = load_cycle(args.checkpoint, args.device)
    if config['name'] != 'cyclediff_image_signal_D' or config.get('geometry_adapter', {}).get('enabled'):
        raise ValueError('Expected original variant D without geometric adaptation')
    foundation = freeze_foundation(config, args.device)
    report = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest,
                  direction='ENDO_TO_CE', steps=config['sampling']['steps'],
                  source_revision='572a0f2', translator_overlap_allowed=True, complete=False, records=[])
    contract = dict(checkpoint_sha256=digest, steps=report['steps'], direction=report['direction'],
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    if args.inference_batch_size != 1:
        contract['inference_batch_size'] = args.inference_batch_size
        report['inference_batch_size'] = args.inference_batch_size
    contract_path = args.output/'contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('Existing cache contract differs')
    contract_path.write_text(json.dumps(contract, indent=2))
    with torch.inference_mode():
        for start in range(0, len(rows), args.inference_batch_size):
            batch, records = [], []
            for row in rows[start:start + args.inference_batch_size]:
                with Image.open(row['image']) as im:
                    rgb_hash = hashlib.sha256(np.asarray(im.convert('RGB')).tobytes()).hexdigest()
                source, geometry = original_tensor({'path': row['image']}, config)
                batch.append(source)
                records.append(dict(sample_id=row['sample_id'], rgb_sha256=rgb_hash,
                                    file=rgb_hash + '.png', geometry=geometry))
            if any(not (args.output / row['file']).is_file() for row in records):
                torch.manual_seed(int(records[0]['rgb_sha256'][:8], 16))
                z = foundation.encode(torch.stack(batch).to(args.device))
                z = translate(networks, z, config, 'ENDO_TO_CE', report['steps'])
                for row, decoded in zip(records, foundation.decode(z)):
                    destination = args.output / row['file']
                    if not destination.is_file():
                        temporary = destination.with_suffix('.tmp')
                        image_from_tensor(decoded).save(temporary, format='PNG')
                        temporary.replace(destination)
            report['records'].extend(records)
            done = len(report['records'])
            if args.inference_batch_size > 1 or (done - 1) % 10 == 0 or done == len(rows):
                print(f'Translated {done}/{len(rows)}', flush=True)
                (args.output/'progress.json').write_text(json.dumps(dict(done=done, total=len(rows))))
    report['complete'] = True
    (args.output/'mapping.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
