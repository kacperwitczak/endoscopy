"""Prepare the exploratory pilot using existing recording splits (translator overlap allowed)."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from ..shared.manifest import validate, write_manifest


def main():
    root = Path(__file__).resolve().parents[1]
    sources = yaml.safe_load((root / 'data/pilot_capsule_sources.yaml').read_text())
    split_path = (root / 'data' / sources['existing_translator_splits']['reconstruction']).resolve()
    splits = json.loads(split_path.read_text())['splits']
    rows, seen, duplicates = [], set(), 0
    indexes = {}
    for domain in ('capsule', 'classic'):
        folder = Path(sources[domain]['images'])
        indexes[domain] = {p.stem: p for label in sources[domain]['labels']
                          for p in folder.rglob('*') if p.is_file() and p.parent.name == label
                          and p.suffix.lower() in ('.png', '.jpg', '.jpeg')}
    for role, records in splits.items():
        for record in records:
            domain = 'capsule' if record['domain'] == 'CE' else 'classic'
            label = record['label']
            if label not in sources[domain]['labels']:
                continue
            path = indexes[domain][Path(record['path']).stem]
            content = record['pixel_sha256']
            if content in seen:
                duplicates += 1
                continue
            seen.add(content)
            video = record.get('patient_id') or record.get('video_id')
            if domain == 'capsule' and not video:
                raise ValueError(f'Missing capsule recording ID: {path}')
            group = f'{domain}/{video or "unknown_hyperkvasir_origin"}'
            rows.append(dict(sample_id=f'{domain}/{path.stem}', group_id=group, study_id=group,
                             dataset=sources[domain]['dataset'], domain=domain, image=str(path), mask='',
                             anatomy=sources[domain]['labels'][label],
                             split={'train':'expert_train','validation':'expert_val','test':'test'}[role]
                             if domain == 'capsule' else 'expert_train'))
    validate(rows)
    destination = root / 'data/pilot_capsule_splits.csv'
    write_manifest(destination, sorted(rows, key=lambda r:r['sample_id']))
    audit = dict(manifest_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                 source_splits=str(split_path), dropped_pixel_duplicates=duplicates,
                 translator_disjointness='not_required_for_exploratory_run_by_user',
                 expert_split_unit='capsule recording; classic unknown collection train only',
                 counts=dict(Counter(f"{r['domain']}/{r['split']}/{r['anatomy']}" for r in rows)))
    (root / 'data/pilot_capsule_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
