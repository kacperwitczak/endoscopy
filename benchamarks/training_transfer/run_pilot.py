"""Run donor translation and then the complete benchmark in separate GPU processes."""
import argparse
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import yaml
from ..shared.manifest import read_manifest


def cache_is_complete(base, config):
    options = config['translator']['options']
    path = (base/options['mapping']).resolve()
    if not path.exists():
        return False
    mapping = json.loads(path.read_text())
    if not mapping.get('complete'):
        return False
    contract = json.loads((path.parent/'contract.json').read_text())
    manifest = base/config['manifest']
    expected = {r['sample_id'] for r in read_manifest(manifest)
                if r['domain']=='classic' and r['split']=='expert_train'}
    if (mapping['checkpoint_sha256'] != options['checkpoint_sha256']
            or contract['checkpoint_sha256'] != options['checkpoint_sha256']
            or mapping['direction'] != 'ENDO_TO_CE' or contract['direction'] != 'ENDO_TO_CE'
            or mapping['steps'] != contract['steps']
            or contract['manifest_sha256'] != hashlib.sha256(manifest.read_bytes()).hexdigest()
            or {r['sample_id'] for r in mapping['records']} != expected
            or len(mapping['records']) != len(expected)):
        raise ValueError('Completed translation cache does not match the experiment')
    return all((path.parent/r['file']).is_file() for r in mapping['records'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--job-dir', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='Reuse completed variants in this existing run')
    parser.add_argument('--dry-run', action='store_true', help='Check the complete cache and six optimizer updates only')
    args = parser.parse_args()
    args.job_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    options = config['translator']['options']
    base = config_path.parent
    env = dict(os.environ)
    env['PYTHONPATH'] = str((base/options['source_root']).resolve()) + os.pathsep + env.get('PYTHONPATH','')
    stage = 'translation'

    def status(state, **extra):
        value = dict(pid=os.getpid(), state=state, stage=stage, config=str(config_path),
                     updated_at=datetime.now(timezone.utc).isoformat(), **extra)
        tmp = args.job_dir/'status.tmp'
        tmp.write_text(json.dumps(value, indent=2))
        tmp.replace(args.job_dir/'status.json')

    try:
        status('running')
        if cache_is_complete(base, config):
            print('Using complete translation cache; skipping CycleDiff loading and inference', flush=True)
        elif args.dry_run:
            raise ValueError('Dry run requires the complete translation cache')
        else:
            subprocess.run([sys.executable, '-u', '-m', 'benchamarks.training_transfer.cache_cyclediff',
                        '--manifest', str((base/config['manifest']).resolve()),
                        '--checkpoint', str((base/options['source_checkpoint']).resolve()),
                        '--output', str((base/options['mapping']).resolve().parent)], env=env, check=True)
        stage = 'preflight'
        status('running')
        subprocess.run([sys.executable, '-u', '-m', 'benchamarks.training_transfer.preflight', str(config_path),
                        '--output', str(args.job_dir/'preflight'), '--smoke-device', config['device']],
                       env=env, check=True)
        if args.dry_run:
            status('complete')
            return
        stage = 'classifier_training'
        status('running')
        command = [sys.executable, '-u', '-m', 'benchamarks.training_transfer', str(config_path)]
        if args.resume:
            command += ['--resume', str(args.resume.resolve())]
        subprocess.run(command,
                       env=env, check=True)
        status('complete')
    except KeyboardInterrupt:
        status('stopped_by_user')
        raise
    except Exception as error:
        status('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
