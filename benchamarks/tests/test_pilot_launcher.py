import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

from ..training_transfer.run_pilot import main


class PilotLauncherTests(unittest.TestCase):
    def test_preflight_precedes_training_and_dry_run_stops_there(self):
        for mode in ('dry', 'resume', 'failure'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                config = root/'config.yaml'
                config.write_text(yaml.safe_dump(dict(device='cuda:0', manifest='unused.csv',
                    translator=dict(options=dict(source_root='runtime', mapping='cache/mapping.json',
                                                 source_checkpoint='unused.pt')))))
                args = ['pilot', str(config), '--job-dir', str(root/'job')]
                if mode == 'dry':
                    args += ['--dry-run']
                elif mode == 'resume':
                    args += ['--resume', str(root/'previous')]
                with patch('sys.argv', args), patch('benchamarks.training_transfer.run_pilot.cache_is_complete', return_value=True), \
                        patch('benchamarks.training_transfer.run_pilot.subprocess.run') as call:
                    if mode == 'failure':
                        call.side_effect = subprocess.CalledProcessError(1, 'preflight')
                        with self.assertRaises(subprocess.CalledProcessError):
                            main()
                    else:
                        main()
                    commands = [c.args[0] for c in call.call_args_list]
                    self.assertEqual(len(commands), 2 if mode == 'resume' else 1)
                    self.assertIn('benchamarks.training_transfer.preflight', commands[0])
                    if mode == 'resume':
                        self.assertIn('benchamarks.training_transfer', commands[1])
                        self.assertEqual(commands[1][-2:], ['--resume', str(root/'previous')])
                    state = json.loads((root/'job/status.json').read_text())
                    self.assertEqual(state['state'], 'failed' if mode=='failure' else 'complete')
