import copy
from pathlib import Path
import tempfile
import unittest
from utils.frozen_sim_config import validate_frozen_config


class FrozenConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ('net.xml', 'route.xml'):
            (self.root / name).write_text('<root/>')
        (self.root/'run.xml').write_text('<configuration><input><net-file value="net.xml"/>'
            '<route-files value="route.xml"/></input><random_number><seed value="811"/>'
            '</random_number><time><step-length value="0.5"/></time>'
            '<processing><scale value="1"/></processing></configuration>')
        self.cfg = dict(seed=811, interval=.5, scale=1, dir='.', combined_file='run.xml',
                        roadnetFile='net.xml', flowFile='route.xml')

    def test_match(self):
        validate_frozen_config(self.cfg, copy.deepcopy(self.cfg), self.root)

    def test_logger_preserves_extra_settings_and_bytes(self):
        import json
        from unittest.mock import patch
        from utils.logger import modify_config_file
        path = self.root/'config.json'
        path.write_text(json.dumps(self.cfg))
        before = path.read_bytes()
        config = dict(world={**self.cfg, 'freeze_sim_config':True, 'saveReplay':False},
                      logger={}, command={'world':'sumo'})
        with patch('pathlib.Path.cwd', return_value=self.root):
            extra = modify_config_file(str(path), config)
        self.assertFalse(extra['saveReplay'])
        self.assertEqual(path.read_bytes(), before)

    def test_reject_overwrite(self):
        with self.assertRaisesRegex(ValueError, 'conflict'):
            validate_frozen_config(self.cfg, {**self.cfg, 'seed':42}, self.root)

    def test_reject_runtime_seed(self):
        cfg = {**self.cfg, 'seed':42}
        with self.assertRaisesRegex(ValueError, 'seed'):
            validate_frozen_config(cfg, cfg, self.root)

    def test_reject_route(self):
        cfg = {**self.cfg, 'flowFile':'other.xml'}
        with self.assertRaisesRegex(ValueError, 'flowFile'):
            validate_frozen_config(cfg, cfg, self.root)

if __name__ == '__main__':
    unittest.main()
