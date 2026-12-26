from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model_assets import FILES, fetch


class ColdCacheTests(unittest.TestCase):
    def test_download_verify_reuse(self):
        with TemporaryDirectory() as tmp, patch.dict(FILES, {'a': ('https://example.invalid', sha256(b'ok').hexdigest())}), \
                patch('model_assets.urlopen', side_effect=[BytesIO(b'bad'), BytesIO(b'ok')]) as read:
            cache = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                fetch(cache, 'a')
            self.assertEqual(list(cache.iterdir()), [])
            self.assertEqual(fetch(cache, 'a').read_bytes(), b'ok')
            self.assertEqual(fetch(cache, 'a'), cache/'a')
            self.assertEqual(read.call_count, 2)
