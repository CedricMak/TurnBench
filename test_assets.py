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

    def test_cache_hit_and_miss_use_streams(self):
        data = bytes(range(256))*8192
        url = 'https://example.invalid/model'
        with TemporaryDirectory() as tmp, patch.dict(FILES, {'model': (url, sha256(data).hexdigest())}), \
                patch('model_assets.urlopen', return_value=BytesIO(data)) as get, \
                patch.object(Path, 'read_bytes', side_effect=AssertionError('Unbounded file read')):
            cache = Path(tmp)
            model = fetch(cache, 'model')
            self.assertEqual(model.stat().st_size, len(data))
            self.assertEqual(fetch(cache, 'model'), model)
            with model.open('r+b') as f:
                f.seek(-1, 2)
                f.write(b'x')
            with self.assertRaisesRegex(ValueError, 'Unexpected cached content'):
                fetch(cache, 'model')
            get.assert_called_once_with(url, timeout=120)
