import unittest
from unittest.mock import MagicMock

import numpy as np

from device_check import verify_device


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.core = MagicMock()
        self.core.available_devices = ['CPU', 'GPU.0']
        self.model = self.core.compile_model.return_value
        self.model.get_property.return_value = ['GPU.0']
        self.model.return_value = {'scores': np.array([1.]), 'label': np.array([1])}

    def check_device(self, name='GPU'):
        return verify_device(self.core, name, 'model.onnx', {}, ['scores', 'label'],
                             [np.array([1.]), np.array([1])], 5)

    def test_target(self):
        result = self.check_device()
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(result['target'], 'GPU.0')
        self.assertEqual(self.model.call_count, 8)
        self.assertEqual(len(result['ms']), 5)

    def test_missing_and_ambiguous(self):
        self.assertEqual(self.check_device('GPU.1')['status'], 'unavailable')
        self.core.available_devices.append('GPU.1')
        self.assertEqual(self.check_device()['status'], 'ambiguous')
        self.core.compile_model.assert_not_called()
        self.assertEqual(self.check_device('GPU.0')['status'], 'pass')

    def test_redirect(self):
        for placement in ([], ['CPU'], ['GPU.0', 'CPU'], ['GPU.1']):
            self.model.get_property.return_value = placement
            self.assertEqual(self.check_device()['status'], 'unverified_placement')
        self.model.assert_not_called()

    def test_secondary_output(self):
        self.model.return_value['label'][0] = 2
        self.assertEqual(self.check_device()['status'], 'output_difference')

    def test_invalid_scores(self):
        self.model.return_value['scores'][0] = np.inf
        self.assertEqual(self.check_device()['status'], 'invalid_output')

    def test_error_privacy(self):
        self.core.compile_model.side_effect = RuntimeError('/private/model.onnx')
        result = self.check_device()
        self.assertEqual(result['status'], 'runtime_error')
        self.assertNotIn('/private', str(result))
