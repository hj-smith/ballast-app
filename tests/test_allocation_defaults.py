import inspect
import unittest

from invest.app.pages import allocation, mobile_fusion
from invest.modules.allocation.engine import DEFAULT_SCHEME, SCHEMES


class AllocationDefaultsTest(unittest.TestCase):
    def test_unparameterized_allocation_uses_dual_track(self):
        self.assertEqual(DEFAULT_SCHEME, "dual_track_5050_v2")
        self.assertIn(DEFAULT_SCHEME, SCHEMES)
        for endpoint in (allocation.allocation_page, allocation.allocation_api,
                         allocation.allocation_export_csv, mobile_fusion.mobile_allocation):
            with self.subTest(endpoint=endpoint.__name__):
                self.assertEqual(inspect.signature(endpoint).parameters["scheme"].default, DEFAULT_SCHEME)
        self.assertEqual(allocation.DcaPlanRequest().scheme, DEFAULT_SCHEME)
        self.assertEqual(allocation.DcaPlanRequest(scheme="core_band_rebal").scheme, "core_band_rebal")
