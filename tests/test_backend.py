import unittest

from morph.backend import create_backend


class BackendFactoryTest(unittest.TestCase):
    def test_black_box_backend_omits_public_metadata(self) -> None:
        backend = create_backend("numpy", black_box=True)

        self.assertEqual(backend.info().metadata, {})
        self.assertEqual(backend.info().device, "redacted")
        self.assertEqual(backend.info().runtime, "redacted")


if __name__ == "__main__":
    unittest.main()
