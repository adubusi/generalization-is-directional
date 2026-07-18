import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is an optional runtime dependency")
class ModelTests(unittest.TestCase):
    def test_all_models_preserve_1d_output_shape(self):
        from gpd.models import build_model
        x = torch.randn(2, 2, 32)
        for name in ("unet", "fno", "deeponet", "ffno"):
            with self.subTest(model=name):
                self.assertEqual(tuple(build_model(name, (2, 32), width=8, modes=4)(x).shape),
                                 (2, 1, 32))

    def test_all_models_preserve_2d_output_shape(self):
        from gpd.models import build_model
        x = torch.randn(2, 4, 16, 16)
        for name in ("unet", "fno", "deeponet", "ffno", "mgno"):
            with self.subTest(model=name):
                self.assertEqual(tuple(build_model(name, (4, 16, 16), width=8, modes=4)(x).shape),
                                 (2, 1, 16, 16))

    def test_all_2d_models_support_vector_outputs_and_gradients(self):
        from gpd.models import build_model
        x = torch.randn(2, 8, 16, 16, requires_grad=True)
        for name in ("unet", "fno", "deeponet", "ffno", "mgno"):
            with self.subTest(model=name):
                model = build_model(name, (8, 16, 16), width=8, modes=4, out_channels=2)
                y = model(x)
                self.assertEqual(tuple(y.shape), (2, 2, 16, 16))
                y.square().mean().backward(retain_graph=True)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                    if p.grad is not None))

    def test_mgno_rejects_1d_fields(self):
        from gpd.models import build_model
        with self.assertRaisesRegex(ValueError, "2D"):
            build_model("mgno", (2, 32), width=8)


if __name__ == "__main__":
    unittest.main()
