from __future__ import annotations

import unittest

import torch

from experiments.temporal_campaign.models import (
    CampaignTCNRefiner,
    CampaignTransformerRefiner,
    PretrainedFrameTemporalResidual,
    SignedRelativePositionBias,
    StructuredFrameEncoder,
    WindowFrameRefiner,
    attention_bias_mask,
    build_campaign_model,
)
from field_converter.models.root_refiner import RootRefiner
from field_converter.models.root_tcn_refiner import RootTCNRefiner
from field_converter.models.root_transformer_refiner import RootTransformerRefiner
from field_converter.training.config import InputConfig
from field_converter.training.features import describe_feature_schema
from field_converter.training.prediction import apply_prediction_mode


TCN_PARAMETERS = dict(encoder_hidden_dims=[8], temporal_hidden_dim=8,
                      temporal_dilations=[1, 2], temporal_kernel_size=3,
                      activation="gelu", dropout=0.0, head_hidden_dims=[6])
TRANSFORMER_PARAMETERS = dict(encoder_hidden_dims=[8], d_model=8, num_layers=2,
                            num_heads=2, dim_feedforward=16, activation="gelu",
                            dropout=0.0, head_hidden_dims=[6], max_window_size=20,
                            norm_first=True, positional_encoding="learned")


class CampaignModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def setUp(self) -> None:
        torch.manual_seed(31)

    def test_controls_reuse_exact_temporal_implementations(self) -> None:
        for architecture, parameters, baseline in (
            ("tcn", TCN_PARAMETERS, RootTCNRefiner),
            ("transformer", TRANSFORMER_PARAMETERS, RootTransformerRefiner),
        ):
            torch.manual_seed(5)
            control = build_campaign_model(architecture, 5, parameters)
            torch.manual_seed(5)
            original = baseline(input_dim=5, **parameters)
            self.assertIs(type(control), baseline)
            self.assertEqual(set(control.state_dict()), set(original.state_dict()))
            for name, tensor in control.state_dict().items():
                torch.testing.assert_close(tensor, original.state_dict()[name], rtol=0, atol=0)

    def test_signed_bias_depends_on_relative_offset_only(self) -> None:
        bias = SignedRelativePositionBias(num_heads=2, max_distance=3)
        with torch.no_grad():
            bias.embedding.weight.copy_(torch.arange(14).reshape(7, 2))
        positions = torch.tensor([0, 1, 2, 8])
        torch.testing.assert_close(bias(positions), bias(positions + 113), rtol=0, atol=0)
        self.assertFalse(torch.equal(bias(positions)[:, 0, 1], bias(positions)[:, 1, 0]))
        self.assertTrue(torch.equal(bias(positions)[:, 0, 3], bias(positions)[:, 1, 3]))

    def test_relative_transformer_is_invariant_to_padded_window_shift(self) -> None:
        model = build_campaign_model("transformer", 5, TRANSFORMER_PARAMETERS,
                                     {"positional_encoding": "relative", "local_attention_radius": 2})
        model.eval()
        # A nonzero learned relative table ensures this exercises signed bias.
        with torch.no_grad():
            model.relative_position.embedding.weight.normal_(std=0.2)
        x = torch.randn(2, 7, 5)
        shifted = torch.cat([torch.full((2, 3, 5), float("nan")), x], dim=1)
        valid = torch.cat([torch.zeros(2, 3, dtype=torch.bool), torch.ones(2, 7, dtype=torch.bool)], dim=1)
        with torch.no_grad():
            expected = model(x)
            observed = model(shifted, valid_mask=valid)
        torch.testing.assert_close(observed[:, 3:], expected, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(observed[:, :3], torch.zeros_like(observed[:, :3])))

    def test_local_and_padding_attention_mask_preserves_finite_softmax_rows(self) -> None:
        valid = torch.tensor([[True, False, True, True], [False, False, False, False]])
        mask = attention_bias_mask(valid_mask=valid, num_heads=2, dtype=torch.float32,
                                   positions=torch.arange(4), local_attention_radius=1)
        self.assertEqual(tuple(mask.shape), (4, 4, 4))
        self.assertTrue(torch.isneginf(mask[0, 0, 1]))  # invalid key
        self.assertTrue(torch.isneginf(mask[0, 0, 2]))  # outside support
        self.assertTrue(torch.isfinite(mask).any(dim=-1).all())
        probabilities = mask.softmax(dim=-1)
        self.assertTrue(torch.isfinite(probabilities).all())
        self.assertEqual(float(probabilities[0, 0, 0]), 1.0)

    def test_padding_inputs_cannot_change_valid_outputs_or_create_nans(self) -> None:
        valid = torch.tensor([[True, True, False, True, True], [False] * 5])
        x = torch.randn(2, 5, 5)
        corrupted = x.clone()
        corrupted[~valid] = float("nan")
        variants = [
            build_campaign_model("tcn", 5, TCN_PARAMETERS, {"mask_invalid": True, "latent_layer_norm": True}),
            build_campaign_model("transformer", 5, TRANSFORMER_PARAMETERS,
                                 {"positional_encoding": "relative", "local_attention_radius": 0}),
        ]
        for model in variants:
            model.eval()
            with torch.no_grad():
                a, b = model(x, valid), model(corrupted, valid)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertTrue(torch.isfinite(b).all())
            self.assertTrue(torch.equal(b[~valid], torch.zeros_like(b[~valid])))

    def test_masked_tcn_retains_all_valid_baseline_behavior(self) -> None:
        original = RootTCNRefiner(input_dim=5, **TCN_PARAMETERS).eval()
        campaign = CampaignTCNRefiner(input_dim=5, mask_invalid=True, **TCN_PARAMETERS).eval()
        campaign.load_state_dict(original.state_dict(), strict=True)
        x = torch.randn(2, 9, 5)
        with torch.no_grad():
            torch.testing.assert_close(campaign(x), original(x), rtol=0, atol=0)

    def test_zero_initialized_temporal_residual_preserves_pretrained_delta(self) -> None:
        frame = WindowFrameRefiner(input_dim=5, hidden_dims=[9, 7], dropout=0.0).eval()
        checkpoint = {"model_state_dict": frame.state_dict(), "input_dim": 5,
                      "model_parameters": {"hidden_dims": [9, 7], "dropout": 0.0},
                      "prediction_mode": "delta", "training_provenance": {"fold": "train_only"}}
        x = torch.randn(2, 6, 5)
        valid = torch.ones(2, 6, dtype=torch.bool)
        valid[0, 4:] = False
        root_init = torch.randn(2, 6, 3)
        for architecture, parameters in (("tcn", TCN_PARAMETERS), ("transformer", TRANSFORMER_PARAMETERS)):
            model = build_campaign_model(architecture, 5, parameters, {"frame_pretrained": True},
                                         frame_checkpoint=checkpoint).eval()
            self.assertIsInstance(model, PretrainedFrameTemporalResidual)
            with torch.no_grad():
                output = model(x, valid)
                base = frame(x, valid)
            torch.testing.assert_close(output, base, rtol=0, atol=0)
            torch.testing.assert_close(apply_prediction_mode(output, {"root_init_norm": root_init},
                                      prediction_mode="delta"), root_init + base, rtol=0, atol=0)
            model.train()
            model(x, valid).sum().backward()
            self.assertGreater(float(model.temporal_model.head.net[-1].weight.grad.abs().sum()), 0.0)

    def test_pretrained_loader_handles_unwrapped_frame_and_rejects_absolute_checkpoint(self) -> None:
        frame = RootRefiner(input_dim=5, hidden_dims=[7], dropout=0.0)
        payload = {"model_state_dict": frame.state_dict(), "input_dim": 5,
                   "model_parameters": {"hidden_dims": [7], "dropout": 0.0}, "prediction_mode": "delta"}
        model = build_campaign_model("tcn", 5, TCN_PARAMETERS, {"frame_pretrained": True},
                                     frame_checkpoint=payload).eval()
        x = torch.randn(1, 4, 5)
        with torch.no_grad():
            torch.testing.assert_close(model(x), frame(x), rtol=0, atol=0)
        for invalid in ({**payload, "prediction_mode": "absolute"}, {**payload, "input_dim": 6}):
            with self.assertRaises(ValueError):
                build_campaign_model("tcn", 5, TCN_PARAMETERS, {"frame_pretrained": True},
                                     frame_checkpoint=invalid)

    def test_frozen_frame_encoder_stays_frozen_and_deterministic(self) -> None:
        frame = RootRefiner(input_dim=5, hidden_dims=[7], dropout=0.5)
        temporal = CampaignTCNRefiner(input_dim=5, **TCN_PARAMETERS)
        model = PretrainedFrameTemporalResidual(frame_model=frame, temporal_model=temporal,
                                               freeze_frame_encoder=True).train()
        self.assertFalse(model.frame_model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.frame_model.parameters()))
        self.assertTrue(model.temporal_model.training)
        x = torch.randn(1, 5, 5)
        with torch.no_grad():
            torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)

    def test_structured_encoder_routes_complete_schema_and_checks_stale_dimensions(self) -> None:
        config = InputConfig(use_x2d_img=True, use_x2d_box=True, use_pitch_points_2d=True,
                             use_ground_intersection=True, use_root_init_as_input=True)
        schema = describe_feature_schema(config)
        encoder = StructuredFrameEncoder(input_dim=schema["dimension"], output_dim=8,
                                         feature_schema=schema, hidden_dims=[8], dropout=0.0)
        self.assertEqual(set(encoder.branches), {"pose", "player", "camera_terrain"})
        output = encoder(torch.randn(2, schema["dimension"]))
        self.assertEqual(tuple(output.shape), (2, 8))
        with self.assertRaises(ValueError):
            StructuredFrameEncoder(input_dim=schema["dimension"] + 1, output_dim=8, feature_schema=schema)
        duplicate = dict(schema, fields=[*schema["fields"], schema["fields"][0]])
        with self.assertRaises(ValueError):
            StructuredFrameEncoder(input_dim=schema["dimension"], output_dim=8, feature_schema=duplicate)

    def test_invalid_variant_and_mask_shapes_fail_explicitly(self) -> None:
        with self.assertRaises(ValueError):
            build_campaign_model("transformer", 5, TRANSFORMER_PARAMETERS, {"local_attentin_radius": 8})
        with self.assertRaises(ValueError):
            build_campaign_model("tcn", 5, TCN_PARAMETERS, {"positional_encoding": "relative"})
        model = build_campaign_model("transformer", 5, TRANSFORMER_PARAMETERS,
                                     {"positional_encoding": "relative"})
        with self.assertRaises(ValueError):
            model(torch.randn(2, 5, 5), torch.ones(2, 4, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
