"""Offline regression tests; run with the Hermes checkout on PYTHONPATH."""
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

from providers.base import ProviderProfile


MINIMAX = "MiniMaxAI/MiniMax-M3.1-Flash"
GEMMA = "google/gemma-4-31b-it"
RETIRED = {
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B",
    "meta-models/Muse-Glimmer-30B",
}


class ModularProviderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("providers.register_provider"):
            plugin = runpy.run_path(str(Path(__file__).resolve().parents[1] / "__init__.py"))
        cls.models = plugin["MODELS"]
        cls.profile = plugin["modular"]

    def test_retirement_and_fallback(self):
        self.assertTrue(RETIRED.isdisjoint(self.models))
        self.assertEqual(self.profile.default_aux_model, MINIMAX)
        self.assertIn(self.profile.default_aux_model, self.models)
        self.assertIn(GEMMA, self.models)
        self.assertEqual(self.profile.fallback_models, tuple(self.models))
        self.assertEqual(
            self.profile.model_capabilities,
            {model: spec["capabilities"] for model, spec in self.models.items()},
        )

    def test_live_catalog_filters_retired_and_unknown_ids(self):
        with patch.object(ProviderProfile, "fetch_models", return_value=[
            MINIMAX, *RETIRED, "unknown-model", GEMMA,
        ]):
            self.assertEqual(self.profile.fetch_models(), [MINIMAX, GEMMA])
        for result in (None, []):
            with self.subTest(result=result):
                with patch.object(ProviderProfile, "fetch_models", return_value=result):
                    self.assertEqual(self.profile.fetch_models(), result)

    def test_replacement_reasoning_controls(self):
        for model, config, expected in (
            (MINIMAX, None, {}),
            (MINIMAX, {"enabled": False}, {"reasoning": {"effort": "low"}}),
            (MINIMAX, {"effort": "minimal"}, {"reasoning": {"effort": "low"}}),
            (MINIMAX, {"effort": "ultra"}, {"reasoning": {"effort": "max"}}),
            (GEMMA, None, {}),
            (GEMMA, {"effort": "none"}, {"reasoning": {"enabled": False}}),
            (GEMMA, {"effort": "high"}, {"reasoning": {"enabled": True}}),
            ("unknown-model", {"effort": "high"}, {}),
        ):
            with self.subTest(model=model, config=config):
                self.assertEqual(
                    self.profile.build_api_kwargs_extras(model=model, reasoning_config=config),
                    (expected, {}),
                )


if __name__ == "__main__":
    unittest.main()
