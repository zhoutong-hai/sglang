"""A tensor weight update loads the entry of the process's deployment TP rank."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    LocalSerializedTensor,
    WeightUpdater,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import MultiprocessingSerializer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class TestTensorUpdateRank(unittest.TestCase):
    def test_a_narrowed_updater_reads_the_deployment_rank_entry(self):
        model = torch.nn.Linear(2, 2, bias=False)
        # An attention-owning draft records its attention-TP rank at init.
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        per_rank = [torch.full((2, 2), float(rank)) for rank in range(2)]
        payload = LocalSerializedTensor(
            values=[MultiprocessingSerializer.serialize(t) for t in per_rank]
        )
        with (
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater.get_model",
                return_value=SimpleNamespace(weight_cache_mode="off"),
            ),
            get_parallel().override(tp_rank=1),
        ):
            success, message = updater.update_weights_from_tensor(
                [("weight", payload)], load_format="direct"
            )
        self.assertTrue(success, message)
        self.assertTrue(torch.equal(model.weight.detach(), per_rank[1]))


class TestWeightLoadProfiling(unittest.TestCase):
    def test_stages_keep_the_existing_copy_and_single_device_fence(self):
        model = torch.nn.Linear(2, 2, bias=False)
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        records = []
        source = torch.ones(2, 2)
        with (
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater._unsupported_derived_weight_cache_error",
                return_value=None,
            ),
            patch.object(WeightUpdater, "_assert_weight_cache_inactive"),
            get_parallel().override(tp_rank=0),
            patch("torch.cpu.synchronize", wraps=torch.cpu.synchronize) as fence,
        ):
            result = updater.update_weights_from_tensor(
                [("weight", source)],
                load_format="direct",
                observer=lambda elapsed, stage: records.append((stage, elapsed)),
            )
        self.assertEqual(result, (True, "Success"))
        self.assertTrue(torch.equal(model.weight, source))
        self.assertEqual(
            [stage for stage, _ in records],
            ["tensor_unwrap", "tensor_model_load", "tensor_device_wait"],
        )
        self.assertTrue(all(elapsed >= 0 for _, elapsed in records))
        self.assertEqual(fence.call_count, 1)


if __name__ == "__main__":
    unittest.main()
