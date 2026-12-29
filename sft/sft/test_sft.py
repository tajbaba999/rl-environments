"""Small CPU checks that do not download a model or dataset."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from .dataset import tokenize_example
from .evaluate import evaluate
from .train import parse_args, train_epoch


class SFTTests(unittest.TestCase):
    def test_training_options(self):
        args = parse_args(["--samples", "12", "--out-dir", "example"])
        self.assertEqual(args.num_samples, 12)
        self.assertEqual(str(args.output_dir), "example")
        self.assertEqual(args.lr, 2e-4)
        self.assertEqual(parse_args(["--full-finetune"]).lr, 2e-5)

    def test_partial_accumulation_uses_actual_token_count(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.0))

            def forward(self, labels, use_cache):
                target = labels[labels != -100].float().mean()
                return SimpleNamespace(loss=(self.weight - target).square())

        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        batches = [
            {"labels": torch.tensor([[-100, 0, 0]])},
            {"labels": torch.tensor([[-100, 1, -100]])},
        ]
        loss = train_epoch(model, batches, optimizer, "cpu", grad_accum=8)
        self.assertAlmostEqual(loss, 1 / 3)
        self.assertAlmostEqual(model.weight.item(), 0.2 / 3)

    def test_only_response_tokens_are_labeled(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = [[1, 2], [1, 2, 3, 4]]
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey"}]
        example = tokenize_example({"messages": messages}, tokenizer)
        self.assertEqual(example["labels"], [-100, -100, 3, 4])

    def test_loss_weights_only_unmasked_targets(self):
        model = Mock()
        model.side_effect = [SimpleNamespace(loss=torch.tensor(x)) for x in (1.0, 4.0)]
        batches = [
            {"labels": torch.tensor([[-100, -100, 3, 4]])},
            {"labels": torch.tensor([[-100, 5, -100, -100]])},
        ]
        result = evaluate(model, batches, "cpu")
        self.assertEqual(result["loss"], 2.0)
        self.assertAlmostEqual(result["perplexity"], math.exp(2.0))

    def test_empty_targets(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        batches = [{"labels": torch.tensor([[-100, -100]])}]
        with self.assertRaisesRegex(ValueError, "No supervised tokens"):
            train_epoch(model, batches, optimizer, "cpu", 1)
        with self.assertRaisesRegex(ValueError, "No supervised tokens"):
            evaluate(model, batches, "cpu")


if __name__ == "__main__":
    unittest.main()
