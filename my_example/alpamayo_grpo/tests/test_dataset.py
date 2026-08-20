import json
from types import SimpleNamespace

import torch

from my_example.alpamayo_grpo.dataset import AlpamayoReasoningDataset


class _Tokenizer:
    eos_token_id = 2

    def encode(self, _text):
        return [10, 11, 12]


class _Processor:
    tokenizer = _Tokenizer()

    def apply_chat_template(self, *_args, **kwargs):
        if kwargs.get("tokenize") is False:
            return "<image><image>What next?"
        return {
            "input_ids": torch.tensor([[10, 11, 12]]),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
            "pixel_values": torch.ones((2, 3, 2, 2)),
            "image_grid_thw": torch.tensor([[1, 1, 1], [1, 1, 1]]),
        }

    def __call__(self, **_kwargs):
        return {
            "input_ids": torch.tensor([[10, 99, 99, 11, 12]]),
            "attention_mask": torch.ones((1, 5), dtype=torch.long),
            "pixel_values": torch.ones((4, 3, 2, 2)),
            "image_grid_thw": torch.tensor([[1, 1, 1]] * 4),
        }


def _config():
    data = SimpleNamespace(
        max_prompt_length=8,
        alpamayo_num_frames=2,
        alpamayo_default_t0_us=5_100_000,
        alpamayo_prompt="Drive safely.",
        alpamayo_prompt_adapter="qwen_vl_native",
        alpamayo_max_images=8,
        alpamayo_min_pixels=None,
        alpamayo_max_pixels=None,
    )
    data.get = lambda key, default=None: getattr(data, key, default)
    return SimpleNamespace(data=data)


def test_dataset_builds_rlinf_item(tmp_path):
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({"clip_id": "clip-a", "question": "What next?", "answer": "Go."}) + "\n",
        encoding="utf-8",
    )

    def loader(clip_id, t0_us, num_frames):
        assert (clip_id, t0_us, num_frames) == ("clip-a", 5_100_000, 2)
        return {
            "image_frames": torch.arange(2 * 2 * 3 * 2 * 2, dtype=torch.uint8).reshape(2, 2, 3, 2, 2),
            "camera_indices": torch.tensor([0, 1]),
            "ego_history_xyz": torch.zeros((1, 1, 16, 3)),
            "ego_history_rot": torch.zeros((1, 1, 16, 3, 3)),
            "ego_future_xyz": torch.zeros((1, 1, 64, 3)),
            "ego_future_rot": torch.zeros((1, 1, 64, 3, 3)),
        }

    dataset = AlpamayoReasoningDataset(
        manifest,
        _config(),
        _Tokenizer(),
        processor=_Processor(),
        sample_loader=loader,
    )
    item = dataset[0]

    assert item.prompt.tolist() == [2, 2, 2, 2, 2, 10, 11, 12]
    assert item.length == 3
    assert item.answer == "Go."
    assert len(item.image_data) == 4
    assert all(value.startswith(b"\x89PNG") for value in item.image_data)
    assert item.meta == {
        "clip_id": "clip-a",
        "t0_us": 5_100_000,
        "prompt_adapter": "qwen_vl_native",
        "num_images": 4,
    }
    assert set(item.multi_modal_inputs) >= {
        "pixel_values",
        "image_grid_thw",
        "postprocess_prompt_ids",
        "postprocess_attention_mask",
    }
    assert item.multi_modal_inputs["postprocess_prompt_ids"].tolist() == [
        [10, 99, 99, 11, 12]
    ]
