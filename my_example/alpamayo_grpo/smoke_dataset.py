"""Inspect one real Alpamayo sample before launching distributed training."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

from transformers import AutoTokenizer

from my_example.alpamayo_grpo.dataset import AlpamayoReasoningDataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    parser.add_argument("--num-frames", type=int, default=4)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    config = SimpleNamespace(
        data={
            "max_prompt_length": args.max_prompt_length,
            "alpamayo_num_frames": args.num_frames,
            "alpamayo_default_t0_us": 5_100_000,
        }
    )
    # Provide attribute access plus ``get`` like OmegaConf.
    config.data = SimpleNamespace(**config.data)
    config.data.get = lambda key, default=None: getattr(config.data, key, default)
    dataset = AlpamayoReasoningDataset(args.manifest, config, tokenizer)
    item = dataset[0]
    multimodal = item.multi_modal_inputs or {}
    postprocess_ids = multimodal.get("postprocess_prompt_ids")
    postprocess_length = (
        int(postprocess_ids.shape[-1]) if postprocess_ids is not None else None
    )
    print(
        {
            "samples": len(dataset),
            "raw_prompt_shape": tuple(item.prompt.shape),
            "raw_prompt_length": item.length,
            "postprocess_prompt_length": postprocess_length,
            "num_images": len(item.image_data or []),
            "multi_modal_keys": sorted(multimodal.keys()),
            "meta": item.meta,
        }
    )


if __name__ == "__main__":
    main()
