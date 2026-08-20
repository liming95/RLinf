"""Alpamayo dataset adapter for RLinf's reasoning rollout contract.

The adapter intentionally depends only on RLinf and the official ``alpamayo1_5``
package.  It does not import code from the reference VERL experiment.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor

from rlinf.data.datasets.item import DatasetItem
from rlinf.data.utils import batch_pad_to_fixed_len


SampleLoader = Callable[[str, int, int], Mapping[str, Any]]


def _read_records(paths: str | Path | Sequence[str | Path]) -> list[dict[str, Any]]:
    """Read manifest records from JSON, JSONL, or Parquet files."""
    path_list = [paths] if isinstance(paths, (str, Path)) else list(paths)
    records: list[dict[str, Any]] = []
    for raw_path in path_list:
        path = Path(raw_path)
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as stream:
                records.extend(json.loads(line) for line in stream if line.strip())
        elif suffix == ".json":
            with path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
            records.extend(payload if isinstance(payload, list) else [payload])
        elif suffix == ".parquet":
            try:
                import pandas as pd
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise ImportError("Reading Parquet manifests requires pandas.") from exc
            records.extend(pd.read_parquet(path).to_dict(orient="records"))
        else:
            raise ValueError(f"Unsupported Alpamayo manifest format: {path}")
    return records


def _official_sample_loader(clip_id: str, t0_us: int, num_frames: int) -> Mapping[str, Any]:
    """Load one sample through the official Alpamayo 1.5 data API."""
    try:
        from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
    except ImportError as exc:  # pragma: no cover - requires optional package
        raise ImportError(
            "Install the official alpamayo1_5 package and physical_ai_av to "
            "load real driving clips."
        ) from exc
    return load_physical_aiavdataset(
        clip_id,
        t0_us=t0_us,
        num_frames=num_frames,
    )


def _frame_to_png_bytes(frame: torch.Tensor | Image.Image) -> bytes:
    """Encode a CHW image tensor or PIL image as RGB PNG bytes."""
    if isinstance(frame, torch.Tensor):
        value = frame.detach().cpu()
        if value.ndim != 3:
            raise ValueError(f"Expected a CHW image tensor, got shape {tuple(value.shape)}")
        if value.shape[0] in (1, 3, 4):
            value = value.permute(1, 2, 0)
        if value.dtype.is_floating_point:
            if value.numel() and float(value.max()) <= 1.0:
                value = value * 255
            value = value.clamp(0, 255).to(torch.uint8)
        else:
            value = value.to(torch.uint8)
        array = value.numpy()
        if array.shape[-1] == 1:
            array = array[..., 0]
        image = Image.fromarray(array).convert("RGB")
    else:
        image = frame.convert("RGB")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _clone_cpu_tensor(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    return value


class AlpamayoReasoningDataset(Dataset):
    """Turn Alpamayo clip manifests into RLinf ``DatasetItem`` objects.

    Manifest records must contain ``clip_id`` and may contain ``t0_us``,
    ``question``, ``answer``, ``solution``, and ``nav_text``.  Images are kept
    as encoded bytes for vLLM/SGLang rollout. Processor tensors and trajectory
    context are kept in ``multi_modal_inputs`` for later actor-side adaptation.

    Args:
        data_paths: JSON, JSONL, or Parquet manifest path(s).
        config: RLinf Hydra configuration.
        tokenizer: Alpamayo tokenizer used by the official processor.
        processor: Optional injected processor, primarily for tests.
        sample_loader: Optional injected clip loader, primarily for tests.
    """

    def __init__(
        self,
        data_paths: str | Path | Sequence[str | Path],
        config: Any,
        tokenizer: Any,
        *,
        processor: Any | None = None,
        sample_loader: SampleLoader | None = None,
    ) -> None:
        self.records = _read_records(data_paths)
        self.config = config
        self.tokenizer = tokenizer
        self.max_prompt_length = int(config.data.max_prompt_length)
        self.num_frames = int(config.data.get("alpamayo_num_frames", 4))
        self.default_t0_us = int(config.data.get("alpamayo_default_t0_us", 5_100_000))
        self.default_prompt = str(
            config.data.get(
                "alpamayo_prompt",
                "Explain the driving situation and output the future trajectory.",
            )
        )
        self.prompt_adapter = str(
            config.data.get("alpamayo_prompt_adapter", "qwen_vl_native")
        )
        self.max_images = int(config.data.get("alpamayo_max_images", 8))
        self.min_pixels = config.data.get("alpamayo_min_pixels")
        self.max_pixels = config.data.get("alpamayo_max_pixels")
        self.sample_loader = sample_loader or _official_sample_loader
        self._processor = processor

        if self.num_frames <= 0:
            raise ValueError("data.alpamayo_num_frames must be positive.")
        if self.prompt_adapter not in {"qwen_vl_native", "alpamayo"}:
            raise ValueError(
                "data.alpamayo_prompt_adapter must be qwen_vl_native or alpamayo."
            )
        for index, record in enumerate(self.records):
            if not record.get("clip_id"):
                raise ValueError(f"Alpamayo manifest row {index} is missing clip_id.")

    @property
    def processor(self) -> Any:
        """Lazily construct the official processor inside DataLoader workers."""
        if self._processor is None:
            if self.prompt_adapter == "qwen_vl_native":
                model_path = self.config.rollout.model.model_path
                self._processor = AutoProcessor.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                )
            else:
                try:
                    from alpamayo1_5 import helper
                except ImportError as exc:  # pragma: no cover - optional package
                    raise ImportError(
                        "The official alpamayo1_5 package is required."
                    ) from exc
                self._processor = helper.get_processor(self.tokenizer)
        return self._processor

    def __len__(self) -> int:
        return len(self.records)

    def _messages(self, sample: Mapping[str, Any], record: Mapping[str, Any]) -> Any:
        frames = sample["image_frames"].flatten(0, 1)
        camera_indices = sample.get("camera_indices")
        question = record.get("question")
        try:
            from alpamayo1_5 import helper
        except ImportError:
            helper = None

        if helper is not None and question:
            return helper.create_vqa_message(
                frames=frames,
                question=str(question),
                camera_indices=camera_indices,
                num_frames_per_camera=self.num_frames,
            )
        if helper is not None:
            return helper.create_message(
                frames=frames,
                camera_indices=camera_indices,
                num_frames_per_camera=self.num_frames,
                nav_text=record.get("nav_text"),
            )

        # Test processors can accept this compact, dependency-free message.
        return [{"role": "user", "content": str(question or self.default_prompt)}]

    def _native_qwen_inputs(
        self,
        image_frames: torch.Tensor,
        record: Mapping[str, Any],
    ) -> tuple[torch.Tensor, dict[str, Any], list[torch.Tensor], str]:
        """Build raw rollout IDs and separately expanded actor-side inputs."""
        images = list(image_frames.flatten(0, 1))
        if self.max_images > 0:
            images = images[: self.max_images]
        prompt_text = str(record.get("question") or self.default_prompt)
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]

        raw_prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        processor_tokenizer = getattr(self.processor, "tokenizer", None)
        tokenizer = processor_tokenizer or self.tokenizer
        raw_ids = torch.tensor(tokenizer.encode(raw_prompt), dtype=torch.long)

        processor_kwargs = {
            "do_rescale": True,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
        }
        processor_kwargs = {
            key: value for key, value in processor_kwargs.items() if value is not None
        }
        expanded = self.processor(
            text=[raw_prompt],
            images=images,
            return_tensors="pt",
            **processor_kwargs,
        )
        actor_inputs = {
            key: _clone_cpu_tensor(value)
            for key, value in expanded.items()
            if key not in {"input_ids", "attention_mask"}
        }
        actor_inputs["postprocess_prompt_ids"] = (
            expanded["input_ids"].detach().cpu().to(torch.long).contiguous()
        )
        actor_inputs["postprocess_attention_mask"] = (
            expanded.get("attention_mask", torch.ones_like(expanded["input_ids"]))
            .detach()
            .cpu()
            .to(torch.long)
            .contiguous()
        )
        return raw_ids, actor_inputs, images, raw_prompt

    def __getitem__(self, idx: int) -> DatasetItem:
        record = self.records[idx]
        clip_id = str(record["clip_id"])
        t0_us = int(record.get("t0_us") or self.default_t0_us)
        sample = dict(self.sample_loader(clip_id, t0_us, self.num_frames))

        image_frames = sample.get("image_frames")
        if not isinstance(image_frames, torch.Tensor) or image_frames.ndim != 5:
            raise ValueError(
                "Alpamayo loader must return image_frames with shape "
                "[num_cameras, num_frames, C, H, W]."
            )
        if self.prompt_adapter == "qwen_vl_native":
            input_ids, processor_inputs, rollout_images, rendered_prompt = (
                self._native_qwen_inputs(image_frames, record)
            )
        else:
            messages = self._messages(sample, record)
            tokenized = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=True,
                return_dict=True,
                return_tensors="pt",
            )
            input_ids = tokenized["input_ids"].squeeze(0).to(torch.long)
            processor_inputs = {
                key: _clone_cpu_tensor(value)
                for key, value in tokenized.items()
                if key not in {"input_ids", "attention_mask"}
            }
            rollout_images = list(image_frames.flatten(0, 1))
            rendered_prompt = str(record.get("question") or self.default_prompt)
        if input_ids.numel() > self.max_prompt_length:
            input_ids = input_ids[-self.max_prompt_length :]
        prompt_length = int(input_ids.numel())
        eos_id = int(self.tokenizer.eos_token_id)
        padded_ids = batch_pad_to_fixed_len(
            [input_ids], self.max_prompt_length, eos_id, left_pad=True
        )[0]

        if self.prompt_adapter == "alpamayo":
            for key in (
                "camera_indices",
                "ego_history_xyz",
                "ego_history_rot",
                "ego_future_xyz",
                "ego_future_rot",
                "relative_timestamps",
                "absolute_timestamps",
            ):
                if key in sample:
                    processor_inputs[key] = _clone_cpu_tensor(sample[key])

        image_data = [
            _frame_to_png_bytes(frame)
            for frame in rollout_images
        ]
        answer = record.get("answer") or record.get("ground_truth") or ""
        return DatasetItem(
            prompt=padded_ids,
            length=prompt_length,
            answer=str(answer),
            idx=idx,
            solution=record.get("solution"),
            image_data=image_data,
            prompt_text=rendered_prompt,
            meta={
                "clip_id": clip_id,
                "t0_us": t0_us,
                "prompt_adapter": self.prompt_adapter,
                "num_images": len(image_data),
            },
            multi_modal_inputs=processor_inputs,
        )


def create_alpamayo_datasets(config: Any, tokenizer: Any) -> tuple[Dataset, Dataset | None]:
    """Build train and optional validation Alpamayo datasets."""
    train_dataset = AlpamayoReasoningDataset(
        config.data.train_data_paths,
        config,
        tokenizer,
    )
    val_paths = config.data.get("val_data_paths")
    val_dataset = (
        AlpamayoReasoningDataset(val_paths, config, tokenizer) if val_paths else None
    )
    return train_dataset, val_dataset
