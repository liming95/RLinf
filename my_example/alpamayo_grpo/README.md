# Alpamayo reasoning input adapter

This directory contains a local, self-contained input adapter modeled after
RLinf's `examples/reasoning/run_main_grpo_vqa.sh` data flow. It does not import
or modify the sibling VERL experiment.

The manifest may be JSON, JSONL, or Parquet. Every row must contain `clip_id`;
optional fields are `t0_us`, `question`, `answer`, `solution`, and `nav_text`.

```json
{"clip_id":"030c760c-ae38-49aa-9ad8-f5650a545d26","t0_us":5100000,"question":"What should the ego vehicle do?","answer":"Proceed safely."}
```

Run a single-sample input check before distributed work:

```bash
bash my_example/alpamayo_grpo/run_dataset_smoke.sh \
  --manifest /path/to/train.jsonl \
  --model /path/to/Alpamayo-1.5-10B
```

The adapter returns RLinf `DatasetItem` objects with:

- `prompt`: left-padded native Qwen-VL chat-template token IDs;
- `image_data`: per-camera/per-frame PNG bytes accepted by RLinf rollout;
- `multi_modal_inputs`: processor tensors and trajectory context;
- `meta`: `clip_id` and `t0_us`.

The default `qwen_vl_native` adapter follows a two-token-view contract:

- `prompt` contains raw chat-template IDs with one placeholder per image, for
  rollout-side Qwen-VL processing;
- `multi_modal_inputs.postprocess_prompt_ids` contains processor-expanded IDs,
  for the later actor/log-prob adapter;
- `pixel_values` and grid metadata are produced by the same Qwen-VL processor.

## Current boundary

This is the input-adaptation stage only. RLinf's stock reasoning actor calls a
standard VLM forward signature and concatenates every multimodal value. Alpamayo
requires a dedicated actor/rollout adapter for trajectory context and real
old/new log-probabilities. That worker integration must be completed before the
dataset is used for GRPO training.

`main_grpo.py` and `run_main_grpo.sh` preserve the stock reasoning orchestration
while replacing dataset creation locally. See `config/README.md` for why a fake
training YAML is not included at this stage.
