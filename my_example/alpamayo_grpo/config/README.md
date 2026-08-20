# Training configuration boundary

`run_main_grpo.sh` expects an `alpamayo-grpo-fsdp.yaml` file in this directory.
It is intentionally not populated with a misleading runnable configuration yet.

Start from `examples/reasoning/config/vqa/qwen2.5-vl-3b-grpo-fsdp.yaml` and update
the data section as follows:

```yaml
data:
  type: vision_language
  dataset_name: alpamayo_local
  train_data_paths: [/path/to/train.jsonl]
  val_data_paths: [/path/to/val.jsonl]
  max_prompt_length: 4096
  alpamayo_num_frames: 4
  alpamayo_default_t0_us: 5100000
  alpamayo_prompt_adapter: qwen_vl_native
  alpamayo_prompt: Describe the driving scene and likely ego vehicle behavior.
  alpamayo_max_images: 8
  alpamayo_min_pixels: 3136
  alpamayo_max_pixels: 1179648
```

Before adding the final YAML, the Alpamayo actor and rollout model registrations
must be implemented. Setting `model_type` to Qwen merely to pass validation
would exercise the wrong forward and weight-sync paths, so this experiment does
not do that.
