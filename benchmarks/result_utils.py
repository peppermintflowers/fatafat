from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import torch
import transformers

from benchmarks.benchmark_utils import get_model_memory_mb

# ============================================================
# Get Hardware metadata
# ============================================================

def get_hardware_info(device):
    hardware = {
        "device_type": device.type,
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": None,
        "gpu_count": 0,
        "gpu_total_memory_mb": None,
    }

    if device.type == "cuda":
        device_index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )

        properties = torch.cuda.get_device_properties(
            device_index
        )

        hardware["gpu_name"] = properties.name
        hardware["gpu_count"] = torch.cuda.device_count()
        hardware["gpu_total_memory_mb"] = (
            properties.total_memory / (1024 ** 2)
        )

    return hardware


# ============================================================
# JSON output
# ============================================================

def dump_results_to_json(
    experiment_name,
    model,
    tokenizer,
    inputs,
    max_new_tokens,
    repetition_penalty,
    notes,
    warmup_runs,
    measurement_runs,
    timed_metrics,
    summary,
    use_cache=True,
    results_directory="results",
):
    if not timed_metrics:
        raise ValueError(
            "Cannot save experiment: timed_metrics is empty."
        )

    if len(timed_metrics) != measurement_runs:
        raise ValueError(
            f"measurement_runs={measurement_runs}, but "
            f"{len(timed_metrics)} measurements were supplied."
        )

    device = model.device

    prompt_lengths = (
        inputs["attention_mask"]
        .sum(dim=1)
        .tolist()
    )

    batch_size = inputs["input_ids"].shape[0]

    if len(prompt_lengths) != batch_size:
        raise RuntimeError(
            "Prompt-length count does not match batch size."
        )

    experiment_data = {
        "metadata": {
            "experiment_name": experiment_name,
            "timestamp_utc":
                datetime.now(timezone.utc).isoformat(),
            "notes": notes,
        },

        "hardware": get_hardware_info(device),

        "config": {
            "model_name": model.config._name_or_path,

            # torch.float32 is not JSON serializable.
            "dtype": str(model.dtype).replace("torch.", ""),

            "batch_size": batch_size,

            "prompt_tokens_total":
                int(sum(prompt_lengths)),

            "prompt_tokens_per_sequence":
                prompt_lengths,

            "model_memory_mb":
                get_model_memory_mb(model),

            "max_new_tokens": max_new_tokens,

            "generation": {
                "do_sample": False,
                "repetition_penalty":
                    repetition_penalty,
                "use_cache": use_cache,
                "eos_token_id":
                    tokenizer.eos_token_id,
                "pad_token_id":
                    tokenizer.pad_token_id,
            },

            "benchmark": {
                "warmup_runs": warmup_runs,
                "measurement_runs":
                    measurement_runs,
                "cuda_synchronize":
                    device.type == "cuda",
            },
        },

        "runs": timed_metrics,

        "summary": summary,
    }

    output_directory = Path(results_directory)
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Prevent spaces/slashes/etc. from creating problematic filenames.
    safe_experiment_name = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        experiment_name.strip(),
    )

    if not safe_experiment_name:
        raise ValueError(
            "experiment_name does not contain any usable "
            "filename characters."
        )

    file_path = (
        output_directory
        / f"{safe_experiment_name}_results.json"
    )

    try:
        with file_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                experiment_data,
                file,
                indent=4,
            )

    except (OSError, TypeError) as exc:
        raise RuntimeError(
            f"Failed to write results to {file_path}."
        ) from exc

    print(f"\nResults written to: {file_path}")

    return file_path