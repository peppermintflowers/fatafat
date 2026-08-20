import torch
from benchmarks.benchmark_utils import get_model_memory_mb, validate_benchmark_config
from benchmarks.metrics import benchmark_generation, summarize_timed_metrics
from benchmarks.model_utils import decode_output, generate_output, load_model_for_evaluation, prepare_inputs
from benchmarks.result_utils import dump_results_to_json

# ============================================================
# Main experiment
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Experiment configuration
    # --------------------------------------------------------

    experiment_name = "initial_trial"

    notes = (
        "Baseline deterministic generation benchmark."
    )

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    messages = [
        [
            {
                "role": "user",
                "content": "Who are you?"
            }
        ],
        [
            {
                "role": "user",
                "content": "What is PyTorch?"
            }
        ],
        [
            {
                "role": "user",
                "content": "Explain GPUs briefly."
            }
        ],
        [
            {
                "role": "user",
                "content": "What is a transformer?"
            }
        ],
    ]

    dtype = torch.float32

    max_new_tokens = 50

    repetition_penalty = 1.3

    use_cache = True

    warmup_runs = 5

    measurement_runs = 10

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Using device:", device)

    # --------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------

    validate_benchmark_config(
        model_name=model_name,
        messages=messages,
        dtype=dtype,
        device=device,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        warmup_runs=warmup_runs,
        measurement_runs=measurement_runs,
    )

    # --------------------------------------------------------
    # Load model and tokenizer
    # --------------------------------------------------------

    model, tokenizer = load_model_for_evaluation(
        model_name,
        dtype,
        device,
    )

    print(
        f"Model memory: "
        f"{get_model_memory_mb(model):.2f} MB"
    )

    # --------------------------------------------------------
    # Prepare input batch
    # --------------------------------------------------------

    inputs = prepare_inputs(
        tokenizer,
        messages,
        device,
    )

    # --------------------------------------------------------
    # Sanity-check generation
    # --------------------------------------------------------

    outputs = generate_output(
        model,
        tokenizer,
        inputs,
        max_new_tokens,
        repetition_penalty,
        use_cache,
    )

    responses = decode_output(
        tokenizer,
        inputs,
        outputs,
    )

    for index, response in enumerate(responses):
        print(f"\nResponse {index + 1}:")
        print(response)

    # --------------------------------------------------------
    # Benchmark
    # --------------------------------------------------------

    timed_metrics = benchmark_generation(
        model=model,
        tokenizer=tokenizer,
        inputs=inputs,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        warmup_runs=warmup_runs,
        measurement_runs=measurement_runs,
        use_cache=use_cache,
    )

    for metrics in timed_metrics:
        print(f"\nRun {metrics['run']}:")
        print(metrics)

    # --------------------------------------------------------
    # Generate Summarized Metrics Report
    # --------------------------------------------------------

    summary = summarize_timed_metrics(
        timed_metrics
    )

    print("\nSummary:")
    print(summary)

    # --------------------------------------------------------
    # Save Experiment Details and Results to JSON
    # --------------------------------------------------------

    dump_results_to_json(
        experiment_name=experiment_name,
        model=model,
        tokenizer=tokenizer,
        inputs=inputs,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        notes=notes,
        warmup_runs=warmup_runs,
        measurement_runs=measurement_runs,
        timed_metrics=timed_metrics,
        summary=summary,
        use_cache=use_cache,
    )