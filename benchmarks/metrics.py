import statistics
import time
from benchmarks.benchmark_utils import get_peak_memory_mb, reset_peak_memory, synchronize
from benchmarks.model_utils import generate_output

# ============================================================
# Metrics
# ============================================================


def count_generated_tokens(generated_tokens, eos_token_id):
    """
    Counts generated tokens for each sequence.

    If EOS occurs before the maximum generation length, tokens
    through and including the first EOS are counted. Padding after
    EOS is not counted.
    """

    counts = []

    for sequence in generated_tokens:
        if eos_token_id is None:
            count = sequence.numel()

        else:
            eos_positions = (
                sequence == eos_token_id
            ).nonzero(as_tuple=False)

            if eos_positions.numel() > 0:
                count = int(eos_positions[0].item()) + 1
            else:
                count = sequence.numel()

        counts.append(count)

    return counts


def get_metrics(
    tokenizer,
    inputs,
    outputs,
    start_time,
    end_time,
    peak_memory_mb,
):
    input_width = inputs["input_ids"].shape[1]

    total_generation_time = end_time - start_time

    if total_generation_time <= 0:
        raise RuntimeError(
            f"Invalid generation duration: {total_generation_time}"
        )

    generated_tokens = outputs[:, input_width:]

    generated_tokens_per_sequence = count_generated_tokens(
        generated_tokens,
        tokenizer.eos_token_id,
    )

    total_generated_tokens = sum(
        generated_tokens_per_sequence
    )

    if total_generated_tokens <= 0:
        raise RuntimeError("No generated tokens were counted.")

    # Includes padded output positions generated while other batch
    # members are still active.
    total_generated_positions = generated_tokens.numel()

    tokens_per_second = (
        total_generated_tokens / total_generation_time
    )

    ms_per_token = (
        total_generation_time / total_generated_tokens
    ) * 1000

    return {
        "generation_time_s": total_generation_time,
        "generated_tokens_per_sequence":
            generated_tokens_per_sequence,
        "total_generated_tokens": total_generated_tokens,
        "total_generated_positions":
            total_generated_positions,
        "tokens_per_second": tokens_per_second,
        "ms_per_token": ms_per_token,
        "peak_memory_allocated_mb": peak_memory_mb,
    }

def benchmark_generation(
    model,
    tokenizer,
    inputs,
    max_new_tokens,
    repetition_penalty,
    warmup_runs=5,
    measurement_runs=10,
    use_cache=True,
):
    device = model.device

    print(f"\nRunning {warmup_runs} warm-up runs...")

    for _ in range(warmup_runs):
        generate_output(
            model,
            tokenizer,
            inputs,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            use_cache=use_cache,
        )

    # Make sure warm-up work is complete before measurements start.
    synchronize(device)

    measurements = []

    print(f"Running {measurement_runs} measured runs...\n")

    for run_index in range(measurement_runs):

        reset_peak_memory(device)

        synchronize(device)

        start_time = time.perf_counter()

        outputs = generate_output(
            model,
            tokenizer,
            inputs,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            use_cache=use_cache,
        )

        synchronize(device)

        end_time = time.perf_counter()

        peak_memory_mb = get_peak_memory_mb(device)

        metrics = get_metrics(
            tokenizer,
            inputs,
            outputs,
            start_time,
            end_time,
            peak_memory_mb,
        )

        metrics["run"] = run_index + 1

        measurements.append(metrics)

    if len(measurements) != measurement_runs:
        raise RuntimeError(
            f"Expected {measurement_runs} measurements, "
            f"but collected {len(measurements)}."
        )

    return measurements


# ============================================================
# Summary statistics
# ============================================================

def summarize_timed_metrics(measurements):
    if not measurements:
        raise ValueError(
            "Cannot summarize an empty measurement list."
        )

    generation_times = [
        measurement["generation_time_s"]
        for measurement in measurements
    ]

    throughputs = [
        measurement["tokens_per_second"]
        for measurement in measurements
    ]

    times_per_token = [
        measurement["ms_per_token"]
        for measurement in measurements
    ]

    peak_memories = [
        measurement["peak_memory_allocated_mb"]
        for measurement in measurements
        if measurement["peak_memory_allocated_mb"] is not None
    ]

    # stdev requires at least two observations.
    if len(measurements) > 1:
        generation_time_std = statistics.stdev(
            generation_times
        )
        throughput_std = statistics.stdev(throughputs)
        ms_per_token_std = statistics.stdev(times_per_token)

        peak_memory_std = (
            statistics.stdev(peak_memories)
            if len(peak_memories) > 1
            else None
        )

    else:
        generation_time_std = None
        throughput_std = None
        ms_per_token_std = None
        peak_memory_std = None

    return {
        "generation_time_mean_s":
            statistics.mean(generation_times),

        "generation_time_std_s":
            generation_time_std,

        "tokens_per_second_mean":
            statistics.mean(throughputs),

        "tokens_per_second_std":
            throughput_std,

        "ms_per_token_mean":
            statistics.mean(times_per_token),

        "ms_per_token_std":
            ms_per_token_std,

        "peak_memory_allocated_mean_mb":
            (
                statistics.mean(peak_memories)
                if peak_memories
                else None
            ),

        "peak_memory_allocated_std_mb":
            peak_memory_std,
    }