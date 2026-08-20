import torch

# ============================================================
# Validation
# ============================================================

def validate_benchmark_config(
    model_name,
    messages,
    dtype,
    device,
    max_new_tokens,
    repetition_penalty,
    warmup_runs,
    measurement_runs,
):
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    if not isinstance(messages, list) or len(messages) == 0:
        raise ValueError("messages must contain at least one conversation.")

    for conversation_index, conversation in enumerate(messages):
        if not isinstance(conversation, list) or len(conversation) == 0:
            raise ValueError(
                f"Conversation {conversation_index} must be a non-empty list."
            )

        for message_index, message in enumerate(conversation):
            if not isinstance(message, dict):
                raise TypeError(
                    f"Message {message_index} in conversation "
                    f"{conversation_index} must be a dictionary."
                )

            if "role" not in message or "content" not in message:
                raise ValueError(
                    f"Message {message_index} in conversation "
                    f"{conversation_index} must contain 'role' and 'content'."
                )

            if not isinstance(message["role"], str):
                raise TypeError("'role' must be a string.")

            if not isinstance(message["content"], str):
                raise TypeError("'content' must be a string.")

    supported_dtypes = {
        torch.float32,
        torch.float16,
        torch.bfloat16,
    }

    if dtype not in supported_dtypes:
        raise ValueError(
            "dtype must be torch.float32, torch.float16, or torch.bfloat16."
        )

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device was requested but torch.cuda.is_available() is False."
        )

    if (
        device.type == "cuda"
        and dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "BF16 was requested, but this CUDA GPU does not support BF16."
        )

    if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer.")

    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be greater than 0.")

    if not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise ValueError("warmup_runs must be a non-negative integer.")

    if not isinstance(measurement_runs, int) or measurement_runs <= 0:
        raise ValueError("measurement_runs must be a positive integer.")


# ============================================================
# Device / memory helpers
# ============================================================

def synchronize(device):
    """
    CUDA work is asynchronous relative to the CPU, so timed CUDA
    regions must be synchronized before reading the CPU timer.
    """

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_memory_mb(device):
    if device.type != "cuda":
        return None

    return (
        torch.cuda.max_memory_allocated(device)
        / (1024 ** 2)
    )


def get_model_memory_mb(model):
    """
    Approximate memory occupied by model parameters and registered buffers.
    """

    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )

    buffer_bytes = sum(
        buffer.numel() * buffer.element_size()
        for buffer in model.buffers()
    )

    return (parameter_bytes + buffer_bytes) / (1024 ** 2)