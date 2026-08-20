import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================
# Model setup
# ============================================================

def load_model_for_evaluation(model_name, dtype, device):
    """
    Loads the tokenizer and model, moves the model to the requested
    device, and places it in evaluation mode.
    """

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Decoder-only models should use left padding for batched generation.
        tokenizer.padding_side = "left"

        # Some causal LMs do not define a dedicated padding token.
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError(
                    "Tokenizer defines neither a pad token nor an EOS token."
                )

            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
        )

        model = model.to(device)
        model.eval()

    except Exception as exc:
        raise RuntimeError(
            f"Failed to load '{model_name}' on {device} with dtype {dtype}."
        ) from exc

    if model.device.type != device.type:
        raise RuntimeError(
            f"Model placement failed. Expected {device}, "
            f"but model is on {model.device}."
        )

    return model, tokenizer


# ============================================================
# Input preparation
# ============================================================

def prepare_inputs(tokenizer, messages, device):
    """
    Converts each independent conversation into its chat-template
    representation and tokenizes the conversations as one batch.
    """

    texts = []

    for conversation in messages:
        text = tokenizer.apply_chat_template(
            conversation=conversation,
            tokenize=False,
            add_generation_prompt=True,
        )

        texts.append(text)

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
    )

    if "input_ids" not in inputs:
        raise RuntimeError("Tokenizer did not return input_ids.")

    if "attention_mask" not in inputs:
        raise RuntimeError("Tokenizer did not return an attention_mask.")

    if inputs["input_ids"].ndim != 2:
        raise RuntimeError(
            f"Expected 2D input_ids, got shape "
            f"{inputs['input_ids'].shape}."
        )

    if inputs["input_ids"].shape[0] == 0:
        raise RuntimeError("Tokenizer produced an empty batch.")

    print("Input shape:", inputs["input_ids"].shape)
    print("Input dtype:", inputs["input_ids"].dtype)
    print("Input device before transfer:", inputs["input_ids"].device)
    print("Target device:", device)

    inputs = inputs.to(device)

    if inputs["input_ids"].device.type != device.type:
        raise RuntimeError(
            f"Input placement failed. Expected {device}, "
            f"got {inputs['input_ids'].device}."
        )

    return inputs


# ============================================================
# Generation
# ============================================================

def generate_output(
    model,
    tokenizer,
    inputs,
    max_new_tokens,
    repetition_penalty,
    use_cache=True,
):
    """
    Runs deterministic greedy generation.
    """

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=repetition_penalty,
            use_cache=use_cache,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    if outputs.ndim != 2:
        raise RuntimeError(
            f"Expected 2D generation output, got shape {outputs.shape}."
        )

    if outputs.shape[0] != inputs["input_ids"].shape[0]:
        raise RuntimeError(
            "Output batch size does not match input batch size."
        )

    if outputs.shape[1] <= inputs["input_ids"].shape[1]:
        raise RuntimeError(
            "Generation produced no new token positions."
        )

    return outputs


# ============================================================
# Output decoding
# ============================================================

def decode_output(tokenizer, inputs, outputs):
    """
    Removes the padded input portion from every batch member
    and decodes only newly generated output.
    """

    input_width = inputs["input_ids"].shape[1]

    generated_tokens = outputs[:, input_width:]

    return tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True,
    )
