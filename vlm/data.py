import torch
from pathlib import Path
from PIL import Image

from .inference import prepare_inputs, VALID_LABELS


def prepare_training_example(processor, root, sample):

    # Verify that this is a valid training sample
    assert sample["split"] == "train"
    assert sample["target"] in VALID_LABELS

    # Load the RF constellation image
    with Image.open(Path(root) / sample["image_path"]) as img:
        image = img.convert("RGB")

    # Create a supervised conversation
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": sample["instruction"]}
            ]
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": sample["target"]}
            ]
        }
    ]

    # Format the full conversation
    training_prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=False
    )

    # Convert the full conversation into tensors
    training_inputs = processor(
        text=training_prompt,
        images=[image],
        return_tensors="pt"
    )

    # Prepare the input without the correct answer
    prompt_inputs = prepare_inputs(
        processor,
        image,
        sample["instruction"]
    )

    prompt_length = prompt_inputs["input_ids"].shape[1]

    # Verify token alignment
    assert torch.equal(
        training_inputs["input_ids"][:, :prompt_length],
        prompt_inputs["input_ids"]
    ), "Prompt token alignment failed"

    # Create labels
    labels = training_inputs["input_ids"].clone()

    # Ignore prompt tokens during loss calculation
    labels[:, :prompt_length] = -100

    # Ignore padding tokens
    labels[training_inputs["attention_mask"] == 0] = -100

    training_inputs["labels"] = labels

    return training_inputs