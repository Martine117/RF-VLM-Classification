
import torch

VALID_LABELS = ("BPSK", "QPSK", "16-QAM")

def configure_processor(processor):
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": 512}
    return processor


def prepare_inputs(processor, image, instruction):

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": instruction}
            ]
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False
    )

    return processor(
        text=prompt,
        images=[image.convert("RGB")],
        return_tensors="pt"
    )


def predict(model, processor, image, instruction):

    model.eval()
    device = next(model.parameters()).device

    inputs = prepare_inputs(
        processor, image, instruction
    ).to(device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            num_beams=1
        )

    new_tokens = generated_ids[:, inputs["input_ids"].shape[1]:]

    return processor.batch_decode(
        new_tokens,
        skip_special_tokens=True
    )[0]


def extract_label(response):
    label = response.strip().upper()

    return label if label in VALID_LABELS else "INVALID"
