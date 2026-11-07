import re


TASK_PROPMT = {
    'densecap': [
        dict(
            instruction='Given the 3D scene, describe the object.',
            answer='{caption}',
        ),
        dict(
            instruction='Describe the object in the given 3D scene.',
            answer='{caption}',
        ),
        dict(
            instruction='Given the 3D scene, localize and describe the object.',
            answer='the object is localized at {locations}, {caption}',
        ),
        dict(
            instruction='Localize and describe the object in the given 3D scene.',
            answer='the object is localized at {locations}, {caption}',
        ),
        dict(
            instruction='Given the 3D scene, describe the object first, then localize it.',
            answer='{caption}. It is localized at {locations}',
        ),
        dict(
            instruction='Describe then localize the object from the 3D scene.',
            answer='{caption}. It is localized at {locations}',
        ),
    ],
    'ov-det': [
        dict(
            instruction='What is this object?',
            answer='the {category} is localized at {locations}, {caption}',
        ),
    ],
    'qa': [
        dict(
            instruction='Given the 3D scene, answer the question: "{question}"',
            answer='{answer}',
        ),
        dict(
            instruction='Answer this question according to the given 3D scene: "{question}"',
            answer='{answer}',
        ),
        dict(
            instruction='Answer the question: "{question}" with the related object locations in the input 3D scene.',
            answer='the answer is: {answer}, and the related objects are localized at {locations}',
        ),
        dict(
            instruction='Given the 3D scene, localize all the related objects first, then answer the question: "{question}"',
            answer='the related objects are localized at {locations}, the answer is: {answer}',
        ),
    ],
    # SQA3D does not annotate question-related object IDs, so it cannot use
    # ScanQA's answer-and-localize auxiliary targets.
    'sqa3d': [
        dict(
            instruction='Given the 3D scene, answer the question: "{question}"',
            answer='{answer}',
        ),
        dict(
            instruction='Answer this question according to the given 3D scene: "{question}"',
            answer='{answer}',
        ),
        dict(
            instruction='Based on the given 3D scene, answer the question: "{question}"',
            answer='{answer}',
        ),
        dict(
            instruction='Given the 3D scene, what is the answer to: "{question}"',
            answer='{answer}',
        ),
    ],
}

BOX_FORMAT = '<obj>{}, {}, {}, {}, {}, {}</obj>'

def configure_llm_tokenizer(tokenizer):
    """Apply the shared Qwen2.5/Qwen3 ChatML tokenization protocol."""
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "P2SP requires an instruction-tuned Qwen tokenizer with a chat "
            "template; a base-only checkpoint is not supported."
        )
    if tokenizer.eos_token_id is None:
        raise ValueError("The Qwen tokenizer must define an EOS token.")
    tokenizer.add_bos_token = False
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    return tokenizer


def _instruction_messages(instruction: str) -> list:
    """Convert legacy ``### human/assistant`` turns to ChatML messages."""
    instruction = instruction.strip()
    matches = list(re.finditer(
        r'###\s*(human|assistant)\s*:', instruction, flags=re.IGNORECASE
    ))
    if not matches:
        return [{"role": "user", "content": instruction}]

    messages = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(instruction)
        content = instruction[start:end].strip()
        if content:
            role = "user" if match.group(1).lower() == "human" else "assistant"
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] += " " + content
            else:
                messages.append({"role": role, "content": content})
    return messages


def build_instruction_text(tokenizer, instruction: str) -> str:
    """Format a user turn and append the assistant generation prompt."""
    configure_llm_tokenizer(tokenizer)
    return tokenizer.apply_chat_template(
        _instruction_messages(instruction),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def build_instruction_response_text(tokenizer, instruction: str, response: str) -> str:
    """Format a user turn together with its supervised assistant response."""
    configure_llm_tokenizer(tokenizer)
    messages = _instruction_messages(instruction)
    response = re.sub(
        r'###\s*(?:human|assistant)\s*:', ' ', response, flags=re.IGNORECASE
    ).strip()
    return tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": response}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
