"""Turn JSONL conversations into causal windows with assistant-only targets."""

import json


def read_rows(path):
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number} must be a JSON object")
                yield row


def windows(row, tokenizer, max_length):
    """Yield (token IDs, target positions) for each assistant response chunk.

    Accepted rows are {"prompt": ..., "response": ...} or {"messages":
    [{"role": "user"|"assistant", "content": ...}, ...]}. The latter keeps
    prior dialogue as context and indexes every assistant turn.
    """
    if "messages" in row:
        messages = row["messages"]
    else:
        messages = [{"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row["response"]}]
    pieces, spans, cursor = [], [], 0
    for turn, message in enumerate(messages):
        role, content = message.get("role", ""), message.get("content", "")
        if not isinstance(content, str) or not content:
            continue
        prefix = "" if ((turn == 0 and role == "user") or
                        (turn == 1 and role == "assistant")) else f"\n\n{role.title()}: "
        pieces.extend((prefix, content))
        cursor += len(prefix)
        start = cursor
        cursor += len(content)
        if role.lower() == "assistant":
            spans.append((start, cursor))
    encoded = tokenizer("".join(pieces), add_special_tokens=True,
                        return_offsets_mapping=True, truncation=False)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    for start, end in spans:
        targets = [i for i, (lo, hi) in enumerate(offsets)
                   if hi > lo and lo >= start and hi <= end]
        # Half-window response chunks retain context for long assistant turns.
        for offset in range(0, len(targets), max(1, max_length // 2)):
            chunk = targets[offset:offset + max(1, max_length // 2)]
            stop = chunk[-1] + 1
            begin = max(0, stop - max_length)
            local = [i - begin for i in chunk if i > begin]
            if local:
                yield ids[begin:stop], local
