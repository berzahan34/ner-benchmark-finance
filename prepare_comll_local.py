import json
from pathlib import Path
import kagglehub

ALLOWED_TYPES = {"PER", "ORG", "LOC"}

SYSTEM_PROMPT = """You are a Named Entity Recognition system.

Extract only these entity types:
- PER: person names
- ORG: organizations, companies, institutions
- LOC: locations, countries, cities, regions

Return ONLY valid JSON.
Do not add explanation.
Do not use markdown.

Required format:
{"entities":[{"text":"entity text","type":"PER","start":0,"end":4}]}

If there are no entities, return exactly:
{"entities":[]}""".strip()


def detokenize_with_offsets(tokens):
    text = ""
    offsets = []

    no_space_before = {
        ".", ",", "!", "?", ";", ":", "%", ")", "]", "}",
        "'s", "n't", "'m", "'re", "'ve", "'d", "'ll"
    }

    for tok in tokens:
        tok = str(tok)

        if not text:
            start = 0
            text += tok
            end = len(text)
            offsets.append((start, end))
            continue

        if tok in no_space_before:
            start = len(text)
            text += tok
        else:
            start = len(text) + 1
            text += " " + tok

        end = len(text)
        offsets.append((start, end))

    return text, offsets


def parse_conll_file(path: Path):
    sentences = []
    tokens = []
    tags = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            if not line.strip():
                if tokens:
                    sentences.append((tokens, tags))
                    tokens, tags = [], []
                continue

            # DOCSTART satırlarını at
            if line.startswith("-DOCSTART-"):
                continue

            parts = line.split()

            # Çoğu CoNLL dosyasında ilk kolon token, son kolon NER etiketi
            token = parts[0]
            ner_tag = parts[-1]

            tokens.append(token)
            tags.append(ner_tag)

    if tokens:
        sentences.append((tokens, tags))

    return sentences


def extract_entities_from_iob(tokens, tags):
    text, offsets = detokenize_with_offsets(tokens)
    entities = []

    current_type = None
    current_start_token = None
    current_end_token = None

    def flush():
        nonlocal current_type, current_start_token, current_end_token

        if current_type in ALLOWED_TYPES and current_start_token is not None:
            start_char = offsets[current_start_token][0]
            end_char = offsets[current_end_token][1]
            entity_text = text[start_char:end_char]

            entities.append({
                "text": entity_text,
                "type": current_type,
                "start": start_char,
                "end": end_char,
            })

        current_type = None
        current_start_token = None
        current_end_token = None

    for i, raw_tag in enumerate(tags):
        tag = raw_tag.strip()

        if tag == "O":
            flush()
            continue

        if "-" not in tag:
            flush()
            continue

        prefix, ent_type = tag.split("-", 1)

        if ent_type == "MISC":
            flush()
            continue

        if prefix == "B":
            flush()
            current_type = ent_type
            current_start_token = i
            current_end_token = i

        elif prefix == "I":
            if current_type == ent_type and current_start_token is not None:
                current_end_token = i
            else:
                flush()
                current_type = ent_type
                current_start_token = i
                current_end_token = i
        else:
            flush()

    flush()
    return text, entities


def to_message_record(text, entities):
    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": f"Text:\n{text}\n\nJSON:"
            },
            {
                "role": "assistant",
                "content": json.dumps({"entities": entities}, ensure_ascii=False)
            }
        ]
    }


def convert_file(input_path: Path):
    rows = []
    sentences = parse_conll_file(input_path)

    for tokens, tags in sentences:
        text, entities = extract_entities_from_iob(tokens, tags)
        rows.append(to_message_record(text, entities))

    return rows


def save_jsonl(rows, output_path: Path):
    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    path = kagglehub.dataset_download("juliangarratt/conll2003-dataset")
    base = Path(path)

    print("Downloaded to:", base)
    print("\nFiles:")
    for p in base.rglob("*"):
        print(p)

    train_file = next(base.rglob("eng.train"))
    valid_file = next(base.rglob("eng.testa"))
    test_file = next(base.rglob("eng.testb"))

    print("\nUsing files:")
    print("train:", train_file)
    print("valid:", valid_file)
    print("test :", test_file)

    train_rows = convert_file(train_file)
    valid_rows = convert_file(valid_file)
    test_rows = convert_file(test_file)

    output_dir = Path("conll2003_converted")
    output_dir.mkdir(parents=True, exist_ok=True)

    save_jsonl(train_rows, output_dir / "train.jsonl")
    save_jsonl(valid_rows, output_dir / "valid.jsonl")
    save_jsonl(test_rows, output_dir / "test.jsonl")

    print("\nDone.")
    print("train:", len(train_rows))
    print("valid:", len(valid_rows))
    print("test :", len(test_rows))
    print("Output dir:", output_dir.resolve())

    print("\nSample row:")
    print(json.dumps(train_rows[0], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()