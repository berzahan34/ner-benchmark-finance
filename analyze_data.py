import json
import re

# Load test data
samples = []
with open("data/test.jsonl", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        messages = obj.get("messages", [])
        user_content = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        assistant_content = next((m.get("content", "") for m in messages if m.get("role") == "assistant"), "{}")
        
        text_match = re.search(r"Text:\s*(.+)$", user_content, re.DOTALL)
        text = text_match.group(1).strip() if text_match else user_content.strip()
        
        try:
            gold = json.loads(assistant_content).get("entities", [])
        except:
            gold = []
        
        samples.append({"text": text, "gold": gold})

print(f"Total samples: {len(samples)}")

# Count entity distribution
empty = sum(1 for s in samples if len(s["gold"]) == 0)
print(f"Empty entity samples: {empty}/{len(samples)} ({empty/len(samples):.1%})")

# Entity type distribution
type_counts = {"PER": 0, "ORG": 0, "LOC": 0}
total_entities = 0
for s in samples:
    for e in s["gold"]:
        typ = e.get("type", "").upper()
        if typ in type_counts:
            type_counts[typ] += 1
        total_entities += 1

print(f"Total gold entities: {total_entities}")
print(f"Entity distribution: {type_counts}")
print(f"Avg entities per sample: {total_entities/len(samples):.2f}")
print(f"Avg entities per non-empty sample: {total_entities/(len(samples)-empty):.2f}" if (len(samples)-empty) > 0 else "")

# Text length stats
lengths = [len(s["text"]) for s in samples]
print(f"\nText length stats:")
print(f"  Min: {min(lengths)}, Max: {max(lengths)}, Avg: {sum(lengths)/len(lengths):.0f}")

# Show system prompt in the data
first = None
with open("data/test.jsonl", encoding="utf-8") as f:
    first = json.loads(f.readline())

print(f"\n--- First sample messages structure ---")
for msg in first.get("messages", []):
    role = msg.get("role", "")
    content = msg.get("content", "")[:300]
    print(f"  [{role}]: {content}")
