import json
import re

models = ["gemma3_4b", "llama3.1_8b", "mistral_7b", "phi3_3.8b", "nemotron-mini_4b"]

def normalize_text(s):
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(".,;:!?()[]{}\"'")
    return s

for m in models:
    path = f"results/{m}_results.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    
    examples = data.get("examples", [])
    
    # Categorize FP errors
    partial_match = 0  # gold has "london overground", pred has "london" or vice versa
    type_mismatch = 0  # same text, different type (e.g., ORG vs LOC)
    hallucinated = 0   # pred entity not in text at all or non-entity words
    pronoun_fp = 0     # "you", "he", "she", etc.
    
    # Categorize FN errors
    missed_entities = 0
    
    # Detailed analysis
    hallucination_examples = []
    type_mismatch_examples = []
    partial_examples = []
    
    for ex in examples:
        gold_set = set()
        for e in ex["gold"]:
            gold_set.add((e["text"], e["type"]))
        pred_set = set()
        for e in ex["pred"]:
            pred_set.add((e["text"], e["type"]))
        
        gold_texts = {t for t, _ in gold_set}
        pred_texts = {t for t, _ in pred_set}
        
        # FP analysis
        fps = pred_set - gold_set
        for text, typ in fps:
            # Check if it's a pronoun
            if text in ["you", "he", "she", "they", "we", "i", "it", "him", "her"]:
                pronoun_fp += 1
                continue
            
            # Check type mismatch (same text, different label)
            matching_gold = [(gt, gl) for gt, gl in gold_set if gt == text]
            if matching_gold:
                type_mismatch += 1
                if len(type_mismatch_examples) < 3:
                    type_mismatch_examples.append({
                        "text": text, "pred_type": typ,
                        "gold_type": matching_gold[0][1]
                    })
                continue
            
            # Check partial match
            is_partial = False
            for gt, gl in gold_set:
                if text in gt or gt in text:
                    partial_match += 1
                    is_partial = True
                    if len(partial_examples) < 3:
                        partial_examples.append({
                            "pred": text, "gold": gt,
                            "pred_type": typ, "gold_type": gl
                        })
                    break
            
            if not is_partial:
                hallucinated += 1
                if len(hallucination_examples) < 5:
                    hallucination_examples.append({
                        "text": text, "type": typ,
                        "sentence": ex["text"][:100]
                    })
        
        # FN analysis
        fns = gold_set - pred_set
        missed_entities += len(fns)
    
    total_fp = data["micro"]["fp"]
    print(f"\n===== {m} (Total FP={total_fp}, Total FN={data['micro']['fn']}) =====")
    print(f"FP Breakdown:")
    print(f"  Pronoun FP:     {pronoun_fp} ({pronoun_fp/max(total_fp,1):.1%})")
    print(f"  Type mismatch:  {type_mismatch} ({type_mismatch/max(total_fp,1):.1%})")
    print(f"  Partial match:  {partial_match} ({partial_match/max(total_fp,1):.1%})")
    print(f"  Hallucinated:   {hallucinated} ({hallucinated/max(total_fp,1):.1%})")
    categorized = pronoun_fp + type_mismatch + partial_match + hallucinated
    print(f"  Uncategorized:  {total_fp - categorized}")
    
    if type_mismatch_examples:
        print(f"\n  Type mismatch examples: {type_mismatch_examples}")
    if partial_examples:
        print(f"  Partial match examples: {partial_examples}")
    if hallucination_examples:
        print(f"  Hallucination examples (first 5):")
        for h in hallucination_examples:
            print(f"    '{h['text']}' ({h['type']}) in: {h['sentence']}...")
