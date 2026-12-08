import json

models = ["gemma3_4b", "llama3.1_8b", "mistral_7b", "phi3_3.8b", "nemotron-mini_4b"]

for m in models:
    path = f"results/{m}_results.json"
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        
        examples = data.get("examples", [])
        ns = data["n_samples"]
        pf = data["parse_failures"]
        pfr = data["parse_failure_rate"]
        rf = data["request_failures"]
        rfr = data["request_failure_rate"]
        mf1 = data["micro"]["f1"]
        mp = data["micro"]["precision"]
        mr = data["micro"]["recall"]
        tp = data["micro"]["tp"]
        fp = data["micro"]["fp"]
        fn = data["micro"]["fn"]
        egc = data["empty_gold_count"]
        egcr = data["empty_gold_correct"]
        ea = data["empty_accuracy"]
        
        print(f"\n===== {m} =====")
        print(f"Total samples: {ns}")
        print(f"Parse failures: {pf} ({pfr:.2%})")
        print(f"Request failures: {rf} ({rfr:.2%})")
        print(f"Micro F1: {mf1:.4f}")
        print(f"Precision: {mp:.4f}, Recall: {mr:.4f}")
        print(f"TP: {tp}, FP: {fp}, FN: {fn}")
        print(f"Empty gold count: {egc}, Correct: {egcr}, Accuracy: {ea:.4f}")
        
        # Analyze false positive patterns
        total_fp_entities = 0
        fp_by_type = {"PER": 0, "ORG": 0, "LOC": 0, "OTHER": 0}
        
        # Count how many predictions per sample on average
        total_pred_count = 0
        total_gold_count = 0
        empty_gold_but_predicted = 0
        
        for ex in examples:
            gold_set = set()
            for e in ex["gold"]:
                gold_set.add((e["text"], e["type"]))
            pred_set = set()
            for e in ex["pred"]:
                pred_set.add((e["text"], e["type"]))
            
            total_pred_count += len(pred_set)
            total_gold_count += len(gold_set)
            
            # FP entities
            fps = pred_set - gold_set
            for text, typ in fps:
                if typ in fp_by_type:
                    fp_by_type[typ] += 1
                else:
                    fp_by_type["OTHER"] += 1
            
            # Empty gold but model predicted something
            if not gold_set and pred_set:
                empty_gold_but_predicted += 1
        
        avg_pred = total_pred_count / ns
        avg_gold = total_gold_count / ns
        print(f"Avg pred entities/sample: {avg_pred:.2f}")
        print(f"Avg gold entities/sample: {avg_gold:.2f}")
        print(f"Pred/Gold ratio: {avg_pred/avg_gold:.2f}" if avg_gold > 0 else "")
        print(f"Empty gold but predicted: {empty_gold_but_predicted}/{egc}")
        print(f"FP by type: {fp_by_type}")
        
        # Show 3 error examples
        print("\n--- Sample errors ---")
        shown = 0
        for ex in examples[:100]:
            gold_set = set()
            for e in ex["gold"]:
                gold_set.add((e["text"], e["type"]))
            pred_set = set()
            for e in ex["pred"]:
                pred_set.add((e["text"], e["type"]))
            
            if gold_set != pred_set and shown < 3:
                shown += 1
                print(f"  idx={ex['idx']}")
                print(f"  text: {ex['text'][:120]}...")
                print(f"  gold: {sorted(gold_set)}")
                print(f"  pred: {sorted(pred_set)}")
                raw = ex["raw_response"][:200].replace("\n", " ")
                print(f"  raw:  {raw}")
                print()
        
    except Exception as e:
        print(f"Error loading {m}: {e}")
