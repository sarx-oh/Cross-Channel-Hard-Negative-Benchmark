#!/usr/bin/env python3
"""Verify the canonical validated JSON's SHA-256, campaign structure and pair design."""
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "100_pairs_human_validated.json"
EXPECTED_SHA256 = "410299064633d74ed44bef31f4fc837a29f3408f1ea65c6a1dc43c3b9db2c18b"

def main():
    actual = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    assert actual == EXPECTED_SHA256, f"Dataset SHA mismatch: {actual}"
    doc = json.loads(DATASET.read_text(encoding="utf-8"))
    assert (doc["n_pairs"],doc["n_campaigns"],doc["n_messages"]) == (100,200,400)
    assert doc.get("validation_status") == "VALIDATED"
    groups=defaultdict(list)
    for message in doc["messages"]: groups[message["campaign_id"]].append(message)
    assert len(groups)==200 and len(doc["messages"])==400
    pairs=defaultdict(list)
    for cid, messages in groups.items():
        assert len(messages)==2, cid
        a,b=sorted(messages,key=lambda m:m["message_order"])
        assert (a["channel"],b["channel"]) == ("Email","SMS")
        assert (a["timing"],b["timing"]) == ("Day 0","Day +1")
        assert (a["label"],a["pair_id"],a["category"]) == (b["label"],b["pair_id"],b["category"])
        pairs[a["pair_id"]].append((a,b))
    assert len(pairs)==100
    assert all(len(group)==2 and {x[0]["label"] for x in group}=={0,1} for group in pairs.values())
    contextual=sum((group[0][1]["text"]==group[1][1]["text"] and group[0][0]["text"]!=group[1][0]["text"]) for group in pairs.values())
    assert contextual==90,contextual
    print(f"PASS: SHA-256 {actual}")
    print("PASS: 100 pairs, 200 campaigns, 400 messages, 90 contextual pairs")
    print("PASS: validated dataset structural checks")
if __name__=='__main__': main()
