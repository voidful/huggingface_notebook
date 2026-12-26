"""Rerank English ASR text alternatives with a local masked language model."""

import argparse
import json
import math
from pathlib import Path


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_candidates(path):
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as f:
        for line, text in enumerate(f, 1):
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line}: invalid JSON") from exc
            key = row.get("id") if isinstance(row, dict) else None
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"line {line}: expected a unique, nonempty string id")
            seen.add(key)
            candidates = row.get("candidates")
            if not isinstance(candidates, list) or len(candidates) < 2:
                raise ValueError(f"line {line}: supply at least two ASR candidates for {key}")
            texts = set()
            for i, c in enumerate(candidates, 1):
                if (not isinstance(c, dict) or not isinstance(c.get("text"), str)
                        or not c["text"].strip() or not number(c.get("asr_score"))):
                    raise ValueError(f"line {line}, candidate {i}: expected text and finite asr_score")
                if c["text"].strip() in texts:
                    raise ValueError(f"line {line}, candidate {i}: duplicate text")
                texts.add(c["text"].strip())
            yield row
    if not seen:
        raise ValueError("empty input")


def rank_candidates(candidates, scores, weight):
    if not number(weight) or weight < 0:
        raise ValueError("weight must be finite and nonnegative")
    if len(scores) != len(candidates) or not all(map(number, scores)):
        raise ValueError("expected one finite mean log score per candidate")
    ranked = []
    for c, score in zip(candidates, scores):
        total = c["asr_score"] + weight * score
        if not math.isfinite(total):
            raise ValueError("combined score overflowed")
        ranked.append(dict(text=c["text"], asr_score=c["asr_score"],
                           mean_log_score=score, combined=total))
    return sorted(ranked, key=lambda c: c["combined"], reverse=True)


def score_text(text, tokenizer, model, batch_size=8):
    """Mean log probability of the observed WordPieces, masked one at a time."""
    import torch

    encoded = tokenizer(text, return_tensors="pt", return_special_tokens_mask=True,
                        truncation=False)
    special = encoded.pop("special_tokens_mask")[0].bool()
    ids = encoded["input_ids"][0]
    if len(ids) > model.config.max_position_embeddings:
        raise ValueError("candidate exceeds the model context, split the utterance first")
    if tokenizer.mask_token_id is None:
        raise ValueError("a masked-language-model tokenizer is required")
    if set(ids[~special].tolist()).intersection(tokenizer.all_special_ids):
        raise ValueError("candidate includes an unknown or reserved token")
    positions = torch.where(~special)[0]
    if not len(positions) or batch_size < 1:
        raise ValueError("expected at least one token and a positive batch size")
    scores = []
    with torch.inference_mode():
        for cols in positions.split(batch_size):
            rows = torch.arange(len(cols))
            batch = {k: v.repeat(len(cols), 1) for k, v in encoded.items()}
            batch["input_ids"][rows, cols] = tokenizer.mask_token_id
            logits = model(**batch).logits[rows, cols]
            values = logits.log_softmax(dim=-1)[rows, ids[cols]]
            scores.extend(values.tolist())
    return math.fsum(scores) / len(scores)


def load_scorer(directory):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if not directory.is_dir():
        raise ValueError("--model must point to a local checkpoint directory")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(directory, local_files_only=True).eval()
    if len(tokenizer) > model.config.vocab_size or tokenizer.mask_token_id is None:
        raise ValueError("load matching masked language model weights and tokenizer")
    return lambda text: score_text(text, tokenizer, model)


def rerank(rows, weight, scorer=None, replay=None):
    for row in rows:
        key, candidates = row["id"], row["candidates"]
        texts = [c["text"] for c in candidates]
        if scorer is not None:
            scores = [scorer(text) for text in texts]
        else:
            cached = replay.get(key) if isinstance(replay, dict) else None
            if not isinstance(cached, dict) or cached.get("texts") != texts:
                raise ValueError(f"{key}: replay requires the same candidate texts in order")
            scores = cached.get("scores")
            if not isinstance(scores, list):
                raise ValueError(f"{key}: no saved scores")
        baseline = max(candidates, key=lambda c: c["asr_score"])
        ranked = rank_candidates(candidates, scores, weight)
        yield dict(id=key, baseline=baseline["text"], selected=ranked[0]["text"], ranked=ranked)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="one utterance per JSON line")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate the candidate lists only")
    mode.add_argument("--model", type=Path, help="local BERT masked LM with its tokenizer")
    mode.add_argument("--replay", type=Path, help="reuse matching text scores offline")
    p.add_argument("--weight", type=float, default=0.2, help="LM weight, 0 preserves the ASR ranking")
    args = p.parse_args(argv)
    try:
        if not number(args.weight) or args.weight < 0:
            p.error("--weight must be finite and nonnegative")
        rows = list(read_candidates(args.input))
        if args.check:
            print(f"{len(rows)} utterances, {sum(len(r['candidates']) for r in rows)} candidates")
            return
        scorer = load_scorer(args.model) if args.model else None
        replay = json.loads(args.replay.read_text(encoding="utf-8")) if args.replay else None
        for result in rerank(rows, args.weight, scorer=scorer, replay=replay):
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (ImportError, OSError, ValueError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
