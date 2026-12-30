# ASR notebooks

| I have | Start here | First run |
| --- | --- | --- |
| Several English transcripts of one utterance | [English BERT rescoring](english_bert_rescoring.ipynb) | Saved scores, no model download |
| A short Mandarin recording | [XLSR and Chinese GPT](xlsr_gpt.ipynb) | About 1.77 GB for the two models |

Run the notebooks from the repository root so the `examples` files are
available. Both paths support CPU. Neither requires microphone access.

[Input examples](examples) · [Rescoring](rescore.py) · [Tests](test_rescore.py)

## Compare English candidates offline

With just Python, validate the [input rows](examples/candidates.jsonl)
and repeat the example ranking using [saved BERT scores](examples/bert-scores.json).

```sh
python rescore.py examples/candidates.jsonl --check
python rescore.py examples/candidates.jsonl --replay examples/bert-scores.json --weight 0.2
```

The first command prints `3 utterances, 6 candidates`. The second writes
one JSON line per utterance to stdout, including every input score,
BERT score and combined score.

| ID | Acoustic winner | After rescoring |
| --- | --- | --- |
| light | please turn on the knight | please turn on the light |
| see | i would like to sea you | i would like to see you |
| library | the library opens at nine | the library opens at nine |

These are invented ASR alternatives and acoustic scores. Only the BERT
scores are model outputs. Changing the weight to zero restores all three
acoustic winners. Replay rejects edits to the words or their order.

### Score your own candidates

Export at least two distinct candidate texts per utterance as UTF-8 JSONL.
Supply **higher-is-better** acoustic scores on a comparable scale within
each row. A single transcript cannot be improved by ranking it alone.

```json
{"id":"a","candidates":[{"text":"we flew home","asr_score":-0.5},{"text":"we flu home","asr_score":-0.7}]}
```

Download the tokenizer, config and `model.safetensors` for
[bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)
into one folder. The model file is about 440 MB. To reproduce the example
from weights, run the following, then substitute your own JSONL.

```sh
python -m pip install torch transformers
python rescore.py examples/candidates.jsonl --model ./bert-base-uncased --weight 0.2
```

The scoring script reads local files only. Each nonspecial WordPiece is
masked in turn. Its log probability under BERT is averaged with the other
positions, following [masked language model scoring](https://aclanthology.org/2020.acl-main.240/).
The combined score is `asr_score + weight * mean_log_score`.
Choose a weight on held-out data and compare word error rate on a
separate test set. Small numerical differences are possible across
machines and batch sizes. Unknown tokens and inputs longer than the
model context are rejected.

[Wav2Vec2 Base 960h](https://huggingface.co/facebook/wav2vec2-base-960h/raw/main/config.json)
has 32 CTC output classes.
[BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased/raw/main/config.json)
has 30,522 token IDs. Decode CTC alternatives to text first. Multiplying
these logits directly would mix unrelated IDs and time axes.

## Chinese audio example

```sh
python -m pip install "torch>=2.6" "transformers>=4.46,<6" huggingface_hub scipy soundfile jupyter
```

The Chinese notebook checks the ID-to-token mapping for all 21,128 entries
before applying the original frame-level language model adjustment.
The checkpoints are pinned in the notebook. Set `TW_ASR_MODEL` and
`TW_GPT_MODEL` to local folders to run offline. They must include
the original `vocab.json` and `vocab.txt` respectively. Set `clip` to a
local file. The notebook uses the input sample rate and mixes channels
before resampling. Optional recording requires Colab, FFmpeg and
`ffmpeg-python`.

The bundled [eSpeak greeting](https://github.com/voidful/wav2vec2-xlsr-multilingual-56/tree/main/examples)
says 早安你好. In a CPU run, CTC produced 早安離考 and the adjusted output
was 早安離開. Both missed the end of the greeting. A language model can
also introduce errors. Compare both outputs on recordings you care about.

Run the offline ranking tests with `python -m unittest`.
