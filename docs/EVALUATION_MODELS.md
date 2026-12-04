# Model comparison on held-out employment contracts

Three held-out contracts (H08, H09, H11; 32 sections: 9 void, 3 unfair, 20 valid) from the
lawyer-annotated set described in `EVALUATION_CONTRACTS_HELDOUT_AFTER.md`, run through the
whole pipeline with five models offered in the app. Raw results:
`evaluation_contracts_model_<name>.json`; the GPT-4.1 mini numbers are the same three
contracts from `evaluation_contracts_heldout_after.json`.

Each run had a hard spending cap (`--max-usd`), because the account had about 9 USD left.
Three models reached their cap before finishing, so each model is compared with GPT-4.1 mini
**on the sections that model completed**. "Flagged" means likely invalid or questionable.

| Model | Sections completed | Void flagged | Unfair flagged | False alarms | Same sections, GPT-4.1 mini (void / unfair / false alarms) | USD per section |
|---|---|---|---|---|---|---|
| GPT-4.1 mini (default) | 32 of 32 | 6 of 9 | 2 of 3 | 2 of 20 | – | 0.019 |
| Claude Haiku 5.5 | 31 of 32 | 6 of 9 | 3 of 3 | 15 of 19 | 6 of 9 / 2 of 3 / 2 of 19 | 0.016 |
| Mistral Large 4 | 20 of 32 | 1 of 4 | 2 of 3 | 2 of 13 | 2 of 4 / 2 of 3 / 2 of 13 | 0.080 |
| Gemini 3.8 Flash | 20 of 32 | 2 of 4 | 1 of 3 | 4 of 13 | 2 of 4 / 2 of 3 / 2 of 13 | 0.090 |
| Claude Sonnet 5.5 | 19 of 32 | 1 of 3 | 2 of 3 | 8 of 13 | 1 of 3 / 2 of 3 / 2 of 13 | 0.215 |

## What it shows

- **No model did better than the default on these contracts.** None found more void
  sections on the sections it completed, and none had fewer false alarms.
- **The two Claude models flag far too much.** Haiku 5.5 flagged 15 of 19 valid sections and
  Sonnet 5.5 8 of 13. They find the same real problems as the default but lose the user's
  trust with false alarms. The prompts and rules were developed with GPT-4.1 mini; the other
  models were not tuned for.
- **Cost per section differs by a factor of ten.** Haiku is slightly cheaper than the default
  although it used twice the tokens; Sonnet costs about eleven times as much.
- **Mistral Large 4 does not run cleanly.** Ten sections failed with a provider error
  ("Assistant message must have either content or tool_calls"): an empty model reply was
  sent back in the transcript. The transcript is now repaired for that case
  (`repair_tool_calls`), but this fix was not re-run against Mistral.

## How much this is worth

Small numbers: at most 9 void and 3 unfair sections, and for three models only 3 or 4 void
sections. A difference of one section means nothing. The false-alarm gap for the Claude
models (15 of 19 against 2 of 19) is large enough to be real; the rest only says "not
clearly better". One run per model, and models are not fully deterministic.
