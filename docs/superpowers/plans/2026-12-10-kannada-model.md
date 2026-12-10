# Model K: task list

Spec: `docs/superpowers/specs/2026-12-10-kannada-model-design.md`.

Do not start heavy CPU jobs before 2:00 PM on 2026-12-11 (the Hindi run). Tasks 1 to 5 are light.

## Now (light)
1. **Kannada letter list and tokens.** `KANNADA_VOCAB` and the ottu tokens in `hw/model/data.py`. Script switch in `owner_items`, `transfer`, `widen`, `train`, `write` and the CLI `--script` choices. Tests on synthetic text. **Done 2026-12-10.**
2. **Chars74K stage.** Read the `.m` files (`hw.model.ktrace_score.chars74k_strokes`) and the class map (`data/chars74k/Maps/Kannada/Img/map.mat`; the text is UTF-8 read as cp1252). Save in the BRUSH npz layout at the owner's size. **Done 2026-12-10.**
3. **IIIT prep for Kannada.** `hw model prep-kannada iiit`: `ktrace.scan_ink` and `ktrace.trace`, the `SLOW` time limit, only words with model K letters. Reads `data/iiit-kannada/kannada/train.txt`. **Done 2026-12-10.**
4. **Font words for Kannada.** `hw model prep-kannada fonts` with Anek Kannada, Baloo Tamma 2 and Noto Sans Kannada. **Done 2026-12-10.**
5. **Checks.** Kannada sheet labels. (Tesseract `kan`: done, 2% exact reads, not used.) **Done 2026-12-10.**

## After 2:00 PM on 2026-12-11 (heavy)
6. Measure seconds per step on this Mac. Give times only after that.
7. Run the IIIT and font prep (time limit per scan).
8. Train: Chars74K stage, then scans and fonts, then self, then finetune (move old checkpoints aside with `mv`).
9. Check sheet for the owner. Owner notes go in `data/model/weak-kannada.json`.

## When the owner has about 100 Kannada words
10. Decide the tokens (spec section 2) from how the owner draws vowel signs, ottu and arkavattu. **Done 2026-12-10.**
11. Tune the tracer again on held-out owner words (`python -m hw.model.ktrace_score --sessions data/sessions`). **Done 2026-12-10.**
12. Next prompt batch with the fixed filter (spec section 6), only when the owner asks.

## Added 2026-12-10 (evening)
- **First run, ready.** `data/run/kannada1.sh` waits for the Hindi run to end, then runs the IIIT prep (12,000 scans), the font prep (6,000 words), Chars74K, fonts and finetune stages, and the check sheet. It measures the seconds per step and fits all steps before 4:30 PM on 2026-12-11. Progress: `data/run/STATUS-K.md`. It does not run the self stage.
- **Prompt filter, done.** The filter drops one-article names and case endings after numbers and brackets. The live list stays the same until the owner asks for a new batch.
- **Self-stage shape check, done.** `kshape`: each kept word must be near its own font shape.
- **Notebook style: waits for the owner.** Photograph 2 or 3 Kannada notebook pages into `data/notebook/inbox`. Then run `hw notebook import --script kannada`, label the pages, and run `hw notebook stats` and `hw model calibrate --script kannada`.
