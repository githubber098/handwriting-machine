# Kannada handwriting (model K): design

Status: draft, 2026-12-10. The owner chose the start point, the fonts and the OCR test (2026-12-10).

This document adds the owner's Kannada hand. It builds on the Hindi design (`2026-12-01-hindi-model-design.md`). Everything there applies to Kannada unless this document changes it.

## 1. Goal

`hw write` and `hw page` write Kannada words and pages in the owner's hand. A tester who reads Kannada cannot tell a machine page from a real page. The spelling must be correct: no missing vowel sign, ottu or talekattu.

## 2. Model K

- The same network as models A and H (`hw/model/net.py`). Its own checkpoint, calibration and letter list.
- **Start point (owner, 2026-12-10): model H.** All weights except the letter columns come across (`transfer.py`).
- Letter list (`VOCAB`): the Kannada letters, vowel signs, virama, anusvara, visarga, the digits ೦-೯ and 0-9, and the punctuation in the corpus.
- **Tokens (decide after 100 owner words).** Kannada has hundreds of conjuncts, so one token per conjunct (the Hindi `JOINED` fix) does not scale. The plan: one token per virama + consonant (the ottu, about 34 tokens). The model then sees "ಕ, ottu-ತ" and not "ಕ, ್, ತ". Check on the owner's words before training:
  - The owner draws an ottu right after its base letter (5 of 6 single words, 2026-12-10).
  - The owner draws the talekattu as the end of the letter's stroke (an upward tick), not as a separate stroke.
  - Still open: is a vowel sign on a conjunct drawn before or after the ottu? Is the arkavattu (ರ್ before a consonant) drawn after its base? The spelling check (`spelled_ok`) must follow the order the owner draws.
- The spelling check and the writing rules of model H apply.

## 3. Data, in training order

| Stage | Data | Pen order |
|---|---|---|
| 1. aksharas | Chars74K KannadaHnd: 8,968 aksharas, 657 classes, drawn on a tablet (Microsoft Research India; cite de Campos et al. 2009) | real |
| 2. scans and fonts | IIIT-INDIC-HW-WORDS Kannada: 73,517 word scans (research use). Font words: Google Fonts Kannada (SIL OFL) | traced |
| 3. self | model K's own words that pass the checks, mixed with the owner's words (`OWNER_SHARE`) | model |
| 4. finetune | the owner's iPad words, at most 10,000 steps, early stop | real |

- No free Kannada pen data of whole words exists. MILE lab (IISc) has a 100,000-word online set, but it is not a public download.
- Corpus: `data/corpus/kannada.txt` (Kannada Wikipedia). Kannada Wikisource is old and formal too, so no stories file yet.
- **Fonts (owner, 2026-12-10): Anek Kannada, Baloo Tamma 2, Noto Sans Kannada** (`data/fonts/kannada/`, sample sheet there). Fonts teach font shapes (Hindi lesson), so only these three.

## 4. Tracer (done, 2026-12-10)

`hw/model/ktrace.py`. It is a new module; the Hindi tracer (`cpar.trace`) does not change. It was tuned on real pen paths with `python -m hw.model.ktrace_score`. A trace is "good" when its points in pen order are within 4 px of the real path on average.

| Test | Hindi tracer | Kannada tracer |
|---|---|---|
| Chars74K, 300 aksharas | 21% good | 52% good |
| Owner's 16 words | 19% good | 44% good |
| IIIT scans: ink covered | not checked | 99.7% median |

What the human paths showed, and the fixes:
1. Kannada has no headline. The Hindi headline and stem rules cut letters into pieces, so they are not used.
2. Thinning turns one crossing into two near junctions, and a cusp into a junction with a short stub. Near junctions merge and stubs go, so the stroke goes on through.
3. 85% of strokes start at their left end. 90% of closed loops go counterclockwise from the top left.
4. Strokes come left to right by their mean x (82% of stroke pairs are in the human order).
5. Scans: box frames and ruled lines were traced as strokes. `scan_ink` removes them.
6. Thick ink: a short piece can be a real part (the bar of ಕ). A dropped piece that no stroke covers comes back.

With the best direction and order for each traced stroke, 73% of traces would be good. Tune again on the owner's words when there are about 100, with test words kept apart. The owner's eye on a sheet is the final check.

## 5. Checks

- Apple Vision OCR has no Kannada (checked on this Mac, 2026-12-10).
- **OCR (owner, 2026-12-10): test Tesseract `kan`** on 200 IIIT scans first. Use it to filter self words only if its exact-read rate is good; otherwise only the spelling check and the owner's eye.
- **Result (2026-12-10): Tesseract `kan` (tessdata_best, single-word mode) reads 2% of 200 IIIT scans exactly**, raw or cleaned. It is not used. The self stage keeps words by the spelling check only, and the owner checks each sheet by eye. A recognizer trained on the IIIT scans stays an option for later (heavy CPU).
- Sheet labels use a Kannada font with `hb-view` (Hindi lesson 7).

## 6. Prompts

- `hw serve --port 8002 --prompts collector/prompts-kannada.json`. A batch of 250 words, fixed (`prompts-kannada.fixed`).
- Words only: no years, no initials, no words of one article, no words with a final virama (loanwords).
- Fix for the next batch: count the spread of a word by article, not by line (ಸ್ಟಾನಿಸ್ಲಾವಸ್ಕಿ came through), and drop suffix pieces (ರಿಂದ).

## 7. Not in scope

Kannada and English on one page. Piece-joining (model B).

## 9. After 100 owner words (2026-12-10)

- **Tokens (decided).** Model K reads each akshara in the owner's drawing order: base letter, vowel signs, ottu, arkavattu, then ಂ and ಃ (`data.kannada_spans`). Each ottu is one token (34 tokens), and the arkavattu is one token. The corpus uses 32 of them. All 73,517 IIIT labels encode.
- **Spelling check.** Model K checks the attention in token order, not character order, because the tokens are not in Unicode order. No OCR and no headline fixes.
- **Tracer on held-out words.** The 90 new owner words were not used for tuning. Good share: 53% (Hindi tracer 11%), median 3.85 px.
- **Pen lifts.** The tracer lifted the pen 3 more times per word than the owner (median). A join rule (`JOIN = 3` ink widths) makes it 2, at the same score.
- **What is left.** Best stroke directions would give 63%. Stroke order is already 98.7% right by pairs, so order is not the main loss.
- **Chars74K labels.** 41 classes are "Nothing", class 8 is drawn as ೠ but labelled ಖೊ, and about 30 `ೃ` labels appear twice. These are left out: 7,898 aksharas are kept.

## 10. Self stage and stroke direction (2026-12-10)

- **Self stage.** `hw model prep-self --script kannada` has model K write common words of 3 or more aksharas. No OCR reads Kannada, so a try is kept if it passes the spelling check and its size matches the owner's words. The width per akshara must be in the owner's 5-95 percentile range, and the height must be 0.6 to 1.6 times the owner's. The train self stage adds the owner's words as `OWNER_SHARE`. Risk: without OCR, a wrong letter shape of the right size can pass. The owner's check sheet must catch it.
- **Stroke direction: no change.** Human strokes start at the left end 96-100% of the time, except steep rising strokes (45%). Short steep strokes start at the top 92-96% of the time, but a rule for them did not help: Chars74K went from 52% to 51% good.
- **Why.** For each type of traced stroke, flipping it helps in at most 28% of cases, and in less than 10% for most types. The direction errors come from traced strokes that do not match human strokes, not from a wrong rule. The 63% ceiling needs the letter as context. Model K can learn this from Chars74K and the owner's words, which have the real direction.
