# Hindi handwriting (model H): design

Status: approved by the owner in chat, 2026-12-01. Builder check done; the owner answered its questions.

This document adds the owner's Hindi hand to the project. It builds on the main spec, `2026-11-20-handwriting-model-design.md`. Everything in the main spec applies to Hindi unless this document changes it.

## 1. Intent

The owner writes whole pages of Hindi, in Devanagari, in the same notebook as the English pages. The Hindi pages are school notes, everyday writing, letters and sometimes stories. The owner writes Hindi only in Devanagari, and Hindi and English never share a page.

The goal is the same as for English. A tester sees a real Hindi page and a machine Hindi page, and cannot tell which one is real. The writing machine writes the Hindi pages with the same pen in the same notebook.

## 2. Goals, non-goals, anti-goals

### Goals
- `hw page` writes a full Hindi page on ruled paper that matches the owner's notebook Hindi: letter shapes, size, slant, the headline (शिरोरेखा), word gaps, line placement and strike-outs.
- The blind test (main spec, section 7) passes for Hindi pages: the pick rate is near 50%.
- **The testers read Hindi (owner, 2026-12-01).** So the spelling must be correct: no missing or extra matra, no matra on the wrong letter, no broken joined letter (conjunct).
- The English output does not change.

### Non-goals
- Other languages in Devanagari (Marathi, Sanskrit, Nepali). Their prompts and letters are not in scope.
- Hindi and English on the same page or in the same line.
- Kannada. It stays as the main spec says, for later.

### Anti-goals
- **Not for homework**, or any work submitted as handwritten. The main spec's agreement applies to Hindi without change. The owner's school notes are only a guide to how the owner writes.
- English output that gets worse because of the Hindi work.

## 3. Decided by the owner

- **A separate model for Hindi (model H).** Model A stays as it is. The owner's reason: one model for both scripts can get too big or get worse.
- The Hindi text the model must write well: school notes, everyday writing, letters, stories.
- The same goal and the same blind test as for English.

## 4. Model H

- Model H has the same design as model A (`hw/model/net.py`, the attention LSTM with a mixture output).
- Its letter list (`VOCAB`) is Devanagari: the letters, matras, virama, anusvara, chandrabindu, visarga, nukta forms, the digits ०-९ and 0-9, and the punctuation that Hindi text uses (। , ? ! - and the space). The builder makes the exact list from the corpus.
- The text goes to the model as Unicode code points in their stored order, not as aksharas. The model learns the order on paper. For example, the ि matra is stored after its consonant but is written before it.
- **Builder's call (check this):** model H starts from model A's fine-tuned weights for everything except the letter part (the character embedding and the attention input), which starts new. Reason: there is no free public Hindi pen dataset like BRUSH, so the pen motion that model A learned lets fewer Hindi samples go further. If the builder finds a free-licence online Devanagari dataset, pretrain on it first.
- **Pretraining on traced letters (2026-12-02):** no free online Devanagari pen set can be downloaded (the HP Labs files are gone). So model H first trains on CPAR-2012 (R. Kumar, figshare, doi:10.6084/m9.figshare.25835629, CC BY 4.0): 29,491 scanned letters (49 classes, about 600 writers), traced into pen paths with a guessed order (left to right, headline last, as in the owner's samples). Then it trains on the owner's samples. On 197 owner samples this gave a validation loss of 0.39, against 0.92 from model A alone, and words with headlines and matras. The traced pen order is a guess, so the owner's samples must still teach the real order.
- **Traced notebook words (2026-12-03): no gain yet.** The owner checked 3 Hindi notebook pages (765 words with text). `hw.model.notebook_words` traces them like the CPAR letters, and model H trained on them between the CPAR stage and the owner's samples. The best validation loss was 0.410, against 0.394 without them. The iPad validation set has only 12 words, so this gap is noise, and the check sheet showed no clear change. The stage is not used. Try it again when the owner has about 500 iPad samples (about 50 validation words). The pages still give the Hindi notebook measurements: x-height 0.228 line gaps, so model H now writes 1.35 times larger.
- **Retrain at 586 iPad samples (2026-12-04):** on the same 54 validation words, the new model H has a validation loss of -0.146, against 0.439 for the model trained on 197 samples. With the traced notebook stage it is -0.126, so the stage still gives no gain and is not used. The new calibration writes 1.96 times larger.
- **Font words (2026-12-05):** `hw model prep-fonts` renders the 10,000 most common corpus words, each in 2 of 6 free handwriting-style Devanagari fonts (Kalam, Tillana, Amita, Yatra One; SIL OFL, in `data/fonts/`), with random slant and width, and traces them like the CPAR letters (20,000 words). Model H trains on them between the CPAR stage and the owner's samples (`hw model train --stage fonts --script devanagari`). At 736 owner samples: validation loss -0.238 with the stage and -0.270 without it, but on the check sheet 0 of 51 words stopped at the step limit with it and 8 of 51 without it. The owner chose the stage, because the testers read Hindi and an unfinished word is a spelling error. No free online Devanagari pen set can be downloaded (the HP Labs word set links give 404 and 502), and InkSight (Google, Apache-2.0) knows only English, Chinese, Japanese and Vietnamese.
- **Big font stage (2026-12-05):** the tracer lost dots (anusvara, nukta), small parts (the knot of ध, the second stroke of ै) and the join of each stem to the headline. After the fix, Apple OCR (hi-IN) reads 93% of traced font words exactly, against 42% before and 95% for the clean font renders; ink coverage is 99.8%. `hw model prep-fonts` now traces every writable corpus word in 3 fonts (56,235 words). The fonts stage early-stopped at step 9,000. Then model H trained on 822 owner samples. At bias 1, OCR reads 20 of 100 generated words exactly, against 13 for the previous model H, and the validation loss on the same 75 words is -0.393 against -0.129. The font stage model alone reads 32 of 100: training on the owner's hand lowers OCR legibility, so more owner samples are still needed.
- **Spelling check (needed because the testers read Hindi):** after model H writes a word, the software checks that each code point got its turn. The model's attention must pass every character in order, with no skip and no repeat. A word that fails is written again with a new seed, a few times at most, and the last failure is reported. The builder may add other checks, and tests them on real Hindi samples.
- Model H has its own checkpoint, calibration and notebook statistics. Model A files are not changed.
- `hw write` and `hw page` select model A or model H from the script of the text (`hw/units.py`, `script_of`). Text with both scripts is an error with a clear message.

## 5. Data

### 5.1 iPad samples
- The owner writes Hindi prompts on the iPad with the existing collector and `hw serve`. This works now for Devanagari.
- Target: about 1,000 Hindi samples, the same as for English. The coverage report (`hw coverage`) shows when aksharas, common pairs and common triplets reach N instances.
- **Builder's call (check this):** add public-domain Hindi stories and letters (for example Premchand, on Hindi Wikisource) to `data/corpus/devanagari.txt`. The present corpus is Hindi Wikipedia, which is formal and full of names. The stories and letters make the prompts sound like the owner's everyday Hindi.

### 5.2 Notebook pages
- The owner scans and labels **more than 6** Hindi notebook pages (owner, 2026-12-01) with the existing labeler (`hw notebook import --script devanagari`). More pages give a better strike-out rate: the 6 English pages gave only 17 strike-outs.
- `load_style` and `data/notebook/stats.json` read only `roman` now. They must read the statistics for the script of the text. Until the Hindi pages are labeled, Hindi uses the English values.
- The page statistics then give the Hindi letter size, slant, thickness, word gaps, line placement, drift and strike-out rate.
- The x-height measure must work for Devanagari: the body of the letters hangs under the headline, and matras go above the headline and below the baseline. The builder checks `hw/notebook/measure.py` on real Hindi pages and adapts it if needed.

## 6. Page output

- Page layout, neat mode and notebook adaptation work as in the main spec (6.3 to 6.5), with the Hindi statistics.
- **Strike-outs, builder's call (check this):** the wrong word comes from the mistakes Hindi writers make: a short or long matra swap (ि/ी, ु/ू), a missing or extra anusvara or chandrabindu, or a near word. The rate comes from the Hindi notebook pages.
- **Strike-out rules, builder's call (check this):** the English rules in `hw/model/strike.py` (owner, 2026-11-26) also apply to Hindi: at least 2 strike-outs on each page, the same three kinds, and no z cut on long words (more than 6 aksharas for Hindi). Until the Hindi pages give their own counts, the English values are used.
- **Digits, builder's call:** the model choice ignores digits, because `script_of` counts 0-9 as Roman. A Hindi text with 0-9 goes to model H.
- Piece-joining (model B) is not used for Hindi in this version. The main spec's roll-out order stands: model H first, then a blind test of the hybrid.

## 7. Writing machine

No change. The machine follows pen paths and does not know the script. The webcam line and margin check works the same for Hindi pages.

## 8. Success measures

- Coverage report for Devanagari reaches N for aksharas, common pairs and common triplets.
- The Hindi page statistics of generated pages fall within the notebook distributions.
- The Hindi blind test is near 50%.
- The English tests and the English output do not change: for the same text and seed, `hw page` makes the same English page before and after the Hindi work (a saved reference page is the test). Any change to `hw/notebook/measure.py` applies only to Devanagari.

## 9. Left to the builder

- The exact Devanagari `VOCAB`, and how to handle a character that is not in it.
- How much of model A to reuse, and the fine-tune steps for model H.
- The Wikisource texts to add and how to clean them.
- The value N for Hindi coverage.

## 10. Open

- After the first blind test: is model H with no Hindi pretraining good enough, or does it need more Hindi samples?
- Later: test piece-joining (model B) on frequent akshara pairs.
