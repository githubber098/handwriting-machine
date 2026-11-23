# Personal handwriting model: design

Date: 2026-11-20
Status: approved by the owner on 2026-11-22

## 1. Intent

The owner wants a small model that writes text in the owner's own handwriting. The model must run locally on an M1 MacBook Air with 8 GB unified memory. The output is a full page on ruled paper that looks like a page from the owner's notebooks.

The model must copy the owner's habits, not only letter shapes:
- how the owner writes each letter, letter pair, and letter triplet
- how the owner joins letters
- how the gaps between words vary
- how often the owner strikes out words, and how the strike-outs look
- how the owner goes back and fixes letters after writing (for example, a longer i or a traced-over w). The owner does this on paper too, so the data keeps these strokes in their real order. Do not clean them out.

This is a side project. The owner may later enter it in a competition.

## 2. Goals, non-goals, anti-goals

### Goals
- Three scripts: Kannada, Devanagari, and Roman. Each script works by itself first.
- Input: plain Unicode text. Output: a full page image (PNG) on ruled paper.
- The page statistics match the owner's notebooks: letter size, slant, line thickness, word gaps, baseline position, and strike-out rate.
- The software keeps a visible record of which letters, pairs, and triplets it has data for (coverage).

### Non-goals
- The owner will not use this for school homework or any work that the owner submits as handwritten by hand. The owner agreed to this.
- No pen plotter or physical output in this version.
- No mixed-script lines (for example, English words inside a Kannada sentence) in this version. This is a stretch goal.
- No handwriting recognition (reading handwriting into text).

### Anti-goals (failure even if it "works")
- Output that looks like a font: the same letter shape every time.
- Visible seams where pieces of handwriting join.
- Perfectly even word gaps or perfectly straight baselines.
- Strike-outs that look random or are placed on correct words with no reason.

## 3. Constraints

- **Hardware.** M1 MacBook Air, 8 GB, no fan. Long training runs throttle. Use PyTorch on the MPS backend. Keep models to a few million parameters. Training must save checkpoints and resume after a stop.
- **Budget.** Free tools only. No paid APIs. A free cloud GPU (for example Google Colab or Kaggle) is allowed for long runs, but the final model must run on the Mac.
- **Capture device.** iPad with Apple Pencil. The owner's iPad hand is a little different from the notebook hand, because glass feels different from paper.
- **Data.** The owner has many notebooks from this year and can write as much new data as needed.

## 4. Data

### 4.1 iPad stroke data (main training data)

A web page runs in Safari on the iPad.
- The page shows a prompt (a word or a short sentence). The owner writes it with the Pencil.
- The page records Pointer Events with `getCoalescedEvents()`, to get dense samples with x, y, time, and pressure.
- The page saves each sample as JSON with its prompt text, script, and pen-up and pen-down events.
- The page saves the session as a JSON file on the iPad. The owner sends the file to the Mac with AirDrop or Gmail (owner's decision). No server is necessary.
- The page has ruled lines at the same spacing as the notebooks, so the owner writes at notebook size.
- A matte "paper-feel" screen protector is recommended. It brings the iPad hand closer to the paper hand.

**Prompt selection.** The prompt list is the main driver of data collection.
- Select prompts greedily, per script, to get the most new letter, pair, and triplet coverage per minute of writing.
- Some prompts are single letters (or aksharas), and some are frequent pairs by themselves (owner's decision). There are no triplet prompts (owner's decision, 2026-11-23): a triplet alone feels forced, so the list gives real words that hold the missing triplets. Boundaries of frequent triplets inside words come from model A (6.1 B). These samples give recorded pieces with known boundaries, so the owner does not mark boundaries inside sentences by hand.
- The other prompts are real words and sentences, so the owner writes naturally and the learned model sees letters in context.
- Numbers are included: the digits 0-9 and multi-digit numbers. Kannada and Devanagari digits are also included, at a lower share **(builder's call)**.
- No free-text prompts (removed on 2026-11-22). Free text has no transcript, so model A cannot learn from it. Strike-out data comes from the notebook scans (4.2).

### 4.2 Notebook scans (style and page statistics)

The owner scans or photographs notebook pages.
- The software finds word boxes, lines, and ruled lines. The owner corrects the boxes and tags strike-outs.
- The owner writes only in blue ink (owner's decision, 2026-11-23). Only blue pixels count as ink, so black or grey ruled lines, margin lines and shadows never count. Scans must be in color.
- Full transcription of the notebook text is not necessary. Word boxes and strike-out tags are enough. This keeps the labeling work to a few evenings, not weeks.
- From the scans, the software measures these distributions, per script:
  - letter height (x-height or the script's equivalent) and line thickness
  - slant
  - word-gap widths (the full distribution, not only the mean)
  - baseline position relative to the ruled line, and baseline drift along a line
  - left and right margins, and where lines break
  - strike-out rate (per word) and strike-out shapes (single line, double line, scribble)

## 5. Units: letters, pairs, triplets

- **Roman:** the unit is one letter.
- **Kannada and Devanagari:** the unit is one akshara (a syllable cluster with its conjuncts and matras). Use Unicode extended grapheme-cluster segmentation to split text into aksharas.
- **Pairs and triplets** are sequences of two and three units in a row (bigrams and trigrams).

Example: for "inconsistent", the software uses data for single letters (i, n, c, ...), pairs (in, nc, co, ...), and triplets (inc, con, ons, ...).

### 5.1 Tracking store

The software keeps a store of every recorded instance of every unigram, bigram, and trigram, per script. Each instance keeps:
- its stroke data
- its join geometry: where the pen enters and exits, and if the pen lifts between units
- its source sample

A coverage report shows, per script, which units, pairs, and triplets have data, how many instances each has, and which common ones are missing. The prompt selector (4.1) uses this report.

## 6. Generation

### 6.1 Word generation: hybrid (owner's decision)

Two parts work together.

**A. Single learned stroke model (always present).** One model generates a pen path from text for all three scripts. It learns pairs and triplets from context, because each letter shape depends on its neighbors. It writes every part of a word that piece-joining does not cover.

**B. Piece-joining for common pairs and triplets only.**
- A short list of frequent pairs and triplets, per script, is selected by how often they occur in real text in that script (for example, the top few hundred). The builder sets the list size.
- Only these frequent pieces go into the piece store. Rare combinations never use piece-joining.
- For each word: find the frequent triplets and pairs in it, pick one recorded instance of each at random, and let model A write the rest of the word. Model A also writes the joins between pieces, so that no seams show.
- Only instances of frequent pieces need boundary marks (where the piece starts and ends in the pen path). This keeps the marking work small. The builder may use model A to propose boundaries for the owner to correct.

**Roll-out order.**
1. Roman: hybrid (A + B).
2. Kannada and Devanagari: build A first. Then test B on frequent akshara pairs and triplets, and compare the hybrid against A alone with the blind test (section 7).
3. The owner decides from the test result: keep the hybrid for Indic scripts, or use A alone for them.

### 6.2 Rendering

The pen path becomes ink. Pen pressure and pen speed control the line thickness.

iPad pressure is not the same as pressure on paper (owner's note). Do not use raw iPad pressure values as thickness. Use pressure only for the relative change of thickness along a stroke. The absolute thickness and its range come from the notebook measurements (6.3).

### 6.3 Notebook adaptation

The software adjusts the rendered ink to match the notebook distributions from 4.2: letter size, slant, line thickness, and ink texture. The first version uses measurement and adjustment only. A trained image-to-image model is a later upgrade, used only if real and generated pages still look different.

### 6.4 Page layout

- Draw a ruled page with the same line pitch and margins as the notebooks.
- Place words on lines. Sample each word gap from the notebook word-gap distribution.
- Break lines when the next word does not fit, with the same margin variation as the notebooks.
- Apply baseline position and baseline drift from the notebook distributions. Not all words sit on the ruled line: some words sit above it and some below it, at the rate measured in the notebooks (owner's decision).

### 6.5 Neat mode

A setting switches between normal mode and neat mode (owner's decision). Neat mode changes these things:
- Word gaps vary less. The software narrows the notebook gap distribution around its mean.
- Letters are a little bigger.
- Words stay close to the ruled line. The software limits the baseline offset to a small range.
- No strike-outs.

The builder sets the exact amounts, and the amounts are settings.

### 6.6 Strike-outs

- At the notebook strike-out rate, the software inserts a wrong word (a realistic misspelling or a near word), strikes it out with one of the owner's strike-out shapes, and then writes the correct word.
- A setting can turn strike-outs off. Neat mode turns them off.

## 7. Success measures

- **Coverage:** per script, the percentage of letters, common pairs, and common triplets with at least N instances. The builder sets N.
- **Statistics match:** the generated pages' word gaps, letter size, slant, and strike-out rate fall within the notebook distributions.
- **Blind test:** a friend sees pairs of pages (one real, one generated) and picks the real one. Success is a pick rate near 50% (chance).

## 8. Decided by the owner

- Approach: iPad stroke data for structure, then notebook adaptation for style (option 2).
- The output matches the notebook hand, not the iPad hand.
- Output: full pages on ruled paper.
- Track letters, pairs, and triplets. Use recorded pieces only for frequent pairs and triplets. A learned model writes everything else (hybrid, 6.1).
- Word gaps follow the notebook distribution.
- Three scripts: Kannada, Devanagari, Roman.
- Not for homework.

## 9. Left to the builder

- Model architecture and size, within the hardware constraint.
- Programming language and libraries (Python and PyTorch are the expected choice).
- The prompt list size and the value N in the coverage measure.
- The order of work and the first milestone. A suggested first milestone: Roman script only, single words, end to end.

## 10. Calls made during review (check these)

- **Notebook match is global in version 1.** Section 6.3 matches size, slant, thickness, gaps and ink texture, not individual letter shapes. The owner said the two hands are similar, so this is enough to start. If the blind test shows shape differences, notebook transcription and an image model come next.
- **Public data is allowed.** There is no competition yet, so the builder may pretrain model A on public online-handwriting datasets (for example IAM-OnDB, and any Indic stroke sets with a free license). If a competition later forbids this, retrain on the owner's data only.
- **Indic segmentation.** Unicode grapheme clusters do not always keep a conjunct together (Kannada is not covered by the newer conjunct rule). The builder writes a small akshara segmenter that keeps consonant + virama + consonant sequences together, with tests.

## 11. Open decisions

- After the Indic test in 6.1: hybrid or model A alone for Kannada and Devanagari.
