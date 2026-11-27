# Handwriting model

This project teaches a small model to write in your own handwriting. The design is in `docs/superpowers/specs/2026-11-20-handwriting-model-design.md`.

This part (plan 1) collects your handwriting from the iPad and shows how much of each script you have written.

## Before you start

- Put a matte "paper-feel" screen protector on the iPad, if you have one. It makes your iPad writing closer to your notebook writing.
- Connect the Mac and the iPad to the same Wi-Fi.

## Set up (one time)

1. Download text to choose prompts from (about 5 minutes):

```bash
uv run python -m hw corpus
```

2. Build the prompt list:

```bash
uv run python -m hw prompts --scripts roman   # Roman only for now. Remove --scripts for all three scripts.
# The list holds only prompts you have not written that add a missing piece, most new coverage per letter first.
# Send to Mac redoes this order after each send.
```

## Write on the iPad

Do not close the Safari tab before you press **Save session**. The page keeps your samples if Safari reloads, but a closed private tab loses them.

1. Start the page server on the Mac:

```bash
uv run python -m hw serve
```

2. Open the address that the command shows (for example `http://192.168.1.5:8000`) in Safari on the iPad.
3. On first use, set **Line spacing** with **−** and **+** so the lines match your notebook.
4. Write each prompt with the Apple Pencil. Write naturally. You can write above or below the line.
5. Press **Next** for the next prompt. Press **Redo** to clear. Press **Skip** to leave a prompt out.
6. Press **Send to Mac** when you stop. The Mac saves the session in `data/sessions/`.
7. If the send fails, press **Save session**. Send the downloaded `hw-session-….json` file to the Mac with AirDrop or Gmail, and put it in `data/sessions/`.

You can save many times. If the same file arrives twice, it is counted once.

## See your progress

```bash
uv run python -m hw coverage
```

The table shows, for each script, how many letters, pairs and triplets you wrote at least 3 times, and the most common ones that are still missing.

## Add notebook pages

1. Scan Roman notebook pages with **Scan Documents** in the Files app on the iPad or iPhone. The scan is a PDF. Set the scan to **Color**. A grey scan cannot show which pixels are blue ink, so import skips it.
2. Send the PDF to the Mac with AirDrop.
3. Put the PDF in `data/notebook/inbox/` in this folder.
4. Run this command. It finds the ruled lines and proposes one box per word:

```bash
uv run python -m hw notebook import
```

Use `--script devanagari` or `--script kannada` for pages in those scripts. The command never changes a page that it imported before.

## Correct the word boxes

1. Run this command, then open `http://127.0.0.1:8001` in a browser on the Mac:

```bash
uv run python -m hw label
```

2. Correct the boxes so that each box holds one word. The keys are on the page.
3. Tag each struck-out word: **1** single line, **2** double line, **3** scribble.
4. Set the script, tick **Page checked**, and press **Save**. Only checked pages go into the statistics.

## Measure the notebook pages

Run this command after you check some pages in the labeler:

```bash
uv run python -m hw notebook stats
```

It writes `data/notebook/stats.json` and shows, per script, the 10%, median and 90% values of letter height, thickness, slant, word gaps, baseline, margins, and the strike-out rate. Lengths are in line spacings: 1.0 is the distance between two ruled lines.

## Model: write Roman text in your hand

The model learns pen paths. It learns general handwriting from the BRUSH set (170 writers), then learns your style from your iPad samples.

Do not put BRUSH into git. BRUSH is for non-commercial research only.

### Prepare BRUSH (one time)

1. Put the BRUSH zip at `data/brush/brush.zip`.
2. Run this command. It scales each BRUSH line to the size of your words (about 1 minute):

```bash
uv run python -m hw model prep-brush
```

### Train

Use `--device cpu` on an 8 GB Mac. The Apple GPU (`mps`) runs out of memory on BRUSH.

1. Pretrain on BRUSH. This takes about 6 hours (about 1.1 s per step). If it stops, run the same command again to continue:

```bash
uv run python -m hw model train --stage pretrain --device cpu
```

2. Fine-tune on your iPad samples. This takes about 10 to 15 minutes:

```bash
uv run python -m hw model train --stage finetune --device cpu
```

The fine-tune continues from `data/model/finetune.ckpt` if that file exists. To train again after you write more samples, first move `finetune.ckpt`, `finetune.best.ckpt` and `finetune.log` out of `data/model/`.

### Match the notebook (after each fine-tune)

`write` takes letter size, slant, pen width, ink color, word gaps and baselines from your notebook. Do these steps after you check notebook pages, and again after each fine-tune.

1. Measure the notebook pages (see "Measure the notebook pages"):

```bash
uv run python -m hw notebook stats
```

2. Match the model's letter size and slant to the notebook (about 10 seconds):

```bash
uv run python -m hw model calibrate
```

It shows the notebook value, the model value before, and the model value after, for x-height and slant.

3. Cut your common pairs and triplets ("th", "the", "er", …) from your samples (about 15 seconds):

```bash
uv run python -m hw model pieces
```

`write` and `page` then put your own recorded pieces into words, and model A writes the rest of each word and the joins. Only pieces with 3 or more clean copies are used, so the same shape does not repeat on every page. Check the cuts in `data/model/pieces.png`.

### Write

```bash
uv run python -m hw write "This is a test." --seed 0 --out test.png
```

- The model writes each word separately, then puts the words on one line.
- Each word gets its pen width, its gap and its baseline offset from your notebook values. Rare extreme values (the lowest 5% and the highest 5%) are not used.
- Two corrections that you chose by eye: the pen is 0.385 mm (median), and gaps are 60% of the notebook gaps. They are `PEN` and `GAP_SCALE` in `hw/model/render.py`.
- `--bias` sets how neat the writing is. The default is 1. Use `--bias 2` for fewer letter errors and less variety.
- `--seed` gives the same result each time. Without it, each run is different.
- `--no-pieces` makes model A write every letter, without your recorded pieces.

### Write a page

```bash
uv run python -m hw page text.txt --seed 0 --out page.png
```

- The argument is a `.txt` file or the text itself. A newline starts a new line. A blank line leaves one line empty.
- The page has 34 ruled lines and a margin line, as in your notebook. The top line stays empty. Words break to the next line before the right edge.
- Each line gets its start position and a small tilt from your notebook pages.
- Strike-outs come at your notebook rate (about 1 word in 70), in your 3 kinds: a correction above struck words, a struck word and then the text, and struck first letters. A page gets at least 2. The cut is a single line, a double line, or a z-shaped double cut. The struck words are invented. Your text is always the final text.
- `--neat` makes gaps more even, letters 5% bigger and baselines straighter, with no strike-outs. `--no-strikes` turns off only the strike-outs.
- A long text goes on more pages: `page.png`, `page-2.png` and so on, at most 5 pages.

To check many words at once (20 words, 3 tries each):

```bash
uv run python -m hw model sheet --out data/model/sheet.png
```

## Tests

```bash
uv run pytest
```

```bash
node --test collector/session.test.mjs
```
