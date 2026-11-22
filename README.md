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
uv run python -m hw prompts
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
6. For "Write anything" prompts, write freely. Strike out words as you normally do.
7. Press **Save session** when you stop.
8. Send the downloaded `hw-session-….json` file to the Mac with AirDrop or Gmail.
9. Put the file in `data/sessions/` in this folder.

You can save many times. If the same file arrives twice, it is counted once.

## See your progress

```bash
uv run python -m hw coverage
```

The table shows, for each script, how many letters, pairs and triplets you wrote at least 3 times, and the most common ones that are still missing.

## Tests

```bash
uv run pytest
```

```bash
node --test collector/session.test.mjs
```
