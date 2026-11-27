# Writing machine: design (draft)

Status: draft, 2026-11-27. The frame is sized for the owner's notebook. The page turner is not designed yet.

## 1. Intent

The machine writes model A's text with the owner's pen in the owner's real notebook. It has two jobs:

- **Test rig.** Testers compare real pages with machine pages, both on paper. Screen pages lose to real pages because real ink pools and blots (owner, 2026-11-27: blots in about 2 of 7 words, often with no retrace).
- **Show piece.** A complete physical AI build for hackathons (for example the Arduino Physical AI Challenge). Page turning shows the most skill.

This is a side project.

## 2. Goals, non-goals, anti-goals

### Goals
- Write on both the left and the right page of each spread, then turn the page, with no help (fully autonomous).
- Move the pen at the owner's speed: slow at turns, at stroke ends and at pauses. A liquid-ink gel pen blots where it moves slowly, so the blots come from the real ink.
- Find the ruled lines and the margin with a webcam before each page.
- Precision first: the x-height is about 1 mm, so the pen must place points to about 0.05 mm with no backlash.

### Non-goals
- Other pens or notebooks in this version.
- Writing scripts other than Roman in this version.

### Anti-goals
- **Not for homework**, or any work submitted as handwritten. This is the owner's agreement in the main spec, section 2. It applies to the machine without change.
- Writing on the wrong page after a failed page turn.
- Shaky or stepped lines from slack in the motion parts.

## 3. Constraints

- **Pen:** Pilot V7 (0.7 mm tip, liquid gel ink). The line on paper is about 0.385 mm.
- **Notebook:** stapled in the middle along the long side. One page is 210 x 279.4 mm (21 cm x 11 in), so the open book is 420 x 279.4 mm. It does not lie flat near the staples.
- **Budget:** the owner first said ₹1000 at most, then allowed more for precision (2026-11-27). Each extra spend is the owner's call.
- **Tools:** the owner's own 3D printer (arriving soon) and Fusion 360. A webcam.
- **Compute:** the laptop first. The Arduino Uno Q (4 GB) is an option later.

## 4. Decided by the owner

- Real pen, real notebook, autonomous page turns.
- Both pages of each spread.
- Precision over cost.
- A webcam for the lines and the margin.

## 5. Builder's calls (check these)

- **Motion: CoreXY.** Both motors stay on the frame, so the pen carriage is light and stops cleanly at the owner's speed changes. The pen moves over a fixed book: the book cannot move while the page turner holds it.
- **Rails: 8 mm smooth rods with LM8UU bearings.** These are cheap and common. MGN12 linear rails are stiffer and cost more. Upgrade if the test lines show wobble.
- **Drive: NEMA 17 motors, GT2 6 mm belts, 20-tooth pulleys, 16x microstepping:** 0.0125 mm per step.
- **Pen lift: an SG90 servo.** It lifts a pen sleeve that slides on two 3 mm rods. When the pen is down, its own weight presses it on the paper (plus a small added weight if needed), so the pressure is the same on every stroke.
- **Controller: an Arduino Uno with a CNC shield, running GRBL with servo support.** The laptop sends the moves. The Uno Q can replace this later for the hackathon story.
- **CAD as code** (build123d, in `hardware/`). Each part is a STEP file that Fusion 360 opens and edits. The whole machine is imported into the owner's Fusion 360 design "Writing machine".

## 6. Frame (from the notebook size)

| Item | Value |
|---|---|
| X rods | 2 x 500 mm, 8 mm |
| Y rods | 2 x 400 mm, 8 mm, axes 520 mm apart |
| Pen travel | 416 x 294 mm: the open book is 420 wide, so the outer 2 mm of each page edge is out of reach (inside the margins) |
| Rod centres | 50 mm above the base board; the pen carriage bottom is 22 mm above it, so an open book up to 12 mm thick fits |
| Belts | stacked CoreXY: belt A 20 mm and belt B 32 mm above the rod centres |
| Base board | about 600 x 500 x 12 mm MDF or plywood (bought) |
| Webcam | on a 20 x 20 mm aluminium mast (430 mm) and arm (about 265 mm), about 400 mm above the book |

`hardware/assembly.py` places every part and reports overlaps with the pen at the four corners of its travel (0 clashes, 2026-11-27). The check found a deliberate 10 mm overtravel, so it works.

## 7. Open

- Page turner: how to lift exactly one sheet (roller, light suction or air), the swing arm, and clamps that flatten the pages again.
- Belt paths: the idler positions follow a stacked CoreXY, but no belt is drawn or measured yet.
- Fits (`PRESS`, `SLIDE`) need a test print on the owner's printer.
- The 500 mm X rods sag about 0.1 mm in the middle under their own weight. This changes the pen pressure a little, not the pen position. Upgrade to 10 mm rods or MGN12 rails if the line thickness varies across the page.
