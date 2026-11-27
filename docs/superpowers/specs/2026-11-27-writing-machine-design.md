# Writing machine: design (draft)

Status: draft, 2026-11-27. The frame is sized for the owner's notebook. The page turner is a first draft to test on the real notebook.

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
| Pen travel | 416 x 294 mm: the open book is 420 wide, so only the outer 2 mm of each page edge is out of reach |
| Rod centres | 50 mm above the base board; the pen carriage bottom is 22 mm above it, so an open book up to 12 mm thick fits |
| Belts | stacked CoreXY: belt A 20 mm and belt B 32 mm above the rod centres |
| Base board | about 600 x 500 x 12 mm MDF or plywood (bought) |
| Webcam | on a 20 x 20 mm aluminium mast (430 mm) and arm (about 265 mm), about 400 mm above the book |

`hardware/assembly.py` places every part and reports overlaps with the pen at the four corners of its travel (0 clashes, 2026-11-27). The check found a deliberate 10 mm overtravel, so it works.

## 7. Page turner (draft)

The notebook has 50 sheets (100 pages). Writing may start on any page, so the right-hand stack is anything from about 5 mm down to one sheet, and the left-hand stack grows to match.

The machine copies the owner's own way (video, 2026-11-27): bend the stack, rub the top sheet free, turn it.

1. The gantry parks at the back.
2. **Lifter** (MG90S, front right): its paddle always lies under the front-right corner of the book. It lifts the corner and bends the right-hand stack, so the sheet edges fan apart.
3. **Rub pad** (SG90 on the pen carriage, rubber pad): the carriage moves the pad over the top sheet near the corner (x about 160-170 mm), lowers it, and moves about 10 mm toward the staples. Only the top sheet slides and lifts. This uses the CoreXY motion, so no extra motor.
4. **Page arm** (MG996R at the staples, in front of the book): the arm rests on the left. It swings right, its finger (pointing into the book, along the shaft) slides under the lifted corner, and it swings back left with the sheet.
5. **Clamps** (2 x MG90S, outer page edges): their pads lift during the turn and press both outer page edges flat again before writing.
6. The webcam checks that exactly one sheet turned (ruled lines, margin, and the page number if there is one). If the check fails, the machine stops.

Builder's calls (check these):
- All turner servos lie on their side and stay under 22 mm, so the pen carriage passes over them.
- **Full reach:** the pen travels x = -208 to +208 mm, so it reaches the margin of the left page. The rub servo sits in front of the pen, inside the carriage width, so it does not hit the front idler corners.
- **Control:** GRBL drives only one servo (the pen lift). The 5 turner servos and the rub servo need a second controller: a PCA9685 servo board (16 channels) on a second small board, or the Uno Q's microcontroller.
- The turner is the riskiest part. Print and test it on the real notebook before the rest is final: lifter angle, pad rubber and pressure, rub distance, and the arm finger length are all guesses.

## 8. Parts list

The priced bill of materials (bought and printed parts) is the artifact "Writing machine: bill of materials" (2026-11-27): about ₹10,800 with the 3Deality print service, or about ₹8,900 with the owner's printer.

## 9. Open

- Page turner: test on the real notebook (section 7).
- Belt paths: the idler positions follow a stacked CoreXY, but no belt is drawn or measured yet.
- Fits (`PRESS`, `SLIDE`) need a test print on the owner's printer.
- The 500 mm X rods sag about 0.1 mm in the middle under their own weight. This changes the pen pressure a little, not the pen position. Upgrade to 10 mm rods or MGN12 rails if the line thickness varies across the page.
