# Writing machine: design (draft)

Status: CAD complete, 2026-11-29. Test prints of the fits and a page-turner trial on the real notebook are still to do.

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
- **Tools:** the owner's Bambu Lab P1S 3D printer, PLA filament, a webcam and a drill.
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
- **Pen lift: an SG90 servo.** It sits above the top guide arm, left of the pen, shaft forward. Its horn swings in its left half-circle in front of the slider and lifts a shelf on the slider from below (fixed 2026-12-07: the first draft put the lift tab under the guide arm, out of the horn's reach). It lifts a pen sleeve that slides on two 6 x 60 mm hardened dowel pins (bought at length: the owner has no saw). The sleeve travels 35 mm, so the tip lifts 3 mm over a 30 mm notebook (changed 2026-12-19: 22 mm, then 45 mm, then 35 mm). A printed lift horn (`lift_horn`, 18 mm reach) is glued to the SG90 horn. Software lifts the pen only as far as the page under it needs (see small pen lifts in section 9). When the pen is down, its own weight presses it on the paper (plus a small added weight if needed), so the pressure is the same on every stroke.
- **Pen angle: 45 degrees from vertical, top toward the writer (-y)** (added 2026-12-17). The owner wrote the same line four ways: a slanted pen gave bolder, darker lines than an upright pen, and more force at 90 degrees did not. The guide rods stay vertical; only the pen leans. A clamp below the front of the slider holds it, 20 to 36 mm from the tip (the grip must be 9.6 mm there: measure your pen). The tip is straight below the slider centre, so the tip lands on the same x, y at every page height, and the paper pushes straight up through the guides. The pen passes below the lower guide arm. A column joins the clamp to the slider, in front of the lower arm. The lean is straight forward, not forward and right as in a right hand: with a rollerball the angle matters more than its direction.
- **Controller: an Arduino Uno with a CNC shield, running GRBL with servo support.** The laptop sends the moves. The Uno Q can replace this later for the hackathon story.
- **CAD as code** (build123d, in `hardware/`). `parts.py` holds every part; `assembly.py` checks the whole machine for clashes. `models.py` opens each part in the text-to-cad viewer (the `cad` skill), and `check.py` runs its FDM print check (walls, bridges, overhangs, bed size) on every part. Each part is also a STEP file that FreeCAD opens.

## 6. Frame (from the notebook size)

| Item | Value |
|---|---|
| X rods | 2 x 500 mm, 8 mm |
| Y rods | 2 x 500 mm, 8 mm, axes 520 mm apart: pen travel 408 x 387 mm (the home switches take 8 mm at the left and at the back) |
| Pen travel | 416 x 294 mm: the open book is 420 wide, so only the outer 2 mm of each page edge is out of reach |
| Rod centres | 50 mm above the base; the pen carriage bottom is 33.5 mm above it, so a notebook up to 30 mm thick (closed) fits. At the first pages one side of the open book is almost the full thickness |
| Belts | stacked CoreXY: belt A 20 mm and belt B 32 mm above the rod centres |
| Base | the owner's 4 MDF boards (18 to 20 mm): two 445 x 455 mm at the back (frame, book), two 480 x 330 mm at the front (idler corners, electronics, page turner); 5 printed straps join them (`hardware/README-base.md`). The book lies fully on the back boards, 10 mm behind the seam |
| Webcam (phase 2) | on a printed L of 25 mm square tubes: a 430 mm post at the back edge of the base board and a 250 mm arm to over the book centre; the webcam hangs about 400 mm above the book |
| Corner columns | each motor mount and idler corner stands on its own printed column, down to the board (the owner has no saw, so no MDF risers) |

`hardware/assembly.py` places every part and reports overlaps with the pen at 9 points of its travel: the corners, the edge midpoints and the centre (0 clashes, 2026-12-07). The check found a deliberate 10 mm overtravel, so it works.

## 7. Page turner (draft)

The notebook has 50 sheets (100 pages). Writing may start on any page, so the right-hand stack is anything from about 5 mm down to one sheet, and the left-hand stack grows to match.

The machine copies the owner's own way (video, 2026-11-27): bend the stack, rub the top sheet free, turn it.

1. The gantry parks at the back.
2. **Lifter** (MG90S, front right): its paddle always lies under the front-right corner of the book. It lifts the corner and bends the right-hand stack, so the sheet edges fan apart.
3. **Rub pad** (SG90 on the pen carriage, rubber pad): the carriage moves the pad over the top sheet near the corner (pad at x 140-145 mm, pen at x 150-155 mm), lowers it, and moves about 10 mm toward the staples. Only the top sheet slides and lifts. This uses the CoreXY motion, so no extra motor.
4. **Page arm** (MG996R at the staples, in front of the book): the gantry parks at the back again. The arm rests on the left. It swings right, its finger (pointing into the book, along the shaft) slides under the lifted corner, and it swings back left with the sheet.
5. **Clamps** (2 x MG90S, outer page edges): their pads lift during the turn and press both outer page edges flat again before writing.
6. The webcam checks that exactly one sheet turned (ruled lines, margin, and the page number if there is one). If the check fails, the machine stops.

Builder's calls (check these):
- All turner servos lie on their side and stay under 25 mm, so the pen carriage (43.5 mm up) passes over them. The two clamp cradles have 60 mm slots: slide them in for pages from 150 to 210 mm wide.
- **Not yet redesigned for 30 mm notebooks (2026-12-19):** the lifter, the clamp fingers and the page arm work at board level, as drawn for a 12 mm book. Test them on the real notebook and raise them before you print phase 2. The rub servo seat now sits 10 mm higher (`RUB_Z`), clear of a 30 mm book; its lever must reach down to the page.
- **Full reach:** the pen travels x = -208 to +208 mm, so it reaches the margin of the left page. The rub servo sits in front of the pen, inside the carriage width, so it does not hit the front idler corners.
- **Control:** the Uno R3 runs GRBL for the 2 motors. The Uno Q (owner's, 4 GB) runs model A, the webcam check and the page turn on its Linux side, drives the 5 page-turner servos from its STM32 side, and sends G-code to the R3 over USB. The laptop is for training and beta tests only.
- **Swing limits (clash check, 2026-12-07):** while the lifter is up, keep the pen at x 155 mm or less, so the carriage stays left of the lifter paddle (x 184-205 mm), and keep the rub pad over the page (gantry y -28 mm or more in the 2026-12-19 layout, where the book centre is at y = 9 mm): further forward, the X rods hit the lifter at 30-35 degrees. Park the gantry at the back before the page arm passes 145 degrees. Stop the page arm at 175 degrees: at 178 degrees it hits the lifter cradle. The clamp fingers swing up to 90 degrees freely. The clamp fingers lie over the outer page edges: the pen cannot write further out than x = +-196 mm where the pen is between y = -23 and +22 mm (the band of each clamp, about 4 ruled lines). If the top margin of your notebook faces the back, move both clamps to the back of the page (`clamp_cradle` in `assembly.py`): then the band is in the margin. Lower the pen only over the page: at the front of its travel the pen is in front of the book, over the resting page arm.
- The turner is the riskiest part. Print and test it on the real notebook before the rest is final: lifter angle, pad rubber and pressure, rub distance, and the arm finger length are all guesses.

## 8. Parts list

The priced bill of materials is `BOM.csv` (2026-12-07): parts to buy now, parts to print now, and a separate "Later: page-turner" section. The artifact "Writing machine: bill of materials" is older. Each store order is above that store's free-delivery threshold, so delivery is free. You print all the printed parts yourself.

## 9. Build notes (CAD complete, 2026-11-29)

- **Belts (standard CoreXY, re-routed 2026-12-07):** each belt runs carriage, its Y-carriage idler, back to its motor, across the back, the idler on the other motor mount, forward to the other Y-carriage idler, carriage: about 1.6 m in one piece. Belt A (20 mm) has its motor at the back left; belt B (32 mm) has its motor at the back right. The two runs across the back cross at different heights. The old route through the front corners left belt B with no motor. The two motor mounts are different parts (`motor_mount` and `motor_mount_b`): the right one holds its motor 12 mm higher and further out. The front corners only clamp the rods. Buy one continuous 5 m open belt and two 20T pulleys (the belt comes without pulleys); joined pieces do not work. Fold each belt end into its clamp slot on the carriage. Belt A ends on the left in a tensioner block, belt B on the right: pull the belt tight by hand, fold its end into the block slot, then turn its M3 x 25 screw to pull the block toward the middle anchor. The screw head sits on the block's outer face and the screw threads into the anchor. Turn it with a 2 mm hex key through the hole in the guide post (fixed 2026-12-08: the first draft put the head between the anchor and the far clamp post, where no tool could turn it). Stop at a 1 mm gap from the anchor (4 mm of travel): the screw tip then stays 0.5 mm short of the far post. Tighten both screws equally, until each belt twangs like the other.
- **Screws:** idler posts and the rub bracket holes are 2.8 mm, so an M3 screw cuts its own thread in the PLA. All M3 screws are button-head hex socket screws (2 mm hex key). Idlers (6): M3 x 25, with a 5 mm M3 washer under and over each idler. Motors, rub bracket: M3 x 10. Pen clamp: M3 x 25 and nut across the two ears on the right of the clamp. Frame feet: 4 x 20 mm wood screws into the base (12: each motor mount has 5, each idler corner 1). Board straps: 4 each (20). Servo cradles: 8; webcam holder foot: 4. Every wood screw is one size, 4 x 20 mm, from one online pack of 100. Pen carriage lower part: 2 M3 x 16. Webcam holder spigots: M3 x 10 (12). No screw goes through the base board, so nothing sticks out under it and the board lies flat. `FASTENERS` in `parts.py` lists every screw; `check.py` checks the lengths and the BOM counts. Motor pulleys: hub up, 1 mm or more above the plate, teeth level with the belt. Turn each motor so its cable socket faces an open side of the mount. Tools: a 2 mm hex key (M3 screws) and a 1.5 mm hex key (pulley grub screws); buy them online with the parts. Page turner (later): the rub servo sits left of the pen clamp; its lever must swing down on its left side, away from the pen.
- **Electronics:** the Uno R3 with the CNC shield, the Uno Q and the XL4015 stand on two M3 nuts per hole (4.8 mm), fixed with M3 x 16 bolts into 2.5 mm pilot holes in the base board, on the front boards, right of the middle seam strap. Left to right: Uno R3 (near the middle, USB and power jacks facing left), XL4015, Uno Q, breadboard. Each motor cable then runs under 0.9 m along the board edges. The motors come without cables: use the two 1 m cables (6-pin JST XH to 4-pin Dupont). If a motor turns the wrong way, turn its Dupont plug round on the shield. The pen-lift servo reaches the board through three 30 cm extensions plugged in a row. At the last extension's female plug: push two male-to-male jumpers into its + and - sockets and into the breadboard 5 V and GND rails, and a male-to-female jumper into its signal socket, with the female end on the shield pin. Its signal goes to the pin that your GRBL servo build uses (usually D11, the Z+ end-stop pin on the CNC shield); its power comes from the breadboard 5 V rail.
- **Power:** the 24 V adapter feeds the CNC shield (motors) and the XL4015. Set the XL4015 to 5.1 V before you connect anything to it, and turn its current trimmer fully clockwise, so it does not limit the current. It feeds the breadboard servo rail and the 5V and GND pins of the Uno Q. Use the 20 AWG red and black pair for every power link: DC jack to CNC shield, DC jack to XL4015, XL4015 to the breadboard rail and to the Uno Q. Use jumper wires for signals only. Do not power the Uno Q from VIN: VIN power does not reach its USB-C port, so the Uno R3 (and in phase 2 the hub and the webcam) gets no power. Power from the 5V pin does reach the port (Arduino forum, 2026), but users report limited current and USB devices that are not found after boot. Test this on the bench first: power the Uno Q from its 5V pin, connect the Uno R3 (in phase 2: the hub with the webcam and the Uno R3), start it cold, and run `lsusb`. If a device is missing, use a powered USB hub. The Uno R3 takes its power from the USB port (the hub in phase 2). Connect all grounds together. The XL4015 gives 5 A at most: move one page-turner servo at a time (an MG996R takes up to 2.5 A when it stalls).
- **Pen guides:** two hardened, ground 6 x 60 mm dowel pins, bought at length (Amazon).
- **Webcam (phase 2):** only the page turner needs the webcam (the line and margin check and the one-sheet check), so the webcam, its holder and the USB hub wait for phase 2. In phase 1 the Uno R3 connects to the Uno Q through the OTG cable, and you set the first line by hand. The holder is 7 printed parts: a foot, 2 post tubes, a joiner, an elbow, an arm tube and an end cap. Each tube is 25 mm square with 1.8 mm walls and prints lying flat. Printed spigots go 20 mm into the tube ends; 2 M3 x 10 screws go through the tube walls into each spigot. Screw the foot to the base at the back edge centre, across the middle seam (4 wood screws 4 x 20 mm). Tie the webcam under the end cap with 2 cable ties, lens down, over the book centre.
- **Motor current:** set each A4988 to about 1.0 A before the first run (Vref = 0.8 V with R100 sense resistors, 0.4 V with R050). At 1.5 A a motor gets hot enough to soften the PLA mount. After 30 minutes of running, a motor must still be comfortable to hold (under about 50 degrees C).
- **Firmware:** build GRBL with `COREXY` enabled in `config.h`, from a GRBL fork with servo support for the pen lift. Home with the two switches (below), then turn on soft limits.
- **Home switches (2026-12-19):** two KW11 roller-lever micro switches (Amazon 5-pack), both at the back-left corner. X: flat on the top of the left Y carriage at its inner edge, roller end at the back; the left belt B clamp post on the pen carriage presses the roller. Y: on the inner face of the left motor mount's rod clamp, lever edge flush with the clamp front; the left Y carriage's back face presses the roller. Each switch: two M3 x 16 into the printed 2.8 mm pilots. If your switch holes do not line up, drill new 2.5 mm pilots. Wiring: use the COM and NO tabs. Run a 2 m red and black pair from each switch to the breadboard (strip 8 mm, twist each end through its tab hole, then tape it; solder it if you have an iron). From the breadboard, male-to-female jumpers go to the CNC shield X- (X switch), Y- (Y switch) and GND pins. Give the X switch wire some slack: it moves with the gantry. GRBL settings: `$5=0` (normally open), `$21=1` (hard limits), `$22=1` (homing on), `$23=1` (X homes toward -x; Y homes toward +y, the back), `$24=100`, `$25=1500`, `$27=2` (back-off), then `$130=408`, `$131=387`, `$20=1` (soft limits). Test each switch first: press it by hand and send `?`; the `Pn:X` or `Pn:Y` flag must show. If an axis homes the wrong way, change `$23`. Each switch takes 8 mm of travel at its end.
- **Small pen lifts (rule for the G-code step, 2026-12-19):** the servo can lift the pen 35 mm, but most lifts must be small. Between strokes of one word, lift the tip only about 2 mm above the page under it. Lift it fully only to cross the book edge or to park. A small lift is faster and keeps the strokes close to how a hand writes. Calibrate the servo angle for "tip on the page" and for "tip 2 mm up" on the real notebook, and keep both values in the machine settings.
- **Acceleration tuning (on the real machine, 2026-12-19):** the GRBL values are guesses until the machine is built. Start at `$110=$111=6000` mm/min (maximum speed) and `$120=$121=500` mm/s2 (acceleration). Draw a test square of 50 mm and a row of small "o" letters at writing speed. Raise `$120`/`$121` in steps of 250 until the corners show ripples or a motor skips (the square does not close). Then set them 30 % lower than that value. Do the same with `$110`/`$111`. Repeat after any change to the belts or the motor current.
- **X rods:** the Y-carriage bores are 1 mm deeper than needed at each end, so an X rod up to 502 mm long still fits.
- **Motors:** the 17HS4401S is 40 mm long. Its M3 holes are about 4.5 mm deep: the 6 mm motor plate leaves 4 mm of an M3 x 10 in the motor. The pulley top stands about 1.5 mm above the shaft end; its grub screws still grip the shaft.
- **Print phases** (`PHASES` in `parts.py`, files in `hardware/out/print/`). Open each `.gcode.3mf` in Bambu Studio and print its plates. No later phase changes or removes a part of an earlier phase: each later part bolts to holes that the earlier parts or the base board already have.
  1. `first`: the fit test (shorter since 2026-12-19: no extrusion socket).
  2. Phase 1, the machine (283 g, about 38 h 30 min), in five batches. Print them in this order:
     - `phase1_a_pen_head`: pen carriage, its lower part, pen slider, lift horn. 9 h 5 min. Test the LM8UU and guide pin fits in it. The slider STL is turned 45 degrees (pen bore vertical) and stands on a small flat chamfer; the slicer adds a little tree support.
     - `phase1_b_y_carriages`: 2 Y carriages, 2 belt tensioners. 6 h 49 min.
     - `phase1_c_corners_straps_light`: 2 idler corners, 5 board straps, with the light profile. 7 h 3 min (2 plates).
     - `phase1_d_motor_left`: the left motor mount (belt A). 7 h 17 min.
     - `phase1_e_motor_right`: the right motor mount (belt B). 8 h 19 min.
     The machine writes after batch e; set the first line by hand; the webcam comes with phase 2.
  3. `phase2_page_turner`: 1 MG90S cradle, 2 slotted MG90S clamp cradles, 1 MG996R cradle, lifter finger, 2 clamp fingers, page arm, rub bracket, rub lever. 70 g, about 10 h (2 plates).
- **Print settings** (`hardware/slicer/`, Generic PLA, 0.20 mm layers, tree supports): every batch uses `strong.json` (3 walls, 15 % gyroid infill), except a folder whose name ends in `_light`: it uses `light.json` (2 walls, 10 % gyroid). Only the idler corners and the straps print light: they hold the rod ends and the boards. The motor mounts stay strong: their columns also carry a motor and the belt pull. The tensioners stay strong for their screw threads. After any change to `parts.py`, run `parts.py`, then `slicer/phases.py`: it slices each phase and checks that each file opens and holds every part. Phase 1 uses 283 g (215 g before 2026-12-19; 315 g with the 40 mm book).
- **No supports under the pen carriage (2026-12-09):** its lower guide arm and the plate below the body are a separate part, `pen_carriage_lower`, held by two screws up into the carriage (M3 x 16 since 2026-12-19). Before, the whole 63 x 50 mm body underside printed on tree supports. The rub bracket's plate and beam now reach the seat bottom, so it also prints flat.
- **Rewrite (2026-12-09), less filament and fewer parts:** MDF risers replace the printed columns under the frame corners (idler corner 14 cm3, was 26; each motor mount stands 12 or 24 mm lower). An MDF post and arm replace the printed mast, elbow, camera plate and the extrusion. Nuts replace the 12 printed board standoffs. Wood screws replace the M4 bolts, and jumper caps replace the female-to-female jumpers. Washers were added under and over each idler (the BOM had none).
- **No saw, no shop, thicker books (2026-12-19):** the owner has no saw and buys online only. Printed columns replace the MDF risers. The owner's 4 home boards replace the cut base board, joined by 5 printed straps. Dowel pins bought at 70 mm replace the cut 6 mm rod. One online pack of 4 x 20 mm wood screws replaces the shop screws and the glue. The Y rods grow to 500 mm (4 x 500 mm rods, one Amazon pack, cost less than the old 400 + 500 mm rods). Notebooks up to 40 mm thick: the rods are 10 mm higher and the pen lift travels 45 mm. The fit test lost its unused 20 x 20 extrusion socket.
- **30 mm books, home switches, light batch (2026-12-19, later):** the thickest notebook is now 30 mm: the rods are 50 mm above the board, the pen lift travels 35 mm, the lift horn reaches 18 mm and the guide pins are 6 x 60 mm. Two home switches replace the hand homing. The idler corners and the straps print with the light profile; the tensioners moved to batch b. Phase 1: 283 g, about 38 h 30 min (was 315 g, 42 h 40 min). The A4988 drivers stay: TMC2209 drivers cost about Rs 950 more for two. Four stores stay: dropping one costs Rs 580 or more.
- **Webcam holder (2026-12-18):** a printed L of 25 mm square tubes replaces the MDF post and arm, which felt weak. The webcam and the USB hub move to phase 2.
- **Print check (2026-12-09):** `check.py` found a 0.6 mm wall between the belt-A hex-key hole and the belt slot on the pen carriage; the hole also broke out of the guide post side. The key hole is now 3.0 mm (a 2 mm hex key still fits) and each tensioner guide post is 1.5 mm wider outward: walls 0.9 mm and 1.5 mm. Every part now passes the check.
- **Camera view:** the gantry hides part of the book from the camera at every park position. Take two images, one with the gantry parked at the back and one at the front, and join them in software.
- **MG996R cradle:** its floor and walls are 1.5 mm, not 2 mm, so its top stays 1 mm under the rub seat when the pen writes at the front of the page.
- **Y rods:** the rod clamps have through bores. Set each rod end flush with the outer face of its clamp, at both ends.
- The clash check runs 9 gantry positions and covers the pen slider at three heights (lowest, highest, and the tip on the 30 mm book), both home switches, the pen (a 20 mm cone and a 12 mm barrel, leaning 45 degrees), the pen-lift servo, the rub servo and its lever (up), the electronics on the front boards, the 5 board straps, and both belts with every idler and pulley: 0 clashes. It also reports any part that stands off the base board. It also turns each page-turner arm through its full swing (within the limits in section 7).

## 10. Open

- Fits (`PRESS`, `SLIDE`, `M3_TAP`) need a test print. Print `hardware/out/print/first/1x_fit_test.stl` first, with the settings you will use for the parts. It takes about 2 h 22 min on the P1S (`fit_test_P1S.gcode`, standard 0.20 mm process, no supports). Its holes, left to right: LM8UU (press), 8 mm rod (press), pen grip (press), 6 mm pin (press), 6 mm pin (slide), M3 clearance, M3 self-tap, servo screw, belt slot, then two horizontal holes (LM8UU press, 8 mm rod press). The carriages, motor mounts and idler corners print their bearing and rod holes horizontally, with a flat-topped teardrop shape so they need no support inside (fixed 2026-12-08: round horizontal holes filled with tree supports, and the fit test had only vertical holes). Judge the LM8UU and 8 mm rod fits in the horizontal holes and tune `PRESS_H`; judge the pen and 6 mm pin fits in the vertical holes and tune `PRESS`. You need the bought parts for this: an LM8UU, a rod, a dowel pin, the pen, an M3 screw, a servo screw, and the belt. Push in the real part. Fold a belt end into the slot: it must go in with firm force and not pull out. A press fit needs firm hand force and then holds; a slide fit moves freely without play. If a fit is too tight, increase `PRESS`, `PRESS_H` or `SLIDE` in `parts.py` by 0.05 mm; if too loose, decrease it. For `M3_TAP`, an M3 screw must cut a thread without splitting the plastic. Then run `parts.py` again.
- Servo sizes in `parts.py` (SG90, MG90S, MG996R: tab depth, shaft position, horn reach) are typical values. Measure your servos before you print the parts that hold them. Glue each printed arm hub to its servo horn: the centre screw alone does not stop it turning.
- Page turner: test on the real notebook (section 7).
- The 500 mm X rods sag about 0.1 mm in the middle under their own weight. This changes the pen pressure a little, not the pen position. Upgrade to 10 mm rods or MGN12 rails if the line thickness varies across the page.
