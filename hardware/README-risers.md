# MDF risers and base board

The risers lift the four frame corners, so the printed corner parts stay short. Numbers come from `parts.py` (`RISERS`) and `assembly.py`.

## Cut list (12 mm MDF, from the base board offcut)

| Corner | Pieces | Size (X x Y) | Stack height |
|---|---|---|---|
| Back left (motor mount, belt A) | 1 | 75 x 83 mm | 12 mm |
| Back right (motor mount, belt B) | 2 | 75 x 83 mm | 24 mm |
| Front left (idler corner) | 3 | 44 x 20 mm | 36 mm |
| Front right (idler corner) | 3 | 44 x 20 mm | 36 mm |

## Where each stack goes (base board 600 x 580 mm, seen from above, the electronics strip at the front)

| Stack | Gap to the side edge | Gap to the back edge | Gap to the front edge |
|---|---|---|---|
| Back left | 15 mm from the left edge | 14 mm | - |
| Back right | 2 mm from the right edge | 14 mm | - |
| Front left | 16 mm from the left edge | - | 116 mm |
| Front right | 16 mm from the right edge | - | 116 mm |

A position error of 2 mm is fine: the rods set the real distances.

## Steps

1. Glue each stack together and to the base board (Fevicol SH). Weigh it down for 8 hours.
2. Push the rods into the printed parts and stand the frame on the risers.
3. Drill 2.5 mm pilot holes, 20 mm deep, through the printed foot holes.
4. Fix the feet with 4 x 20 mm wood screws.
5. Put each board (Uno R3, Uno Q, XL4015) on the front strip. Drill 2.5 mm pilot holes, 10 mm deep, through its holes.
6. Fix each board with M3 x 16 bolts, with two M3 nuts under each hole as spacers.
