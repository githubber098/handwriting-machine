# The base: 4 home MDF boards

You need no saw and no timber shop. The base is the 4 MDF boards you have. Printed straps join them. Each frame corner part stands on its own printed column. Numbers come from `parts.py` (`BOARD_BACK`, `BACK_BOARD`, `FRONT_BOARD`) and `assembly.py`.

## Layout (seen from above, the writer at the front)

| Boards | Size (x by y) | Where |
|---|---|---|
| 2 back boards | 445 x 455 mm each | Side by side: 890 x 455 mm. They carry the motor mounts, the book and the webcam post (phase 2). |
| 2 front boards | 480 x 330 mm each | Side by side, in front of the back boards: 960 x 330 mm. They carry the idler corners, the electronics and the page turner (phase 2). |

The whole base is 960 mm wide and 785 mm deep. Put the book fully on the back boards, 10 mm behind the seam: then no seam is under the paper.

## Straps (5 printed, 60 x 40 x 4 mm, 4 wood screws 4 x 20 mm each)

| Strap | Across | Where |
|---|---|---|
| 1 | Middle seam of the back boards | Behind the book (y = 185 mm in `assembly.py`) |
| 2, 3 | Middle seam of the front boards | 160 mm and 290 mm in front of the cross seam |
| 4, 5 | Cross seam (back boards to front boards) | 400 mm left and right of the middle |

## Steps

1. Lay the 4 boards on a flat floor in the layout above. Push the seams tight.
2. Put each strap on top, across its seam. Drill 2.5 mm pilot holes, 14 mm deep, through its holes. Do not drill through the board.
3. Fix each strap with 4 wood screws 4 x 20 mm.
4. Push the rods into the printed parts and stand the frame on the base.
5. Drill 2.5 mm pilot holes, 14 mm deep, through the printed foot holes. Fix the feet with 4 x 20 mm wood screws.
6. Put each board (Uno R3, Uno Q, XL4015) on the front boards, right of strap 2. Drill 2.5 mm pilot holes, 10 mm deep, through its holes.
7. Fix each board with M3 x 16 bolts, with two M3 nuts under each hole as spacers.

A position error of 2 mm is fine: the rods set the real distances.
