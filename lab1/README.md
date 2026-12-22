# Lab 1 — Change It and See

**AIML ZG525 Computer Vision · 90 minutes, hands-on · contact sessions 1, 2 and 3**

The student changes a picture and watches whether the computer can still find
its way around it. That is the whole lab. No rates, no checkpoints, no
arithmetic.

It still arrives where the measured version arrived — a corner detector with
the obvious descriptor survives photometric change and is destroyed by
geometric change — but it gets there by looking rather than by computing.

## What to give the students

| file | |
|---|---|
| `Lab 1 - Change It and See (90 min).ipynb` | the notebook, with all outputs saved |
| `photos.npz` | 0.4 MB — 8 photographs, must sit **beside** the notebook |
| `AIML ZG525 - Lab 1 Worksteps.pdf` | one page: what to do, the four calls, changes worth trying |
| `requirements.txt` | the four packages, pinned to what it was tested on |

**opencv-python, pillow and numpy.** No model, no GPU, nothing to download —
Colab has all three. Every call takes about a second.

## It runs live

The measured version precomputed a 45-setting sweep because every rate had to
be reproducible. Nothing here is a rate, so **OpenCV runs in the session** and
the student can rotate by any angle they like rather than one of ten.

Four functions, and that is the entire interface:

```python
photo(0)
show(a, b, titles=["before", "after"])
change(picture, rotate=15, brighter=40, blur=2, contrast=1.6, scale=0.5, jpeg=20)
match(before, after, method="sift")
```

## Edges and corners, then matching

§2 is Canny and Harris, one call each, added because contact session 3 covers
both and the lab was using Harris inside `match` without the student ever
seeing a corner.

```python
edges(picture, low, high)     # Canny. Two thresholds.
corners(picture)              # Harris. Draws the strongest it found.
```

Four exercises, each with something to write down:

1. **The threshold hunt** — a pair that keeps the outline and loses the
   texture. Under five per cent of the picture is a useful target.
2. **What the second threshold buys** — set both equal and hysteresis is off,
   so a faint stretch in the middle of a strong contour is no longer rescued.
   150/150 marks 9.2 per cent of the picture, 50/150 marks 15.7, and the
   difference is visible as contours that stop breaking into dashes.
3. **Edges and corners side by side** — pick any long smooth edge and look for
   a line of corners along it. There isn't one, because along an edge you can
   slide the window and nothing changes.
4. **An exact half turn** — `im[::-1, ::-1]`, not `change(rotate=180)`.
   Reversing both axes resamples nothing; a warp would shift this picture's
   columns one place over and drop one. Both counts come out **4,833**, so
   Harris does not care which way up the world is. That is the setup for §4,
   where the matching fails under a rotation the detector shrugs off.

**The blur cell at the end of §2 is the one to slow down on.** Canny collapses
from 20,447 edge pixels to 1,582, as anyone would predict. Harris appears to
go the other way, 4,833 corners to 8,137 — and it has not improved. The
threshold is one per cent of the strongest response *in that same picture*,
and blur weakens the strongest response more than the rest, so more pixels
clear a bar that has itself dropped. A count that moves because the bar moved
is a good thing for students to meet early, and it is in the notebook prose.

## The payoff is the picture, not the number

`match` draws a line for every point it believes is the same point. That is
the whole teaching device: under a brightness change the lines are a tidy
horizontal comb, and under a small rotation they are a fan of nonsense. A
student sees it before they read the count.

From the saved run, on photograph 0:

| change | patch | sift |
|---|---|---|
| brighter by 60 | **197 of 243** matched | |
| rotated 5° | 150 of 243 | |
| rotated 15° | **0 of 243** | **193 of 300** |

Zero. Not degraded — zero, at an angle the student can barely see, while every
corner is still plainly there and SIFT still finds 193 of them.

## The teaching moments

**§1, the uint8 trap.** Brightening by adding 40 to a `uint8` array wraps 230
round to 14, so the brightest parts of the picture turn black. Worth letting
them see once; it is the kind of bug that survives code review because the
code looks right.

**§2 is the lab.** Have them guess what rotation will do before they run it.
Everyone expects some degradation; nobody expects zero at fifteen degrees.
Then let them hunt for the angle — it falls apart somewhere between 5 and 15.

**§3, the honest wrinkle.** SIFT is not better at everything. Ask them to find
a change where the raw patch beats it; brightness and contrast both do. A
descriptor built to ignore rotation is throwing away information a raw patch
keeps. Invariance is bought, never given.

## The measured version is still there

`D:\Computer Vision\Lab1` holds the earlier version, *Finding the Same Point
Twice* — the same findings reached by computing match rates across a
precomputed 45-setting sweep, with eight checkpoints and a `check()` harness.
Nothing in it was deleted.

Use that one if you want the measurement and the arithmetic; use this one if
you want the hour spent changing pictures. They do not combine: the measured
version needs `pixels_and_features.npz` and no OpenCV, this one needs OpenCV
and no precomputed sweep.

## `build/` — how this was made

| script | |
|---|---|
| `make_photos1.py` | strips the 8 photographs out of the measured lab's data file |
| `build_lab1_simple.py` | writes the notebook |
| `execute_lab1_simple.py` | runs it and saves the outputs |
| `build_lab1_simple_worksteps.py` | the one-page sheet |

`execute_lab1_simple.py` runs under **broncho_fix**, which has OpenCV. It does
not use matplotlib: that environment's Agg backend DLL is blocked by an
Application Control policy, so the notebook shows pictures with PIL through
`IPython.display` and the executor stands in for `display()` to capture them.
That also means students need one fewer library.
