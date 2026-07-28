# Shorts Object Remover — MVP

The minimal, real version of the pipeline from the full blueprint, scoped to
what you actually need right now: no GPU laptop, no desktop app yet — just
remove an object from a Short using rented Colab/Kaggle GPU time.

## What's here

```
shorts-object-remover/
├── README.md                  # this file
├── requirements.txt
├── colab_quickstart.ipynb     # upload this to Colab/Kaggle and run it
└── src/
    ├── pipeline.py            # the actual pipeline: mask -> propagate -> inpaint -> mux audio
    └── preview_frame.py        # shows frame 0 with a coordinate grid, for picking --point/--box
```

## The model choices, briefly

- **SAM 2** (`facebook/sam2.1-hiera-large`) for turning your click/box into a mask and
  tracking it across the whole clip. Apache 2.0, mature, works great on a free-tier T4.
  (SAM 3 is the newer, text-promptable option from the earlier blueprint - worth
  swapping in later once you want "type a description" instead of clicking, but its
  license terms need a quick read first, and SAM 2 is simpler to get running today.)
- **ProPainter** for the actual inpainting. Fast, well-documented, auto-downloads its
  own checkpoints, and comfortably fits a free-tier GPU for a Short-length clip. It
  won't remove an object's shadow/reflection on its own — if that's visible in your
  result, bump `--mask-dilation` up (try 8-12) when you re-run.

This intentionally skips the diffusion-based "Quality mode" (MiniMax-Remover/ROSE)
from the full blueprint for now — they need more VRAM and setup than is worth it
before you've confirmed the basic loop works on your actual footage.

## Workflow: VS Code (local) -> GitHub -> Colab/Kaggle (GPU) -> back to you

You have no local GPU, so the split is:

1. **Write and edit code here, in VS Code**, using this repo.
2. **Push it to GitHub** (`git init`, `git add .`, `git commit`, push to a repo you create
   on github.com). Doesn't need to be public.
3. **Open `colab_quickstart.ipynb`** in Google Colab (colab.research.google.com > Upload
   notebook) or Kaggle (create a new Notebook > File > Upload Notebook).
4. In the notebook, `git clone` your repo (cell 1), install deps + clone ProPainter
   (cell 2), upload your clip (cell 3), and run.
5. Download the finished `final.mp4` at the end.

Since you already use Kaggle for GPU work, Kaggle's fine here too — its main practical
difference from Colab is a shared 30 GPU-hrs/week quota across all your notebooks
(rather than Colab's daily reset), and file upload via "Add Data" instead of Drive/the
upload widget. Either works for this; the notebook has a note at the relevant cell.

**You don't need to re-clone/reinstall every single run** — as long as the Colab/Kaggle
session stays alive, just re-run cell 5 onward for a new clip or a different point/box.

## Running it

```bash
python src/pipeline.py \
    --video my_short.mp4 \
    --point 540 960 \
    --propainter-repo ProPainter \
    --output final.mp4
```

Or with a box instead of a point:

```bash
python src/pipeline.py \
    --video my_short.mp4 \
    --box 420 800 700 1200 \
    --propainter-repo ProPainter \
    --output final.mp4
```

Use `src/preview_frame.py` (or the notebook cell that calls it) to read off the
X/Y coordinates by eye first — there's no click-to-select UI yet.

## What to actually test first

Since this is going on a published channel, run it on 2-3 real Shorts before trusting
it on anything you care about:

- One with a **static or slow-panning camera** and a clearly isolated object — this is
  the easy case and should look clean.
- One where the object **casts a visible shadow or sits on a reflective surface** — this
  is where you'll likely need to raise `--mask-dilation`, and where you'll see the
  ceiling of what ProPainter alone can do (this is exactly the gap the diffusion-based
  "Quality mode" models close, if you end up needing it later).
- One with **some camera motion or a moving object** — checks that SAM 2's tracking
  holds up, not just the inpainting.

## Next steps, in order

1. Get this running end-to-end on one real clip today.
2. If tracking loses the object partway through (common with occlusion or fast motion),
   that's the manual-correction gap from the full blueprint (Part 12) — for now, the
   practical fix is picking a cleaner reference frame/point, not building correction UI yet.
3. If shadow/reflection ghosting is a real problem for your content, that's the point to
   add MiniMax-Remover or ROSE as a second, swappable inpainting backend — not before.
4. Only once the *results* are good enough to publish should the desktop-app UI
   (Parts 4-9 of the full blueprint) be worth building — it's real engineering effort
   that doesn't improve output quality, only editing speed.