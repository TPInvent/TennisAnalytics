"""Theory deck 2 — YOLO object detection, ending on this repo's YOLOv11 player detector."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import slides  # noqa: E402

st.set_page_config(page_title="YOLO · Tennis CV", page_icon="🟦", layout="wide")
st.title("🟦 YOLO Object Detection")
st.caption("Single-shot detection — and how this repo uses YOLOv11 for players.")

N = 7

SLIDES = [
    # 1 — title
    f"""
    <section class="slide">
      <span class="slide-num">01 / {N}</span>
      <h1>YOLO</h1>
      <p class="subtitle">"You Only Look Once" — detection at video speed</p>
      <div class="epigraph">A CNN heatmap finds <em>one</em> thing per channel. YOLO finds
        <em>many</em> objects — with class and box — in a single forward pass.</div>
      <div class="callout callout-note"><span class="icon">🎯</span>
        <p>This deck: detection vs. classification → the grid idea → boxes &amp; confidence →
        NMS → why it's fast → the repo's <span class="hl">YOLOv11 player detector</span>.</p></div>
      <div class="footer">Data Science Jour Fixe · Tennis Analytics</div>
    </section>
    """,
    # 2 — detection vs classification
    f"""
    <section class="slide">
      <span class="slide-num">02 / {N}</span>
      <h1>Detection ≠ classification</h1>
      <div class="cols">
        <div>
          <h3 style="color:var(--accent)">Classification</h3>
          <p>"Is there a player?" → one label for the whole image. <strong>What</strong>, not
            <strong>where</strong>.</p>
        </div>
        <div>
          <h3 style="color:var(--green)">Detection</h3>
          <p>"Where is each player?" → a <span class="hl">bounding box + class + confidence</span>
            for every object, possibly many per frame.</p>
        </div>
      </div>
      <div class="callout callout-note"><span class="icon">🎾</span>
        <p>For analytics we need detection: two players, their positions on court, every frame —
        boxes we can later project onto a court minimap.</p></div>
    </section>
    """,
    # 3 — single-shot grid
    f"""
    <section class="slide">
      <span class="slide-num">03 / {N}</span>
      <h1>The single-shot grid idea</h1>
      <p>YOLO splits the image into a grid. Each cell is responsible for predicting objects whose
        centre falls inside it — all cells, all objects, in <span class="hl">one pass</span>.</p>
      <div class="grid-demo">
        <div></div><div></div><div></div><div></div><div></div><div></div><div></div>
        <div></div><div></div><div class="hit"></div><div></div><div></div><div></div><div></div>
        <div></div><div></div><div></div><div></div><div></div><div></div><div></div>
        <div></div><div></div><div></div><div></div><div class="hit"></div><div></div><div></div>
        <div></div><div></div><div></div><div></div><div></div><div></div><div></div>
      </div>
      <p>Contrast with older detectors (R-CNN) that ran a classifier over <em>thousands</em> of
        region proposals. YOLO turns detection into a <span class="hl">single regression</span> over
        the whole image — hence the speed.</p>
    </section>
    """,
    # 4 — boxes, objectness, class confidence
    f"""
    <section class="slide">
      <span class="slide-num">04 / {N}</span>
      <h1>Boxes, objectness &amp; class confidence</h1>
      <p>For each prediction the network outputs:</p>
      <ul>
        <li><strong>Box</strong> — centre (x, y), width, height. Anchor/grid-relative, then decoded to pixels.</li>
        <li><strong>Objectness</strong> — probability that a box contains <em>any</em> object.</li>
        <li><strong>Class scores</strong> — probability per class (player, ball, …).</li>
      </ul>
      <div class="math">confidence = objectness × class_probability</div>
      <p>Early YOLO used hand-picked <span class="hl">anchor boxes</span> as size priors; modern
        versions (incl. v11) are largely <span class="hl-green">anchor-free</span>, predicting box
        geometry directly — fewer hyperparameters, cleaner training.</p>
    </section>
    """,
    # 5 — NMS
    f"""
    <section class="slide">
      <span class="slide-num">05 / {N}</span>
      <h1>Non-Max Suppression (NMS)</h1>
      <p>One object often fires several overlapping boxes. <span class="hl">NMS</span> cleans up:</p>
      <ol>
        <li>Sort candidate boxes by confidence.</li>
        <li>Keep the top box; drop any box that overlaps it too much (high <span class="hl">IoU</span>).</li>
        <li>Repeat on the rest.</li>
      </ol>
      <div class="math">IoU = area(overlap) / area(union)   →   drop if IoU &gt; threshold</div>
      <div class="callout callout-warn"><span class="icon">⚠️</span>
        <p>The <span class="hl">confidence threshold</span> (this repo uses <code>conf=0.3</code>)
        and the IoU threshold are the knobs that trade <strong>precision vs. recall</strong> —
        you can feel this live with the Lab's slider.</p></div>
    </section>
    """,
    # 6 — why fast
    f"""
    <section class="slide">
      <span class="slide-num">06 / {N}</span>
      <h1>Why it's fast enough for live video</h1>
      <ul>
        <li><span class="hl">One forward pass</span> per frame — no region-proposal stage.</li>
        <li>A single fully-convolutional network → great GPU utilisation.</li>
        <li>Small variants run in <strong>milliseconds</strong>; real-time at 30+ FPS.</li>
      </ul>
      <div class="callout callout-tip"><span class="icon">💡</span>
        <p>The player model here is small enough to run a <strong>single image on CPU in well
        under a second</strong> — which is exactly the live-demo path in the Lab.</p></div>
    </section>
    """,
    # 7 — repo usage
    f"""
    <section class="slide">
      <span class="slide-num">07 / {N}</span>
      <h1>In this repo: <span class="hl">YOLOv11 for players</span></h1>
      <p>From <code>Inference_Player.py</code>, via the <code>ultralytics</code> library:</p>
      <div class="math">model = YOLO("YOLOv11_Player.pt")<br>model.predict(image, conf=0.3, device=cuda_or_cpu)</div>
      <ul>
        <li><strong>Fine-tuned</strong> YOLOv11 on tennis footage for the <em>player</em> class (class 0).</li>
        <li>Keep detections with <span class="hl">conf ≥ 0.3</span>.</li>
        <li>Select the <span class="hl">top-2 by confidence</span> — a singles match has two players.</li>
        <li>Box bottom-centre → later projected onto the court minimap via homography.</li>
      </ul>
      <div class="callout callout-note"><span class="icon">➡️</span>
        <p>Now see it run: open the <strong>Interactive Lab</strong>, pick an image, and watch the
        boxes, confidences and latency appear.</p></div>
      <div class="footer">Thanks! → Interactive Lab</div>
    </section>
    """,
]

slides.render_deck("yolo", SLIDES, height=660)

with st.expander("Speaker notes (Markdown fallback)"):
    st.markdown(
        "- **Detection vs classification**: boxes + class + confidence per object.\n"
        "- **Grid / single-shot**: one regression over the whole image — the speed story.\n"
        "- **confidence = objectness × class prob**; v11 is largely anchor-free.\n"
        "- **NMS**: IoU-based dedup; conf=0.3 in `Inference_Player.py`.\n"
        "- **Repo**: fine-tuned YOLOv11, class 0 = player, top-2 selection for singles."
    )
