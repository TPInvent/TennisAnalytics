"""Theory deck 1 — Convolutional Neural Networks, ending on this repo's BallTrackNet."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import slides  # noqa: E402

st.set_page_config(page_title="CNNs · Tennis CV", page_icon="🧠", layout="wide")
st.title("🧠 Convolutional Neural Networks")
st.caption("From a sliding kernel to the BallTrackNet heatmap used in this repo.")

N = 8

SLIDES = [
    # 1 — Title
    f"""
    <section class="slide">
      <span class="slide-num">01 / {N}</span>
      <h1>Convolutional Neural Networks</h1>
      <p class="subtitle">How a network learns to <em>see</em> a tennis ball</p>
      <div class="epigraph">A CNN doesn't look at pixels one by one — it slides small
        pattern-detectors across the image and builds up meaning, layer by layer.</div>
      <div class="callout callout-note"><span class="icon">🎯</span>
        <p>Goal of this deck: build intuition for <span class="hl">convolution → features →
        pooling → encoder/decoder</span>, then map it onto the real
        <span class="hl-green">BallTrackNet</span> in <code>Inference_Ball_TrackNet.py</code>.</p></div>
      <div class="footer">Data Science Jour Fixe · Tennis Analytics</div>
    </section>
    """,
    # 2 — Convolution
    f"""
    <section class="slide">
      <span class="slide-num">02 / {N}</span>
      <h1>Convolution = a sliding kernel</h1>
      <p>A <span class="hl">kernel</span> is a tiny grid of weights (e.g. 3×3). We slide it
        over the image; at each position we multiply-and-sum the overlap. The result is a new
        image that lights up where the kernel's pattern appears.</p>
      <div class="grid-demo">
        <div></div><div></div><div></div><div></div><div></div><div></div><div></div>
        <div></div><div class="kernel"></div><div class="kernel"></div><div class="kernel"></div><div></div><div></div><div></div>
        <div></div><div class="kernel"></div><div class="kernel"></div><div class="kernel"></div><div></div><div class="hit"></div><div></div>
        <div></div><div class="kernel"></div><div class="kernel"></div><div class="kernel"></div><div></div><div></div><div></div>
        <div></div><div></div><div></div><div></div><div></div><div></div><div></div>
      </div>
      <p>Same kernel, every location → <span class="hl">weight sharing</span>. Far fewer
        parameters than a dense layer, and the detector is <strong>translation-invariant</strong>:
        a ball looks like a ball wherever it is on court.</p>
      <div class="math">out[i,j] = Σ<sub>u,v</sub> kernel[u,v] · image[i+u, j+v] (+ bias)</div>
    </section>
    """,
    # 3 — feature maps + ReLU
    f"""
    <section class="slide">
      <span class="slide-num">03 / {N}</span>
      <h1>Feature maps &amp; ReLU</h1>
      <p>One kernel makes one <span class="hl">feature map</span>. A conv layer learns
        <em>many</em> kernels in parallel — edges, corners, colour blobs, textures — so a layer
        with 64 filters outputs 64 stacked feature maps.</p>
      <h2>Why ReLU?</h2>
      <div class="math">ReLU(x) = max(0, x)</div>
      <p>After each convolution we apply a non-linear activation. Without it, stacking convs
        would collapse into a single linear filter. ReLU keeps positive responses, zeroes the
        rest — cheap, and it lets the network compose simple features into complex ones.</p>
      <div class="callout callout-note"><span class="icon">🧩</span>
        <p>In this repo every conv is a <code>ConvBlock = Conv2d → ReLU → BatchNorm2d</code>.
        <span class="hl">BatchNorm</span> normalises activations so training stays stable.</p></div>
    </section>
    """,
    # 4 — pooling
    f"""
    <section class="slide">
      <span class="slide-num">04 / {N}</span>
      <h1>Pooling &amp; downsampling</h1>
      <p><span class="hl">Max-pooling</span> takes the strongest response in each 2×2 window,
        halving width and height. We lose precise location but gain:</p>
      <ul>
        <li><strong>A bigger receptive field</strong> — deeper neurons "see" more of the image.</li>
        <li><strong>Cheaper compute</strong> — fewer pixels to process.</li>
        <li><strong>Some robustness</strong> — small shifts don't change the pooled value.</li>
      </ul>
      <div class="math">288×512  →pool→  144×256  →pool→  72×128  →pool→  36×64</div>
      <p>This shrinking stack of ever-richer feature maps is the <span class="hl">encoder</span>
        (the "what's in the image?" path).</p>
    </section>
    """,
    # 5 — encoder/decoder + skips
    f"""
    <section class="slide">
      <span class="slide-num">05 / {N}</span>
      <h1>Encoder–decoder (U-Net) + skip connections</h1>
      <div class="cols">
        <div>
          <h3 style="color:var(--accent)">Encoder (down)</h3>
          <p>Convolutions + pooling compress the image into <em>what</em> is present, but throw
            away <em>where</em>.</p>
        </div>
        <div>
          <h3 style="color:var(--green)">Decoder (up)</h3>
          <p><span class="hl-green">Upsampling</span> grows the maps back to full resolution so we
            can output a per-pixel answer (a heatmap).</p>
        </div>
      </div>
      <h2>Skip connections</h2>
      <p>Pure decoding gives blurry blobs. <span class="hl-purple">Skip connections</span>
        concatenate the matching high-resolution encoder map back in, restoring sharp spatial
        detail. That "U" shape — down, then up with cross-links — is the <strong>U-Net</strong>.</p>
      <div class="callout callout-tip"><span class="icon">💡</span>
        <p>Detecting a tiny fast ball needs both: <em>context</em> (encoder) to know it's a ball,
        and <em>precision</em> (skips) to pin the exact pixel.</p></div>
    </section>
    """,
    # 6 — BallTrackNet layers
    f"""
    <section class="slide">
      <span class="slide-num">06 / {N}</span>
      <h1>The real net: <span class="hl-green">BallTrackNet</span></h1>
      <p>Straight from <code>Inference_Ball_TrackNet.py</code>. Input = <strong>5 stacked frames</strong>
        (5×3 = 15 channels) so motion helps find the ball.</p>
      <div class="netflow">
        <span class="layer down">in 15ch</span><span class="arrow">→</span>
        <span class="layer down">conv1·2 (64)</span><span class="arrow">→</span>
        <span class="layer">pool</span><span class="arrow">→</span>
        <span class="layer down">conv3·4 (128)</span><span class="arrow">→</span>
        <span class="layer">pool</span><span class="arrow">→</span>
        <span class="layer down">conv5·6·7 (256)</span><span class="arrow">→</span>
        <span class="layer">pool</span><span class="arrow">→</span>
        <span class="layer down">conv8·9·10 (512)</span>
      </div>
      <div class="netflow">
        <span class="layer up">up ×2</span><span class="arrow">+</span>
        <span class="layer skip">skip 256</span><span class="arrow">→</span>
        <span class="layer up">conv11·12·13 (256)</span><span class="arrow">→</span>
        <span class="layer up">up + skip 128</span><span class="arrow">→</span>
        <span class="layer up">conv14·15 (128)</span><span class="arrow">→</span>
        <span class="layer up">up + skip 64</span><span class="arrow">→</span>
        <span class="layer up">conv16·17 (64)</span><span class="arrow">→</span>
        <span class="layer">1×1 conv → sigmoid</span>
      </div>
      <div class="math">torch.cat([up1, x3]) → conv11…  # the skip connections, in code</div>
    </section>
    """,
    # 7 — output heatmap
    f"""
    <section class="slide">
      <span class="slide-num">07 / {N}</span>
      <h1>Output: a heatmap, not coordinates</h1>
      <p>The final <span class="hl">1×1 convolution + sigmoid</span> produces a probability map:
        every pixel gets "how likely is the ball here?" in [0, 1].</p>
      <h2>From heatmap to a point</h2>
      <ul>
        <li>Threshold the map at 0.5 → a binary blob.</li>
        <li>Run <span class="hl">connected-component analysis</span> (<code>cv2.connectedComponentsWithStats</code>).</li>
        <li>Take the <strong>centroid of the largest blob</strong> as the ball position.</li>
        <li>Scale back up from the 512-wide model space to the original frame.</li>
      </ul>
      <div class="math">position = centroid(largest_component(heatmap &gt; 0.5)) · (width / 512)</div>
      <div class="callout callout-note"><span class="icon">📌</span>
        <p>The court-keypoint model (<code>Court_TN</code>) is the <em>same</em> U-Net, but with
        <strong>15 output channels</strong> — one heatmap per court landmark.</p></div>
    </section>
    """,
    # 8 — recap
    f"""
    <section class="slide">
      <span class="slide-num">08 / {N}</span>
      <h1>Recap</h1>
      <ul>
        <li><span class="hl">Convolution</span> — slide a small learned kernel; weight sharing + translation invariance.</li>
        <li><span class="hl">Feature maps + ReLU</span> — many filters, non-linear, composed into rich features.</li>
        <li><span class="hl">Pooling</span> — downsample for context and speed.</li>
        <li><span class="hl-green">Encoder–decoder + skips</span> — compress then reconstruct, keeping spatial detail.</li>
        <li><span class="hl">Heatmap → centroid</span> — per-pixel probability, then a connected-component point.</li>
      </ul>
      <div class="callout callout-tip"><span class="icon">➡️</span>
        <p>CNNs give us <strong>where the ball is</strong>. Next deck: <strong>YOLO</strong>, which
        finds <strong>players</strong> in a single fast pass — head to <em>Theory · YOLO</em>.</p></div>
      <div class="footer">Try it live in the <strong>Interactive Lab</strong> →</div>
    </section>
    """,
]

slides.render_deck("cnn", SLIDES, height=660)

with st.expander("Speaker notes (Markdown fallback)"):
    st.markdown(
        "- **Convolution**: emphasise weight-sharing — one kernel, whole image.\n"
        "- **ReLU/BatchNorm**: the repo's `ConvBlock` is exactly Conv2d→ReLU→BatchNorm2d.\n"
        "- **U-Net**: down path = context, up path = resolution, skips = sharp detail.\n"
        "- **BallTrackNet**: 5-frame input (15 channels), sigmoid heatmap output.\n"
        "- **Punchline**: the output is a *heatmap*; the ball is the centroid of the largest blob."
    )
