# ruff: noqa: E501
"""Build a 5-slide 1080x1350 LinkedIn PDF carousel from kernelforge's real benchmark figures.

Usage:
    uv run --with playwright --with pypdfium2 python docs/carousel/build_carousel.py
"""

from __future__ import annotations

import base64
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "benchmarks" / "figures"
CAROUSEL_DIR = Path(__file__).resolve().parent
PREVIEW_DIR = CAROUSEL_DIR / "preview"
HTML_PATH = CAROUSEL_DIR / "carousel.html"
PDF_PATH = CAROUSEL_DIR / "kernelforge_linkedin_carousel.pdf"


def _encode_png_data_uri(filename: str) -> str:
    path = FIGURES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Expected committed figure not found: {path}")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html() -> str:
    """Assemble the self-contained 5-slide HTML document with base64-embedded PNGs."""
    fig_01 = _encode_png_data_uri("01_speed_ladder_gflops.png")
    fig_04 = _encode_png_data_uri("04_fusion_memory_bandwidth.png")
    fig_05 = _encode_png_data_uri("05_usecase_inference_throughput.png")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>kernelforge v0.1.0 — LinkedIn Technical Carousel</title>
<style>
  @page {{
    size: 1080px 1350px;
    margin: 0;
  }}

  :root {{
    --bg: #F8FAFC;
    --surface: #FFFFFF;
    --border: #E2E8F0;
    --border-strong: #CBD5E1;
    --ink: #0F172A;
    --ink-secondary: #475569;
    --ink-muted: #64748B;
    --accent: #1D4ED8;
    --accent-soft: #EFF6FF;
    --accent-border: #BFDBFE;
    --gain: #0F766E;
    --gain-soft: #F0FDFA;
    --gain-border: #99F6E4;
    --sans: "Inter", "IBM Plex Sans", "Liberation Sans", "DejaVu Sans", -apple-system, BlinkMacSystemFont, sans-serif;
    --mono: "JetBrains Mono", "Fira Code", "Liberation Mono", "DejaVu Sans Mono", monospace;
  }}

  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}

  html, body {{
    width: 1080px;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  .slide {{
    width: 1080px;
    height: 1350px;
    padding: 76px 80px;
    box-sizing: border-box;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: var(--bg);
    position: relative;
  }}

  .slide:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}

  .top-accent-bar {{
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 8px;
    background: var(--accent);
  }}

  .eyebrow {{
    font-family: var(--mono);
    font-size: 21px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 18px;
  }}

  h1 {{
    font-size: 62px;
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -0.025em;
    color: var(--ink);
  }}

  h2 {{
    font-size: 54px;
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -0.022em;
    color: var(--ink);
  }}

  .subheadline {{
    font-size: 29px;
    line-height: 1.46;
    color: var(--ink-secondary);
    margin-top: 28px;
    max-width: 900px;
  }}

  .mono {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }}

  code {{
    font-family: var(--mono);
    font-size: 0.9em;
    background: #F1F5F9;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 7px;
    color: var(--ink);
  }}

  /* Cover-specific layout */
  .cover-middle {{
    display: flex;
    flex-direction: column;
    gap: 28px;
    margin-top: 24px;
  }}

  .stack-strip {{
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
  }}

  .stack-pill {{
    font-family: var(--mono);
    font-size: 22px;
    font-weight: 600;
    color: var(--ink-secondary);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 18px;
  }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 22px;
  }}

  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid var(--accent);
    border-radius: 12px;
    padding: 30px 24px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 245px;
  }}

  .kpi-card.gain {{
    border-top-color: var(--gain);
  }}

  .kpi-value {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 56px;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--accent);
    line-height: 1.05;
  }}

  .kpi-card.gain .kpi-value {{
    color: var(--gain);
  }}

  .kpi-label {{
    font-size: 24px;
    line-height: 1.35;
    color: var(--ink-secondary);
    margin-top: 18px;
    font-weight: 500;
  }}

  /* Framed benchmark figures */
  .figure-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}

  .figure-card img {{
    width: 100%;
    height: auto;
    display: block;
    object-fit: contain;
  }}

  /* Bullet takeaways */
  .takeaway-list {{
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}

  .takeaway-item {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 18px 24px;
    font-size: 25px;
    line-height: 1.42;
    color: var(--ink-secondary);
  }}

  .takeaway-item strong {{
    color: var(--ink);
  }}

  /* Slide 3 comparison strip */
  .compare-strip {{
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}

  .compare-row {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 22px;
    display: grid;
    grid-template-columns: 270px 1fr auto;
    align-items: center;
    gap: 14px;
  }}

  .compare-op {{
    font-family: var(--mono);
    font-size: 21px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }}

  .compare-times {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 21px;
    color: var(--ink-secondary);
    white-space: nowrap;
    text-align: center;
  }}

  .gain-badge {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 20px;
    font-weight: 700;
    color: var(--gain);
    background: var(--gain-soft);
    border: 1px solid var(--gain-border);
    border-radius: 8px;
    padding: 6px 12px;
    white-space: nowrap;
  }}

  .body-note {{
    font-size: 26px;
    line-height: 1.45;
    color: var(--ink-secondary);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 24px;
  }}

  /* Slide 4 two-column comparison */
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
  }}

  .info-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}

  .info-card-title {{
    font-family: var(--mono);
    font-size: 22px;
    font-weight: 700;
    color: var(--ink);
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }}

  .info-card.accent-top {{
    border-top: 4px solid var(--accent);
  }}

  .info-card.gain-top {{
    border-top: 4px solid var(--gain);
  }}

  .info-card p {{
    font-size: 24px;
    line-height: 1.42;
    color: var(--ink-secondary);
  }}

  .caption-bar {{
    margin-top: 12px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 17.5px;
    color: var(--ink-secondary);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 12px 16px;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    border-radius: 8px;
  }}

  .caption-bar span {{
    white-space: nowrap;
  }}

  .caption-bar strong {{
    color: var(--accent);
  }}

  /* Slide 5 scorecard table */
  .scorecard {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }}

  .scorecard th {{
    text-align: left;
    font-family: var(--mono);
    font-size: 19px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-muted);
    background: #F1F5F9;
    padding: 18px 16px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}

  .scorecard th.num,
  .scorecard td.num {{
    text-align: right;
  }}

  .scorecard td {{
    font-size: 23px;
    padding: 20px 16px;
    border-bottom: 1px solid var(--border);
    color: var(--ink-secondary);
    vertical-align: middle;
  }}

  .scorecard tr:last-child td {{
    border-bottom: none;
  }}

  .scorecard td.workload {{
    font-weight: 700;
    color: var(--ink);
  }}

  .scorecard td.kf-val {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }}

  .scorecard td.base-val {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 20px;
    white-space: nowrap;
  }}

  .scorecard td.gain-cell {{
    text-align: right;
    white-space: nowrap;
  }}

  .gain-pill {{
    display: inline-block;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 22px;
    font-weight: 800;
    color: var(--gain);
    background: var(--gain-soft);
    border: 1px solid var(--gain-border);
    border-radius: 7px;
    padding: 4px 12px;
  }}

  .cta-box {{
    background: var(--ink);
    color: #F8FAFC;
    border-radius: 12px;
    padding: 26px 30px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}

  .cta-title {{
    font-size: 25px;
    font-weight: 700;
    color: #FFFFFF;
  }}

  .cta-url {{
    font-family: var(--mono);
    font-size: 25px;
    font-weight: 700;
    color: #93C5FD;
  }}

  .cta-cmd {{
    font-family: var(--mono);
    font-size: 21px;
    color: #CBD5E1;
  }}

  /* Shared Footer */
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    padding-top: 22px;
    border-top: 1px solid var(--border-strong);
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 18.5px;
    color: var(--ink-muted);
  }}

  .footer span {{
    white-space: nowrap;
  }}

  .footer-right {{
    font-weight: 700;
    color: var(--ink-secondary);
  }}
</style>
</head>
<body>

  <!-- SLIDE 1: COVER -->
  <section class="slide">
    <div class="top-accent-bar"></div>
    <div>
      <div class="eyebrow">KERNELFORGE v0.1.0 · CPU ML SYSTEMS</div>
      <h1>Python doesn't do ML math.<br />C++ and CPU caches do.</h1>
      <p class="subheadline">
        I built 3 core ML operators from scratch in C++20 + OpenMP with zero-copy
        <code>pybind11</code> bindings, and benchmarked every step against Python and NumPy.
      </p>
    </div>

    <div class="cover-middle">
      <div class="stack-strip">
        <span class="stack-pill">C++20</span>
        <span class="stack-pill">OpenMP</span>
        <span class="stack-pill">pybind11</span>
        <span class="stack-pill">Zero-PyTorch CNN+MLP</span>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-value">1,206×</div>
          <div class="kpi-label">Faster than Pure Python<br /><span class="mono">(256×256 MatMul)</span></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">254.5×</div>
          <div class="kpi-label">Faster than Naive C++<br /><span class="mono">(2048×2048 MatMul)</span></div>
        </div>
        <div class="kpi-card gain">
          <div class="kpi-value">18.0×</div>
          <div class="kpi-label">Faster than NumPy<br /><span class="mono">(4096×4096 LayerNorm)</span></div>
        </div>
      </div>
    </div>

    <footer class="footer">
      <span>Intel Xeon Platinum 8581C (4 cores) · g++ 13.3 · float32</span>
      <span class="footer-right">01 / 05 · Swipe →</span>
    </footer>
  </section>

  <!-- SLIDE 2: THE CACHE CLIFF -->
  <section class="slide">
    <div class="top-accent-bar"></div>
    <div>
      <div class="eyebrow">01 · COMPUTE-BOUND</div>
      <h2>Same math. 254.5× different speed.</h2>
    </div>

    <div class="figure-card">
      <img src="{fig_01}" alt="Matrix Multiplication Optimization Ladder" style="max-height: 500px;" />
    </div>

    <div class="takeaway-list">
      <div class="takeaway-item">
        <strong>Naive <code>i-j-k</code> C++</strong> strides across columns in RAM, stalling at
        <strong class="mono">0.25 GFLOP/s</strong> (<span class="mono">68.2 s</span> at <span class="mono">2048×2048</span>).
      </div>
      <div class="takeaway-item">
        <strong><code>i-k-j</code> + Cache Tiling (<code>B=128</code>) + OpenMP</strong> keeps active tiles in L1/L2 cache,
        reaching <strong class="mono">64.1 GFLOP/s</strong> (<span class="mono">268 ms</span>).
      </div>
      <div class="takeaway-item">
        <strong>Takeaway:</strong> At scale, memory access patterns dominate instruction count.
      </div>
    </div>

    <footer class="footer">
      <span>kernelforge</span>
      <span class="footer-right">02 / 05 · Next: Beating NumPy by 18× →</span>
    </footer>
  </section>

  <!-- SLIDE 3: THE SURPRISE WIN -->
  <section class="slide">
    <div class="top-accent-bar"></div>
    <div>
      <div class="eyebrow">02 · MEMORY-BANDWIDTH-BOUND</div>
      <h2>Why fused C++ beat NumPy by 18× on LayerNorm.</h2>
    </div>

    <div class="figure-card">
      <img src="{fig_04}" alt="Operator Fusion Memory Bandwidth" style="max-height: 430px;" />
    </div>

    <div class="compare-strip">
      <div class="compare-row">
        <span class="compare-op">LayerNorm (4096×4096)</span>
        <span class="compare-times">NumPy 203.9 ms → <strong>11.3 ms</strong></span>
        <span class="gain-badge">18.0× · 11.91 GB/s</span>
      </div>
      <div class="compare-row">
        <span class="compare-op">Softmax (4096×4096)</span>
        <span class="compare-times">NumPy 85.5 ms → <strong>22.4 ms</strong></span>
        <span class="gain-badge">3.8× · 5.98 GB/s</span>
      </div>
    </div>

    <div class="body-note">
      NumPy chains separate ops, allocating multiple 64 MiB temporary arrays and thrashing RAM.
      Single-pass row fusion keeps data cache-resident and eliminates RAM round-trips.
    </div>

    <footer class="footer">
      <span>kernelforge</span>
      <span class="footer-right">03 / 05 · Next: Why OpenBLAS still wins MatMul →</span>
    </footer>
  </section>

  <!-- SLIDE 4: HONEST GAP & END-TO-END USE CASE -->
  <section class="slide">
    <div class="top-accent-bar"></div>
    <div>
      <div class="eyebrow">03 · HONEST GAP &amp; END-TO-END USE CASE</div>
      <h2 style="font-size: 50px;">OpenBLAS hit 506 GFLOP/s.<br />We hit 64. Here's why.</h2>
    </div>

    <div class="two-col">
      <div class="info-card accent-top">
        <div class="info-card-title">Why OpenBLAS Wins GEMM</div>
        <p>
          Our C++ relies on compiler auto-vectorization. OpenBLAS uses decades of hand-unrolled
          AVX-512/AVX2 assembly micro-kernels, explicit register blocking, and memory packing.
        </p>
      </div>
      <div class="info-card gain-top">
        <div class="info-card-title">Where Custom Kernels Win</div>
        <p>
          Never rewrite BLAS for standard GEMM. Write custom fused kernels where frameworks waste
          memory bandwidth—or pair <code>im2col</code> + tiled MatMul for Conv2D (<span class="mono">13.95×</span> over direct 6-loop C++).
        </p>
      </div>
    </div>

    <div>
      <div class="figure-card" style="padding: 14px;">
        <img src="{fig_05}" alt="Zero-PyTorch CNN+MLP Inference Throughput" style="max-height: 360px;" />
      </div>
      <div class="caption-bar">
        <span>Zero-PyTorch CNN+MLP (B=64): <strong>2,874 img/s</strong> (4.50× vs Naive C++)</span>
        <span>max |diff| = <strong>1.79e-7</strong></span>
      </div>
    </div>

    <footer class="footer">
      <span>kernelforge</span>
      <span class="footer-right">04 / 05 · Next: Full Scorecard &amp; Repo →</span>
    </footer>
  </section>

  <!-- SLIDE 5: VERIFIED SCORECARD & CTA -->
  <section class="slide">
    <div class="top-accent-bar"></div>
    <div>
      <div class="eyebrow">04 · VERIFIED SCORECARD</div>
      <h2>Benchmark Summary<br />(kernelforge v0.1.0)</h2>
    </div>

    <table class="scorecard">
      <thead>
        <tr>
          <th>Workload</th>
          <th class="num">Baseline</th>
          <th class="num">kernelforge</th>
          <th class="num">Gain</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="workload">MatMul 256×256</td>
          <td class="num base-val">602.5 ms (Python)</td>
          <td class="num kf-val">0.50 ms</td>
          <td class="gain-cell"><span class="gain-pill">1,206×</span></td>
        </tr>
        <tr>
          <td class="workload">MatMul 2048×2048</td>
          <td class="num base-val">68.2 s (Naive C++)</td>
          <td class="num kf-val">268.1 ms</td>
          <td class="gain-cell"><span class="gain-pill">254.5×</span></td>
        </tr>
        <tr>
          <td class="workload">LayerNorm 4096×4096</td>
          <td class="num base-val">203.9 ms (NumPy)</td>
          <td class="num kf-val">11.3 ms</td>
          <td class="gain-cell"><span class="gain-pill">18.0×</span></td>
        </tr>
        <tr>
          <td class="workload">Softmax 4096×4096</td>
          <td class="num base-val">85.5 ms (NumPy)</td>
          <td class="num kf-val">22.4 ms</td>
          <td class="gain-cell"><span class="gain-pill">3.8×</span></td>
        </tr>
        <tr>
          <td class="workload">Conv2D (8,32,28,28)→64</td>
          <td class="num base-val">143.4 ms (Direct)</td>
          <td class="num kf-val">10.3 ms</td>
          <td class="gain-cell"><span class="gain-pill">13.95×</span></td>
        </tr>
        <tr>
          <td class="workload">CNN+MLP Engine (B=64)</td>
          <td class="num base-val">100.3 ms (Naive)</td>
          <td class="num kf-val">22.3 ms</td>
          <td class="gain-cell"><span class="gain-pill">4.50×</span></td>
        </tr>
      </tbody>
    </table>

    <div class="cta-box">
      <div class="cta-title">Open-source C++20 kernels, raw JSON benchmarks &amp; DEEP_DIVE.md</div>
      <div class="cta-url">github.com/prime-programmer-ar/kernelforge</div>
      <div class="cta-cmd">$ uv sync &amp;&amp; uv run pytest &amp;&amp; uv run kernelforge demo</div>
    </div>

    <footer class="footer">
      <span>kernelforge · MIT License · Zain Qamar</span>
      <span class="footer-right">05 / 05</span>
    </footer>
  </section>

</body>
</html>
"""


def _export_pdf_playwright(html_path: Path, pdf_path: Path) -> None:
    from playwright.sync_api import sync_playwright

    chrome_bin = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
    )
    launch_kwargs = {"headless": True}
    if chrome_bin:
        launch_kwargs["executable_path"] = chrome_bin

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": 1080, "height": 1350})
        page.goto(html_path.as_uri(), wait_until="load")
        page.pdf(
            path=str(pdf_path),
            print_background=True,
            prefer_css_page_size=True,
        )
        browser.close()


def _export_pdf_weasyprint(html_path: Path, pdf_path: Path) -> None:
    from weasyprint import HTML

    HTML(filename=str(html_path)).write_pdf(str(pdf_path))


def _render_pdf_previews(pdf_path: Path, preview_dir: Path) -> int:
    import pypdfium2 as pdfium

    preview_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_path))
    num_pages = len(doc)
    for idx in range(num_pages):
        page = doc[idx]
        # Render at 1.0x (1080x1350 CSS px -> 810x1012.5 pt, scale=1080/width -> exact 1080px wide)
        width_pt = page.get_width()
        scale = 1080.0 / width_pt
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()
        out_png = preview_dir / f"slide_{idx + 1:02d}.png"
        pil_image.save(out_png)
        print(f"  Rendered {out_png.name} ({pil_image.width}x{pil_image.height})")
    doc.close()
    return num_pages


def main() -> None:
    CAROUSEL_DIR.mkdir(parents=True, exist_ok=True)
    html_content = build_html()
    HTML_PATH.write_text(html_content, encoding="utf-8")
    print(f"Wrote {HTML_PATH} ({HTML_PATH.stat().st_size / 1024:.1f} KiB)")

    try:
        _export_pdf_playwright(HTML_PATH, PDF_PATH)
        print(f"Exported PDF via Playwright/Chrome: {PDF_PATH}")
    except Exception as exc:
        print(f"Playwright export failed ({exc}); falling back to WeasyPrint...")
        _export_pdf_weasyprint(HTML_PATH, PDF_PATH)
        print(f"Exported PDF via WeasyPrint: {PDF_PATH}")

    num_pages = _render_pdf_previews(PDF_PATH, PREVIEW_DIR)
    print(f"Verified PDF page count: {num_pages} pages ({PDF_PATH.stat().st_size / 1024:.1f} KiB)")
    if num_pages != 5:
        raise RuntimeError(f"Expected exactly 5 PDF pages, got {num_pages}")


if __name__ == "__main__":
    main()
