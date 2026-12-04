"""Road Crack Inspector - Streamlit entry point (share.streamlit.io main file)."""
import io

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src import about, report, samples
from src.inspection import inspect_all
from src.model import load
from src.predict import crack_probability, cam_to_size, gradcam_map, overlay
from src.severity import COVER_LEVEL, HIGH_AT, MEDIUM_AT, coverage, grid_extent, severity
from src.tiles import draw_grid, scan

st.set_page_config(page_title="Road Crack Inspector", page_icon="🛣️", layout="wide")

DOMAIN_NOTE = ("The model was trained on 227 px crops of **concrete** walls (METU campus). It has **not** been validated on "
               "asphalt or other road surfaces: treat results as a screening aid and confirm on site.")


@st.cache_resource
def get_model():
    return load()


@st.cache_data(show_spinner=False)
def _inspect(files, threshold):
    return inspect_all(files, get_model(), threshold)


def pick_image(key: str):
    """Upload or bundled sample -> (PIL image, name) or (None, None)."""
    src = st.radio("Image source", ["Bundled sample", "Upload"], horizontal=True, key=f"{key}_src")
    if src == "Upload":
        f = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"], key=f"{key}_up")
        if f:
            return ImageOps.exif_transpose(Image.open(f)).convert("RGB"), f.name
        return None, None
    name = st.selectbox("Sample", list(samples.SINGLES), key=f"{key}_sample")
    return samples.open_sample(name), name


def page_single():
    st.header("Single image")
    st.info(DOMAIN_NOTE)
    img, name = pick_image("single")
    thr = st.slider("Crack threshold", 0.05, 0.95, 0.5, 0.05, key="single_thr",
                    help="Verdict is 'crack' when probability is at or above this.")
    if img is None:
        st.stop()
    model = get_model()
    prob = crack_probability(img, model)
    cam = gradcam_map(img, model)
    cov = coverage(cam)
    ext = grid_extent(img, model, thr)
    sev = severity(prob, ext, thr)
    verdict = "CRACK" if prob >= thr else "No crack"
    (st.error if prob >= thr else st.success)(f"**{verdict}**  -  crack probability {prob:.1%} (threshold {thr:.0%})")
    c1, c2, c3 = st.columns(3)
    c1.metric("Crack probability", f"{prob:.1%}")
    c2.metric("Crack extent (3x3 grid)", f"{ext:.0%}", help="Share of the 9 grid cells the model flags as crack")
    c3.metric("Severity (heuristic)", sev)
    a, b = st.columns(2)
    a.image(img, caption=name, use_container_width=True)
    b.image(overlay(img, cam), caption="Grad-CAM: where the model looks for 'crack' (red = most)", use_container_width=True)
    st.caption("The heatmap is normalised per image, so it highlights the most crack-like area even when no crack is present. "
               "Read it together with the probability.")


def page_batch():
    st.header("Batch inspection")
    st.info(DOMAIN_NOTE)
    thr = st.slider("Crack threshold", 0.05, 0.95, 0.5, 0.05, key="batch_thr")
    ups = st.file_uploader("Photos or one .zip of photos", type=["jpg", "jpeg", "png", "webp", "zip"], accept_multiple_files=True, key="batch_up")
    use_demo = st.checkbox("Use the bundled geotagged demo set (6 photos, invented coordinates)", value=not ups, key="batch_demo")
    files = [(f.name, f.getvalue()) for f in ups] if ups else ([("geotagged_demo.zip", samples.geotagged_zip())] if use_demo else [])
    if not files:
        st.stop()
    with st.spinner("Scoring photos..."):
        df = _inspect(tuple(files), thr)
    if df.empty:
        st.warning("No readable images found.")
        st.stop()
    counts = df["severity"].value_counts()
    cols = st.columns(4)
    for c, s in zip(cols, ["high", "medium", "low", "none"]):
        c.metric(s, int(counts.get(s, 0)))
    st.caption(f"Severity is an uncalibrated triage heuristic, not a measured metric: 'none' below the threshold; otherwise by crack extent "
               f"(share of a 3x3 grid's cells flagged): low < {MEDIUM_AT:.0%}, medium < {HIGH_AT:.0%}, high from {HIGH_AT:.0%}.")
    table = df.copy()
    table["thumb"] = table["thumb"].map(lambda im: _data_url(im) if im is not None else None)
    st.dataframe(table, use_container_width=True, hide_index=True, column_config={
        "thumb": st.column_config.ImageColumn("photo", width="small"),
        "crack_probability": st.column_config.ProgressColumn("crack_probability", min_value=0.0, max_value=1.0, format="%.3f"),
        "heatmap_coverage": st.column_config.NumberColumn(format="%.2f")}, row_height=72)
    geo = df[(df["lat"].notna()) & (df["crack_probability"] >= thr)][["lat", "lon"]].astype(float)
    st.subheader("Map of geotagged cracks")
    if geo.empty:
        st.write("No cracked photos with EXIF GPS in this set.")
    else:
        st.map(geo, latitude="lat", longitude="lon", size=12)
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", _csv(df), "crack_inspection.csv", "text/csv")
    c2.download_button("Download printable report (HTML; print to PDF)", report.build_html(df, threshold=thr).encode(),
                       "crack_inspection_report.html", "text/html")


def _csv(df):
    from src.inspection import to_csv
    return to_csv(df)


def _data_url(im):
    import base64
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def page_tiles():
    st.header("Tiled scan of a large image")
    st.info("Large photos are cut into windows (the model was trained on 227 px crops) and every window is scored. "
            + DOMAIN_NOTE)
    src = st.radio("Image source", ["Bundled synthetic mosaic", "Upload"], horizontal=True, key="tile_src")
    if src == "Upload":
        f = st.file_uploader("Large photo", type=["jpg", "jpeg", "png", "webp"], key="tile_up")
        if not f:
            st.stop()
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    else:
        img = Image.open(samples.DIR / "mosaic_synthetic.jpg").convert("RGB")
        st.caption("Mosaic stitched from flipped copies of two real samples; 4 of its 12 tiles contain a crack.")
    a, b, c = st.columns(3)
    tile = a.select_slider("Window size (px)", [113, 227, 454], 227, key="tile_size")
    overlap = b.select_slider("Window overlap", [0, 25, 50], 0, format_func=lambda v: f"{v}%", key="tile_ov")
    thr = c.slider("Crack threshold", 0.05, 0.95, 0.5, 0.05, key="tile_thr")
    stride = max(1, int(tile * (1 - overlap / 100)))
    boxes, probs = scan(img, get_model(), tile, stride)
    hits = [i for i, p in enumerate(probs) if p >= thr]
    st.metric("Windows with crack", f"{len(hits)} of {len(boxes)}")
    st.image(draw_grid(img, boxes, probs, thr), caption="Red = window at or above threshold", use_container_width=True)
    st.dataframe(pd.DataFrame([{"left": boxes[i][0], "top": boxes[i][1], "right": boxes[i][2], "bottom": boxes[i][3],
                                "crack_probability": round(float(probs[i]), 4)} for i in hits]), hide_index=True, use_container_width=True)


def page_about():
    st.header("About the model")
    m = about.load_metrics()
    log = about.load_train_log()
    st.markdown("**MobileNetV3-Small** (ImageNet-pretrained, fine-tuned), binary classifier *crack / no crack*. Input: RGB squashed to "
                "224x224, ImageNet normalisation. Weights: 6.2 MB, CPU inference.")
    st.subheader(f"Held-out test split: {m['n']:,} images from the same dataset (`results/metrics.json`)")
    c = st.columns(4)
    for col, k in zip(c, ["accuracy", "precision", "recall", "f1"]):
        col.metric(k, f"{m[k]:.2%}")
    st.table(pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], index=["true no crack", "true crack"], columns=["pred no crack", "pred crack"]))
    st.caption(f"Training: {log['train_images']:,} train / {log['val_images']:,} validation images, {log['epochs']} epochs; validation accuracy "
               + ", ".join(f"{e['val_acc']:.2%}" for e in log["log"]) + " (`results/train_log.json`).")
    st.warning("**Read the numbers honestly.** The dataset (Concrete Crack Images for Classification, Ozgenel, Mendeley Data, CC BY 4.0) holds "
               "40,000 crops cut from only 458 photos of METU campus buildings, split randomly per crop, so neighbouring crops of one wall can sit "
               "in both train and test. The score is optimistic for new buildings, cameras and materials, and **nothing was measured on asphalt roads**.")
    st.subheader("Live check on the 2 bundled sample images (sanity check only, n=2)")
    rows = [{"image": n, "crack_probability": round(crack_probability(samples.open_sample(n), get_model()), 4)} for n in samples.SINGLES]
    st.table(pd.DataFrame(rows))
    a, b = st.columns(2)
    a.image(str(about.ROOT / "results" / "confusion_matrix.png"), caption="results/confusion_matrix.png (test split)")
    b.image(str(about.ROOT / "results" / "gradcam_example.png"), caption="results/gradcam_example.png")
    st.subheader("Severity heuristic")
    st.markdown(f"None below the threshold. Otherwise graded by **crack extent**: the share of cells of a 3x3 grid (each scored by the model alone) "
                f"flagged as crack. Low < {MEDIUM_AT:.0%} <= medium < {HIGH_AT:.0%} <= high. Cut-points were hand-picked so the bundled crack sample falls in "
                "*medium*. This is **an uncalibrated triage heuristic**, not a measured metric, crack width/length or an engineering condition rating.")


PAGES = {"Single image": page_single, "Batch inspection": page_batch, "Tiled scan": page_tiles, "About the model": page_about}

st.sidebar.title("Road Crack Inspector")
page = st.sidebar.radio("Mode", list(PAGES), key="page")
st.sidebar.caption("Screening aid for road, campus and facilities teams. Not a substitute for a site inspection.")
PAGES[page]()
