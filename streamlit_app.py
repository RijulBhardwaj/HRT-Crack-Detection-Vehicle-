"""Road Crack Inspector - Streamlit entry point (share.streamlit.io main file)."""

import gc
import io
import time

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src import about, report, roaddamage, samples, survey, track, workorder
from src.severity import HIGH_AT, MEDIUM_AT, coverage, grid_extent, severity

try:  # fewer glibc malloc arenas = less fragmentation across Streamlit/torch threads (M_ARENA_MAX = -8)
    import ctypes

    ctypes.CDLL("libc.so.6").mallopt(-8, 2)
except (OSError, AttributeError):
    pass

st.set_page_config(page_title="Road Crack Inspector", page_icon="🛣️", layout="wide")

DOMAIN_NOTE = (
    "This **concrete-wall** classifier (227 px METU crops) is **not suitable for asphalt roads**: measured on 300 "
    "RDD2022 road photos it flags 98% of the clean ones as cracked (see About). For roads use *Road damage* "
    "or *Road survey*."
)
ROAD_NOTE = (
    "RF-DETR Nano fine-tuned on RDD2022 (Apache-2.0). The condition index is an **uncalibrated PCI-style heuristic**, "
    "not an ASTM D6433 PCI. Boxes are a screening aid: a person must confirm findings on site."
)
SAMPLES = samples.DIR


@st.cache_resource
def get_road_session():
    return roaddamage.load_session()


@st.cache_resource
def get_model():
    import torch

    from src.model import load

    torch.set_num_threads(2)
    return load()


@st.cache_data(show_spinner=False, max_entries=1)
def _inspect(files, threshold):
    from src.inspection import inspect_all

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
    from src.predict import crack_probability, gradcam_map, overlay

    st.header("Single image")
    st.info(DOMAIN_NOTE)
    img, name = pick_image("single")
    thr = st.slider(
        "Crack threshold",
        0.05,
        0.95,
        0.5,
        0.05,
        key="single_thr",
        help="Verdict is 'crack' when probability is at or above this.",
    )
    if img is None:
        st.stop()
    model = get_model()
    prob = crack_probability(img, model)
    cam = gradcam_map(img, model)
    coverage(cam)
    ext = grid_extent(img, model, thr)
    sev = severity(prob, ext, thr)
    verdict = "CRACK" if prob >= thr else "No crack"
    (st.error if prob >= thr else st.success)(
        f"**{verdict}**  -  crack probability {prob:.1%} (threshold {thr:.0%})"
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Crack probability", f"{prob:.1%}")
    c2.metric(
        "Crack extent (3x3 grid)", f"{ext:.0%}", help="Share of the 9 grid cells the model flags as crack"
    )
    c3.metric("Severity (heuristic)", sev)
    a, b = st.columns(2)
    a.image(img, caption=name, use_container_width=True)
    b.image(
        overlay(img, cam),
        caption="Grad-CAM: where the model looks for 'crack' (red = most)",
        use_container_width=True,
    )
    st.caption(
        "The heatmap is normalised per image, so it highlights the most crack-like area even when no crack is present. "
        "Read it together with the probability."
    )


def page_batch():
    st.header("Batch inspection")
    st.info(DOMAIN_NOTE)
    thr = st.slider("Crack threshold", 0.05, 0.95, 0.5, 0.05, key="batch_thr")
    ups = st.file_uploader(
        "Photos or one .zip of photos",
        type=["jpg", "jpeg", "png", "webp", "zip"],
        accept_multiple_files=True,
        key="batch_up",
    )
    use_demo = st.checkbox(
        "Use the bundled geotagged demo set (6 photos, invented coordinates)", value=not ups, key="batch_demo"
    )
    files = (
        [(f.name, f.getvalue()) for f in ups]
        if ups
        else ([("geotagged_demo.zip", samples.geotagged_zip())] if use_demo else [])
    )
    if not files:
        st.stop()
    with st.spinner("Scoring photos..."):
        df = _inspect(tuple(files), thr)
    if df.empty:
        st.warning("No readable images found.")
        st.stop()
    counts = df["severity"].value_counts()
    cols = st.columns(4)
    for c, s in zip(cols, ["high", "medium", "low", "none"], strict=False):
        c.metric(s, int(counts.get(s, 0)))
    st.caption(
        f"Severity is an uncalibrated triage heuristic, not a measured metric: 'none' below the threshold; otherwise by crack extent "
        f"(share of a 3x3 grid's cells flagged): low < {MEDIUM_AT:.0%}, medium < {HIGH_AT:.0%}, high from {HIGH_AT:.0%}."
    )
    table = df.copy()
    table["thumb"] = table["thumb"].map(lambda im: _data_url(im) if im is not None else None)
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "thumb": st.column_config.ImageColumn("photo", width="small"),
            "crack_probability": st.column_config.ProgressColumn(
                "crack_probability", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "heatmap_coverage": st.column_config.NumberColumn(format="%.2f"),
        },
        row_height=72,
    )
    geo = df[(df["lat"].notna()) & (df["crack_probability"] >= thr)][["lat", "lon"]].astype(float)
    st.subheader("Map of geotagged cracks")
    if geo.empty:
        st.write("No cracked photos with EXIF GPS in this set.")
    else:
        st.map(geo, latitude="lat", longitude="lon", size=12)
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", _csv(df), "crack_inspection.csv", "text/csv")
    c2.download_button(
        "Download printable report (HTML; print to PDF)",
        report.build_html(df, threshold=thr).encode(),
        "crack_inspection_report.html",
        "text/html",
    )


def _csv(df):
    from src.inspection import to_csv

    return to_csv(df)


def _data_url(im):
    import base64

    b = io.BytesIO()
    im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def page_tiles():
    from src.tiles import draw_grid, scan

    st.header("Tiled scan of a large image")
    st.info(
        "Large photos are cut into windows (the model was trained on 227 px crops) and every window is scored. "
        + DOMAIN_NOTE
    )
    src = st.radio("Image source", ["Bundled synthetic mosaic", "Upload"], horizontal=True, key="tile_src")
    if src == "Upload":
        f = st.file_uploader("Large photo", type=["jpg", "jpeg", "png", "webp"], key="tile_up")
        if not f:
            st.stop()
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    else:
        img = Image.open(samples.DIR / "mosaic_synthetic.jpg").convert("RGB")
        st.caption(
            "Mosaic stitched from flipped copies of two real samples; 4 of its 12 tiles contain a crack."
        )
    a, b, c = st.columns(3)
    tile = a.select_slider("Window size (px)", [113, 227, 454], 227, key="tile_size")
    overlap = b.select_slider("Window overlap", [0, 25, 50], 0, format_func=lambda v: f"{v}%", key="tile_ov")
    thr = c.slider("Crack threshold", 0.05, 0.95, 0.5, 0.05, key="tile_thr")
    stride = max(1, int(tile * (1 - overlap / 100)))
    boxes, probs = scan(img, get_model(), tile, stride)
    hits = [i for i, p in enumerate(probs) if p >= thr]
    st.metric("Windows with crack", f"{len(hits)} of {len(boxes)}")
    st.image(
        draw_grid(img, boxes, probs, thr),
        caption="Red = window at or above threshold",
        use_container_width=True,
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "left": boxes[i][0],
                    "top": boxes[i][1],
                    "right": boxes[i][2],
                    "bottom": boxes[i][3],
                    "crack_probability": round(float(probs[i]), 4),
                }
                for i in hits
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )


ROAD_SAMPLES = {
    "Pothole": "road_pothole.jpg",
    "Alligator cracking": "road_alligator.jpg",
    "Longitudinal crack": "road_longitudinal.jpg",
    "Transverse crack": "road_transverse.jpg",
    "Clean asphalt": "road_clean.jpg",
}


@st.cache_data(show_spinner=False, max_entries=1)
def _survey_photos(files, conf):
    records, shots, dets = survey.survey_photos(files, get_road_session(), conf)
    return records, shots, [[(d.label, d.score, d.box) for d in ds] for ds in dets]


def _work_order_ui(records, key, seg_len):
    """Priority table, map and downloads for a list of records."""
    segs = workorder.sort_work(workorder.segments(records, seg_len))
    st.subheader("Work order")
    if not segs:
        st.info(
            "No geo-referenced photos/frames, so no road segments. Per-photo results are still downloadable."
        )
    else:
        st.caption(
            f"Geo-referenced photos are chained in the order shown into segments of about {seg_len:.0f} m of travel. "
            "Priority from the PCI-style index (P1 urgent .. P4 monitor); any pothole is at least P2."
        )
        st.dataframe(
            pd.DataFrame(segs).drop(columns=["coords", "sources"]), hide_index=True, use_container_width=True
        )
        geo = pd.DataFrame(
            [
                {"lat": r["lat"], "lon": r["lon"]}
                for r in records
                if r["lat"] is not None and r["priority"] != "-"
            ]
        )
        if not geo.empty:
            st.map(geo, latitude="lat", longitude="lon", size=10)
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "Work order GeoJSON",
        workorder.to_geojson(segs, records).encode(),
        "work_order.geojson",
        "application/geo+json",
        key=f"{key}_gj",
    )
    c2.download_button(
        "Segments CSV",
        workorder.segments_csv(segs),
        "work_order_segments.csv",
        "text/csv",
        key=f"{key}_sc",
        disabled=not segs,
    )
    c3.download_button(
        "Per-photo CSV", workorder.records_csv(records), "road_survey_photos.csv", "text/csv", key=f"{key}_pc"
    )


def _result_table(records):
    st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True)


def page_road():
    st.header("Road damage (asphalt)")
    st.info(ROAD_NOTE)
    conf = st.slider(
        "Detection confidence",
        0.1,
        0.9,
        0.25,
        0.05,
        key="road_conf",
        help="0.25 is the operating point used for the image-level numbers in About.",
    )
    seg_len = st.number_input("Segment length (m)", 10, 500, 50, 10, key="road_seg")
    src = st.radio("Photos", ["Bundled samples", "Upload"], horizontal=True, key="road_src")
    if src == "Upload":
        ups = st.file_uploader(
            "Road photos (or one .zip); EXIF GPS is used when present",
            type=["jpg", "jpeg", "png", "webp", "zip"],
            accept_multiple_files=True,
            key="road_up",
        )
        files = [(f.name, f.getvalue()) for f in ups]
    else:
        files = [(fn, (SAMPLES / fn).read_bytes()) for fn in ROAD_SAMPLES.values()]
        st.caption(
            "Five real RDD2022 photos (Japan; chosen where the detector works). No GPS in these files."
        )
    if not files:
        st.stop()
    with st.spinner("Detecting..."):
        records, shots, dets = _survey_photos(tuple(files), conf)
    if not records:
        st.warning("No readable images found.")
        st.stop()
    prio = pd.Series([r["priority"] for r in records]).value_counts()
    cols = st.columns(5)
    for c, p in zip(cols, ["P1", "P2", "P3", "P4", "-"], strict=False):
        c.metric("no work" if p == "-" else p, int(prio.get(p, 0)))
    idx = st.selectbox(
        "Photo", range(len(records)), format_func=lambda i: records[i]["source"], key="road_pick"
    )
    r = records[idx]
    a, b = st.columns([3, 2])
    a.image(
        shots[idx],
        use_container_width=True,
        caption="D00 longitudinal, D10 transverse, D20 alligator, D40 pothole",
    )
    b.metric(
        "PCI-style condition index",
        f"{r['condition_index']:.0f} / 100",
        help="100 = no detected damage; heuristic",
    )
    b.write(f"**{r['band']}**  ·  priority **{r['priority']}**  ·  {len(dets[idx])} detections")
    b.dataframe(pd.DataFrame(dets[idx], columns=["class", "score", "box"]).round(3), hide_index=True)
    _result_table(records)
    _work_order_ui(records, "road", float(seg_len))


@st.cache_data(show_spinner=False, max_entries=1)
def _survey_video(video, suffix, track_name, track_bytes, every_s, conf, offset_s):
    tr = track.parse_track(track_name, track_bytes) if track_bytes else None
    records, shots, dets, dur = survey.survey_video(
        video, tr, get_road_session(), every_s, conf, offset_s, suffix
    )
    return records, shots, dur


def page_video():
    st.header("Road survey: dashcam video + GPS track")
    st.info(
        "Samples a frame every N seconds, detects damage, places each frame on the GPS track (GPX or CSV) and writes a "
        "municipal work order. " + ROAD_NOTE
    )
    c1, c2, c3 = st.columns(3)
    every = c1.select_slider("Sample every (s)", [0.5, 1, 2, 5, 10], 2, key="vid_every")
    conf = c2.slider("Detection confidence", 0.1, 0.9, 0.25, 0.05, key="vid_conf")
    seg_len = c3.number_input("Segment length (m)", 10, 500, 50, 10, key="vid_seg")
    src = st.radio(
        "Source",
        ["Bundled demo (8 RDD2022 photos as a 16 s clip, invented GPS)", "Upload"],
        key="vid_src",
        horizontal=True,
    )
    offset = 0.0
    if src == "Upload":
        v = st.file_uploader(
            "Video (mp4/mov/avi/mkv, up to 200 MB; the first 200 sampled frames are used)",
            type=["mp4", "mov", "avi", "mkv"],
            key="vid_up",
        )
        t = st.file_uploader(
            "GPS track (.gpx, or .csv with lat, lon[, time])", type=["gpx", "csv"], key="vid_track"
        )
        offset = st.number_input(
            "Video start offset into the track (s)",
            -600.0,
            600.0,
            0.0,
            1.0,
            key="vid_off",
            help="Timestamped tracks: the clip is assumed to start at the first track point; shift here "
            "if it started later (+) or earlier (-).",
        )
        if not v:
            st.stop()
        video, suffix = v.getvalue(), "." + v.name.rsplit(".", 1)[-1].lower()
        tname, tbytes = (t.name, t.getvalue()) if t else ("", b"")
        if not t:
            st.warning(
                "No GPS track: frames are analysed but cannot be placed on a map or grouped into segments."
            )
    else:
        video, suffix = (SAMPLES / "road_demo.mp4").read_bytes(), ".mp4"
        tname, tbytes = "road_demo_track.csv", (SAMPLES / "road_demo_track.csv").read_bytes()
    t0 = time.perf_counter()
    try:
        with st.spinner("Sampling frames and detecting..."):
            records, shots, dur = _survey_video(
                video, suffix, tname, tbytes, float(every), conf, float(offset)
            )
    except ValueError as e:
        st.error(str(e))
        st.stop()
    st.caption(
        f"{len(records)} frames from a {dur:.0f} s video ({time.perf_counter() - t0:.1f} s incl. cache)."
    )
    worst = sorted(range(len(records)), key=lambda i: records[i]["condition_index"])[:4]
    st.subheader("Worst frames")
    for col, i in zip(st.columns(max(1, len(worst))), worst, strict=False):
        col.image(
            shots[i],
            caption=f"{records[i]['source']}: {records[i]['condition_index']:.0f} ({records[i]['band']})",
            use_container_width=True,
        )
    _result_table(records)
    _work_order_ui(records, "vid", float(seg_len))


def page_about():
    from src.predict import crack_probability

    st.header("About the models")
    rm = about.load_road_metrics()
    det, clf = rm["detector"], rm["concrete_classifier_on_asphalt_image_level_p0.5"]
    st.subheader("1. Road-damage detector (asphalt)")
    st.markdown(
        "**RF-DETR Nano** fine-tuned on RDD2022 by `dronefreak/rdd2022-rfdetr-nano` (Apache-2.0), exported to ONNX (weights "
        "stored as fp16, computed in fp32), 384 px input, 30.5 M parameters, CPU. Classes D00 longitudinal, D10 transverse, "
        "D20 alligator, D40 pothole. Its model card reports mAP@50 60.85 % on the full RDD2022 held-out split (not re-run here)."
    )
    st.markdown(
        f"**Re-measured here** on a seeded random sample of **{rm['images']} images** of that split "
        f"({rm['images_with_damage']} with damage; `results/road_damage_metrics.json`, `tools/eval_road_damage.py`):"
    )
    c = st.columns(5)
    c[0].metric("mAP@50", f"{det['mAP50']:.1%}")
    for col, (k, v) in zip(c[1:], det["AP50_per_class"].items(), strict=False):
        col.metric(f"AP50 {roaddamage.CODES[k]}", f"{v:.1%}")
    d = det["image_level_conf0.25"]
    st.caption(
        f"Image-level 'any damage' at confidence 0.25: precision {d['precision']:.1%}, recall {d['recall']:.1%} "
        f"(TP {d['tp']}, FP {d['fp']}, FN {d['fn']}, TN {d['tn']}). Six countries mixed; one random sample, no confidence "
        "intervals, so +-5 points is plausible. Not a field validation on your roads or camera."
    )
    st.error(
        f"**The concrete classifier below on the same {rm['images']} asphalt photos** (image-level, p>=0.5): precision "
        f"{clf['precision']:.1%}, accuracy {clf['accuracy']:.1%}, and it calls {clf['fp']} of {clf['fp'] + clf['tn']} "
        "damage-free road photos 'crack'. That is why it is kept only as a concrete-wall tool."
    )
    st.header("2. Concrete crack classifier")
    m = about.load_metrics()
    log = about.load_train_log()
    st.markdown(
        "**MobileNetV3-Small** (ImageNet-pretrained, fine-tuned), binary classifier *crack / no crack*. Input: RGB squashed to "
        "224x224, ImageNet normalisation. Weights: 6.2 MB, CPU inference."
    )
    st.subheader(f"Held-out test split: {m['n']:,} images from the same dataset (`results/metrics.json`)")
    c = st.columns(4)
    for col, k in zip(c, ["accuracy", "precision", "recall", "f1"], strict=False):
        col.metric(k, f"{m[k]:.2%}")
    st.table(
        pd.DataFrame(
            [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
            index=["true no crack", "true crack"],
            columns=["pred no crack", "pred crack"],
        )
    )
    st.caption(
        f"Training: {log['train_images']:,} train / {log['val_images']:,} validation images, {log['epochs']} epochs; validation accuracy "
        + ", ".join(f"{e['val_acc']:.2%}" for e in log["log"])
        + " (`results/train_log.json`)."
    )
    st.warning(
        "**Read the numbers honestly.** The dataset (Concrete Crack Images for Classification, Ozgenel, Mendeley Data, CC BY 4.0) holds "
        "40,000 crops cut from only 458 photos of METU campus buildings, split randomly per crop, so neighbouring crops of one wall can sit "
        "in both train and test. The score is optimistic for new buildings, cameras and materials, and the asphalt measurement above shows it does not transfer to roads."
    )
    st.subheader("Live check on the 2 bundled sample images (sanity check only, n=2)")
    rows = [
        {"image": n, "crack_probability": round(crack_probability(samples.open_sample(n), get_model()), 4)}
        for n in samples.SINGLES
    ]
    st.table(pd.DataFrame(rows))
    a, b = st.columns(2)
    a.image(
        str(about.ROOT / "results" / "confusion_matrix.png"),
        caption="results/confusion_matrix.png (test split)",
    )
    b.image(str(about.ROOT / "results" / "gradcam_example.png"), caption="results/gradcam_example.png")
    st.subheader("Severity heuristic")
    st.markdown(
        f"None below the threshold. Otherwise graded by **crack extent**: the share of cells of a 3x3 grid (each scored by the model alone) "
        f"flagged as crack. Low < {MEDIUM_AT:.0%} <= medium < {HIGH_AT:.0%} <= high. Cut-points were hand-picked so the bundled crack sample falls in "
        "*medium*. This is **an uncalibrated triage heuristic**, not a measured metric, crack width/length or an engineering condition rating."
    )


PAGES = {
    "Road damage (asphalt)": page_road,
    "Road survey (video + GPS)": page_video,
    "Concrete: single image": page_single,
    "Concrete: batch inspection": page_batch,
    "Concrete: tiled scan": page_tiles,
    "About the models": page_about,
}

st.sidebar.title("Road Crack Inspector")
page = st.sidebar.radio("Mode", list(PAGES), key="page")
st.sidebar.caption("Screening aid for road and facilities teams. Not a substitute for a site inspection.")
# Free-tier memory (~1 GB): keep only the model family of the current page resident.
if page.startswith("Road"):
    get_model.clear()
elif page.startswith("Concrete"):
    get_road_session.clear()
gc.collect()
try:  # hand freed heap pages back to the OS (glibc only)
    import ctypes

    ctypes.CDLL("libc.so.6").malloc_trim(0)
except (OSError, AttributeError):
    pass
PAGES[page]()
