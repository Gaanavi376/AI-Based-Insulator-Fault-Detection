from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="INSIGHT AI | Insulator Fault Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "best.pt"
IMAGE_SIZE = 640


# =========================================================
# 2. PROFESSIONAL DARK THEME
# =========================================================
st.markdown(
    """
    <style>
    :root {
        --bg: #070B14;
        --panel: #101B2B;
        --line: #293B52;
        --cyan: #4DE2D0;
        --text: #F0F6FF;
        --muted: #B0C0D4;
    }

    html, body, [class*="css"] {
        font-family: Inter, "Segoe UI", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                ellipse at 10% 0%,
                rgba(24, 104, 125, .20),
                transparent 35%
            ),
            radial-gradient(
                ellipse at 95% 5%,
                rgba(65, 86, 170, .15),
                transparent 30%
            ),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(7, 11, 20, .95);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg, #101B2B, #09111E
        );
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] * {
        color: var(--text);
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: var(--muted) !important;
    }

    .hero {
        padding: 2.3rem;
        margin: .5rem 0 2rem 0;
        border: 1px solid rgba(77, 226, 208, .35);
        border-radius: 22px;
        background: linear-gradient(
            120deg, #102137 0%, #123447 65%, #10514F 100%
        );
        box-shadow: 0 16px 45px rgba(0, 0, 0, .24);
    }

    .hero-eyebrow {
        color: #77F4E5;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .8rem;
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 1.15;
        font-weight: 800;
        margin: 0 0 1rem 0;
    }

    .hero p {
        color: #D4E3F0 !important;
        font-size: 1.03rem;
        line-height: 1.75;
        max-width: 800px;
        margin: 0;
    }

    .pill {
        display: inline-block;
        margin-top: 1rem;
        margin-right: .45rem;
        padding: .45rem .8rem;
        border-radius: 100px;
        border: 1px solid rgba(77, 226, 208, .4);
        background: rgba(77, 226, 208, .10);
        color: #C3FFF7 !important;
        font-size: .78rem;
        font-weight: 700;
    }

    .section-title {
        color: #F2F7FF;
        font-size: 1.25rem;
        font-weight: 800;
        margin: .5rem 0 .4rem 0;
    }

    .muted-text {
        color: var(--muted);
        line-height: 1.65;
        font-size: .94rem;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(
            145deg, #142338, #0D1726
        );
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 1rem;
    }

    div[data-testid="stMetricLabel"] {
        color: #B0C0D4 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #70F4E4 !important;
        font-weight: 800;
    }

    div.stButton > button[kind="primary"] {
        color: #06171A;
        background: linear-gradient(
            100deg, #24C7B8, #70F4E4
        );
        border: none;
        border-radius: 11px;
        min-height: 3rem;
        font-weight: 800;
    }

    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(
            100deg, #53E8D8, #A0FFF3
        );
        color: #06171A;
    }

    div.stButton > button:not([kind="primary"]) {
        background: #142338;
        color: #F0F6FF;
        border: 1px solid #40536B;
        border-radius: 10px;
    }

    [data-testid="stFileUploader"] {
        background: #101B2B;
        border: 1px dashed #4B7888;
        border-radius: 15px;
        padding: .8rem;
    }

    [data-testid="stFileUploader"] section {
        background: transparent;
    }

    [data-testid="stFileUploader"] button {
        color: #FFFFFF !important;
        background: #174152 !important;
        border: 1px solid #387487 !important;
    }

    [data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid var(--line);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    hr {
        border-color: var(--line);
    }

    @media (max-width: 768px) {
        .hero {
            padding: 1.4rem;
        }

        .hero h1 {
            font-size: 1.9rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## ⚡ INSIGHT AI")
    st.caption("POWER INSULATOR INTELLIGENCE")
    st.divider()

    st.markdown("### Project overview")
    st.write(
        "AI-assisted visual inspection of electrical insulators."
    )

    st.markdown("### Detection classes")
    st.markdown("- **Broken**")
    st.markdown("- **Insulator**")
    st.markdown("- **Pollution-flashover**")

    st.divider()
    st.markdown("### How to use")
    st.markdown(
        "1. Upload multiple images.\n"
        "2. Adjust the confidence threshold.\n"
        "3. Click **Detect faults**.\n"
        "4. Review individual detection results.\n"
        "5. Download annotated images and the CSV report."
    )

    st.divider()
    st.caption("Model: YOLOv8m")
    st.caption("Inference image size: 640 × 640")
    st.caption("Existing model weights are not modified.")


# =========================================================
# 4. HERO HEADER
# =========================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">
            AI-Powered Visual Inspection
        </div>
        <h1>Insulator Fault Detection</h1>
        <p>
            Inspect multiple electrical insulator images using your
            trained YOLOv8m model. Review detected objects, bounding
            boxes, confidence scores and suggested maintenance actions.
        </p>
        <span class="pill">⚡ YOLOv8m Engine</span>
        <span class="pill">Batch Image Analysis</span>
        <span class="pill">AI-Assisted Inspection</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 5. LOAD THE EXISTING MODEL
# =========================================================
@st.cache_resource
def load_model(model_path, modified_time):
    return YOLO(model_path)


if not MODEL_PATH.is_file():
    st.error(
        f"Model not found: {MODEL_PATH}\n\n"
        "Place your existing best.pt file in the same folder "
        "as app_redesigned.py."
    )
    st.stop()

try:
    model = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime,
    )
except Exception as error:
    st.error(f"Could not load the YOLOv8m model: {error}")
    st.stop()


# =========================================================
# 6. FAULT EXPLANATIONS AND SUGGESTED ACTIONS
# =========================================================
fault_info = {
    "broken": {
        "description": (
            "A potentially broken or damaged component was detected."
        ),
        "solution": (
            "Arrange an inspection by qualified maintenance personnel. "
            "Replace confirmed damaged components according to approved "
            "utility safety procedures."
        ),
    },
    "pollution-flashover": {
        "description": (
            "A possible pollution-flashover condition was detected."
        ),
        "solution": (
            "Arrange an inspection for contamination and flashover damage. "
            "Follow approved isolation, cleaning and maintenance procedures."
        ),
    },
    "insulator": {
        "description": (
            "An insulator was detected. This label alone does not confirm "
            "whether the component is faulty."
        ),
        "solution": (
            "Inspect for cracks, contamination, physical damage and other "
            "visible defects. Refer suspected defects to qualified personnel."
        ),
    },
}


# =========================================================
# 7. MULTIPLE IMAGE UPLOAD
# =========================================================
st.markdown(
    '<div class="section-title">01 · Upload images</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="muted-text">'
    'Select 10 or more JPG, JPEG or PNG images for batch inspection.'
    '</div>',
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "Choose insulator images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help=(
        "Select multiple images at once. "
        "Hold Ctrl to select individual files or Shift to select a range."
    ),
    key="insulator_multiple_image_upload",
)

if not uploaded_files:
    st.info("Upload one or more images to begin the inspection.")
    st.stop()


# =========================================================
# 8. VALIDATE AND PREPARE ALL IMAGES
# =========================================================
valid_images = []
invalid_images = []

for uploaded_file in uploaded_files:
    try:
        image_bytes = uploaded_file.getvalue()

        with Image.open(BytesIO(image_bytes)) as source_image:
            image = ImageOps.exif_transpose(
                source_image
            ).convert("RGB")

            image.load()

        valid_images.append({
            "name": uploaded_file.name,
            "bytes": image_bytes,
            "image": image,
        })

    except (UnidentifiedImageError, OSError, ValueError):
        invalid_images.append(uploaded_file.name)

    except Exception:
        invalid_images.append(uploaded_file.name)


if invalid_images:
    st.warning(
        "These files could not be opened and will be skipped: "
        + ", ".join(invalid_images)
    )

if not valid_images:
    st.error(
        "No valid images were uploaded. "
        "Please select valid JPG, JPEG or PNG files."
    )
    st.stop()


# =========================================================
# 9. ANALYSIS SETTINGS
# =========================================================
st.divider()

st.markdown(
    '<div class="section-title">Analysis settings</div>',
    unsafe_allow_html=True,
)

settings_col, summary_col = st.columns(
    [1, 1],
    gap="large",
)

with settings_col:
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        format="%.2f",
        key="confidence_threshold",
        help=(
            "Detections below this confidence threshold are filtered out. "
            "Individual detections can have different confidence scores."
        ),
    )

with summary_col:
    st.metric(
        "Valid images selected",
        len(valid_images),
    )

    st.caption(
        "Model inference image size: 640 × 640"
    )

st.info(
    f"Ready to analyse {len(valid_images)} image(s) "
    f"at a minimum confidence threshold of "
    f"{confidence_threshold * 100:.0f}%."
)


# =========================================================
# 10. IMAGE PREVIEW
# =========================================================
st.markdown(
    '<div class="section-title">Image preview</div>',
    unsafe_allow_html=True,
)

# Show four image previews per row.
for start in range(0, len(valid_images), 4):
    preview_batch = valid_images[start:start + 4]
    preview_columns = st.columns(4, gap="medium")

    for column, item in zip(preview_columns, preview_batch):
        with column:
            st.image(
                item["image"],
                caption=item["name"],
                use_container_width=True,
            )


# =========================================================
# 11. BATCH FAULT DETECTION
# =========================================================
st.divider()

detect_button = st.button(
    f"⚡ Detect faults in {len(valid_images)} image(s)",
    type="primary",
    use_container_width=True,
)

if detect_button:
    batch_results = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        for index, item in enumerate(valid_images):
            status_text.text(
                f"Analysing image {index + 1} of "
                f"{len(valid_images)}: {item['name']}"
            )

            prediction_results = model.predict(
                source=item["image"],
                imgsz=IMAGE_SIZE,
                conf=confidence_threshold,
                verbose=False,
            )

            result = prediction_results[0]

            # Create a separate annotated image for this upload.
            annotated_rgb = result.plot()[:, :, ::-1].copy()

            detections = (
                result.boxes.data.cpu().tolist()
                if result.boxes is not None
                else []
            )

            batch_results.append({
                "image_name": item["name"],
                "image_bytes": item["bytes"],
                "threshold": confidence_threshold,
                "annotated_image": annotated_rgb,
                "detections": detections,
                "names": dict(result.names),
            })

            progress_bar.progress(
                (index + 1) / len(valid_images)
            )

        # Save the results for display after Streamlit reruns.
        st.session_state["batch_results"] = batch_results

        st.session_state["last_batch_id"] = (
            tuple(
                (item["name"], item["bytes"])
                for item in valid_images
            ),
            confidence_threshold,
        )

        status_text.success(
            f"Analysis completed for "
            f"{len(batch_results)} image(s)!"
        )

    except Exception as error:
        st.session_state.pop("batch_results", None)
        st.session_state.pop("last_batch_id", None)

        status_text.empty()
        progress_bar.empty()

        st.error(f"Batch prediction failed: {error}")
        st.stop()


# =========================================================
# 12. CHECK THAT RESULTS MATCH THE CURRENT UPLOADS
# =========================================================
current_batch_id = (
    tuple(
        (item["name"], item["bytes"])
        for item in valid_images
    ),
    confidence_threshold,
)

saved_batch_results = st.session_state.get(
    "batch_results", []
)

saved_batch_id = st.session_state.get("last_batch_id")

if (
    not saved_batch_results
    or saved_batch_id != current_batch_id
):
    st.info(
        "Your images are ready. Click the detection button "
        "to analyse all selected images."
    )
    st.stop()


# =========================================================
# 13. BATCH SUMMARY
# =========================================================
st.divider()

st.markdown(
    '<div class="section-title">02 · Detection results</div>',
    unsafe_allow_html=True,
)

total_detections = sum(
    len(item["detections"])
    for item in saved_batch_results
)

images_with_detections = sum(
    1
    for item in saved_batch_results
    if item["detections"]
)

summary_columns = st.columns(3)

summary_columns[0].metric(
    "Images analysed",
    len(saved_batch_results),
)

summary_columns[1].metric(
    "Images with detections",
    images_with_detections,
)

summary_columns[2].metric(
    "Total detections",
    total_detections,
)

st.caption(
    "Detection counts represent model predictions, not independently "
    "verified physical faults."
)


# =========================================================
# 14. INDIVIDUAL IMAGE RESULTS
# =========================================================
for image_index, saved_result in enumerate(saved_batch_results):
    st.divider()

    st.markdown(
        f"### Image {image_index + 1}: "
        f"{saved_result['image_name']}"
    )

    result_col, details_col = st.columns(
        [1.1, 0.9],
        gap="large",
    )

    raw_detections = saved_result["detections"]
    class_names = saved_result["names"]

    with result_col:
        st.image(
            saved_result["annotated_image"],
            caption="YOLOv8m detection output",
            use_container_width=True,
        )

        image_buffer = BytesIO()

        Image.fromarray(
            saved_result["annotated_image"]
        ).save(
            image_buffer,
            format="PNG",
        )

        image_stem = Path(
            saved_result["image_name"]
        ).stem

        st.download_button(
            label="⬇ Download annotated image",
            data=image_buffer.getvalue(),
            file_name=f"{image_stem}_detected.png",
            mime="image/png",
            key=f"download_image_{image_index}",
            use_container_width=True,
        )

    with details_col:
        st.markdown("#### Prediction details")

        if not raw_detections:
            st.warning(
                "No objects were detected at the selected confidence "
                f"threshold of "
                f"{saved_result['threshold'] * 100:.0f}%. "
                "Try another image or a different threshold."
            )

        else:
            detection_rows = []

            for detection in raw_detections:
                # YOLO box format:
                # x1, y1, x2, y2, confidence, class_id
                x1, y1, x2, y2, confidence, class_id = detection

                class_id = int(class_id)
                class_name = class_names[class_id]

                detection_rows.append({
                    "Detected class": class_name.replace(
                        "-", " "
                    ).title(),
                    "Confidence": f"{confidence * 100:.2f}%",
                    "X1": round(x1, 1),
                    "Y1": round(y1, 1),
                    "X2": round(x2, 1),
                    "Y2": round(y2, 1),
                })

            st.dataframe(
                pd.DataFrame(detection_rows),
                hide_index=True,
                use_container_width=True,
            )

            st.markdown("#### Inspection guidance")

            detected_classes = sorted({
                class_names[int(row[5])]
                for row in raw_detections
            })

            for class_name in detected_classes:
                info = fault_info.get(class_name)

                if info:
                    with st.container(border=True):
                        st.markdown(
                            f"**{class_name.replace('-', ' ').title()}**"
                        )

                        st.write(info["description"])

                        st.markdown("**Suggested action**")
                        st.write(info["solution"])

                else:
                    st.write(
                        f"Detected class: {class_name}. "
                        "Consult a qualified inspector to assess "
                        "the component."
                    )


# =========================================================
# 15. DOWNLOAD THE COMPLETE BATCH REPORT
# =========================================================
st.divider()

st.markdown(
    '<div class="section-title">03 · Batch inspection report</div>',
    unsafe_allow_html=True,
)

report_rows = []

for saved_result in saved_batch_results:
    raw_detections = saved_result["detections"]
    class_names = saved_result["names"]

    if not raw_detections:
        report_rows.append({
            "Image": saved_result["image_name"],
            "Detected class": "No detections",
            "Confidence (%)": "",
            "X1": "",
            "Y1": "",
            "X2": "",
            "Y2": "",
        })

    for detection in raw_detections:
        x1, y1, x2, y2, confidence, class_id = detection

        class_name = class_names[int(class_id)]

        report_rows.append({
            "Image": saved_result["image_name"],
            "Detected class": class_name.replace(
                "-", " "
            ).title(),
            "Confidence (%)": round(confidence * 100, 2),
            "X1": round(x1, 1),
            "Y1": round(y1, 1),
            "X2": round(x2, 1),
            "Y2": round(y2, 1),
        })

report_df = pd.DataFrame(report_rows)

st.dataframe(
    report_df,
    hide_index=True,
    use_container_width=True,
)

st.download_button(
    label="⬇ Download complete batch report (CSV)",
    data=report_df.to_csv(index=False).encode("utf-8"),
    file_name="insulator_batch_detection_report.csv",
    mime="text/csv",
    use_container_width=True,
)


# =========================================================
# 16. PREVIOUSLY RECORDED MODEL EVALUATION
# =========================================================
st.divider()

st.markdown(
    '<div class="section-title">04 · Model evaluation</div>',
    unsafe_allow_html=True,
)

st.caption(
    "These are previously recorded evaluation results from a "
    "separate labelled test set. They are not calculated from "
    "the images uploaded in this session."
)

metric_cols = st.columns(4)

metric_cols[0].metric("Precision", "96.1%")
metric_cols[1].metric("Recall", "94.6%")
metric_cols[2].metric("mAP@50", "96.2%")
metric_cols[3].metric("mAP@50–95", "66.2%")

st.caption(
    "Reported evaluation set: 160 test images and 542 labelled "
    "instances. Re-run model validation to verify or update these metrics."
)


# =========================================================
# 17. FOOTER
# =========================================================
st.markdown(
    """
    <div style="
        text-align: center;
        color: #91A5BC;
        padding: 2rem 0 1rem 0;
        font-size: .85rem;
    ">
        INSIGHT AI · Insulator Fault Detection · YOLOv8m
        <br>
        AI-assisted visual inspection for maintenance support
    </div>
    """,
    unsafe_allow_html=True,
)