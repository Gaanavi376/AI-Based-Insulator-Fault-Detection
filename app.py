import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path

# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Insulator Fault Detection",
    page_icon="⚡",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "best.pt"

st.title("⚡ AI-Based Insulator Fault Detection")
st.write(
    "Upload an insulator image to detect broken insulators, "
    "insulators, and pollution-flashover using YOLOv8m."
)

# --------------------------------------------------
# 2. LOAD TRAINED YOLOv8m MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


if not MODEL_PATH.exists():
    st.error(
        "Model file best.pt was not found. "
        "Place best.pt in the same folder as app.py."
    )
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the YOLOv8m model: {e}")
    st.stop()

st.success("YOLOv8m model loaded successfully!")

# --------------------------------------------------
# 3. FAULT INFORMATION AND SUGGESTED ACTIONS
# --------------------------------------------------

fault_info = {
    "broken": {
        "description": (
            "A potentially broken or damaged component was detected."
        ),
        "solution": (
            "Arrange an inspection by qualified maintenance personnel. "
            "Replace confirmed damaged components according to approved "
            "utility safety procedures."
        )
    },
    "pollution-flashover": {
        "description": (
            "A possible pollution-flashover condition was detected."
        ),
        "solution": (
            "Arrange an inspection for contamination and flashover damage. "
            "Follow approved isolation, cleaning, and maintenance procedures."
        )
    },
    "insulator": {
        "description": (
            "An insulator was detected. This label alone does not indicate "
            "whether the insulator is faulty."
        ),
        "solution": (
            "Inspect for cracks, contamination, physical damage, and other "
            "visible defects."
        )
    }
}

# --------------------------------------------------
# 4. IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an insulator image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")
        st.image(
            image,
            caption="Input image",
            width="stretch"
        )

        detect_button = st.button(
            "Detect Faults",
            type="primary"
        )

        if detect_button:

            with st.spinner("Analysing image with YOLOv8m..."):

                # Run object detection directly on the uploaded image
                results = model.predict(
                    source=image,
                    imgsz=640,
                    conf=0.25,
                    verbose=False
                )

            result = results[0]

            # --------------------------------------------------
            # 5. DISPLAY DETECTION RESULTS
            # --------------------------------------------------

            st.divider()
            st.header("Detection Results")

            left, right = st.columns(2)

            with left:
                st.subheader("Detected Objects")

                # Ultralytics draws bounding boxes and labels
                annotated_image = result.plot()

                # Convert OpenCV BGR image to RGB for Streamlit
                annotated_image = annotated_image[:, :, ::-1]

                st.image(
                    annotated_image,
                    caption="YOLOv8m Detection Output",
                    width="stretch"
                )

            with right:
                st.subheader("Prediction Details")

                if result.boxes is None or len(result.boxes) == 0:

                    st.warning(
                        "No objects were detected at the selected "
                        "confidence threshold of 25%. Try a clearer image."
                    )

                else:
                    detections = []

                    for box in result.boxes:
                        class_id = int(box.cls.item())
                        class_name = result.names[class_id]
                        confidence = float(box.conf.item())

                        x1, y1, x2, y2 = (
                            float(value)
                            for value in box.xyxy[0].tolist()
                        )

                        detections.append({
                            "Detected Class": class_name,
                            "Confidence": f"{confidence * 100:.2f}%",
                            "X1": round(x1, 1),
                            "Y1": round(y1, 1),
                            "X2": round(x2, 1),
                            "Y2": round(y2, 1)
                        })

                    st.dataframe(
                        detections,
                        hide_index=True,
                        use_container_width=True
                    )

                    # --------------------------------------------------
                    # 6. FAULT EXPLANATION AND SOLUTION
                    # --------------------------------------------------

                    st.subheader("Inspection Guidance")

                    detected_classes = {
                        item["Detected Class"]
                        for item in detections
                    }

                    for class_name in sorted(detected_classes):

                        info = fault_info.get(class_name)

                        if info:
                            st.markdown(
                                f"**{class_name.replace('-', ' ').title()}**"
                            )
                            st.write(info["description"])
                            st.write(
                                "**Suggested action:** "
                                + info["solution"]
                            )

                        else:
                            st.write(
                                f"Detected class: {class_name}. "
                                "Consult a qualified inspector to assess "
                                "the component."
                            )

            st.info(
                "AI predictions are preliminary. Confirm suspected faults "
                "through qualified inspection before maintenance decisions."
            )

            # --------------------------------------------------
            # 7. MODEL EVALUATION - SHOWN AFTER DETECTION ONLY
            # --------------------------------------------------

            st.divider()
            st.header("Model Evaluation Results")

            st.caption(
                "These are the overall metrics previously measured on "
                "the separate 160-image test dataset. They are not "
                "calculated from this single uploaded image."
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Precision", "96.1%")
            col2.metric("Recall", "94.6%")
            col3.metric("mAP@50", "96.2%")
            col4.metric("F1-score", "95.3%")

            st.markdown("### Performance by Class")

            class_metrics = [
                {
                    "Class": "broken",
                    "Precision": "96.1%",
                    "Recall": "96.9%",
                    "mAP@50": "95.9%",
                    "mAP@50-95": "59.0%",
                    "F1-score (approx.)": "96.5%"
                },
                {
                    "Class": "insulator",
                    "Precision": "98.9%",
                    "Recall": "99.5%",
                    "mAP@50": "99.1%",
                    "mAP@50-95": "93.9%",
                    "F1-score (approx.)": "99.2%"
                },
                {
                    "Class": "pollution-flashover",
                    "Precision": "93.3%",
                    "Recall": "87.6%",
                    "mAP@50": "93.7%",
                    "mAP@50-95": "45.8%",
                    "F1-score (approx.)": "90.4%"
                }
            ]

            st.dataframe(
                class_metrics,
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "F1-score is approximately calculated from precision and "
                "recall. mAP@50-95 measures detection performance across "
                "multiple bounding-box overlap thresholds."
            )

            # --------------------------------------------------
            # 8. CONFUSION MATRIX IMAGE (OPTIONAL)
            # --------------------------------------------------

            st.subheader("Confusion Matrix")

            confusion_matrix_path = (
                PROJECT_DIR / "confusion_matrix.png"
            )

            normalized_matrix_path = (
                PROJECT_DIR / "confusion_matrix_normalized.png"
            )

            if confusion_matrix_path.exists():

                st.image(
                    str(confusion_matrix_path),
                    caption="YOLOv8m Confusion Matrix",
                    width="stretch"
                )

            elif normalized_matrix_path.exists():

                st.image(
                    str(normalized_matrix_path),
                    caption="YOLOv8m Normalized Confusion Matrix",
                    width="stretch"
                )

            else:
                st.warning(
                    "The confusion matrix image is not yet available "
                    "in the project folder. Copy your genuine "
                    "confusion_matrix.png from the YOLOv8 evaluation "
                    "output into the same folder as app.py to display it."
                )

            st.caption(
                "The confusion matrix must be generated from labeled "
                "evaluation data; it cannot be calculated from a single "
                "unlabeled uploaded image alone."
            )

    except Exception as e:
        st.error(f"Image processing or prediction failed: {e}")

else:
    st.info(
        "Upload an image and click Detect Faults to view the "
        "predictions and model evaluation results."
    )