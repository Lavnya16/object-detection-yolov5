import streamlit as st
import torch
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="YOLOv5 Vision Inspection",
    page_icon="🔍",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "yolov5s.pt"


# ============================================================
# LOAD YOLOv5 MODEL
# ============================================================

@st.cache_resource
def load_model():
    model = torch.hub.load(
        str(BASE_DIR),
        "custom",
        path=str(WEIGHTS_PATH),
        source="local"
    )

    model.conf = 0.25

    return model


# ============================================================
# YOLO DETECTION
# ============================================================

def detect_image(model, image):

    # PIL → NumPy
    image_np = np.array(image)

    # RGB → BGR
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # YOLO detection
    results = model(image_bgr)

    # Render bounding boxes
    rendered = results.render()[0]

    # BGR → RGB
    rendered_rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)

    # Detection data
    detections = results.pandas().xyxy[0]

    return rendered_rgb, detections


# ============================================================
# HEADER
# ============================================================

st.title("🔍 YOLOv5 Vision Inspection Dashboard")

st.markdown(
    """
    **AI-powered object detection and visual inspection**

    Upload one or multiple images and run YOLOv5 detection directly
    from this dashboard.
    """
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Inspection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.25,
    step=0.05
)

st.sidebar.info(
    "Current model: yolov5s.pt\n\n"
    "Device: CPU"
)


# ============================================================
# LOAD MODEL
# ============================================================

if not WEIGHTS_PATH.exists():

    st.error(
        f"Model file not found:\n\n{WEIGHTS_PATH}"
    )

    st.stop()


with st.spinner("Loading YOLOv5 model..."):

    model = load_model()

model.conf = confidence


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.subheader("📁 Upload Images")

uploaded_files = st.file_uploader(
    "Upload one or multiple images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True
)


# ============================================================
# PROCESS IMAGES
# ============================================================

if uploaded_files:

    st.success(
        f"{len(uploaded_files)} image(s) uploaded successfully."
    )

    all_results = []

    for index, uploaded_file in enumerate(uploaded_files):

        st.divider()

        st.subheader(
            f"Inspection {index + 1}: {uploaded_file.name}"
        )

        image = Image.open(uploaded_file).convert("RGB")

        with st.spinner("Running YOLOv5 detection..."):

            result_image, detections = detect_image(
                model,
                image
            )

        col1, col2 = st.columns(2)

        # ----------------------------------------------------
        # ORIGINAL IMAGE
        # ----------------------------------------------------

        with col1:

            st.markdown("### Original Image")

            st.image(
                image,
                use_container_width=True
            )

        # ----------------------------------------------------
        # DETECTED IMAGE
        # ----------------------------------------------------

        with col2:

            st.markdown("### YOLOv5 Detection")

            st.image(
                result_image,
                use_container_width=True
            )

        # ----------------------------------------------------
        # DETECTION INFORMATION
        # ----------------------------------------------------

        st.markdown("### 📊 Detection Results")

        if len(detections) > 0:

            detection_count = len(detections)

            st.metric(
                "Objects Detected",
                detection_count
            )

            display_df = detections[
                ["name", "confidence", "xmin", "ymin", "xmax", "ymax"]
            ].copy()

            display_df["confidence"] = (
                display_df["confidence"] * 100
            ).round(2)

            display_df = display_df.rename(
                columns={
                    "name": "Class",
                    "confidence": "Confidence (%)",
                    "xmin": "X1",
                    "ymin": "Y1",
                    "xmax": "X2",
                    "ymax": "Y2"
                }
            )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            # Store results
            for _, row in detections.iterrows():

                all_results.append(
                    {
                        "Image": uploaded_file.name,
                        "Class": row["name"],
                        "Confidence": round(
                            row["confidence"] * 100,
                            2
                        )
                    }
                )

        else:

            st.warning(
                "No objects detected above the confidence threshold."
            )


    # ========================================================
    # OVERALL SUMMARY
    # ========================================================

    st.divider()

    st.header("📈 Inspection Summary")

    if all_results:

        results_df = pd.DataFrame(all_results)

        total_objects = len(results_df)

        total_images = len(uploaded_files)

        detected_images = results_df["Image"].nunique()

        failed_images = total_images - detected_images

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total Images",
                total_images
            )

        with col2:
            st.metric(
                "Images with Detection",
                detected_images
            )

        with col3:
            st.metric(
                "Images without Detection",
                failed_images
            )

        with col4:
            st.metric(
                "Total Objects",
                total_objects
            )

        st.markdown("### Detection Distribution")

        class_counts = (
            results_df["Class"]
            .value_counts()
            .reset_index()
        )

        class_counts.columns = [
            "Class",
            "Count"
        ]

        st.bar_chart(
            class_counts.set_index("Class")
        )

        st.markdown("### Complete Inspection Data")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Inspection CSV",
            data=csv_data,
            file_name="inspection_results.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "No detections were found in the uploaded images."
        )

else:

    st.info(
        "👆 Upload one or more images to start inspection."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "YOLOv5 Vision Inspection System | "
    "Python + PyTorch + OpenCV + Streamlit"
)