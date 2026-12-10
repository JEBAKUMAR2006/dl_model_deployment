import streamlit as st
import numpy as np
import cv2
import torch
from PIL import Image
from io import BytesIO
import zipfile

from inference import load_models, predict_image, CLASS_NAMES

# -----------------------------------------
# PAGE CONFIG
# -----------------------------------------

st.set_page_config(
    page_title="Steel Defect Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Steel Surface Defect Detection")
st.caption("Deep Learning | U-Net Ensemble | MiT-B4 + ConvNeXt")

# -----------------------------------------
# LOAD MODELS ONCE
# -----------------------------------------

@st.cache_resource
def get_models():
    return load_models()

# -----------------------------------------
# VISUALIZATION
# -----------------------------------------

def create_overlay(image, masks):
    colors = [
        (255, 60, 60),
        (60, 255, 60),
        (60, 100, 255),
        (255, 200, 0)
    ]

    overlay = image.copy()

    for i, name in enumerate(CLASS_NAMES):
        mask = masks[name].astype(bool)
        overlay[mask] = (
            0.55 * overlay[mask] +
            0.45 * np.array(colors[i])
        ).astype(np.uint8)

    return overlay


# -----------------------------------------
# USER INTERFACE
# -----------------------------------------

uploaded = st.file_uploader(
    "Upload a steel surface image",
    type=["png", "jpg", "jpeg"]
)

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")
    image = np.array(image)

    st.subheader("Input Image")
    st.image(image, use_container_width=True)

    if st.button("Detect Defects", type="primary"):

        try:
            with st.spinner("Running the ensemble..."):

                models = get_models()

                probabilities, masks = predict_image(
                    models, image
                )

                overlay = create_overlay(
                    cv2.resize(image, (800, 128)),
                    masks
                )

            st.success("Inference completed!")

            st.subheader("Segmentation Results")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    cv2.resize(image, (800, 128)),
                    caption="Original resized image",
                    use_container_width=True
                )

            with col2:
                st.image(
                    overlay,
                    caption="Predicted defect overlay",
                    use_container_width=True
                )

            st.subheader("Individual Defect Masks")

            cols = st.columns(4)

            for i, name in enumerate(CLASS_NAMES):
                mask = masks[name]

                with cols[i]:
                    st.image(
                        mask * 255,
                        caption=name,
                        use_container_width=True
                    )

                    if mask.sum() > 0:
                        st.success(
                            f"Detected: {int(mask.sum())} pixels"
                        )
                    else:
                        st.info("No defect detected")

            # Download all masks
            buffer = BytesIO()

            with zipfile.ZipFile(
                buffer, "w", zipfile.ZIP_DEFLATED
            ) as archive:

                for name, mask in masks.items():
                    encoded = cv2.imencode(
                        ".png", mask * 255
                    )[1].tobytes()

                    archive.writestr(
                        f"{name}.png", encoded
                    )

                overlay_bytes = cv2.imencode(
                    ".png", cv2.cvtColor(
                        overlay, cv2.COLOR_RGB2BGR
                    )
                )[1].tobytes()

                archive.writestr(
                    "overlay.png", overlay_bytes
                )

            st.download_button(
                "Download segmentation results",
                data=buffer.getvalue(),
                file_name="steel_defect_results.zip",
                mime="application/zip"
            )

        except Exception as e:
            st.error(f"Inference failed: {e}")
            st.exception(e)

st.divider()

st.caption(
    "Powered by a weighted ensemble: "
    "ConvNeXt Stage 2 (60%), MiT-B4 Stage 2 (28%), "
    "MiT-B4 Stage 1 (12%)."
)
