
import streamlit as st
import torch
import numpy as np
import json
import os
import io
import csv
import zipfile

from PIL import Image, ImageEnhance, ImageOps
from torchvision import transforms

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "retinal_model.ts")
CONFIG_PATH = os.path.join(APP_DIR, "config.json")

st.set_page_config(
    page_title="Retinal AI Analysis",
    page_icon="👁️",
    layout="wide"
)

with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

CLASSES = CONFIG["classes"]

COLORS = [
    (255, 50, 50),
    (0, 180, 255),
    (0, 255, 100),
    (255, 220, 0)
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = torch.jit.load(
        MODEL_PATH,
        map_location=DEVICE
    )
    model.eval()
    return model

try:
    model = load_model()
    MODEL_READY = True
except Exception as e:
    MODEL_READY = False
    st.error(f"Model loading failed: {e}")

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):

    image = image.convert("RGB")

    original_size = image.size

    resized = image.resize(
        (CONFIG["input_size"], CONFIG["input_size"]),
        Image.Resampling.BILINEAR
    )

    image_array = np.array(
        resized,
        dtype=np.float32
    ) / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    normalized = (image_array - mean) / std

    tensor = torch.from_numpy(
        normalized.transpose(2, 0, 1)
    ).float().unsqueeze(0)

    return tensor.to(DEVICE), original_size

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict(image):

    tensor, original_size = preprocess_image(image)

    with torch.inference_mode():
        output = model(tensor)

        if isinstance(output, (tuple, list)):
            output = output[0]

        probabilities = torch.sigmoid(output)

    probabilities = probabilities.squeeze(0).cpu().numpy()

    masks = []

    for i in range(4):

        probability = Image.fromarray(
            probabilities[i].astype(np.float32),
            mode="F"
        )

        probability = probability.resize(
            original_size,
            Image.Resampling.BILINEAR
        )

        masks.append(np.array(probability))

    return masks

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def create_overlay(image, masks, thresholds):

    base = np.array(
        image.convert("RGB")
    ).astype(np.float32)

    overlay = base.copy()

    for i, mask in enumerate(masks):

        binary = mask >= thresholds[i]

        color = np.array(
            COLORS[i],
            dtype=np.float32
        )

        overlay[binary] = (
            0.55 * overlay[binary]
            + 0.45 * color
        )

    return Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8)
    )


def make_mask_image(mask, threshold):

    binary = (
        mask >= threshold
    ).astype(np.uint8) * 255

    return Image.fromarray(binary)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Analysis Settings")

st.sidebar.write("Model: ResNet34 U-Net")
st.sidebar.write("Input: 512 × 512")
st.sidebar.write(f"Device: {DEVICE}")

st.sidebar.divider()

st.sidebar.subheader("Detection Thresholds")

thresholds = []

for name, default in zip(
    CLASSES,
    CONFIG["thresholds"]
):

    value = st.sidebar.slider(
        name,
        0.01,
        0.99,
        float(default),
        0.01
    )

    thresholds.append(value)

st.sidebar.caption(
    "Thresholds control which predicted pixels "
    "are displayed. They do not improve model accuracy."
)

# --------------------------------------------------
# MAIN INTERFACE
# --------------------------------------------------

st.title("👁️ Retinal Fundus Image Analysis")

st.write(
    "AI-assisted retinal image enhancement "
    "and diabetic retinopathy lesion segmentation."
)

st.warning(
    "Academic research prototype only. "
    "Predictions are experimental and must not "
    "be used for medical diagnosis or treatment."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None and MODEL_READY:

    original = Image.open(uploaded_file).convert("RGB")

    st.subheader("1. Original Retinal Image")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            original,
            caption="Original Fundus Image",
            use_container_width=True
        )

    # Enhancement for visual inspection only
    enhanced = ImageOps.autocontrast(original)

    enhanced = ImageEnhance.Contrast(
        enhanced
    ).enhance(1.15)

    enhanced = ImageEnhance.Sharpness(
        enhanced
    ).enhance(1.3)

    with col2:
        st.image(
            enhanced,
            caption="Enhanced Preview",
            use_container_width=True
        )

    st.caption(
        "The enhanced preview is for visualization. "
        "Model inference uses the original image."
    )

    st.divider()

    if st.button(
        "🔍 Analyze Retinal Image",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Analyzing retinal image..."
        ):

            masks = predict(original)

        st.success("Analysis completed!")

        overlay = create_overlay(
            original,
            masks,
            thresholds
        )

        st.subheader("2. Combined Lesion Overlay")

        st.image(
            overlay,
            caption="Predicted lesion regions",
            use_container_width=True
        )

        st.caption(
            "Red: Microaneurysms | "
            "Blue: Haemorrhages | "
            "Green: Hard Exudates | "
            "Yellow: Soft Exudates"
        )

        st.divider()

        st.subheader("3. Individual Lesion Segmentation")

        columns = st.columns(2)

        for i, name in enumerate(CLASSES):

            binary_mask = make_mask_image(
                masks[i],
                thresholds[i]
            )

            with columns[i % 2]:

                st.markdown(f"**{name}**")

                st.image(
                    binary_mask,
                    caption=f"{name} prediction",
                    use_container_width=True
                )

        st.divider()

        # ------------------------------------------
        # STATISTICS
        # ------------------------------------------

        st.subheader("4. Lesion Statistics")

        total_pixels = (
            original.width * original.height
        )

        results = []

        stat_columns = st.columns(4)

        for i, name in enumerate(CLASSES):

            binary = (
                masks[i] >= thresholds[i]
            )

            positive_pixels = int(
                np.count_nonzero(binary)
            )

            percentage = (
                positive_pixels / total_pixels
            ) * 100

            mean_probability = float(
                masks[i].mean()
            )

            results.append({
                "Lesion": name,
                "Predicted Pixels": positive_pixels,
                "Image Area Percentage": round(percentage, 4),
                "Mean Probability": round(mean_probability, 4),
                "Threshold": thresholds[i]
            })

            with stat_columns[i]:

                st.metric(
                    name,
                    f"{percentage:.3f}%",
                    f"{positive_pixels:,} pixels"
                )

        st.dataframe(
            results,
            use_container_width=True
        )

        # ------------------------------------------
        # DOWNLOAD RESULTS
        # ------------------------------------------

        st.divider()

        st.subheader("5. Download Analysis")

        buffer = io.BytesIO()

        with zipfile.ZipFile(
            buffer,
            "w",
            zipfile.ZIP_DEFLATED
        ) as archive:

            image_buffer = io.BytesIO()
            overlay.save(image_buffer, format="PNG")

            archive.writestr(
                "combined_overlay.png",
                image_buffer.getvalue()
            )

            for i, name in enumerate(CLASSES):

                mask_image = make_mask_image(
                    masks[i],
                    thresholds[i]
                )

                mask_buffer = io.BytesIO()

                mask_image.save(
                    mask_buffer,
                    format="PNG"
                )

                archive.writestr(
                    f"{name.replace(' ', '_')}_mask.png",
                    mask_buffer.getvalue()
                )

            csv_buffer = io.StringIO()

            writer = csv.DictWriter(
                csv_buffer,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

            archive.writestr(
                "lesion_statistics.csv",
                csv_buffer.getvalue()
            )

        st.download_button(
            "⬇️ Download Complete Analysis",
            data=buffer.getvalue(),
            file_name="retinal_analysis.zip",
            mime="application/zip",
            use_container_width=True
        )

st.divider()

st.caption(
    "Retinal Fundus Analysis | ResNet34 U-Net | "
    "Academic Research Project"
)
