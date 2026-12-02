
import streamlit as st
import pandas as pd
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from io import BytesIO
import os

# -----------------------------------
# APPLICATION CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Handwriting Extraction Tester",
    page_icon="📝",
    layout="wide"
)

st.title("📝 Handwritten Text Extraction")
st.caption("Single Image & Batch Image Testing Application")

os.makedirs("output", exist_ok=True)


# -----------------------------------
# LOAD TROCR MODEL
# -----------------------------------

@st.cache_resource
def load_model():

    model_name = "microsoft/trocr-base-handwritten"

    processor = TrOCRProcessor.from_pretrained(model_name)

    model = VisionEncoderDecoderModel.from_pretrained(
        model_name
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    return processor, model, device


# -----------------------------------
# HANDWRITING RECOGNITION
# -----------------------------------

def extract_handwriting(image):

    processor, model, device = load_model()

    image = image.convert("RGB")

    pixel_values = processor(
        images=image,
        return_tensors="pt"
    ).pixel_values.to(device)

    with torch.no_grad():

        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=128
        )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    return text


# -----------------------------------
# SESSION STORAGE
# -----------------------------------

if "results" not in st.session_state:
    st.session_state.results = []


# -----------------------------------
# IMAGE UPLOAD MODE
# -----------------------------------

st.subheader("1. Select Processing Mode")

mode = st.radio(
    "Choose image processing type",
    ["Single Image", "Multiple Images"],
    horizontal=True
)

if mode == "Single Image":

    uploaded_files = st.file_uploader(
        "Upload one image",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=False
    )

    if uploaded_files:
        uploaded_files = [uploaded_files]

else:

    uploaded_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=True
    )


# -----------------------------------
# PROCESS UPLOADED IMAGES
# -----------------------------------

if uploaded_files:

    st.success(
        f"{len(uploaded_files)} image(s) uploaded."
    )

    st.divider()

    for index, file in enumerate(uploaded_files):

        image = Image.open(
            BytesIO(file.getvalue())
        ).convert("RGB")

        width, height = image.size

        with st.expander(
            f"Image {index + 1}: {file.name}",
            expanded=True
        ):

            col1, col2 = st.columns([1, 1])

            with col1:

                st.image(
                    image,
                    caption=f"{width} x {height} pixels",
                    use_container_width=True
                )

            with col2:

                st.markdown("### Answer Region Selection")

                st.write(
                    "Enter the coordinates of the handwritten "
                    "answer area in the original image."
                )

                st.caption(
                    "X = horizontal position, Y = vertical position."
                )

                x1 = st.number_input(
                    "X Start",
                    min_value=0,
                    max_value=width,
                    value=0,
                    key=f"x1_{index}"
                )

                y1 = st.number_input(
                    "Y Start",
                    min_value=0,
                    max_value=height,
                    value=0,
                    key=f"y1_{index}"
                )

                x2 = st.number_input(
                    "X End",
                    min_value=0,
                    max_value=width,
                    value=width,
                    key=f"x2_{index}"
                )

                y2 = st.number_input(
                    "Y End",
                    min_value=0,
                    max_value=height,
                    value=height,
                    key=f"y2_{index}"
                )

                question_number = st.text_input(
                    "Question Number",
                    key=f"question_number_{index}"
                )

                question_text = st.text_area(
                    "Printed Question",
                    key=f"question_text_{index}",
                    height=80
                )

                valid_coordinates = (
                    x2 > x1 and y2 > y1
                )

                if valid_coordinates:

                    cropped_image = image.crop(
                        (int(x1), int(y1), int(x2), int(y2))
                    )

                    st.markdown("### Selected Region")

                    st.image(
                        cropped_image,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "Please enter valid crop coordinates."
                    )

                if st.button(
                    "Extract Handwriting",
                    key=f"extract_{index}",
                    disabled=not valid_coordinates
                ):

                    try:

                        with st.spinner(
                            "Recognizing handwritten text..."
                        ):

                            extracted_text = extract_handwriting(
                                cropped_image
                            )

                        st.session_state.results.append({

                            "Image_Name": file.name,

                            "Question_Number": question_number,

                            "Question": question_text,

                            "Extracted_Answer": extracted_text,

                            "Review_Status": "Pending Review"

                        })

                        st.success("Recognition completed!")

                        st.write(
                            "**Recognized Text:**",
                            extracted_text
                        )

                    except Exception as error:

                        st.error(
                            f"Extraction failed: {error}"
                        )


# -----------------------------------
# RESULTS TABLE
# -----------------------------------

st.divider()

st.subheader("2. Extracted Results")

if st.session_state.results:

    results_df = pd.DataFrame(
        st.session_state.results
    )

    edited_df = st.data_editor(
        results_df,
        use_container_width=True,
        num_rows="dynamic"
    )

    csv_data = edited_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name="handwriting_extraction.csv",
        mime="text/csv",
        use_container_width=True
    )

    if st.button("Clear All Results"):

        st.session_state.results = []

        st.rerun()

else:

    st.info(
        "No extracted results yet. Upload an image "
        "and click Extract Handwriting."
    )
