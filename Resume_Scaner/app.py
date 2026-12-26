import streamlit as st
import requests


# -----------------------------------------
# 1. Page Configuration
# -----------------------------------------

st.set_page_config(
    page_title="AI Resume Scanner",
    page_icon="📄",
    layout="wide"
)


# -----------------------------------------
# 2. Application Title
# -----------------------------------------

st.title("📄 AI Resume Scanner")

st.write(
    "Upload your resume and let our NLP model "
    "identify its professional category."
)

st.info("Supported formats: PDF, DOCX and TXT")


# -----------------------------------------
# 3. FastAPI Endpoint
# -----------------------------------------

API_URL = "http://127.0.0.1:8000/predict"


# -----------------------------------------
# 4. Resume Upload
# -----------------------------------------

uploaded_file = st.file_uploader(
    "Upload your resume",
    type=["pdf", "docx", "txt"]
)


# -----------------------------------------
# 5. Analyze Resume
# -----------------------------------------

if uploaded_file is not None:

    st.success(f"Uploaded: {uploaded_file.name}")

    st.write(
        "File size:",
        round(uploaded_file.size / 1024, 2),
        "KB"
    )

    if st.button("Analyze Resume", use_container_width=True):

        try:

            with st.spinner("Analyzing your resume..."):

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type
                    )
                }

                response = requests.post(
                    API_URL,
                    files=files,
                    timeout=60
                )

                response.raise_for_status()

                result = response.json()

            # Display prediction
            st.divider()

            st.subheader("Resume Analysis Result")

            st.success("Resume analysis completed!")

            st.metric(
                label="Predicted Resume Category",
                value=result["predicted_category"]
            )

            st.write(
                "**Uploaded filename:**",
                result["filename"]
            )

            st.caption(
                "This is an AI-generated classification, "
                "not a professional assessment."
            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Please start your backend first."
            )

        except requests.exceptions.Timeout:

            st.error("The request timed out. Please try again.")

        except requests.exceptions.HTTPError:

            st.error(f"API Error: {response.text}")

        except requests.exceptions.RequestException as e:

            st.error(f"Request failed: {e}")

        except (KeyError, ValueError):

            st.error("The API returned an unexpected response.")

else:

    st.warning("Please upload a resume to get started.")