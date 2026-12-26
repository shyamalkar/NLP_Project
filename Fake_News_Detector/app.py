import streamlit as st
import requests


# -----------------------------------------
# 1. Page Configuration
# -----------------------------------------

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)


# -----------------------------------------
# 2. Application Title
# -----------------------------------------

st.title("📰 Fake News Detector")

st.write(
    "Enter a news headline and article to classify "
    "the content using a Machine Learning model.\n"
    "1 means Real and 0 means Fake"
)

st.info(
    "This is an educational text-classification tool. "
    "Its prediction does not establish whether a news "
    "story is factually true."
)


# -----------------------------------------
# 3. FastAPI URL
# -----------------------------------------

API_URL = "http://127.0.0.1:8000/predict"


# -----------------------------------------
# 4. User Input
# -----------------------------------------

title = st.text_input(
    "News Headline",
    placeholder="Enter the news headline..."
)

text = st.text_area(
    "News Article",
    placeholder="Paste the news article here...",
    height=300
)


# -----------------------------------------
# 5. Prediction
# -----------------------------------------

if st.button(
    "Detect News",
    use_container_width=True
):

    if not title.strip() and not text.strip():

        st.warning("Please enter a headline or article.")

    elif not text.strip():

        st.warning("Please enter the news article.")

    else:

        try:

            with st.spinner("Analyzing news..."):

                response = requests.post(
                    API_URL,
                    json={
                        "title": title,
                        "text": text
                    },
                    timeout=60
                )

                response.raise_for_status()

                result = response.json()


            # -----------------------------------------
            # 6. Display Result
            # -----------------------------------------

            st.divider()

            st.subheader("Detection Result")

            st.metric(
                label="Predicted Dataset Label",
                value=str(result["prediction"])
            )

            st.success("Classification completed successfully!")

            st.caption(
                "Check your dataset documentation to determine "
                "which label represents fake news and which "
                "represents real news."
            )


        # -----------------------------------------
        # 7. Error Handling
        # -----------------------------------------

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Please start the backend first."
            )

        except requests.exceptions.Timeout:

            st.error(
                "Request timed out. Please try again."
            )

        except requests.exceptions.HTTPError:

            st.error(
                f"API Error: {response.text}"
            )

        except requests.exceptions.RequestException as e:

            st.error(f"Request failed: {e}")