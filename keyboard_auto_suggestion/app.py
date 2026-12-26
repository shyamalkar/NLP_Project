
import streamlit as st
import requests
import pandas as pd


# -----------------------------------------
# 1. Page Configuration
# -----------------------------------------

st.set_page_config(
    page_title="Keyword Suggestion",
    page_icon="⌨️",
    layout="wide"
)


# -----------------------------------------
# 2. Application Title
# -----------------------------------------

st.title("⌨️ AI Keyword Suggestion")

st.write(
    "Enter a word and discover similar words "
    "using Jaccard similarity and word frequency."
)


# -----------------------------------------
# 3. FastAPI Endpoint
# -----------------------------------------

API_URL = "http://127.0.0.1:8000/suggest"


# -----------------------------------------
# 4. User Input
# -----------------------------------------

word = st.text_input(
    "Enter a word",
    placeholder="Example: helo"
)

top_k = st.slider(
    "Number of suggestions",
    min_value=1,
    max_value=20,
    value=10
)


# -----------------------------------------
# 5. Generate Suggestions
# -----------------------------------------

if st.button(
    "Find Suggestions",
    use_container_width=True
):

    if not word.strip():

        st.warning("Please enter a word.")

    else:

        try:

            with st.spinner("Finding similar words..."):

                response = requests.post(
                    API_URL,
                    json={
                        "word": word,
                        "top_k": top_k
                    },
                    timeout=60
                )

                response.raise_for_status()

                result = response.json()


            # -----------------------------------------
            # 6. Display Results
            # -----------------------------------------

            st.divider()

            st.subheader("Suggestion Results")

            if result["is_known"]:

                st.success(
                    f"'{result['word']}' already exists in the vocabulary!"
                )

            else:

                st.info(
                    f"Suggestions for: {result['word']}"
                )

                suggestions = result["suggestions"]

                if suggestions:

                    results_df = pd.DataFrame(suggestions)

                    results_df = results_df.rename(
                        columns={
                            "word": "Suggested Word",
                            "similarity": "Jaccard Similarity",
                            "probability": "Word Probability",
                            "frequency": "Frequency"
                        }
                    )

                    st.dataframe(
                        results_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    best_word = suggestions[0]["word"]

                    st.success(
                        f"Top suggestion: {best_word}"
                    )

                else:

                    st.warning(
                        "No similar words found. Try another word."
                    )


        # -----------------------------------------
        # 7. Error Handling
        # -----------------------------------------

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Please start your backend first."
            )

        except requests.exceptions.Timeout:

            st.error(
                "The request timed out. Please try again."
            )

        except requests.exceptions.HTTPError:

            st.error(
                f"API Error: {response.text}"
            )

        except requests.exceptions.RequestException as e:

            st.error(
                f"Request failed: {e}"
            )
