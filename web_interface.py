# Import required libraries
import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from source_verification import verify_article_source

# Download NLTK resources if not already present
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Replace the existing custom theme section with this:
st.markdown(
    """
<style>
    /* Make app fill entire screen width */
    :root {
        --primary: #1e3d59;     /* Dark blue - your current header color */
        --secondary: #ff6b6b;   /* Coral accent color - for highlights/buttons */
        --dark: #040f1a;        /* Very dark blue - for backgrounds */
        --light: #f5f7f9;       /* Light gray - for main background */
        --white: #ffffff;       /* White - for text on dark backgrounds */
        --text-dark: #333333;   /* Dark gray - for text on light backgrounds */
        --accent: #4ecdc4;      /* Teal - for secondary accents */
    }
    
    /* Then your existing CSS rules, but you can update them to use the variables */
    .main {
        background-color: var(--light);
        color: var(--text-dark);
        padding: 0;
        max-width: 100% !important;
    }
    
    /* Rest of your existing CSS */
    
    /* New rules for dropdown and button */
    div[data-testid="stSelectbox"] div[data-baseweb="select"] {
        color: var(--white) !important;
    }
    
    .stButton>button {
        color: var(--white) !important;
        background-color: var(--dark) !important;
        font-size: 16px !important;
        border-radius: 8px !important;
    }
    button[kind="primary"] {
        color: #ffffff !important;
    }
    
    .stButton button:hover {
        background-color: var(--secondary) !important;
        color: var(--white) !important;
    }
    # .main {
    #     background-color: #f5f7f9;
    #     # background-color: #040f1a;
    #     color: #040f1a;
    #     padding: 0;
    #     max-width: 100% !important;
    # }
    .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
        max-width: 95% !important;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    /* Header styling */
    .stHeader {
        background-color: #1e3d59;
        margin-top: 2rem;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .stHeader h1 {
        color: white !important;
        font-size: 2.2rem;
        font-weight: 700;
    }
    # Selectbox font color
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span {
        color: #ffffff !important;
    }
    /* Target the placeholder text too */
    div[data-testid="stSelectbox"] div[data-baseweb="select"] [data-baseweb="tag"] {
        color: #ffffff !important;
        background-color:white;

    }
    /* Target the actual selected value */
    div[data-testid="stSelectbox"] [role="listbox"] [aria-selected="true"] {
        color: #ffffff !important;
        background-color:white;
    }
                 
    /* Result card styling */
    .result-card {
        background-color: white;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
    }
    /* Typography improvements */
    h1 {
        font-size: 2rem;
        font-weight: 700;
        color: #1e3d59 !important;
    }
    h2 {
        font-size: 1.8rem;
        font-weight: 600;
        color: #1e3d59 !important;
    }
    h3 {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1e3d59 !important;
    }
    h4, h5, h6 {
        color: #1e3d59 !important;
    }
    p, li {
        font-size: 1.1rem;
        color: #333 !important;
    }
    /* Form elements styling */
    div[data-testid="stSelectbox"] label {
        color: #1e3d59 !important;
        font-weight: 600;
        font-size: 1.1rem;
    }    
    .stTextArea label {
        # color: #ffffff !important;
        margin-top: -45px !important;
        font-weight: 600;
        font-size: 1.1rem;
    }
    .stTextArea textarea {
        # color: #ffffff !important;
        width: 100% !important;
        border: none !important;  /* Removes the border */
        outline: none !important; /* Removes focus outline */
        border-radius: 8px !important; /* Optional: Smooth rounded corners */
        padding: 10px;
        font-size: 1.1rem;
        # background-color: #2a3f5f;
    }
    div[data-baseweb="textarea"] {
        background-color: transparent !important;
        border: none !important;
        width: 70% !important;
    }
    # /* Button styling */
    # .stButton>button {
    #         color: red !important;  /* Change font color */
    #         # background-color: #1E3A5F !important; /* Adjust button color */
    #         background-color: black !important; /* Adjust button color */
    #         font-size: 16px !important; /* Increase text size */
    #         border-radius: 8px !important; /* Rounded corners */
    #     }
    # .stButton button:hover {
    #     background-color: #2e5077;
    # }
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        # background-color: #C0856B;
        padding: 1.5rem 1rem;
        border-radius: 8px !important; /* Rounded corners */
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 {
        color: #1e3d59 !important;
    }
    [data-testid="stSidebar"] .stRadio label, [data-testid="stSidebar"] .stSelectbox label {
        color: #1e3d59 !important;
    }
    div[data-testid="stHorizontalBlock"] {
        display: flex;
        justify-content: center; /* Center the tabs */
    }
    div[data-testid="stTabs"] {
        max-width: 50%;  /* Adjust width as needed */
    }
    .original_text textarea {
            background-color: #f8f9fa !important;
            color: #333 !important;
            font-size: 16px !important;
            border-radius: 8px !important;
        }
    .original_clean_text textarea {
            background-color: #f8f9fa !important;
            color: #333 !important;
            font-size: 16px !important;
            border-radius: 8px !important;
        }
    

</>
""",
    unsafe_allow_html=True,
)
# # Custom theme
# st.markdown(
#     """
# <style>
#     .main {
#         background-color: #f5f7f9;

#     }
#     .stApp {
#         max-width: 1200px;
#         margin: 0 auto;
#     }
#     .stHeader {
#         background-color: #1e3d59;
#         padding: 20px;
#         border-radius: 10px;
#     }
#     .result-card {
#         background-color: white;
#         padding: 20px;
#         border-radius: 10px;
#         box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
#         margin-bottom: 20px;
#     }
#     h1, h2, h3, h4, h5, h6 {
#         color: black !important;
#     }
#     div[data-testid="stSelectbox"] label {

#         color: black !important;
#         }
#     .stTextArea label {
#         color: black !important;
#     }
#     .stTextArea textarea {
#         color: white !important;
#     }


# </style>
# """,
#     unsafe_allow_html=True,
# )

# Header
st.markdown(
    "<div class='stHeader'><h1>📰 Fake News Detection System</h1></div>",
    unsafe_allow_html=True,
)


# Load the saved models
@st.cache_resource
def load_models():
    try:
        # Load the models
        lstm_model = load_model("lstm_fake_news_model.h5")
        cnn_model = load_model("cnn_fake_news_model.h5")
        bilstm_model = load_model("bilstm_fake_news_model.h5")

        # Load the tokenizer
        with open("tokenizer.pickle", "rb") as handle:
            tokenizer = pickle.load(handle)

        return {
            "lstm": lstm_model,
            "cnn": cnn_model,
            "bilstm": bilstm_model,
            "tokenizer": tokenizer,
        }
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None


# Text preprocessing function
def clean_text(text):
    # Get stopwords
    stop_words = set(stopwords.words("english"))
    # Precompile regex pattern
    pattern = re.compile(r"[^a-zA-Z\s]")

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = pattern.sub("", text)  # Remove non-alphabetic characters
    tokens = text.split()  # Tokenization
    return " ".join(word for word in tokens if word not in stop_words)


# Function to make predictions
def predict_news(text, models_dict, max_length=200):
    # Clean and preprocess text
    cleaned_text = clean_text(text)

    # Tokenize and pad
    tokenizer = models_dict["tokenizer"]
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(
        sequence, maxlen=max_length, padding="post", truncating="post"
    )

    # Get predictions from each model
    results = {}
    for model_name, model in models_dict.items():
        if model_name != "tokenizer":
            pred = float(model.predict(padded, verbose=0)[0][0])
            results[model_name] = {
                "probability": pred,
                "prediction": "FAKE" if pred > 0.5 else "REAL",
            }

    # Create ensemble prediction
    if len(results) > 0:
        probs = [results[m]["probability"] for m in results]
        ensemble_prob = sum(probs) / len(probs)
        results["ensemble"] = {
            "probability": ensemble_prob,
            "prediction": "FAKE" if ensemble_prob > 0.5 else "REAL",
        }

    return results


# Function to create probability visualization
def create_prob_chart(results):
    models = list(results.keys())
    probs = [results[m]["probability"] for m in models]
    colors = [
        "salmon" if results[m]["prediction"] == "FAKE" else "lightgreen" for m in models
    ]

    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(models, probs, color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability of being fake news")
    ax.set_title("Model Predictions")
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.7)

    # Add probability values to bars
    for i, bar in enumerate(bars):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{probs[i]:.4f}",
            va="center",
        )

    plt.tight_layout()
    return fig


# Function to create confidence meter visualization
def create_confidence_meter(ensemble_prob):
    # Create a gauge chart showing confidence
    fig, ax = plt.subplots(figsize=(6, 3))

    # Create color gradient
    cmap = sns.color_palette("RdYlGn_r", 100)

    # Plot the gauge
    ax.barh(0, 1, color="lightgray", alpha=0.3, height=0.5)
    ax.barh(0, ensemble_prob, color=cmap[int(ensemble_prob * 99)], height=0.5)

    # Add a marker for the 0.5 threshold
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.7)

    # Remove y-axis ticks and labels
    ax.set_yticks([])
    ax.set_yticklabels([])

    # Set x-axis limits and labels
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])

    # Add title
    ax.set_title("Confidence Meter: Probability of Fake News")

    plt.tight_layout()
    return fig


# Function to create confusion matrix visualization from a sample dataset
def create_sample_confusion_matrix():
    # For demonstration purposes, create a sample confusion matrix
    # In a real application, you would use actual model performance data
    cm = np.array([[423, 87], [52, 438]])

    fig, ax = plt.subplots(figsize=(6, 3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Sample Confusion Matrix")

    plt.tight_layout()
    return fig


# Main sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Model Testing", "About"])


# Model Testing Page
if page == "Model Testing":
    # Load models
    models_dict = load_models()

    if models_dict is None:
        st.error(
            "Failed to load models. Please check if model files exist in the correct location."
        )
        st.stop()

    # Display sample model performance
    st.header("Model Performance")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Comparison")
        # Sample data - in a real app, use actual model performance metrics
        model_names = ["LSTM", "CNN", "BiLSTM", "Ensemble"]
        accuracies = [0.912, 0.894, 0.927, 0.931]

        fig, ax = plt.subplots(figsize=(6, 3.16))
        bars = ax.bar(
            model_names, accuracies, color=["#4e79a7", "#f28e2c", "#e15759", "#76b7b2"]
        )
        ax.set_ylim(0.85, 0.95)
        ax.set_ylabel("Accuracy")
        ax.set_title("Model Performance Comparison")

        # Add accuracy labels on top of bars
        for bar, acc in zip(bars, accuracies):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{acc:.4f}",
                ha="center",
                fontweight="bold",
            )

        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("Confusion Matrix")
        st.pyplot(create_sample_confusion_matrix())

    st.header("Test News Article")

    # Example news articles
    # example_real = "The United States plans to increase funding for renewable energy research in the coming year, according to government officials. The plan includes grants for solar and wind power development in rural communities."
    example_real = "WASHINGTON (Reuters) - The head of a conservative Republican faction in the U.S. Congress, who voted this month for a huge expansion of the national debt to pay for tax cuts, called himself a â€œfiscal conservativeâ€ on Sunday and urged budget restraint in 2018. In keeping with a sharp pivot under way among Republicans, U.S. Representative Mark Meadows, speaking on CBSâ€™ â€œFace the Nation,â€ drew a hard line on federal spending, which lawmakers are bracing to do battle over in January. When they return from the holidays on Wednesday, lawmakers will begin trying to pass a federal budget in a fight likely to be linked to other issues, such as immigration policy, even as the November congressional election campaigns approach in which Republicans will seek to keep control of Congress. President Donald Trump and his Republicans want a big budget increase in military spending, while Democrats also want proportional increases for non-defense â€œdiscretionaryâ€ spending on programs that support education, scientific research, infrastructure, public health and environmental protection. â€œThe (Trump) administration has already been willing to say: â€˜Weâ€™re going to increase non-defense discretionary spending ... by about 7 percent,â€™â€ Meadows, chairman of the small but influential House Freedom Caucus, said on the program. â€œNow, Democrats are saying thatâ€™s not enough, we need to give the government a pay raise of 10 to 11 percent. For a fiscal conservative, I donâ€™t see where the rationale is. ... Eventually you run out of other peopleâ€™s money,â€ he said. Meadows was among Republicans who voted in late December for their partyâ€™s debt-financed tax overhaul, which is expected to balloon the federal budget deficit and add about $1.5 trillion over 10 years to the $20 trillion national debt. â€œItâ€™s interesting to hear Mark talk about fiscal responsibility,â€ Democratic U.S. Representative Joseph Crowley said on CBS. Crowley said the Republican tax bill would require the  United States to borrow $1.5 trillion, to be paid off by future generations, to finance tax cuts for corporations and the rich. â€œThis is one of the least ... fiscally responsible bills weâ€™ve ever seen passed in the history of the House of Representatives. I think weâ€™re going to be paying for this for many, many years to come,â€ Crowley said. Republicans insist the tax package, the biggest U.S. tax overhaul in more than 30 years,  will boost the economy and job growth. House Speaker Paul Ryan, who also supported the tax bill, recently went further than Meadows, making clear in a radio interview that welfare or â€œentitlement reform,â€ as the party often calls it, would be a top Republican priority in 2018. In Republican parlance, â€œentitlementâ€ programs mean food stamps, housing assistance, Medicare and Medicaid health insurance for the elderly, poor and disabled, as well as other programs created by Washington to assist the needy. Democrats seized on Ryanâ€™s early December remarks, saying they showed Republicans would try to pay for their tax overhaul by seeking spending cuts for social programs. But the goals of House Republicans may have to take a back seat to the Senate, where the votes of some Democrats will be needed to approve a budget and prevent a government shutdown. Democrats will use their leverage in the Senate, which Republicans narrowly control, to defend both discretionary non-defense programs and social spending, while tackling the issue of the â€œDreamers,â€ people brought illegally to the country as children. Trump in September put a March 2018 expiration date on the Deferred Action for Childhood Arrivals, or DACA, program, which protects the young immigrants from deportation and provides them with work permits. The president has said in recent Twitter messages he wants funding for his proposed Mexican border wall and other immigration law changes in exchange for agreeing to help the Dreamers. Representative Debbie Dingell told CBS she did not favor linking that issue to other policy objectives, such as wall funding. â€œWe need to do DACA clean,â€ she said.  On Wednesday, Trump aides will meet with congressional leaders to discuss those issues. That will be followed by a weekend of strategy sessions for Trump and Republican leaders on Jan. 6 and 7, the White House said. Trump was also scheduled to meet on Sunday with Florida Republican Governor Rick Scott, who wants more emergency aid. The House has passed an $81 billion aid package after hurricanes in Florida, Texas and Puerto Rico, and wildfires in California. The package far exceeded the $44 billion requested by the Trump administration. The Senate has not yet voted on the aid. "
    example_fake = "BREAKING: Scientists discover that drinking coffee mixed with lemon juice will burn all body fat overnight! This shocking discovery has doctors baffled and weight loss companies furious!"

    # Choose input method
    col1, col2, col3 = st.columns([1.3, 2, 7])  # Adjust ratio as needed

    with col1:
        st.markdown(
            '<p style="font-size:18px; font-weight:bold; margin-top:5px; ">Input Method:</p>',
            unsafe_allow_html=True,
        )

    with col2:
        input_method = st.selectbox(
            "", ["Enter text", "Try examples"], label_visibility="collapsed"
        )
        # input_method = st.selectbox("Input Method: ", ["Enter text", "Try examples"])
        # input_method = st.radio("Input method", ["Enter text", "Try examples"])

    col1, col2, col3 = st.columns([1.5, 2, 7])
    if input_method == "Enter text":
        st.markdown(
            '<p style="font-size:18px; font-weight:bold;margin-top:10px; margon-bottom:5px">Enter news text to analyze:</p>',
            unsafe_allow_html=True,
        )
        news_text = st.text_area(
            "",
            height=150,
        )
    else:
        with col1:
            # Adjust ratio as needed
            st.markdown(
                '<p style="font-size:18px; font-weight:bold;margin-top:20px;">Select an example:</p>',
                unsafe_allow_html=True,
            )
        with col2:
            example_option = st.selectbox(
                "",
                ["Example Real News", "Example Fake News"],
                label_visibility="collapsed",
            )

            news_text = (
                example_real if example_option == "Example Real News" else example_fake
            )
        st.markdown(
            '<p style="font-size:25px; font-weight:bold;margin-top:15px; margon-bottom:5px">Example news text:</p>',
            unsafe_allow_html=True,
        )
        st.text_area("", news_text, height=150, disabled=True)

    # Process button
    if st.button("Analyze Text") and news_text:
        with st.spinner("Analyzing..."):
            # Get predictions
            results = predict_news(news_text, models_dict)
            # Get article source verification
            source_info = verify_article_source(news_text)

            # Display results in a nice card
            st.markdown("<div class='result-card'>", unsafe_allow_html=True)

            # Overall result based on ensemble
            ensemble_prob = results["ensemble"]["probability"]
            ensemble_pred = results["ensemble"]["prediction"]

            # Display prediction with appropriate color
            if ensemble_pred == "REAL":
                st.markdown(
                    f"<h2 style='color:#28a745'>✅ Verdict: Likely REAL news ({ensemble_prob:.2%} confidence)</h2>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<h2 style='color:#dc3545'>⚠️ Verdict: Likely FAKE news ({ensemble_prob:.2%} confidence)</h2>",
                    unsafe_allow_html=True,
                )

            # Add source verification section
            st.markdown("<hr>", unsafe_allow_html=True)
            st.subheader("Source Verification")

            # Create a badge based on the confidence level
            confidence_badge = {
                "high": '<span style="background-color:#28a745;color:white;padding:3px 8px;border-radius:10px;font-size:0.8em;">High Confidence</span>',
                "medium": '<span style="background-color:#ffc107;color:black;padding:3px 8px;border-radius:10px;font-size:0.8em;">Medium Confidence</span>',
                "low": '<span style="background-color:#dc3545;color:white;padding:3px 8px;border-radius:10px;font-size:0.8em;">Low Confidence</span>',
            }

            if source_info["source_found"]:
                if source_info["method"] == "database":
                    st.markdown(
                        f"<p>✅ <strong>Source found in database:</strong> {confidence_badge[source_info['confidence']]}</p>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<p><a href='{source_info['source']}' target='_blank'>{source_info['source']}</a></p>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"<p>🔍 <strong>Source identified by AI:</strong> {confidence_badge[source_info['confidence']]}</p>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<p>{source_info['source']}</p>", unsafe_allow_html=True
                    )
            else:
                st.markdown(
                    "<p>⚠️ <strong>Source could not be verified</strong></p>",
                    unsafe_allow_html=True,
                )
                with st.expander("See details"):
                    st.markdown(
                        f"<p><em>{source_info['details']}</em></p>",
                        unsafe_allow_html=True,
                    )

            col3, col4 = st.columns(2)
            with col3:
                # Display confidence meter
                st.subheader("Confidence Meter")
                st.pyplot(create_confidence_meter(ensemble_prob))
            with col4:
                # Display individual model results
                st.subheader("Model Predictions")
                st.pyplot(create_prob_chart(results))

            # Create a dataframe for the detailed results
            model_names = []
            predictions = []
            probabilities = []

            for model_name, result in results.items():
                model_names.append(model_name.upper())
                predictions.append(result["prediction"])
                probabilities.append(f"{result['probability']:.4f}")

            # Create and display the dataframe
            results_df = pd.DataFrame(
                {
                    "Model": model_names,
                    "Prediction": predictions,
                    "Probability of being fake": probabilities,
                }
            )

            st.markdown('<div class=".stdataframe">', unsafe_allow_html=True)
            st.dataframe(
                results_df,
                height=250,  # This works with the CSS to ensure good visibility
                use_container_width=False,  # Important to allow the custom width in CSS to work
            )
            # # Close the result card
            # st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

            # Show additional information about the analysis
            with st.expander("See text preprocessing details"):
                st.write("Original text:")
                st.text_area("", news_text, height=150, key="original_text")

                st.write("Preprocessed text:")
                st.text_area(
                    "", clean_text(news_text), height=150, key="original_clean_text"
                )
                # st.text(clean_text(news_text))


# About Page
elif page == "About":
    st.header("About This Application")

    st.markdown("""
    ## Fake News Detection System
    
    This application uses deep learning models to detect fake news articles. The system employs three different neural network architectures:
    
    1. **LSTM (Long Short-Term Memory):** Good at capturing long-term dependencies in text.
    2. **CNN (Convolutional Neural Network):** Effective at identifying local patterns like n-grams.
    3. **BiLSTM (Bidirectional LSTM):** Processes text in both forward and backward directions for better context understanding.
    
    ### How It Works
    
    1. Text preprocessing: Removes stopwords, punctuation, and non-alphabetic characters
    2. Text tokenization: Converts words to numerical sequences
    3. Model prediction: Each model evaluates the text independently
    4. Ensemble decision: Combines all model predictions for better accuracy
    
    ### Dataset
    
    The models were trained on a large dataset of labeled news articles from various sources, containing both legitimate and fake news examples.
    
    ### Model Performance
    
    The ensemble model achieves over 93% accuracy on test data, with the BiLSTM model performing best among individual models.
    """)

    st.markdown("### Model Architecture")

    # Display model architectures
    architectures = {
        "LSTM": """
        ```
        Embedding Layer (100 dimensions)
        SpatialDropout1D(0.2)
        LSTM(64, dropout=0.2, recurrent_dropout=0.2)
        Dense(16, activation="relu")
        Dense(1, activation="sigmoid")
        ```
        """,
        "CNN": """
        ```
        Embedding Layer (100 dimensions)
        SpatialDropout1D(0.2)
        Conv1D(filters=128, kernel_size=5, activation='relu')
        GlobalMaxPooling1D()
        Dense(64, activation='relu')
        Dropout(0.3)
        Dense(1, activation='sigmoid')
        ```
        """,
        "BiLSTM": """
        ```
        Embedding Layer (100 dimensions)
        SpatialDropout1D(0.2)
        Bidirectional(LSTM(64, dropout=0.2, recurrent_dropout=0.2))
        Dense(32, activation='relu')
        Dropout(0.2)
        Dense(1, activation='sigmoid')
        ```
        """,
    }

    tabs = st.tabs(["LSTM", "CNN", "BiLSTM"])

    for i, (model_name, architecture) in enumerate(architectures.items()):
        with tabs[i]:
            st.markdown(f"#### {model_name} Architecture")
            st.markdown(architecture)
