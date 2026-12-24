# Import required libraries
import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.sequence import pad_sequences
from model_loader import load_saved_model, load_tokenizer
from source_verification import verify_article_source
from stopwords_en import STOP_WORDS

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
/* Base variables for consistent theming */
:root {
    --primary: #1e3d59;     /* Dark blue for header/accents */
    --secondary: #ff6b6b;   /* Coral for highlights/buttons */
    --dark: #040f1a;        /* Very dark blue for backgrounds */
    --light: #f5f7f9;       /* Light gray for main background */
    --white: #ffffff;       /* White for text on dark backgrounds */
    --text-dark: #333333;   /* Dark gray for text on light backgrounds */
    --accent: #4ecdc4;      /* Teal for secondary accents */
}

/* Main container styling */
.main {
    padding: 2rem;
    max-width: 1200px !important;
    margin: 0 auto;
    background-color: var(--light);
}

/* Header styling with improved padding */
.stHeader {
    background-color: var(--primary);
    padding: 2rem;
    border-radius: 12px;
    margin-bottom: 2.5rem;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}

.stHeader h1 {
    color: var(--white) !important;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
}

/* Result card with more breathing room */
.result-card {
    background-color: var(--white);
    padding: 2.5rem;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    margin-bottom: 2.5rem;
}

/* Button styling with proper contrast */
.stButton > button {
    color: var(--white) !important;
    background-color: #E6F2FF !important;
    font-size: 16px !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    padding: 0.75rem 1.5rem !important;
    border: none !important;
    transition: all 0.3s !important;
    margin-top: 1rem !important;
    margin-bottom: 1.5rem !important;
}

.stButton > button:hover {
    background-color: var(--secondary) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 8px rgba(0,0,0,0.1) !important;
}

/* Consistent form styling */
div[data-testid="stSelectbox"] label, 
.stTextArea label {
    color: var(--text-dark) !important;
    font-weight: 600;
    font-size: 1.1rem;
    margin-bottom: 0.5rem;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background-color: var(--white);
    border-radius: 8px;
    border: 1px solid #e0e0e0;
}

.stTextArea textarea {
    width: 100% !important;
    border-radius: 8px !important;
    padding: 12px;
    font-size: 1.1rem;
    border: 1px solid #e0e0e0 !important;
    background-color: var(--white);
    color: var(--text-dark) !important;
}

/* Disabled textarea styling */
.stTextArea textarea:disabled {
    background-color: #f8f9fa !important;
    color: #6c757d !important;
}

/* Typography with consistent spacing */
h1, h2, h3, h4, h5, h6 {
    margin-top: 1.5rem;
    margin-bottom: 1rem;
    color: var(--primary) !important;
    line-height: 1.3;
}

h1 { font-size: 2rem; font-weight: 700; }
h2 { font-size: 1.8rem; font-weight: 600; }
h3 { font-size: 1.5rem; font-weight: 600; }
h4 { font-size: 1.3rem; font-weight: 600; }

p, li {
    font-size: 1.1rem;
    line-height: 1.6;
    color: var(--text-dark) !important;
    margin-bottom: 1rem;
}

/* Sidebar improvements */
[data-testid="stSidebar"] {
    padding: 2rem 1.5rem;
    background-color: var(--light);
    border-right: 1px solid #e0e0e0;
}

[data-testid="stSidebar"] h1 {
    font-size: 1.5rem;
    margin-bottom: 1.5rem;
}

/* Tab consistency */
div[data-testid="stTabs"] {
    margin-top: 1rem;
}

div[data-testid="stTabs"] > div[data-testid="stTabsContent"] {
    padding: 1.5rem;
    background-color: var(--white);
    border-radius: 0 0 8px 8px;
    border: 1px solid #e0e0e0;
    border-top: none;
}

div[data-testid="stTabs"] button[role="tab"] {
    padding: 0.75rem 1rem;
    font-weight: 500;
}

/* Dataframe styling */
.dataframe {
    border-collapse: collapse;
    width: 100%;
    margin: 1rem 0;
}

.dataframe th {
    background-color: #f8f9fa;
    padding: 0.75rem;
    text-align: left;
    border-bottom: 2px solid #dee2e6;
}

.dataframe td {
    padding: 0.75rem;
    border-bottom: 1px solid #dee2e6;
}

/* Expander styling */
.streamlit-expanderHeader {
    font-weight: 600;
    color: var(--primary) !important;
}

/* Horizontal rule styling */
hr {
    margin: 2rem 0;
    border: 0;
    border-top: 1px solid #e0e0e0;
}

/* Fix for selectbox text color */
div[data-testid="stSelectbox"] div[data-baseweb="select"] span {
    color: var(--text-dark) !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] [data-baseweb="tag"] {
    color: var(--text-dark) !important;
    background-color: var(--white);
}

div[data-testid="stSelectbox"] [role="listbox"] [aria-selected="true"] {
    color: var(--text-dark) !important;
    background-color: #f8f9fa;
}

/* Consistent column spacing */
div[data-testid="column"] {
    padding: 0.5rem;
}

/* Chart styling */
div[data-testid="stArrow"] {
    display: none;
}

/* Tooltip styling improvements */
div[data-baseweb="tooltip"] {
    background-color: var(--dark);
    padding: 0.5rem 0.75rem;
    border-radius: 4px;
    font-size: 0.875rem;
}

/* Consistent margins for widgets */
div[data-testid="stVerticalBlock"] > div {
    margin-bottom: 1rem;
}

/* Fix vertical spacing between components */
.stTextArea {
    margin-bottom: 0.5rem !important;
}

/* Make button look better */
.stButton > button {
    margin-top: 0.5rem !important;
    margin-bottom: 1rem !important;
}

/* Remove the whitespace in the text area */
.stTextArea > div {
    margin-bottom: 0 !important;
}

/* Fix extra padding in the card div */
.result-card {
    padding-top: 1.5rem !important;
    margin-top: 0 !important;
}

/* Remove extra vertical padding in columns */
[data-testid="column"] {
    padding-top: 0 !important;
    padding-bottom: 0 !important;
}

/* Remove default margins from streamlit containers */
[data-testid="stVerticalBlock"] > div {
    margin-bottom: 0 !important; 
}

/* Fix the empty container issue */
.element-container {
    margin-bottom: 0 !important;
}

/* Fix spinner position */
.stSpinner {
    margin-bottom: 0 !important;
}

/* Fix any gap between spinner and result */
.stSpinner + div {
    margin-top: 0 !important;
}

/* Hide any empty containers without content */
.element-container:empty {
    display: none !important;
}

/* Remove extra padding from result container */
.block-container {
    padding-top: 5rem !important; /* clear the Streamlit toolbar */
    padding-bottom: 0 !important;
}

/* Style the expander to match other containers */
.streamlit-expanderHeader {
    background-color: white !important;
    border-radius: 8px !important;
    margin-top: 1rem !important;
    margin-bottom: 0 !important;
    box-shadow: 0 2px 5px rgba(0,0,0,0.05) !important;
}

/* Fix expander content padding */
.streamlit-expanderContent {
    background-color: white !important;
    border-bottom-left-radius: 8px !important;
    border-bottom-right-radius: 8px !important;
    padding: 1rem !important;
}
</style>
""",
    unsafe_allow_html=True,
)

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
        # lstm_model = load_model("./old_model/lstm_fake_news_model.h5")
        # cnn_model = load_model("./old_model/cnn_fake_news_model.h5")
        # bilstm_model = load_model("./old_model/bilstm_fake_news_model.h5")

        # # Load the tokenizer
        # with open("./old_model/tokenizer.pickle", "rb") as handle:
        #     tokenizer = pickle.load(handle)
        # # Load the models
        lstm_model = load_saved_model("./new_model/lstm_fake_news_model.h5")
        cnn_model = load_saved_model("./new_model/cnn_fake_news_model.h5")
        bilstm_model = load_saved_model("./new_model/bilstm_fake_news_model.h5")

        # Load the tokenizer
        tokenizer = load_tokenizer("./new_model/tokenizer.pickle")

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
    # Precompile regex pattern
    pattern = re.compile(r"[^a-zA-Z\s]")

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = pattern.sub("", text)  # Remove non-alphabetic characters
    tokens = text.split()  # Tokenization
    return " ".join(word for word in tokens if word not in STOP_WORDS)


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


# Ensemble confusion matrix on the 36,148-article test set
# (saved run in 4.4_preprocessing_multimodal.ipynb)
def create_confusion_matrix():
    cm = np.array([[18987, 161], [64, 16936]])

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
    ax.set_title("Ensemble Confusion Matrix")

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

    # Display model performance
    st.header("Model Performance")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Comparison")
        # Test-set accuracy (saved run in 4.4_preprocessing_multimodal.ipynb)
        model_names = ["LSTM", "CNN", "BiLSTM", "Ensemble"]
        accuracies = [0.9803, 0.9931, 0.9930, 0.9938]

        fig, ax = plt.subplots(figsize=(6, 3.16))
        bars = ax.bar(
            model_names, accuracies, color=["#4e79a7", "#f28e2c", "#e15759", "#76b7b2"]
        )
        ax.set_ylim(0.95, 1.0)
        ax.set_ylabel("Accuracy")
        ax.set_title("Model Performance Comparison")

        # Add accuracy labels on top of bars
        for bar, acc in zip(bars, accuracies):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"{acc:.4f}",
                ha="center",
                fontweight="bold",
            )

        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("Confusion Matrix")
        st.pyplot(create_confusion_matrix())

    st.caption(
        "Measured on 36,148 held-out articles from the project's own dataset. "
        "On 2,000 real articles from a different dataset, the ensemble got only "
        "32.8% right, so real news from other sources is often labelled fake."
    )

    st.header("Test News Article")

    # Choose input method
    col1, col2 = st.columns([1, 3])

    with col1:
        st.markdown(
            '<p style="font-size:16px; font-weight:600; margin-top:1rem;">Input Method:</p>',
            unsafe_allow_html=True,
        )

    with col2:
        input_method = st.selectbox(
            "", ["Enter text", "Try examples"], label_visibility="collapsed"
        )

    # Add session state initialization for tracking analysis state
    if "analyzed" not in st.session_state:
        st.session_state.analyzed = False
        st.session_state.results = None
        st.session_state.source_info = None

    # Example news articles
    # example_real = "WASHINGTON (Reuters) - The head of a conservative Republican faction in the U.S. Congress, who voted this month for a huge expansion of the national debt to pay for tax cuts, called himself a â€œfiscal conservativeâ€ on Sunday and urged budget restraint in 2018. In keeping with a sharp pivot under way among Republicans, U.S. Representative Mark Meadows, speaking on CBSâ€™ â€œFace the Nation,â€ drew a hard line on federal spending, which lawmakers are bracing to do battle over in January. When they return from the holidays on Wednesday, lawmakers will begin trying to pass a federal budget in a fight likely to be linked to other issues, such as immigration policy, even as the November congressional election campaigns approach in which Republicans will seek to keep control of Congress. President Donald Trump and his Republicans want a big budget increase in military spending, while Democrats also want proportional increases for non-defense â€œdiscretionaryâ€ spending on programs that support education, scientific research, infrastructure, public health and environmental protection. â€œThe (Trump) administration has already been willing to say: â€˜Weâ€™re going to increase non-defense discretionary spending ... by about 7 percent,â€™â€ Meadows, chairman of the small but influential House Freedom Caucus, said on the program. â€œNow, Democrats are saying thatâ€™s not enough, we need to give the government a pay raise of 10 to 11 percent. For a fiscal conservative, I donâ€™t see where the rationale is. ... Eventually you run out of other peopleâ€™s money,â€ he said. Meadows was among Republicans who voted in late December for their partyâ€™s debt-financed tax overhaul, which is expected to balloon the federal budget deficit and add about $1.5 trillion over 10 years to the $20 trillion national debt. â€œItâ€™s interesting to hear Mark talk about fiscal responsibility,â€ Democratic U.S. Representative Joseph Crowley said on CBS. Crowley said the Republican tax bill would require the  United States to borrow $1.5 trillion, to be paid off by future generations, to finance tax cuts for corporations and the rich. â€œThis is one of the least ... fiscally responsible bills weâ€™ve ever seen passed in the history of the House of Representatives. I think weâ€™re going to be paying for this for many, many years to come,â€ Crowley said. Republicans insist the tax package, the biggest U.S. tax overhaul in more than 30 years,  will boost the economy and job growth. House Speaker Paul Ryan, who also supported the tax bill, recently went further than Meadows, making clear in a radio interview that welfare or â€œentitlement reform,â€ as the party often calls it, would be a top Republican priority in 2018. In Republican parlance, â€œentitlementâ€ programs mean food stamps, housing assistance, Medicare and Medicaid health insurance for the elderly, poor and disabled, as well as other programs created by Washington to assist the needy. Democrats seized on Ryanâ€™s early December remarks, saying they showed Republicans would try to pay for their tax overhaul by seeking spending cuts for social programs. But the goals of House Republicans may have to take a back seat to the Senate, where the votes of some Democrats will be needed to approve a budget and prevent a government shutdown. Democrats will use their leverage in the Senate, which Republicans narrowly control, to defend both discretionary non-defense programs and social spending, while tackling the issue of the â€œDreamers,â€ people brought illegally to the country as children. Trump in September put a March 2018 expiration date on the Deferred Action for Childhood Arrivals, or DACA, program, which protects the young immigrants from deportation and provides them with work permits. The president has said in recent Twitter messages he wants funding for his proposed Mexican border wall and other immigration law changes in exchange for agreeing to help the Dreamers. Representative Debbie Dingell told CBS she did not favor linking that issue to other policy objectives, such as wall funding. â€œWe need to do DACA clean,â€ she said.  On Wednesday, Trump aides will meet with congressional leaders to discuss those issues. That will be followed by a weekend of strategy sessions for Trump and Republican leaders on Jan. 6 and 7, the White House said. Trump was also scheduled to meet on Sunday with Florida Republican Governor Rick Scott, who wants more emergency aid. The House has passed an $81 billion aid package after hurricanes in Florida, Texas and Puerto Rico, and wildfires in California. The package far exceeded the $44 billion requested by the Trump administration. The Senate has not yet voted on the aid. "
    example_real = "Arvind Kejriwal NEW DELHI: As the assembly election draws near, Aam Aadmi Party MLAs have intensified their micro-level canvassing. Organised at different places within the assembly constituencies, the ‘mohalla sabhas’ are being used by MLAs to closely connect with voters.The AAP government’s report card, which lists major achievements of the government in the last five years, is distributed among the public during the meetings and discussions are held.AAP came to power in 2015 winning 67 out of 70 assembly seats. It currently has 61 MLAs as the party lost the Rajouri Garden seat in a by-election to BJP and five MLAs were disqualified under anti-defection laws.The MLAs of the party have been asked to focus on small meetings. Each MLA has to conduct 10 ‘mohalla sabhas’ before January 6 so that they are able to clearly explain to the public the major achievements of the government.CM Arvind Kejriwal had recently launched the report card of his government describing its top 10 achievements. The report card is a major part of the party’s campaign for the upcoming assembly elections and is being taken to 35 lakh households in the city.Meanwhile, Rajya Sabha MP Sanjay Singh on Tuesday welcomed a group of local functionaries from BJP, Congress and Lok Janshakti Party into the party fold and said that AAP will repeat the historic victory of 2015 in the upcoming polls. “People from across the political parties are joining AAP influenced by the government’s achievements. In the report card, we have shown how the honest governance of AAP has resulted in people of Delhi getting free electricity, water, education, health facilities and all the other basic amenities to live a life of dignity. Many are overwhelmed with such a governance model,” said Singh."
    example_fake = "BREAKING: Scientists discover that drinking coffee mixed with lemon juice will burn all body fat overnight! This shocking discovery has doctors baffled and weight loss companies furious!"

    # Define callback function to run analysis
    def run_analysis():
        # Callbacks run before the script body, so read the text box's current
        # value here; news_text still holds the text from the previous run.
        if input_method == "Enter text":
            st.session_state.news_text = st.session_state.input_text
        st.session_state.empty_input = not st.session_state.news_text.strip()
        st.session_state.analyzed = not st.session_state.empty_input
        if st.session_state.empty_input:
            return
        # Get predictions
        st.session_state.results = predict_news(st.session_state.news_text, models_dict)
        # Get article source verification
        st.session_state.source_info = verify_article_source(st.session_state.news_text)

    # Store text in session state
    if input_method == "Enter text":
        st.markdown(
            '<div style="margin-bottom: 0.5rem;"><p style="font-size:16px; font-weight:600;">Enter news text to analyze:</p></div>',
            unsafe_allow_html=True,
        )
        st.session_state.news_text = st.text_area(
            "", height=150, label_visibility="collapsed", key="input_text"
        )

        # Process button for text input
        if st.button("Analyze Text", key="analyze_input_text", on_click=run_analysis):
            pass
    else:
        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown(
                '<p style="font-size:16px; font-weight:600; margin-top:1rem;">Select an example:</p>',
                unsafe_allow_html=True,
            )
        with col2:
            example_option = st.selectbox(
                "",
                ["Example Real News", "Example Fake News"],
                label_visibility="collapsed",
            )

        st.session_state.news_text = (
            example_real if example_option == "Example Real News" else example_fake
        )

        st.markdown(
            '<div style="margin-bottom: 0.5rem;"><p style="font-size:16px; font-weight:600;">Example news text:</p></div>',
            unsafe_allow_html=True,
        )
        st.text_area(
            "",
            st.session_state.news_text,
            height=150,
            disabled=True,
            label_visibility="collapsed",
        )

        # Process button for example text
        if st.button(
            "Analyze Example", key="analyze_example_text", on_click=run_analysis
        ):
            pass

    # Add a small margin before results
    st.markdown('<div style="margin-top: 1rem;"></div>', unsafe_allow_html=True)

    if st.session_state.get("empty_input"):
        st.warning("Please enter some news text to analyze.")

    # Display results section if analysis has been run
    if st.session_state.analyzed:
        results = st.session_state.results
        source_info = st.session_state.source_info

        # Add a visible divider
        st.markdown(
            "<hr style='height:2px;border-width:0;color:#3d85c6;background-color:#3d85c6;margin-top:0.5rem;margin-bottom:1.5rem;'>",
            unsafe_allow_html=True,
        )

        # Instead of using a container div, just display results directly
        # Overall result based on ensemble
        ensemble_prob = results["ensemble"]["probability"]
        ensemble_pred = results["ensemble"]["prediction"]

        # Display prediction with appropriate color
        if ensemble_pred == "REAL":
            st.markdown(
                f"<h2 style='color:#28a745'>✅ Verdict: Likely REAL news ({(1 - ensemble_prob):.2%} confidence)</h2>",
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
            "high": '<span style="background-color:#28a745;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">High Confidence</span>',
            "medium": '<span style="background-color:#ffc107;color:black;padding:5px 10px;border-radius:10px;font-size:0.9em;">Medium Confidence</span>',
            "low": '<span style="background-color:#dc3545;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">Low Confidence</span>',
        }

        # Create authenticity badge
        authenticity_badge = {
            "Likely authentic": '<span style="background-color:#28a745;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">Likely Authentic</span>',
            "Potentially misleading": '<span style="background-color:#dc3545;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">Potentially Misleading</span>',
            "Cannot determine": '<span style="background-color:#6c757d;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">Cannot Determine</span>',
        }

        if source_info["source_found"]:
            st.markdown(
                f"<p style='font-size:1.1rem;'>🔍 <strong>Source identified by AI:</strong> {confidence_badge[source_info['confidence']]}</p>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<p style='font-size:1.1rem;'>{source_info['source']}</p>",
                unsafe_allow_html=True,
            )

            # If we have authenticity assessment information
            if (
                "authenticity" in source_info
                and source_info["authenticity"] in authenticity_badge
            ):
                st.markdown(
                    f"<p style='font-size:1.1rem;'>⚖️ <strong>Authenticity assessment:</strong> {authenticity_badge[source_info['authenticity']]}</p>",
                    unsafe_allow_html=True,
                )

            # If we have red flags
            if (
                "red_flags" in source_info
                and source_info["red_flags"] != "None detected"
            ):
                st.markdown(
                    f"<p style='font-size:1.1rem;'>🚩 <strong>Red flags detected:</strong></p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<p>{source_info['red_flags']}</p>",
                    unsafe_allow_html=True,
                )

            # Add detailed reasoning in expander
            if "details" in source_info and source_info["details"]:
                with st.expander("See detailed analysis"):
                    st.markdown(
                        f"<p>{source_info['details']}</p>",
                        unsafe_allow_html=True,
                    )
        else:
            st.markdown(
                "<p style='font-size:1.1rem;'>⚠️ <strong>Source could not be verified</strong></p>",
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

        st.dataframe(
            results_df,
            height=200,
            width="stretch",
        )

        # Show additional information about the analysis
        with st.expander("See text preprocessing details"):
            st.write("Original text:")
            st.text_area(
                "",
                st.session_state.news_text,
                height=150,
                key="original_text",
                label_visibility="hidden",
            )

            st.write("Preprocessed text:")
            st.text_area(
                "",
                clean_text(st.session_state.news_text),
                height=150,
                key="preprocessed_text",
                label_visibility="hidden",
            )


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
    
    The ensemble model reaches 99.38% accuracy on 36,148 held-out articles from the project's own dataset. Among the individual models, CNN (99.31%) and BiLSTM (99.30%) are almost level, ahead of LSTM (98.03%).
    
    **Limitation:** on a different dataset, the ensemble correctly identified 97.4% of 2,000 fake articles but only 32.8% of 2,000 real ones. Real news from other sources is often labelled fake, so do not treat a verdict as proof.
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
