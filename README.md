# Explainable Fake News Detection

A deep learning-based system that classifies news article text as real or fake, with an AI-assisted source check.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Models](#models)
- [Installation](#installation)
- [Usage](#usage)
- [Data Processing Pipeline](#data-processing-pipeline)
- [Source Verification](#source-verification)
- [Results](#results)
- [Contributing](#contributing)

## Overview

This project aims to detect fake news articles from their text. The system combines natural language processing, deep learning, and an AI-assisted source check to help assess the credibility of news articles.

The system uses multiple models (CNN, LSTM, BiLSTM) and an ensemble approach to improve detection accuracy, and integrates with a web interface for user-friendly interaction.

## Features

- **Multi-model Fake News Detection**: Implements CNN, LSTM, and BiLSTM neural networks for text classification
- **Ensemble Learning**: Combines multiple models for improved accuracy
- **Source Verification**: Uses a large language model to suggest an article's likely source and point out red flags
- **Web Interface**: User-friendly Streamlit application for easy interaction
- **Transparent Output**: Shows each model's score alongside the ensemble verdict (the models do not explain which words led to a verdict)
- **Preprocessing Pipeline**: Complete data cleaning and preprocessing workflow

## System Architecture

The system consists of several components:
- Data preprocessing module
- Neural network models (CNN, LSTM, BiLSTM)
- Source verification module
- Web interface

The pipeline starts with data cleaning and preprocessing, followed by model training, and ends with a comprehensive web interface for end-users.

## Models

The project implements and compares several deep learning models:

1. **CNN (Convolutional Neural Network)**
   - Effective for capturing local patterns in text

2. **LSTM (Long Short-Term Memory)**
   - Captures sequential patterns and long-range dependencies in news articles

3. **BiLSTM (Bidirectional LSTM)**
   - Analyzes text in both forward and backward directions for more comprehensive understanding

4. **Ensemble Model**
   - Combines the strengths of individual models for better performance

## Installation

### Prerequisites

- Python 3.11
- MongoDB (for data storage)
- CUDA-capable GPU (recommended for model training)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/kavish-100403/Explainable-Fake-News-Detection.git
   cd Explainable-Fake-News-Detection
   ```

2. **Create and activate a virtual environment (recommended)**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Setup**
   - Create a `.env` file in the root directory with:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

## Usage

### Running the Web Interface

1. **Start the Streamlit application**
   ```bash
   streamlit run web_interface.py
   ```

2. **Access the web interface**
   - Open your browser and navigate to `http://localhost:8501`

### Using the Interface

1. **Enter news article text** in the provided text area
2. **Click "Analyze Text"** to run all three models and the ensemble
3. **Review results**, including:
   - Fake/real classification
   - Confidence score
   - Each model's prediction
   - Source verification results, with the language model's reasoning

## Data Processing Pipeline

The project includes a complete data processing pipeline:

1. **Data Collection**: Combines fake and real news datasets
2. **Preprocessing**:
   - Text cleaning
   - Stop word removal
   - Tokenization
   - Padding sequences
3. **Feature Engineering**: Creates word embeddings for neural networks
4. **Model Training**: Trains multiple models on the processed data

To retrain the models used by the app (run from the project root):

```bash
git lfs pull --include new_model/news.csv
pip install pyarrow
python training/prepare_data.py
python training/add_politics.py
python training/train_models.py encode
python training/train_models.py cnn      # then lstm, then bilstm
python training/evaluate.py raw          # then current, retrained, report
```

This also needs two public datasets that are not included in the repository:

- [cc_news](https://huggingface.co/datasets/vblagoje/cc_news): save the parquet files in `data/cc_news/`
- Kaggle "Getting Real about Fake News": save the CSV as `Testing/fake_news_database1.csv`

The original notebook, `4.4_preprocessing_multimodal.ipynb`, is kept for reference and trains the earlier models.

## Source Verification

The source verification module uses the Groq API to analyze article content and attempt to identify the original source. The result is the language model's suggestion, not a confirmed source, so check it independently.

The module:
1. Extracts potential source information from the article
2. Uses AI to evaluate the credibility of the claimed source
3. Returns a confidence level (high, medium or low) for the suggested source

## Results

The app uses the models in `multi_source_model/`. They were tested on 8,818 articles from sources never used in training or tuning: 6,255 real articles from 10 news outlets (BBC, NPR, The New York Times, The Washington Post, CBC, The Indian Express, ABC Australia, The Straits Times, The Irish Times and CNN) and 2,563 articles from 62 sites labelled as unreliable.

| Model | Real articles correct | Fake articles correct | Average | F1 Score (fake) |
|-------|-----------------------|-----------------------|---------|-----------------|
| CNN   | 84.3%                 | 90.0%                 | 87.1%   | 0.788           |
| LSTM  | 87.3%                 | 89.9%                 | 88.6%   | 0.814           |
| BiLSTM| 87.1%                 | 91.5%                 | 89.3%   | 0.821           |
| Ensemble| 87.6%               | 91.5%                 | 89.5%   | 0.825           |

This is the second version of these models. The first scored 84.9% on real articles and was weak on US political news (74.4%), so more real political articles from other outlets were added, which raised that to 85.3%. The version was chosen on separate tuning outlets, but because the first test showed the weakness, these figures may be slightly optimistic.

### Why the earlier 99% was misleading

The earlier models in `new_model/` scored 99.38% on a random split of their own dataset. At least 80% of the fake articles in that dataset mention one website by name, and the real ones came largely from Indian newspapers, so the models mostly learned to recognize the source. On the unseen sources above, that ensemble got 97.5% of fake articles right but only 30.5% of real ones (average 64.0%).

### Limitations

- The models judge writing style and topic. They do not check facts.
- Articles are labelled by their source, not fact-checked one by one.
- About 1 in 8 real articles from new outlets is still labelled fake. Results vary by outlet: the weakest are NPR (73.3%), CNN (79.1%) and The New York Times (79.6%).
- Very short texts are unreliable, because the models were trained on full articles.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

2. Create your feature branch with a descriptive name:
   ```bash
   # For new features
   git checkout -b feature/your-feature-name
   
   # For bug fixes
   git checkout -b fix/your-fix-name
   
   # For documentation
   git checkout -b docs/your-doc-updates
   ```
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/your-feature-name`)
5. Open a Pull Request
   
---

Developed as part of research on combating misinformation using AI techniques.
