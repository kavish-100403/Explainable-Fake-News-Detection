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

To run the preprocessing pipeline:
```bash
jupyter notebook 4.4_preprocessing_multimodal.ipynb
```

## Source Verification

The source verification module uses the Groq API to analyze article content and attempt to identify the original source. The result is the language model's suggestion, not a confirmed source, so check it independently.

The module:
1. Extracts potential source information from the article
2. Uses AI to evaluate the credibility of the claimed source
3. Returns a confidence level (high, medium or low) for the suggested source

## Results

### On the project's own test set

Results on 36,148 held-out articles (20% of the combined dataset), from the saved run in `4.4_preprocessing_multimodal.ipynb`. F1 is for the "fake" class.

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| CNN   | 99.31%   | 0.993    |
| LSTM  | 98.03%   | 0.979    |
| BiLSTM| 99.30%   | 0.993    |
| Ensemble| 99.38% | 0.993    |

The same test set was also used to choose the best training epoch, so these figures may be slightly optimistic. The confusion matrices are in `new_model/` as PNG files.

### On a different dataset

The same models were tested on 4,000 articles sampled from `old_model/True.csv` and `old_model/Fake.csv` (2,000 each):

| Model | Real articles correct | Fake articles correct |
|-------|-----------------------|-----------------------|
| CNN   | 44.5%                 | 92.0%                 |
| LSTM  | 13.4%                 | 98.3%                 |
| BiLSTM| 55.6%                 | 93.5%                 |
| Ensemble| 32.8%               | 97.4%                 |

**Limitation:** the models do not generalize well. They label many real articles from other sources as fake, so a verdict should not be treated as proof that an article is fake. Some of these fake articles may also have been in the training data.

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
