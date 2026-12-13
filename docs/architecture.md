# SpeakRight – System Architecture

## 1. Project Overview

SpeakRight is an AI-powered English pronunciation learning application designed to help users improve their spoken English through speech recognition, pronunciation assessment and word-level feedback.

The system allows users to read predefined paragraphs aloud, records their speech, processes the audio and provides feedback to identify words that may require improvement.

The long-term objective is to develop a deep-learning-based pronunciation assessment model trained and evaluated within this project.

## 2. Development Status

| Component | Status |
|---|---|
| Audio recording | Completed |
| Paragraph dataset and JSON loader | Completed |
| Speech-to-text integration | Completed |
| Word alignment | Completed |
| Word-level feedback | Completed |
| CLI workflow | Completed |
| BiLSTM pronunciation model | Planned |
| Model training | Not started |
| Model evaluation | Not started |
| Frontend integration | Planned |

## 3. System Pipeline

The proposed system follows this pipeline:

1. Paragraph Selection – User selects an English paragraph based on difficulty level.
2. Audio Recording – SoundDevice records the user's speech at 16 kHz, mono.
3. Audio Processing – Audio is prepared for transcription and model input.
4. Speech Recognition – Faster-Whisper generates the transcript with word timestamps and confidence information.
5. Word Alignment – SequenceMatcher aligns the recognized transcript with the reference paragraph.
6. Pronunciation Assessment – The planned BiLSTM model evaluates pronunciation using acoustic features.
7. Feedback Generation – The system identifies words requiring improvement and provides visual feedback.
8. Retry – Users can repeat difficult words or paragraphs.

The existing MVP uses transcription-based word matching. Deep-learning-based pronunciation assessment is a future development.

## 4. Model Selection

### Primary Model: Bidirectional LSTM (BiLSTM)

BiLSTM is selected as the primary deep-learning architecture for pronunciation assessment.

It processes sequential speech features in both forward and backward directions, allowing the model to learn contextual information from audio sequences.

The model will be trained and evaluated within the SpeakRight project.

### Planned Ablation Models

Two alternative architectures will be investigated:

- Unidirectional LSTM: Processes speech sequences in one direction.
- CNN-BiLSTM: Uses convolutional layers to extract local acoustic patterns before sequential processing with BiLSTM.

These models will be compared against the primary BiLSTM architecture through controlled experiments.

### Feature Extraction

Acoustic features such as MFCCs or log-Mel spectrograms will be investigated as model inputs.

The final feature representation will be selected during experimentation.

## 5. Datasets

### Primary Dataset: SpeechOcean762

SpeechOcean762 will serve as the primary dataset for pronunciation assessment.

It provides speech recordings and pronunciation-related annotations suitable for evaluating pronunciation assessment models.

### Secondary Dataset: L2-ARCTIC

L2-ARCTIC will be considered as a secondary dataset.

It contains non-native English speech recordings and can help investigate model generalization across different speakers and accents.

Dataset preprocessing, annotation compatibility and licensing requirements will be examined before training.

## 6. Evaluation Strategy

The models will be evaluated using appropriate metrics.

Planned evaluation measures include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Pearson Correlation
- Spearman Correlation

Additional evaluation will investigate:

- Word-level pronunciation assessment.
- Performance across different speakers.
- Generalization to unseen speakers.
- Comparison between BiLSTM, LSTM and CNN-BiLSTM.

The final metrics will depend on the available dataset annotations and prediction targets.

## 7. Development Roadmap

### Phase 1 – MVP Backend
Status: Completed

- Audio recording.
- Paragraph dataset.
- Speech transcription.
- Word alignment.
- Word-level feedback.
- CLI implementation.

### Phase 2 – Dataset Preparation
Status: Planned

- Obtain SpeechOcean762.
- Investigate L2-ARCTIC.
- Inspect annotations.
- Preprocess audio.
- Prepare training and testing splits.

### Phase 3 – Deep Learning Model
Status: Planned

- Extract acoustic features.
- Implement BiLSTM.
- Train the pronunciation assessment model.
- Monitor training performance.

### Phase 4 – Model Comparison
Status: Planned

- Implement unidirectional LSTM.
- Implement CNN-BiLSTM.
- Conduct ablation experiments.
- Compare evaluation metrics.

### Phase 5 – Application Integration
Status: Planned

- Integrate the trained model with the backend.
- Develop the user interface.
- Display pronunciation feedback.
- Test the complete application.

## 8. Limitations

The current MVP relies on speech transcription and text alignment rather than a dedicated pronunciation assessment model.

Speech recognition confidence should not be interpreted as pronunciation accuracy.

Other expected challenges include:

- Variations in accents and speaking styles.
- Background noise and recording quality.
- Limited annotated pronunciation data.
- Differences between training and real-world speech.
- Generalization across speakers.

These limitations will be addressed progressively during model development.

## 9. Conclusion

SpeakRight follows a staged development approach, beginning with a functional speech-processing MVP and progressing toward a deep-learning-based pronunciation assessment system.

BiLSTM is the selected primary architecture, with CNN-BiLSTM and unidirectional LSTM planned for comparative evaluation.

The final objective is to build a reliable English pronunciation learning application that provides meaningful and interpretable feedback.