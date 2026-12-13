# SpeakRight – Development Log

## Project Information

**Project Name:** SpeakRight

**Project Type:** Deep Learning, NLP and Speech Processing

**Programming Language:** Python

**Frontend:** Streamlit

---

## Day 1 – Project Setup

**Status:** Completed

- Created the SpeakRight project repository.
- Configured Python virtual environment.
- Created the initial project folder structure.
- Created requirements.txt.
- Configured .gitignore.
- Connected the project with GitHub Desktop.
- Successfully committed the initial project structure.

**Git Commit:** `ff57981 – set up speakright structure`

## Day 2 – Project Documentation

**Status:** Completed

- Defined project objectives.
- Identified major application features.
- Selected the initial technology stack.
- Designed the proposed system architecture.
- Updated README.md.

## Upcoming Development Tasks

- Audio recording and preprocessing.
- Speech-to-text implementation.
- Pronunciation assessment using deep learning.
- Fluency analysis.
- Grammar checking.
- Vocabulary enhancement.
- Streamlit frontend development.
- Integration and testing.
- Deployment.

---

## Development Notes

The project will initially use pretrained deep learning models. Custom model development and fine-tuning will be explored as the project progresses.

## MVP Backend

**Status:** Completed

- Added microphone recording (SoundDevice + SoundFile, 16 kHz mono).
- Built paragraph dataset (easy/medium/hard) with a validated JSON loader.
- Integrated faster-whisper speech-to-text with word timestamps and confidence.
- Implemented word alignment (difflib SequenceMatcher) with per-word status and retry logic.
- Added 14 unit tests (pytest).
- Built an end-to-end CLI: read, transcribe, red/green feedback, retry.

## Architecture Update – Deep Learning Direction

**Status:** In Progress

- Decided on a BiLSTM-based pronunciation model, trained and evaluated in this project.
- CNN-BiLSTM and unidirectional LSTM planned as ablations.
- Primary dataset: speechocean762; secondary: L2-ARCTIC.
- Full plan: docs/architecture.md