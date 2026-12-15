
# SeñaLink

An intelligent web platform for Colombian Sign Language (LSC)
learning and recognition using artificial intelligence.

![Status](https://img.shields.io/badge/status-in%20development-yellow)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.17-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.18-green)

## Overview

SeñaLink is a web application designed to support Colombian Sign
Language learning through interactive lessons, a digital sign
dictionary, and real-time sign recognition.

The platform aims to promote accessibility, inclusion, and
communication between deaf and hearing people through technology.

This project is being developed as a final academic project for
the Software Programming program at SENA, Colombia.

## Project Objectives

- Promote Colombian Sign Language learning.
- Provide an interactive and accessible learning environment.
- Recognize individual signs using artificial intelligence.
- Implement CRUD operations for application resources.
- Store and manage information using a relational database.
- Track users' learning progress and practice results.

## Planned Features

### User Management

- User registration and authentication.
- User profile management.
- Role-based access control.
- Account management.

### Sign Dictionary

- Create, read, update, and delete sign entries.
- Search and filter signs.
- Organize signs by categories.
- Display descriptions and audiovisual resources.

### Learning Management

- Interactive lessons.
- Lesson and category management.
- Practice exercises.
- Learning progress tracking.

### AI Sign Recognition

- Real-time camera capture.
- Body and hand landmark detection.
- Temporal sequence processing.
- Individual sign recognition.
- Prediction confidence analysis.
- Real-time learning feedback.

### Administration

- User management.
- Sign management.
- Category management.
- Lesson management.

## Technology Stack

### Frontend (Planned)

- React
- JavaScript
- Tailwind CSS

### Backend (Planned)

- Node.js
- Express.js
- REST API

### Database (Planned)

- PostgreSQL

### Artificial Intelligence

- Python 3.12
- TensorFlow 2.17.0
- Keras 3.5.0
- MediaPipe 0.10.18
- OpenCV 4.10.0
- NumPy 1.26.4
- Scikit-learn 1.5.1

### Development Tools

- Visual Studio Code
- Git
- GitHub
- Jupyter Notebook

## Proposed Architecture

```mermaid
flowchart TD
    User[User] --> Frontend[React Frontend]
    Frontend <--> Backend[Node.js REST API]
    Backend <--> Database[(PostgreSQL)]
    Backend <--> AI[Python AI Service]
    AI --> MediaPipe[MediaPipe]
    AI --> TensorFlow[TensorFlow]
```

The architecture is preliminary and may change during the
requirements and system design phases.

## Project Structure

```text
senalink/
├── docs/
├── experiments/
│   ├── inspect_model.py
│   ├── test_camera.py
│   ├── test_features.py
│   ├── test_landmarks.py
│   ├── test_model.py
│   ├── test_sequence.py
│   ├── test_recognition.py
│   ├── test_stable_recognition.py
│   ├── test_optimized_recognition.py
│   ├── test_efficient_recognition.py
│   └── test_offline_recognition.py
├── research/
├── .gitignore
└── README.md
```

### Directory Responsibilities

| Directory | Description |
|---|---|
| `docs/` | Project documentation and software design |
| `experiments/` | AI research and experimental implementations |
| `research/` | External repositories, datasets, and models |

The frontend, backend, and AI service directories will be created
during the application development phase.

## AI Research

The current research phase evaluates the feasibility of using
a pretrained LSTM model for Colombian Sign Language recognition.

### Experimental Model

| Property | Value |
|---|---|
| Model | actionPalabrasV2.h5 |
| Architecture | LSTM |
| Input shape | (None, 30, 258) |
| Output shape | (None, 28) |
| Supported classes | 28 |
| Sequence length | 30 frames |
| Features per frame | 258 |
| Trainable parameters | 238,076 |

### Landmark Extraction

MediaPipe Holistic is used to extract body and hand landmarks.

| Component | Landmarks | Features |
|---|---:|---:|
| Body pose | 33 | 132 |
| Left hand | 21 | 63 |
| Right hand | 21 | 63 |
| Total | 75 | 258 |

Each prediction uses a temporal sequence of 30 frames.

```text
Camera
  |
  v
MediaPipe Holistic
  |
  v
Landmark Extraction
  |
  v
Feature Vector (258)
  |
  v
Temporal Sequence (30, 258)
  |
  v
LSTM Model
  |
  v
Sign Prediction
```

### Experimental Dataset

The selected dataset for offline evaluation is
`LSC_words_Data_v2`.

| Property | Value |
|---|---:|
| Classes | 28 |
| Sequences per class | 20 |
| Total sequences | 560 |
| Total frame files | 16,800 |
| Expected frames per sequence | 30 |
| Expected features per frame | 258 |

The number of independent participants has not been verified.

### Experimental Vocabulary

The model provides 28 output classes:

| | | | |
|---|---|---|---|
| Sordo | Hola | Bien | Mal |
| Adiós | Bienvenido | Gracias | Perdón |
| Permiso | Yo | Tú | Él |
| Ella | Nosotros | Usted | Ustedes |
| Qué | Cuándo | Dónde | Cómo |
| Quién | Cuánto | Cuál | Buenos días |
| Buenas tardes | Buenas noches | Cómo estás | Por favor |

These classes represent the model's experimental vocabulary,
not a validated production vocabulary.

## Performance Benchmarks

The following results were obtained during local experiments.

| Experiment | FPS | Status |
|---|---:|---|
| Baseline with temporal smoothing | 4.5 | Completed |
| TensorFlow graph optimization | 15.5 | Completed |
| Inference frequency optimization | 15.0 | Completed |


### Offline Model Evaluation

The pretrained LSTM model was evaluated using all 560
sequences from the original LSC_words_Data_v2 dataset.

| Metric | Result |
|---|---:|
| Evaluated sequences | 560 |
| Evaluated classes | 28 |
| Accuracy | 96.43% |
| Average confidence | 98.95% |
| Correct predictions | 540 |
| Incorrect predictions | 20 |
| Macro F1-score | 0.96 |
| Confidence threshold | 80% |
| Accepted predictions | 547 |
| Rejected predictions | 13 |
| Prediction coverage | 97.68% |
| Accepted prediction accuracy | 97.26% |

The experiment was executed twice, producing identical
evaluation results.

These results confirm that the model can process the
original dataset successfully. However, they do not
demonstrate generalization to independent users because
the evaluated dataset may include training samples.

Real-time recognition continues to produce incorrect
predictions. Further analysis of the original training
configuration, data collection process, and preprocessing
pipeline is required.


### Optimization Results

- Maximum observed FPS improvement: 244.4%.
- Maximum observed frame rate: 15.5 FPS.
- Latest inference time: approximately 4.0 ms.
- Latest prediction frequency: approximately 5 predictions/s.

## Research and References

### External Research Repository

- [LSTM Colombian Sign Language Recognition](https://github.com/FerchoRV/LSTM-Reconocimiento-de-signos-colombianos)

This repository provides experimental datasets, training
notebooks, pretrained models, and real-time recognition examples.

### Research Materials

- Research article referenced by the original repository:
  *Fortaleciendo el Reconocimiento de Lenguaje de Signos
  Colombiano usando modelos de Aprendizaje Profundo.*

- [Original Real-Time Recognition Demonstrations](https://drive.google.com/drive/folders/1iGG54aZw0ZHs6ThBYGFU2_HXfooUtFB2?usp=sharing)

### Official Documentation

- [Python](https://docs.python.org/3/)
- [TensorFlow](https://www.tensorflow.org/)
- [MediaPipe](https://developers.google.com/mediapipe)
- [OpenCV](https://docs.opencv.org/)
- [Scikit-learn](https://scikit-learn.org/)
- [React](https://react.dev/)
- [Node.js](https://nodejs.org/)
- [PostgreSQL](https://www.postgresql.org/)

### Research Attribution

External models, datasets, and research materials belong to
their respective authors.

They are currently being evaluated for research purposes.

External repositories, datasets, and pretrained model files
are excluded from version control.

Their integration and redistribution are subject to
verification of the applicable licenses and permissions.

## Development Roadmap

### Phase 1 - Research and Technical Feasibility

- [x] Development environment setup
- [x] Project structure initialization
- [x] Git repository initialization
- [x] Pretrained model research
- [x] Model inspection and loading
- [x] Camera integration
- [x] Landmark detection
- [x] Feature extraction
- [x] Temporal sequence processing
- [x] Real-time recognition prototype
- [x] Temporal prediction smoothing
- [x] TensorFlow inference optimization
- [x] Inference frequency optimization
- [x] Dataset discovery
- [x] Dataset structure inspection
- [x] Offline recognition evaluation
- [ ] Training configuration analysis
- [ ] Original preprocessing analysis
- [ ] Real-time accuracy validation
- [ ] External license verification
- [ ] Final model selection

### Phase 2 - Requirements Analysis

- [ ] Project scope definition
- [ ] Functional requirements
- [ ] Non-functional requirements
- [ ] User stories
- [ ] Use cases
- [ ] Acceptance criteria

### Phase 3 - System Design

- [ ] System architecture
- [ ] Entity-relationship diagram
- [ ] Database design
- [ ] REST API design
- [ ] UI/UX design
- [ ] Security design

### Phase 4 - Backend Development

- [ ] Backend initialization
- [ ] Database integration
- [ ] Authentication and authorization
- [ ] User management
- [ ] Sign CRUD
- [ ] Category CRUD
- [ ] Lesson CRUD
- [ ] Learning progress management

### Phase 5 - Frontend Development

- [ ] Frontend initialization
- [ ] Authentication interfaces
- [ ] User dashboard
- [ ] Sign dictionary
- [ ] Learning interfaces
- [ ] Administrative dashboard
- [ ] API integration

### Phase 6 - AI Integration

- [ ] AI service development
- [ ] Model integration
- [ ] Browser camera integration
- [ ] Real-time prediction integration
- [ ] Learning feedback
- [ ] Recognition validation

### Phase 7 - Testing and Deployment

- [ ] Unit testing
- [ ] Integration testing
- [ ] Functional testing
- [ ] Usability testing
- [ ] Security testing
- [ ] Performance testing
- [ ] Deployment

### Phase 8 - Documentation and Delivery

- [ ] Technical documentation
- [ ] User manual
- [ ] Installation guide
- [ ] Final academic report
- [ ] Project presentation

## Development Standards

- English source code and technical documentation.
- Conventional Commits.
- Modular architecture.
- Separation of concerns.
- Reusable components.
- Secure data management.
- Responsible use of artificial intelligence.

## Project Status

Currently in the research and technical feasibility phase.

The AI recognition prototype is operational at a technical
level, but its recognition accuracy requires further validation.

The web application, CRUD operations, and database integration
are planned and have not yet been implemented.

## License

A project license has not been selected yet.

Third-party resources remain subject to their respective
licenses and permissions.
