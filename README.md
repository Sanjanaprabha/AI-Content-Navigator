# AI Course Content Navigator — RAG-Based AI

An AI-powered Retrieval-Augmented Generation (RAG) project that helps
users find where a particular topic was taught in a video course.

Instead of searching through hours of course videos manually, the system
retrieves the most relevant timestamped transcript sections and uses an
LLM to answer which video contains the topic and approximately where it
appears.

## How It Works

``` text
Course Audio / Video
        ↓
Whisper Transcription
        ↓
Timestamped Transcript Chunks
        ↓
Embedding Generation
        ↓
Cosine Similarity Search
        ↓
Top Relevant Transcript Chunks
        ↓
OpenAI GPT-5-mini
        ↓
Answer + Video Number + Timestamp
```

### 1. Transcription

Course audio is transcribed with Whisper, producing segments containing
start time, end time, and transcript text.

Example:

``` json
{
  "start": 125.4,
  "end": 148.7,
  "text": "HTML forms are used to collect information from users..."
}
```

### 2. Embeddings

Transcript chunks are converted into vector embeddings using Ollama
locally with the `bge-m3` model.

### 3. Semantic Search

When a user asks a question, the query is converted into an embedding.
Cosine similarity is then used to compare the query against stored
transcript embeddings. The top three matching chunks are retrieved.

### 4. LLM Generation

The retrieved chunks are passed to OpenAI GPT-5-mini together with the
user’s question. The model is instructed to answer using the course
content and identify the relevant video and timestamp.

## Example

**User:**

> Where was HTML Forms taught?

**RAG response:**

> HTML Forms were covered in Video 7 around the relevant timestamp. Go
> to Video 7 to learn about forms and input tags.

The key idea is that the system does not simply answer what HTML Forms
are. It helps the learner **locate the exact lesson in a long course**.

## Tech Stack

| Technology    | Purpose                                |
|---------------|----------------------------------------|
| Python        | Core application                       |
| Pandas        | Data processing                        |
| NumPy         | Numerical operations                   |
| Scikit-learn  | Cosine similarity                      |
| Joblib        | Embedding storage/loading              |
| Whisper       | Audio transcription                    |
| Ollama        | Local embeddings / LLM experimentation |
| BGE-M3        | Text embeddings                        |
| OpenAI API    | Final response generation              |
| python-dotenv | Environment variable management        |

## Project Structure

``` text
RAG-Based-AI/
├── config.py
├── process_incoming.py
├── create-chunks.py
├── read_chunks.py
├── requirements.txt
├── README.md
└── .gitignore
```

Local course data and generated files are intentionally excluded from
GitHub, including:

``` text
audios/
SOLUTION/
whisper/
embeddings.joblib
output.json
prompt.txt
response.txt
.env
```

## Installation

### Clone the repository

``` bash
git clone <your-repository-url>
cd RAG-Based-AI
```

### Create a virtual environment

Windows:

``` powershell
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

``` bash
python3 -m venv venv
source venv/bin/activate
```

### Install dependencies

``` bash
pip install -r requirements.txt
```

## API Configuration

Never commit an OpenAI API key to GitHub.

Create a `.env` file in the project root:

``` env
Api_KEY=your_openai_api_key_here
```

`config.py` loads it with `python-dotenv`:

``` python
import os
from dotenv import load_dotenv

load_dotenv()

Api_KEY = os.getenv("Api_KEY")
```

The `.env` file is excluded using `.gitignore`.

## Ollama Setup

The current embedding implementation uses Ollama locally.

Install Ollama and download the embedding model:

``` bash
ollama pull bge-m3
```

The project communicates with the local Ollama API at:

``` text
http://localhost:11434
```

Some local experimentation also uses:

``` bash
ollama pull llama3.2
```

This project is intended as a GitHub portfolio project and is not
currently configured as a production deployment.

## Retrieval Logic

The core retrieval process is:

``` python
question_embedding = create_embedding([incomingQuery])[0]

similarities = cosine_similarity(
    np.vstack(df["embedding"]),
    [question_embedding]
).flatten()

top_results = 3
max_index = similarities.argsort()[::-1][:top_results]

new_df = df.loc[max_index]
```

The selected chunks contain information such as:

- Video title
- Video number
- Start timestamp
- End timestamp
- Transcript text

These retrieved chunks are then supplied to the LLM.

## RAG Prompting

The model is instructed to:

1.  Answer the user’s question naturally.
2.  Use the retrieved course content.
3.  Identify the relevant video.
4.  Provide the relevant timestamp.
5.  Guide the user to the appropriate video.
6.  Reject unrelated questions instead of answering from general
    knowledge.

This keeps the response grounded in the course material.

## Key Features

- Timestamp-aware transcription
- Transcript chunking
- Text embeddings
- Semantic search
- Cosine similarity retrieval
- Retrieval-Augmented Generation
- OpenAI API integration
- Local Ollama support
- Video/timestamp identification
- Course-specific responses
- Environment-based API key management

## Limitations

- Transcript and embedding data are generated locally and are not
  included in the repository.
- Ollama must be running locally for the current embedding
  implementation.
- Course audio/reference material is excluded from GitHub.
- This is a local portfolio implementation rather than a production web
  application.
- Retrieval quality depends on transcript quality and embedding quality.

## Future Improvements

Possible extensions include:

- React or Streamlit interface
- FAISS/Chroma/vector database
- Automatic transcript ingestion
- Clickable video timestamps
- Conversation history
- Source citations
- Hybrid keyword + semantic search
- Retrieval reranking
- Retrieval evaluation metrics

## Concepts Demonstrated

This project demonstrates practical experience with:

- Retrieval-Augmented Generation (RAG)
- Text embeddings
- Semantic search
- Vector similarity
- Cosine similarity
- Prompt engineering
- LLM API integration
- Speech-to-text
- Timestamped data processing
- Ollama
- Environment variables

## Author

**Sanjana Prabha**

A portfolio project exploring Generative AI, RAG systems, embeddings,
semantic search, and LLM applications.
