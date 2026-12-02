# 📚 Semantic Book Recommender

A book recommendation system that understands **what a book is about**, not just its title or keywords. Describe the kind of book you want in plain English (e.g. *"A story on a heroic act"*), optionally filter by **category** and **emotional tone**, and get matching books with covers.

Built with sentence embeddings, a vector database, zero-shot classification, emotion analysis and a Gradio web UI.

---

## ✨ Features

- **Semantic search**: finds books by meaning using `all-mpnet-base-v2` embeddings stored in ChromaDB
- **Category filter**: Fiction, Nonfiction, Children's Fiction, Children's Nonfiction
- **Emotional tone sorting**: Happy, Surprising, Angry, Suspenseful, Sad
- **Zero-shot labelling**: books with missing or rare categories are classified automatically with `facebook/bart-large-mnli`
- **Interactive dashboard**: Gradio gallery with book covers, authors and short descriptions

---

## 🧠 How it works

| Step | What happens |
|------|--------------|
| 1. **Load data** | Download the [7k Books with Metadata](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata) dataset via `kagglehub` |
| 2. **Clean data** | Drop rows missing description, page count, rating or year; keep only descriptions with ≥ 25 words; build `title_and_subtitle` |
| 3. **Simplify categories** | Map the 12 most common categories (>50 books each) to Fiction / Nonfiction / Children's variants |
| 4. **Fill missing categories** | Zero-shot classify the remaining books as Fiction or Nonfiction with BART-MNLI |
| 5. **Emotion scoring** | Split every description into sentences, run `emotion-english-distilroberta-base`, and keep the max score per emotion (anger, disgust, fear, joy, neutral, sadness, surprise) |
| 6. **Vector database** | Embed each description with `all-mpnet-base-v2` and store it in Chroma with the book's ISBN13 as metadata |
| 7. **Recommend** | Embed the user's query → fetch the top 50 similar books → filter by category → take top 16 → re-sort by the selected emotional tone |
| 8. **Serve** | Display results in a Gradio gallery |

```
User query ──► embedding ──► Chroma similarity search (top 50)
                                      │
                       category filter ──► top 16 ──► tone re-ranking ──► Gradio gallery
```

---

## 🛠️ Tech stack

Python · pandas · NumPy · Hugging Face Transformers · Sentence-Transformers · LangChain · ChromaDB · Gradio · KaggleHub

---

## 📁 Project structure

```
.
├── book_recommender.py     # full pipeline + Gradio app
├── requirements.txt
├── README.md
└── .gitignore
```

Files generated on first run (git-ignored):

```
books_cleaned.csv           # after cleaning
books_with_categories.csv   # after category simplification
books_with_emotions.csv     # after emotion scoring
chroma_db/                  # persisted vector database
```

---

## 🚀 Setup & run

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Kaggle access
The dataset is downloaded automatically with `kagglehub`. If prompted, log in to Kaggle or place your `kaggle.json` API token in `~/.kaggle/`.

### 5. Run
```bash
python book_recommender.py
```

On the **first run** the script cleans the data, labels categories, scores emotions and builds the vector database. Everything is cached, so later runs start the app in seconds. Then open the local URL printed in the terminal (usually `http://127.0.0.1:7860`).

### Optional flags

| Flag | Purpose |
|------|---------|
| `--share` | Create a temporary public Gradio link |
| `--rebuild` | Ignore cached files and rebuild everything |
| `--eval-zero-shot 100` | Check zero-shot accuracy on 100 books per class and exit |

> ⏱️ **First-run time (CPU only):** zero-shot labelling of ~1,450 books takes roughly an hour, emotion scoring about 15 minutes. A GPU makes both much faster.

---

## 💡 Example queries

- *A book about a detective solving a murder in a small town* · Category: Fiction · Tone: Suspenseful
- *A story about friendship and growing up* · Category: Children's Fiction · Tone: Happy
- *A history of war and its consequences* · Category: Nonfiction · Tone: Sad

---

## ⚠️ Limitations

- Zero-shot labels are predictions, not ground truth, so some books may be mis-categorised
- Only Fiction/Nonfiction is predicted; genre-level filtering is not supported yet
- Emotion scores come from description text only, not the book's actual content
- Books without a cover show a grey placeholder

## 🔮 Future work

- Genre-level filters (mystery, fantasy, romance, ...)
- Hybrid search (semantic + keyword) and re-ranking by rating
- Deploy on Hugging Face Spaces
- Add a "similar to this book" option

---

## 🙏 Acknowledgements

- Dataset: [7k Books with Metadata](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata) by Dylan Castillo
- Embeddings: [`sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)
- Zero-shot model: [`facebook/bart-large-mnli`](https://huggingface.co/facebook/bart-large-mnli)
- Emotion model: [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) (Hartmann, 2022)

## 📄 License

MIT. Add a `LICENSE` file if you want to make this official.
