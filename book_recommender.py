"""
Semantic Book Recommender
=========================
End-to-end pipeline + Gradio app:

1. Download the "7k Books with Metadata" dataset from Kaggle
2. Clean the data (drop missing values, keep descriptions with >= 25 words)
3. Simplify categories to Fiction / Nonfiction (zero-shot classification fills gaps)
4. Score each description for 7 emotions (anger, disgust, fear, joy, neutral, sadness, surprise)
5. Embed descriptions and store them in a Chroma vector database
6. Launch a Gradio dashboard for semantic search, filtered by category and emotional tone

Usage
-----
    python book_recommender.py                # build missing artifacts (first run only), then launch app
    python book_recommender.py --rebuild      # force rebuild of every artifact
    python book_recommender.py --share        # create a public Gradio link
    python book_recommender.py --eval-zero-shot 100   # check zero-shot accuracy on 100 books per class
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DATASET = "dylanjcastillo/7k-books-with-metadata"
CLEANED_CSV = "books_cleaned.csv"
CATEGORIES_CSV = "books_with_categories.csv"
EMOTIONS_CSV = "books_with_emotions.csv"
CHROMA_DIR = "chroma_db"
FALLBACK_COVER = "cover-not-found.jpg"

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

MIN_DESCRIPTION_WORDS = 25
FICTION_LABELS = ["Fiction", "Nonfiction"]
EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

# Map the most common raw categories (> 50 books each) to simple ones
CATEGORY_MAPPING = {
    "Fiction": "Fiction",
    "Juvenile Fiction": "Children's Fiction",
    "Biography & Autobiography": "Nonfiction",
    "History": "Nonfiction",
    "Literary Criticism": "Nonfiction",
    "Religion": "Nonfiction",
    "Philosophy": "Nonfiction",
    "Comics & Graphic Novels": "Fiction",
    "Drama": "Fiction",
    "Juvenile Nonfiction": "Children's Nonfiction",
    "Science": "Nonfiction",
    "Poetry": "Fiction",
}

# UI tone -> emotion column used for re-ranking
TONE_TO_EMOTION = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}


# --------------------------------------------------------------------------- #
# Step 1-2: Load + clean
# --------------------------------------------------------------------------- #
def build_cleaned_csv() -> None:
    import kagglehub

    path = kagglehub.dataset_download(DATASET)
    print(f"Dataset downloaded to: {path}")
    books = pd.read_csv(os.path.join(path, "books.csv"))

    # Keep only books with all key fields present
    books = books.dropna(subset=["description", "num_pages", "average_rating", "published_year"]).copy()

    # Very short descriptions carry too little signal for semantic search
    books["words_in_description"] = books["description"].str.split().str.len()
    books = books[books["words_in_description"] >= MIN_DESCRIPTION_WORDS].copy()

    # title + subtitle (just title when subtitle is missing)
    books["title_and_subtitle"] = np.where(
        books["subtitle"].isna(),
        books["title"],
        books[["title", "subtitle"]].astype(str).agg(": ".join, axis=1),
    )

    # isbn13 + description: keeps every text chunk traceable to its book
    books["tagged_description"] = books[["isbn13", "description"]].astype(str).agg(" ".join, axis=1)

    books = books.drop(columns=["subtitle", "words_in_description"])
    books.to_csv(CLEANED_CSV, index=False)
    print(f"Saved {len(books)} cleaned books -> {CLEANED_CSV}")


# --------------------------------------------------------------------------- #
# Step 3: Simple categories (mapping + zero-shot for the rest)
# --------------------------------------------------------------------------- #
def build_categories_csv() -> None:
    from transformers import pipeline

    books = pd.read_csv(CLEANED_CSV)
    books["simple_categories"] = books["categories"].map(CATEGORY_MAPPING)

    missing = books.loc[books["simple_categories"].isna(), ["isbn13", "description"]].reset_index(drop=True)
    print(f"{len(missing)} books need a zero-shot category (this can take a while on CPU)")

    pipe = pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)

    isbns, predicted = [], []
    for _, row in tqdm(missing.iterrows(), total=len(missing)):
        isbns.append(row["isbn13"])
        predicted.append(predict_label(pipe, row["description"]))

    pred_df = pd.DataFrame({"isbn13": isbns, "predicted_categories": predicted})
    books = books.merge(pred_df, on="isbn13", how="left")
    books["simple_categories"] = books["simple_categories"].fillna(books["predicted_categories"])
    books = books.drop(columns=["predicted_categories"])
    books.to_csv(CATEGORIES_CSV, index=False)
    print(f"Saved -> {CATEGORIES_CSV}")


def predict_label(pipe, text: str, labels=FICTION_LABELS) -> str:
    result = pipe(text, labels)
    return result["labels"][int(np.argmax(result["scores"]))]


def evaluate_zero_shot(n_per_class: int = 100) -> None:
    """Sanity-check the zero-shot classifier on books that already have a known label."""
    from transformers import pipeline

    books = pd.read_csv(CATEGORIES_CSV)
    mapped = books[books["categories"].isin(CATEGORY_MAPPING)].copy()
    mapped["truth"] = mapped["categories"].map(CATEGORY_MAPPING)
    pipe = pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)

    correct, total = 0, 0
    for truth in FICTION_LABELS:
        sample = mapped[mapped["truth"] == truth].head(n_per_class)
        for desc in tqdm(sample["description"], desc=f"Evaluating {truth}"):
            correct += int(predict_label(pipe, desc) == truth)
            total += 1
    print(f"Zero-shot accuracy: {correct / total:.2%} ({correct}/{total})")


# --------------------------------------------------------------------------- #
# Step 4: Emotion scores
# --------------------------------------------------------------------------- #
def max_emotion_scores(predictions) -> dict:
    """For each emotion, take the highest score across all sentences of one description."""
    per_emotion = {label: [] for label in EMOTION_LABELS}
    for sentence_scores in predictions:
        for item in sentence_scores:
            per_emotion[item["label"]].append(item["score"])
    return {label: float(np.max(scores)) for label, scores in per_emotion.items()}


def build_emotions_csv() -> None:
    from transformers import pipeline

    books = pd.read_csv(CATEGORIES_CSV)
    classifier = pipeline("text-classification", model=EMOTION_MODEL, top_k=None)

    rows = []
    for isbn, description in tqdm(zip(books["isbn13"], books["description"]), total=len(books)):
        sentences = [s.strip() for s in description.split(".") if s.strip()]
        scores = max_emotion_scores(classifier(sentences, truncation=True))
        scores["isbn13"] = isbn
        rows.append(scores)

    books = books.merge(pd.DataFrame(rows), on="isbn13")
    books.to_csv(EMOTIONS_CSV, index=False)
    print(f"Saved -> {EMOTIONS_CSV}")


# --------------------------------------------------------------------------- #
# Step 5: Vector database
# --------------------------------------------------------------------------- #
def get_vector_db(books: pd.DataFrame, rebuild: bool = False):
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if os.path.isdir(CHROMA_DIR) and os.listdir(CHROMA_DIR) and not rebuild:
        return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    # One document per book; the ISBN travels as metadata so results map back to the table
    documents = [
        Document(page_content=row.description, metadata={"isbn13": int(row.isbn13)})
        for row in books.itertuples()
    ]
    print(f"Embedding {len(documents)} descriptions...")
    return Chroma.from_documents(documents, embedding=embeddings, persist_directory=CHROMA_DIR)


# --------------------------------------------------------------------------- #
# Step 6: Retrieval + Gradio app
# --------------------------------------------------------------------------- #
def load_books() -> pd.DataFrame:
    books = pd.read_csv(EMOTIONS_CSV)
    books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"  # request a larger cover from Google Books
    books["large_thumbnail"] = np.where(books["large_thumbnail"].isna(), FALLBACK_COVER, books["large_thumbnail"])
    return books


def ensure_fallback_cover() -> None:
    if not os.path.exists(FALLBACK_COVER):
        from PIL import Image

        Image.new("RGB", (400, 600), color=(200, 200, 200)).save(FALLBACK_COVER)


def make_retriever(books: pd.DataFrame, db):
    def retrieve(query: str, category: str = "All", tone: str = "All",
                 initial_top_k: int = 50, final_top_k: int = 16) -> pd.DataFrame:
        recs = db.similarity_search(query, k=initial_top_k)
        ranking = {int(r.metadata["isbn13"]): i for i, r in enumerate(recs)}

        df = books[books["isbn13"].isin(ranking)].copy()
        df["similarity_rank"] = df["isbn13"].map(ranking)
        df = df.sort_values("similarity_rank")

        if category != "All":
            df = df[df["simple_categories"] == category]
        df = df.head(final_top_k)

        if tone in TONE_TO_EMOTION:
            df = df.sort_values(by=TONE_TO_EMOTION[tone], ascending=False)
        return df

    return retrieve


def format_authors(authors) -> str:
    if not isinstance(authors, str) or not authors:
        return "Unknown author"
    parts = authors.split(";")
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    if len(parts) > 2:
        return f"{', '.join(parts[:-1])}, and {parts[-1]}"
    return authors


def launch_app(books: pd.DataFrame, db, share: bool = False) -> None:
    import gradio as gr

    ensure_fallback_cover()
    retrieve = make_retriever(books, db)

    def recommend_books(query: str, category: str, tone: str):
        if not query or not query.strip():
            return []
        results = []
        for _, row in retrieve(query, category, tone).iterrows():
            short_desc = " ".join(row["description"].split()[:30]) + "..."
            caption = f"{row['title']} by {format_authors(row['authors'])}: {short_desc}"
            results.append((row["large_thumbnail"], caption))
        return results

    categories = ["All"] + sorted(books["simple_categories"].dropna().unique())
    tones = ["All"] + list(TONE_TO_EMOTION)

    with gr.Blocks(theme=gr.themes.Ocean()) as dashboard:
        gr.Markdown("## Semantic Book Recommender")
        with gr.Row():
            user_query = gr.Textbox(label="Please enter a book description:",
                                    placeholder="e.g., A story on a heroic act")
            category_dropdown = gr.Dropdown(choices=categories, label="Select a Category:", value="All")
            tone_dropdown = gr.Dropdown(choices=tones, label="Select an emotional tone:", value="All")
            submit_button = gr.Button("Find Recommendations")

        gr.Markdown("### Recommendations")
        output = gr.Gallery(label="Recommended books", columns=8, rows=2, height="auto")
        submit_button.click(fn=recommend_books,
                            inputs=[user_query, category_dropdown, tone_dropdown],
                            outputs=output)

    dashboard.launch(share=share)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Book Recommender")
    parser.add_argument("--rebuild", action="store_true", help="rebuild all cached artifacts")
    parser.add_argument("--share", action="store_true", help="create a public Gradio share link")
    parser.add_argument("--eval-zero-shot", type=int, metavar="N",
                        help="evaluate zero-shot classifier on N books per class and exit")
    args = parser.parse_args()

    if args.rebuild or not os.path.exists(CLEANED_CSV):
        build_cleaned_csv()
    if args.rebuild or not os.path.exists(CATEGORIES_CSV):
        build_categories_csv()

    if args.eval_zero_shot:
        evaluate_zero_shot(args.eval_zero_shot)
        return

    if args.rebuild or not os.path.exists(EMOTIONS_CSV):
        build_emotions_csv()

    books = load_books()
    db = get_vector_db(books, rebuild=args.rebuild)
    launch_app(books, db, share=args.share)


if __name__ == "__main__":
    main()
