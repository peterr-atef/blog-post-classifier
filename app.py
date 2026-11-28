
import gradio as gr
import joblib
import re
import os

data = joblib.load("classifier.pkl")

best_model = data["model"]
tfidf = data["tfidf"]
stop_words = data["stop_words"]
stemmer = data["stemmer"]


def predict_category(article):

    if not article.strip():
        return "Please enter an article first."

    cleaned_article = article.lower()

    cleaned_article = re.sub(r'[^\w\s]', ' ', cleaned_article)

    cleaned_article = ' '.join(
        word for word in cleaned_article.split()
        if word not in stop_words
    )

    cleaned_article = ' '.join(
        stemmer.stem(word) for word in cleaned_article.split()
    )

    article_vector = tfidf.transform([cleaned_article])

    prediction = best_model.predict(article_vector)

    return prediction[0]


with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# Blog Post Topic Classification")
    gr.Markdown("Enter your article and let AI predict its category.")

    article = gr.Textbox(
        lines=7,
        label="Your Article",
        placeholder="Write or paste your article here..."
    )

    with gr.Row():
        predict_btn = gr.Button("Predict Category", variant="primary")
        clear_btn = gr.ClearButton(
            [article],
            value="Try New Article"
        )

    result = gr.Textbox(
        label="Predicted Category",
        interactive=False
    )

    predict_btn.click(
        fn=predict_category,
        inputs=article,
        outputs=result
    )

    clear_btn.add(result)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
