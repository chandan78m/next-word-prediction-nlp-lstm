import pickle
import numpy as np
import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load Model and Artifacts
# -----------------------------
model = load_model("lstm_model.h5", compile=False)

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("max_len.pkl", "rb") as f:
    max_len = pickle.load(f)

# Create reverse mapping: index -> word
index_to_word = {index: word for word, index in tokenizer.word_index.items()}


# -----------------------------
# Prediction Function
# -----------------------------
def predict_next_words(seed_text, num_words):
    if not seed_text.strip():
        return "Please enter some text."

    generated_text = seed_text

    for _ in range(int(num_words)):
        # Convert text to sequence
        token_list = tokenizer.texts_to_sequences([generated_text])[0]

        if len(token_list) == 0:
            return "No known words found in the input."

        # Pad sequence
        token_list = pad_sequences(
            [token_list],
            maxlen=max_len - 1,
            padding="pre"
        )

        # Predict next word
        predicted = model.predict(token_list, verbose=0)
        predicted_index = np.argmax(predicted)

        # Get predicted word
        next_word = index_to_word.get(predicted_index)

        if not next_word:
            break

        # Append predicted word to text
        generated_text += " " + next_word

    return generated_text


# -----------------------------
# Gradio Interface
# -----------------------------
demo = gr.Interface(
    fn=predict_next_words,
    inputs=[
        gr.Textbox(
            label="Enter Starting Text",
            placeholder="Type a sentence..."
        ),
        gr.Number(
            label="Number of Words to Predict",
            value=5,
            precision=0
        )
    ],
    outputs=gr.Textbox(
        label="Generated Text",
        lines=5
    ),
    title="🤖 Next Word Prediction using LSTM",
    description=(
        "Enter some starting text and choose how many words "
        "you want the model to generate."
    ),
    examples=[
        ["I love", 5],
        ["The weather", 3],
        ["Machine learning", 7]
    ]
)

# Launch App
if __name__ == "__main__":
    demo.launch()