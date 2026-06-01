import gradio as gr
import joblib
import re
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# 1. Inisialisasi Preprocessing (Wajib ada di skrip eksternal)
factory_sw = StopWordRemoverFactory()
stopword_remover = factory_sw.create_stop_word_remover()
factory_stemmer = StemmerFactory()
stemmer = factory_stemmer.create_stemmer()

slang_dict = {
    'yg': 'yang', 'gk': 'tidak', 'tdk': 'tidak', 'gak': 'tidak', 'udah': 'sudah',
    'sdh': 'sudah', 'dgn': 'dengan', 'krn': 'karena', 'bgt': 'banget', 'apk': 'aplikasi',
    'kalo': 'kalau', 'pake': 'pakai', 'aja': 'saja', 'tau': 'tahu', 'sy': 'saya'
}

# Update preprocess_final to match the training pipeline: preprocess_text -> lemmatize_text -> normalize_slang
def preprocess_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[!"#$%&\'()*+,-./:;<=>?@[\]^_`{|}~]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = stopword_remover.remove(text)
    return text

def lemmatize_text(text):
    return stemmer.stem(text)

def normalize_slang(text):
    words = str(text).split()
    normalized_words = [slang_dict.get(word, word) for word in words]
    return ' '.join(normalized_words)

def preprocess_final(text):
    # This chain must exactly match the training preprocessing for consistency
    p1 = preprocess_text(text)
    p2 = lemmatize_text(p1)
    p3 = normalize_slang(p2)
    return p3

# 2. Muat Model
try:
    # Assuming the model includes the TF-IDF Vectorizer internally
    model = joblib.load('model_sentimen_shopee_v3.pkl')
    print("Model Berhasil Dimuat!")
except Exception as e:
    print(f"Error: {e}. Pastikan file .pkl ada di folder yang sama.")

# 3. Fungsi Prediksi
def predict_sentiment(text):
    if not text.strip(): return "Masukan teks terlebih dahulu."

    clean_text = preprocess_final(text)
    # Menggunakan predict_proba untuk mendapatkan tingkat keyakinan
    prediction = model.predict([clean_text])[0]
    proba = model.predict_proba([clean_text])[0]

    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = max(proba) * 100
    emoji = "✅" if sentiment == "Positive" else "❌"

    return f"Sentimen: {sentiment} {emoji}\nKeyakinan: {confidence:.2f}%"

# 4. Desain Antarmuka Gradio
with gr.Blocks(theme=gr.themes.Soft(), title="Shopee Sentiment Analyzer") as demo:
    gr.Markdown("# 🛒 Shopee Review Sentiment Analyzer")
    gr.Markdown("Masukkan ulasan pelanggan Shopee di bawah ini untuk mendeteksi apakah sentimennya Positif atau Negatif.")

    with gr.Row():
        with gr.Column():
            input_txt = gr.Textbox(
                label="Tulis Ulasan",
                placeholder="Contoh: Paket tidak pernah sampai, kecewa sekali...",
                lines=5
            )
            btn = gr.Button("Analisis Sentimen", variant="primary")
        with gr.Column():
            output_txt = gr.Textbox(label="Hasil Analisis", interactive=False)

    btn.click(fn=predict_sentiment, inputs=input_txt, outputs=output_txt)
    gr.Markdown("--- S\n*Model: Ultra-Hybrid V3 (Sentiment Aware) | Final Accuracy: 96.79%*")

if __name__ == "__main__":
    # Gunakan share=True jika ingin link publik sementara
    demo.launch()