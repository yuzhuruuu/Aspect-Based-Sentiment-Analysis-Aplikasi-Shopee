# 🛒 Aspect-Based Sentiment Analysis (ABSA) on Shopee Reviews

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square\&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?style=flat-square\&logo=scikit-learn)
![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-lightgrey?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

Repositori ini berisi implementasi sistem **Aspect-Based Sentiment Analysis (ABSA)** untuk mengklasifikasikan polaritas sentimen pengguna aplikasi *e-commerce* Shopee. Sistem ini dikembangkan menggunakan arsitektur kebaruan berupa **Ultra-Hybrid Stacking Ensemble Learning** yang dikombinasikan dengan strategi augmentasi data tingkat lanjut.

---

## ✨ Fitur Utama

* 🔎 **Web Scraping Otomatis**
  Ekstraksi data ulasan langsung dari Google Play Store menggunakan pustaka `google-play-scraper`.

* 🧠 **Negation-Aware Pre-processing**
  Pembersihan teks, normalisasi *slang*, dan lemmatisasi menggunakan **Sastrawi**, serta penyaringan *stopword* yang dimodifikasi untuk mempertahankan konteks negasi seperti *"tidak"* dan *"bukan"*.

* 🔄 **Advanced Data Augmentation**
  Mengatasi *class imbalance* menggunakan **SMOTE** yang dikombinasikan dengan teknik **Back-Translation (ID-EN-ID)**.

* 🤖 **Ultra-Hybrid Stacking Ensemble**
  Kombinasi model:

  * `LinearSVC`
  * `SGDClassifier`
    yang digabungkan menggunakan `Logistic Regression` sebagai *meta-model* untuk mencapai akurasi hingga **96,79%**.

* 🌐 **Real-Time Dashboard**
  Antarmuka interaktif berbasis **Gradio** untuk analisis sentimen secara langsung.

---

## 💻 Teknologi yang Digunakan

* **Bahasa Pemrograman:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, Imbalanced-Learn (SMOTE)
* **NLP:** Sastrawi, NLTK, Deep-Translator
* **Deployment:** Gradio, Hugging Face Spaces

---

## 🚀 Instalasi & Cara Menjalankan

Ikuti langkah berikut untuk menjalankan project secara lokal:

### 1. Clone Repository

```bash
git clone https://github.com/username-kamu/nama-repo-kamu.git
cd nama-repo-kamu
```

### 2. Buat Virtual Environment (Opsional)

```bash
python -m venv env
```

**Aktivasi:**

* Windows:

```bash
env\Scripts\activate
```

* Linux/Mac:

```bash
source env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi

```bash
python app.py
```

Akses di browser:

```
http://localhost:7860
```

---

## 📊 Hasil Evaluasi Model

| Model                                  | Akurasi    |
| -------------------------------------- | ---------- |
| Baseline SGDClassifier                 | 81.20%     |
| Ensemble Bagging Classifier            | 83.80%     |
| Ultra-Hybrid Stacking                  | 96.30%     |
| Proposed (Stacking + Back-Translation) | **96.79%** |

---

## 🌐 Live Demo

Coba langsung aplikasinya di sini:

👉 **Hugging Face Spaces**
https://huggingface.co/spaces/username-kamu/nama-demo-kamu

---

## 👥 Tim Pengembang (Kelompok 3)

Mahasiswa Sistem Informasi, FMIPA, Universitas Negeri Semarang:

* Annisa Yusri Nur Rochmah
* Gilang Muharam
* Yessy Shafitri
* Herdi Rizky Gunawan

---

## 📄 Lisensi

Project ini menggunakan lisensi **MIT License**.
Silakan lihat file `LICENSE` untuk detail lebih lanjut.

---

## 📝 Catatan

* Ganti URL repository dan demo dengan milikmu sendiri.
* Pastikan file `requirements.txt` sudah berisi semua dependency berikut:

  ```
  pandas
  numpy
  scikit-learn
  sastrawi
  nltk
  gradio
  google-play-scraper
  imbalanced-learn
  deep-translator
  ```

---

⭐ Jangan lupa kasih *star* kalau project ini membantu!
