# Analisis Sentimen Ulasan Aplikasi Gojek

Proyek ini melakukan analisis sentimen terhadap ulasan pengguna aplikasi Gojek di Google Play Store menggunakan teknik NLP. Pipeline mencakup scraping data, preprocessing teks, ekstraksi fitur TF-IDF, dan klasifikasi biner (Positif/Negatif) dengan Logistic Regression.

## Struktur Proyek

```
analisis-sentimen-gojek/
├── Scraping_Review_Google_Play_Store.ipynb  # Scraping, cleaning, labeling & balancing dataset
├── NPL_Review_Gojek.ipynb                   # Preprocessing, pelatihan & evaluasi model
├── gojek_reviews_balanced.csv               # Dataset final (4.000 ulasan)
└── requirements.txt                         # Dependensi library
```

## Alur Pipeline

### 1. Scraping & Persiapan Data (`Scraping_Review_Google_Play_Store.ipynb`)

1. **Scraping:** mengambil seluruh ulasan aplikasi `com.gojek.app` dengan `google-play-scraper` (`lang="id"`, `country="id"`) → **1.673.024 ulasan**
2. **Cleaning teks:** lowercase, hapus URL, emoji, angka, simbol/tanda baca, dan kata dengan panjang < 3 huruf
3. **Filter:** buang ulasan yang kosong setelah cleaning (→ 1.570.755), lalu buang teks duplikat (→ 813.436)
4. **Labeling** berdasarkan rating bintang:

   | Rating | Label         |
   | ------ | ------------- |
   | ≤ 2    | Negatif (`-1`) |
   | ≥ 3    | Positif (`1`)  |

   > Rating 3 (netral) sengaja digabung ke kelas Positif.

5. **Balancing:** random undersampling 2.000 sampel per kelas (`random_state=42`) → **4.000 ulasan**
6. **Output:** `gojek_reviews_balanced.csv`

### 2. Pemodelan NLP (`NPL_Review_Gojek.ipynb`)

- **Normalisasi label:** `-1` → `0` (Negatif), `1` → `1` (Positif)
- **Preprocessing:** tokenisasi (NLTK `word_tokenize`), stopword removal (NLTK Indonesian), buang kata dengan panjang ≤ 2 huruf
- **Split:** 80% train (3.200) / 20% test (800), stratified, `random_state=42`
- **Ekstraksi fitur:** TF-IDF berbasis karakter n-gram (`analyzer='char_wb'`, `ngram_range=(3, 5)`) → 25.781 fitur
- **Model:** Logistic Regression (`C=3.0`, `solver='liblinear'`, `class_weight='balanced'`, `max_iter=1000`)

## Hasil Evaluasi

Evaluasi pada 800 data test (400 per kelas):

| Metrik    | Negatif | Positif | Macro Avg |
| --------- | ------- | ------- | --------- |
| Precision | 0.84    | 0.87    | 0.86      |
| Recall    | 0.88    | 0.83    | 0.85      |
| F1-Score  | 0.86    | 0.85    | 0.85      |

**Akurasi: 85,50%**

**Confusion Matrix:**

```
                  Prediksi
                  Negatif  Positif
Aktual  Negatif     351       49
        Positif      67      333
```

## Cara Menjalankan

Proyek ini dijalankan di **Google Colab**, dengan dataset disimpan di Google Drive.

1. Upload `gojek_reviews_balanced.csv` ke Google Drive (folder `MyDrive/`)
2. Buka `NPL_Review_Gojek.ipynb` di Google Colab
3. Mount Google Drive dan sesuaikan variabel `file_path` bila lokasi file berbeda
4. Jalankan seluruh sel secara berurutan

Notebook scraping **tidak wajib** dijalankan karena dataset final sudah tersedia di repositori. Jika ingin membuat ulang dataset, perlu diketahui bahwa proses scraping ±1,6 juta ulasan memakan waktu lama, dan file CSV hasilnya tersimpan di penyimpanan lokal Colab sehingga perlu diunduh atau dipindahkan ke Drive.

Untuk menjalankan di luar Colab (Python 3.12):

```bash
pip install -r requirements.txt
```

### Contoh Prediksi

```python
predict_review("aplikasi gojek sangat membantu dan drivernya ramah")
# Sentimen: Positif

predict_review("aplikasi sering error dan saldo saya tidak masuk")
# Sentimen: Negatif
```

## Dataset

File `gojek_reviews_balanced.csv` berisi 2 kolom:

| Kolom        | Deskripsi                           |
| ------------ | ----------------------------------- |
| `clean_text` | Teks ulasan setelah proses cleaning |
| `label`      | `-1` = Negatif, `1` = Positif       |

## Keterbatasan

- **Duplikat pada dataset final.** Versi `gojek_reviews_balanced.csv` saat ini masih memuat 786 teks duplikat (misalnya "good", "mantap", "bagus"), karena sel notebook scraping tidak dijalankan berurutan. Akibatnya teks yang sama bisa muncul di data train dan test, sehingga akurasi di atas kemungkinan sedikit lebih tinggi dari performa sebenarnya. Menjalankan ulang notebook scraping dari awal akan menghasilkan dataset tanpa duplikat.
- **Label dari rating bintang.** Rating tidak selalu mencerminkan isi ulasan, dan ulasan netral (rating 3) dimasukkan ke kelas Positif.
- **Sampel kecil.** Model dilatih dengan 4.000 dari ±800 ribu ulasan unik yang tersedia.

## Teknologi

- **Platform:** Google Colab
- **Bahasa:** Python 3.12
- **Library utama:** `pandas`, `scikit-learn`, `nltk`, `google-play-scraper`, `emoji`
