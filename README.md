# SIBI Gesture Analytics — InkuSense

Repositori analitik data dan dokumentasi eksperimen untuk klasifikasi gestur huruf **SIBI** (*Sistem Isyarat Bahasa Indonesia*) pada proyek **InkuSense**. Model mengklasifikasikan 26 huruf alfabet (A–Z) dari 63 fitur koordinat *landmark* satu tangan yang diekstraksi menggunakan MediaPipe Hands, kemudian dilatih dengan arsitektur *Multilayer Perceptron* (MLP).

Repositori ini berfokus pada analisis kualitas dataset sebelum pemodelan, interpretasi kesalahan model berbasis struktur geometri tangan, serta pengarsipan hasil eksperimen pelatihan asli secara transparan.

---

## Struktur Repositori

```text
sibi-gesture-analytics/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── landmark_dataset_SIBI.csv          # 3.088 baris × 64 kolom (63 fitur landmark + label)
│   └── failed_images_SIBI.csv             # 2.505 baris log citra yang gagal dideteksi MediaPipe
├── notebooks/
│   ├── 01_eda.ipynb                       # Notebook analisis data eksploratif (dapat dijalankan penuh)
│   └── 02_training_mlp.ipynb              # Arsip notebook pelatihan asli Google Colab
└── outputs/
    ├── confusion_matrix_SIBI.png          # Heatmap confusion matrix test set
    ├── training_history_SIBI.png          # Kurva accuracy & loss (train vs validation)
    ├── error_rate_per_class_SIBI.png      # Visualisasi error rate per huruf A–Z
    ├── error_rate_per_class_SIBI.csv      # Tabel metrik recall & error rate per kelas
    ├── confidence_threshold_SIBI.csv      # Analisis trade-off coverage vs akurasi per threshold
    ├── noise_sensitivity_SIBI.png         # Kurva sensitivitas akurasi terhadap noise Gaussian
    ├── mlp_architecture_SIBI.png          # Diagram arsitektur MLP (63 → 128 → 64 → 26)
    └── ringkasan_12_aspek_SIBI.csv        # Ringkasan evaluasi 12 aspek pengujian model
```

---

## Ringkasan Eksperimen Pelatihan

Eksperimen asli dijalankan pada lingkungan Google Colab (TensorFlow `2.20.0`, MediaPipe `0.10.35`, OpenCV `4.13.0`) menggunakan dataset citra statis SIBI (180–220 citra per kelas, total 5.593 citra):

| Tahap / Aspek | Konfigurasi & Hasil Tervalidasi |
|---|---|
| **Ekstraksi Landmark** | 3.088 vektor valid (55,2%) dari 5.593 citra; 2.505 citra gagal dengan status `no_hand` |
| **Augmentasi Landmark** | *Mirror flip* horizontal (`1 - x`) + *Gaussian jitter* (`σ = 0,01`), menghasilkan 9.264 sampel (3×) |
| **Normalisasi & Split** | Min-Max Scaling `[0, 1]`; *stratified split* 70/15/15 → 6.484 *train*, 1.390 *val*, 1.390 *test* |
| **Arsitektur MLP** | `63 → 128 → 64 → 26` (ReLU + BatchNorm + Dropout `0,3`, Softmax), 18.906 parameter (`18.522` *trainable*) |
| **Pelatihan** | Adam (`lr = 0,001`), batch size 32, maks 50 epoch, EarlyStopping (`patience = 10`); terbaik di epoch 47 (`val_accuracy = 93,74%`, `val_loss = 0,2027`) |
| **Evaluasi Test Set (Keras)** | Accuracy **91,87%**, Precision (weighted) **92,45%**, Recall (weighted) **91,87%**, F1-Score (weighted) **91,91%** |
| **Konversi TFLite** | Float32: `73,3 KB` (akurasi **91,87%**, latensi rata-rata `0,011 ms`) · Quantized: `23,4 KB` (akurasi **91,80%**, selisih `0,072%`, latensi `0,005 ms` di CPU Colab) |
| **Confidence Threshold (`0,75`)** | *Coverage* **84,75%** (*rejection rate* `15,25%`) dengan akurasi pada sampel diterima **97,96%** |
| **Sensitivitas Noise** | Penurunan akurasi **38,92%** pada injeksi noise `σ = 0,10` (dari `91,87%` menjadi `52,95%`) |

---

## Temuan Utama Exploratory Data Analysis (EDA)

Seluruh temuan berikut dihitung langsung pada `notebooks/01_eda.ipynb` dari berkas di `data/` dan dicocokkan dengan hasil evaluasi di `outputs/`:

1. **Ketimpangan kelas muncul akibat kegagalan deteksi, bukan pengumpulan data.**
   Meski setiap folder kelas berisi 180–220 citra mentah, *detection yield* bervariasi tajam mulai dari **35,0% pada Q** (77 sampel valid) dan **36,4% pada P** (80 sampel) hingga **100% pada J dan Z** (masing-masing 220 sampel). Hal ini menghasilkan ketimpangan kelas sebesar **2,86 : 1** di dataset kerja.
2. **Duplikasi vektor terkonsentrasi ekstrem di kelas J dan Z.**
   Terdapat **427 baris (13,8%)** yang memiliki salinan identik (**394 baris / 12,8%** merupakan pengulangan). Seluruhnya berasal dari dua huruf saja: **100% baris J** (220 baris → **18 vektor unik**) dan **94,1% baris Z** (207 dari 220 baris → **28 vektor unik**). Tidak ada kelas lain yang memiliki duplikat persis.
3. **Konflik label lintas kelas antara J dan Z.**
   Sebanyak **10 vektor numerik** (mencakup **174 baris**) tercatat muncul di bawah dua label berbeda sekaligus (`J` dan `Z`). Hal ini menandakan adanya sinyal label yang saling bertentangan selama pelatihan, dan konsisten dengan *error rate* kelas Z sebesar **8,08%** pada evaluasi uji.
4. **Kualitas koordinat bersih dari nilai hilang.**
   Ditemukan **0 *missing value*** di seluruh 64 kolom. Hanya terdapat **7 nilai `x`** dan **187 nilai `y`** yang sedikit melampaui batas `[0, 1]`, sedangkan `z` berada di rentang **`[-1,099, 0,689]`** sebagai kedalaman relatif pergelangan tangan.
5. **Varians fitur didominasi ujung jari dan sumbu `z` paling terikat secara internal.**
   Simpangan baku terbesar berada pada ujung kelingking (`0,162`), telunjuk (`0,157`), jari tengah (`0,152`), sendi DIP kelingking (`0,146`), dan ujung jari manis (`0,140`), sedangkan sendi telapak cenderung stabil. Pada matriks korelasi, blok `z` memiliki rata-rata `|r| = 0,609`, lebih tinggi dibanding blok `x` (`0,508`) dan `y` (`0,450`).
6. **Kesalahan model terkonsentrasi pada klaster huruf dengan pose yang mirip.**
   Pasangan pose rata-rata paling mirip adalah **R–U (`r = 0,999`)**, **M–N (`0,996`)**, **M–S (`0,994`)**, **N–S (`0,994`)**, dan **U–V (`0,993`)**. Pada hasil evaluasi uji, tiga kelas dengan *error rate* tertinggi adalah **R (30,19%)**, **U (22,45%)**, dan **X (22,03%)**. Korelasi Pearson antara kemiripan pose maksimum dan *error rate* uji di seluruh 26 kelas bernilai **`r = 0,39`** — menunjukkan hubungan moderat yang nyata, meski tidak tunggal (misalnya kelas K mirip dengan V pada `0,990`, tetapi *error rate*-nya hanya `5,77%`).

---

## Keterbatasan Penelitian

- **Potensi *data leakage* pada pipeline pelatihan asli.** Pada `notebooks/02_training_mlp.ipynb`, augmentasi (*mirror flip* + *Gaussian jitter*) dijalankan **sebelum** pembagian *train/validation/test*. Karena varian hasil augmentasi dari satu vektor asal yang sama dapat terpecah ke data latih dan data uji, angka akurasi uji (`91,87%`) berpotensi lebih optimistis dibandingkan evaluasi dengan pemisahan berbasis kelompok citra asli (*group-aware split*).
- **Keterbatasan verifikasi tingkat piksel.** Berkas citra mentah tidak disertakan di repositori ini, sehingga analisis duplikasi dan konflik label J–Z disimpulkan dari kesamaan vektor numerik keluaran MediaPipe.
- **Pengujian perangkat fisik belum tercakup.** Empat aspek pada tahap implementasi aplikasi Android — ketahanan terhadap variasi pencahayaan/latar belakang nyata, performa lintas perangkat fisik, konsumsi daya baterai, serta stabilitas prediksi antar-*frame* pada video *real-time* — tidak dapat diuji di lingkungan Google Colab dan memerlukan evaluasi terpisah di perangkat Android.

---

## Menjalankan Notebook EDA

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_eda.ipynb
```

Seluruh *path* di dalam `notebooks/01_eda.ipynb` diselesaikan secara relatif terhadap akar repositori, sehingga notebook dapat dijalankan langsung tanpa konfigurasi manual. Hanya kelompok dependensi pertama di `requirements.txt` yang diperlukan untuk menjalankan `01_eda.ipynb`.

---

## Catatan Berkas yang Dikecualikan

Sesuai praktik manajemen repositori dan batasan ukuran berkas, aset berikut sengaja tidak disertakan (`.gitignore`):
- Dataset citra mentah (`data/raw_images/`)
- Dataset hasil augmentasi (`*_augmented.csv`)
- Berkas model terlatih dan prapemrosesan (`*.h5`, `*.tflite`, `*.pkl`, `hand_landmarker.task`)
