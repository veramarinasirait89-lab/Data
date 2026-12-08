# Census Income Prediction

**Dream Team · Final Project Data Science · DigitalSkola Batch 65**

Aplikasi Streamlit ini mengklasifikasikan pendapatan tahunan ke dalam dua kelompok, **≤ $50.000** dan **> $50.000**, berdasarkan karakteristik demografis dan pekerjaan. Model dilatih dan dievaluasi di Google Colab, lalu diekspor agar bisa digunakan untuk prediksi melalui aplikasi.

## Cara menggunakan aplikasi

1. Isi usia, kelompok pendidikan, hubungan dalam rumah tangga, gender, dan status pernikahan.
2. Pilih kategori pekerjaan dan jenis pekerjaan (*workclass*), lalu masukkan jumlah jam kerja per minggu.
3. Klik **Predict Annual Income** untuk melihat kelas hasil prediksi dan skor kedua kelas.

**Test Accuracy**, **Test F1**, dan **ROC-AUC** berasal dari hasil evaluasi yang tersimpan di artefak model. Skor yang muncul setelah tombol prediksi ditekan berlaku untuk profil yang baru dimasukkan. Skor tersebut belum dikalibrasi sebagai probabilitas.

## Alur prediksi

1. `app.py` memuat model, daftar fitur, ambang keputusan, dan metrik evaluasi dari `final_income_model.joblib`.
2. `preprocessing.py` mengubah input formulir menjadi angka dan menyusun kolom sesuai urutan fitur yang digunakan saat pelatihan.
3. Model menghitung skor kedua kelas. Aplikasi memilih kelas **> $50.000** jika skornya mencapai atau melampaui ambang keputusan yang tersimpan.

## Struktur repositori

| File | Fungsi |
| --- | --- |
| [`app.py`](app.py) | Menampilkan formulir, memuat model, dan menampilkan hasil prediksi. |
| [`preprocessing.py`](preprocessing.py) | Mengodekan kategori dan menyelaraskan fitur input dengan model. |
| [`final_income_model.joblib`](final_income_model.joblib) | Menyimpan model terlatih, daftar fitur, ambang keputusan, dan metrik evaluasi. |
| [`requirements.txt`](requirements.txt) | Mendefinisikan dependensi Python untuk aplikasi. |

## Menjalankan aplikasi secara lokal

```bash
git clone https://github.com/veramarinasirait89-lab/Data.git
cd Data
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka alamat lokal yang ditampilkan di terminal, biasanya `http://localhost:8501`.

## Konfigurasi deployment

| Pengaturan | Nilai |
| --- | --- |
| Platform | Streamlit Community Cloud |
| Repositori | `veramarinasirait89-lab/Data` |
| Branch | `main` |
| File utama | `app.py` |

## Batasan penggunaan

Proyek ini dibuat untuk demonstrasi pembelajaran. Gunakan hasilnya untuk memahami cara kerja klasifikasi pendapatan. Hindari penggunaan hasil prediksi untuk keputusan perekrutan atau pemberian pinjaman.
