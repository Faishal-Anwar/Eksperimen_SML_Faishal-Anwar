# Eksperimen Sistem Machine Learning — Skrining Dini Risiko Diabetes

**Nama Siswa:** Faishal Anwar Hasyim  
**Username Dicoding:** `anwarfaishal86`  
**GitHub:** [Faishal-Anwar](https://github.com/Faishal-Anwar)

## Tentang Proyek
Repositori ini merupakan bagian **Kriteria 1 (Advance)** pada proyek akhir kelas **Membangun Sistem Machine Learning (MSML)** Dicoding. Dataset yang digunakan adalah **Diabetes Prediction Dataset** (100.000 catatan medis pasien) untuk membangun sistem skrining dini risiko penyakit diabetes yang sangat relevan dengan tantangan kesehatan masyarakat di Indonesia.

## Struktur Folder
```text
Eksperimen_SML_Faishal-Anwar/
├── .github/
│   └── workflows/
│       └── preprocessing.yml           # GitHub Actions CI untuk preprocessing otomatis
├── diabetes_raw/
│   └── diabetes_prediction_dataset.csv # Dataset mentah
├── preprocessing/
│   ├── Eksperimen_Faishal-Anwar.ipynb  # Notebook eksperimen manual sesuai Template MSML
│   ├── automate_Faishal-Anwar.py       # Script otomatisasi preprocessing
│   └── diabetes_preprocessing/         # Dataset hasil preprocessing siap latih
│       ├── train_diabetes_preprocessed.csv
│       ├── test_diabetes_preprocessed.csv
│       ├── standard_scaler.joblib
│       └── preprocessing_metadata.json
└── requirements.txt
```

## Cara Menjalankan Otomatisasi Preprocessing
```bash
pip install -r requirements.txt
python preprocessing/automate_Faishal-Anwar.py
```
