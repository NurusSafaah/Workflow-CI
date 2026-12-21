# Workflow-CI: CI/CD untuk Model Prediksi Churn Pelanggan Telco

Pipeline CI/CD berbasis **GitHub Actions** yang melatih ulang model prediksi *customer churn* secara otomatis setiap ada `push` ke branch `main`. Hasil pelatihan dicatat ke **MLflow** (server DagsHub), lalu proyek dibungkus menjadi **image Docker** dan dikirim ke **Docker Hub**.

## Gambaran Singkat

| Komponen | Detail |
|---|---|
| Kasus | Prediksi pelanggan Telco yang berhenti berlangganan (`Churn`: 0 = bertahan, 1 = berhenti) |
| Data | `telco-churn_preprocessing.csv`, sekitar 7.043 baris, 19 fitur + 1 target, seluruhnya sudah numerik (hasil encoding) |
| Model | `RandomForestClassifier` (100 pohon, `random_state=42`) |
| Pembagian data | 80% latih, 20% uji (`random_state=42`) |
| Pelacakan eksperimen | MLflow autolog, tersimpan di DagsHub (`NurusSafaah/Eksperimen-Telco-Churn`) |
| Otomasi | GitHub Actions (`.github/workflows/main.yml`) |
| Kontainer | Docker Hub: [`nurussafaah/telco-churn-project`](https://hub.docker.com/repository/docker/nurussafaah/telco-churn-project) |

## Alur Pipeline

```
push ke main
   │
   ▼
GitHub Actions (ubuntu-latest, Python 3.9)
   ├─ 1. Checkout kode
   ├─ 2. Pasang dependensi (mlflow, dagshub, pandas, scikit-learn, matplotlib, seaborn)
   ├─ 3. mlflow run MLProject  →  latih model, parameter dan metrik dicatat ke DagsHub
   ├─ 4. Login ke Docker Hub
   └─ 5. Buat Dockerfile, build image, push ke Docker Hub (tag: latest)
```

## Struktur Repository

```
Workflow-CI/
├── .github/
│   └── workflows/
│       └── main.yml                    # Definisi pipeline CI/CD
└── MLProject/
    ├── MLProject                       # Konfigurasi MLflow Project (entry point: python modelling.py)
    ├── conda.yaml                      # Lingkungan: Python 3.9 + mlflow, pandas, scikit-learn, dagshub, matplotlib, seaborn
    ├── modelling.py                    # Skrip pelatihan dan evaluasi model
    ├── telco-churn_preprocessing.csv   # Dataset yang sudah dipreproses
    └── DockerHub.txt                   # Tautan ke repository Docker Hub
```

## Cara Kerja `modelling.py`

1. Mengatur *tracking URI* MLflow ke server DagsHub.
2. Memuat `telco-churn_preprocessing.csv` dan memisahkan fitur (`X`) dari target `Churn` (`y`).
3. Membagi data latih dan uji 80:20.
4. Mengaktifkan `mlflow.sklearn.autolog()`, sehingga parameter, metrik, dan artefak model tercatat otomatis pada *run* yang dibuat oleh `mlflow run`.
5. Melatih `RandomForestClassifier`, lalu menghitung akurasi pada data uji.

## Menjalankan Secara Lokal

```bash
git clone https://github.com/NurusSafaah/Workflow-CI.git
cd Workflow-CI

# Opsi 1: lewat MLflow Project
pip install mlflow dagshub pandas scikit-learn matplotlib seaborn
export MLFLOW_TRACKING_USERNAME=<username-dagshub>
export MLFLOW_TRACKING_PASSWORD=<token-dagshub>
mlflow run MLProject --env-manager=local

# Opsi 2: langsung
cd MLProject
python modelling.py
```

> Skrip ini mengirim log ke server DagsHub milik pemilik repo. Untuk mencoba sendiri, ubah `mlflow.set_tracking_uri(...)` di `modelling.py` ke server MLflow milikmu, atau hapus baris itu agar log tersimpan di folder `mlruns/` lokal.

## Menjalankan dari Docker Hub

```bash
docker pull nurussafaah/telco-churn-project:latest
docker run --rm nurussafaah/telco-churn-project:latest
```

Image ini menjalankan `python modelling.py`, yaitu **melatih ulang model** di dalam kontainer. Image ini bukan layanan inferensi (tidak ada server prediksi).

## Konfigurasi Secrets GitHub

Pipeline membutuhkan tiga *secret* di **Settings → Secrets and variables → Actions**:

| Secret | Fungsi |
|---|---|
| `DAGSHUB_TOKEN` | Token DagsHub, dipakai sebagai kata sandi pelacakan MLflow |
| `DOCKER_USERNAME` | Nama pengguna Docker Hub |
| `DOCKER_PASSWORD` | Kata sandi atau access token Docker Hub |

Kredensial tidak pernah ditulis di dalam kode, hanya dibaca dari *secrets*.

## Teknologi

Python 3.9 · scikit-learn · pandas · MLflow · DagsHub · GitHub Actions · Docker · Docker Hub

## Catatan

- Dataset yang dipakai sudah melalui tahap preprocessing (encoding kategori menjadi angka), sehingga `modelling.py` hanya menangani pelatihan dan evaluasi.
- Dockerfile dibuat otomatis di dalam *workflow* saat pipeline berjalan, bukan disimpan sebagai berkas di repository.

## Penulis

**Nurus Safa'ah**, Mahasiswa S1 Sistem Informasi, Universitas Negeri Surabaya
GitHub: [@NurusSafaah](https://github.com/NurusSafaah)
