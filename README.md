<div align="center">

# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Human Resources (PT Jaya Jaya Maju)

**HR Attrition Analytics · Exploratory Data Analysis · Predictive Modeling · Metabase BI Dashboard**

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <br />
  <img src="https://img.shields.io/badge/Metabase-509EE3?style=for-the-badge&logo=metabase&logoColor=white" alt="Metabase" />
  <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/Supabase-3FCF8E?style=for-the-badge&logo=supabase&logoColor=white" alt="Supabase" />
</p>

</div>

---

## 📖 Business Understanding

**PT Jaya Jaya Maju** merupakan perusahaan multinasional yang telah berdiri sejak tahun 2000 dan memiliki lebih dari 1.000 karyawan yang tersebar di berbagai departemen (*Research & Development*, *Sales*, dan *Human Resources*). Meskipun telah berkembang pesat, perusahaan menghadapi tantangan serius dalam pengelolaan sumber daya manusia berupa tingginya tingkat keluarnya karyawan (*attrition rate*) yang melebihi angka 10% — tepatnya mencapai **16,92%** berdasarkan data karyawan yang berlabel (179 dari 1.058 karyawan).

Tingginya *attrition rate* berdampak langsung pada meningkatnya biaya rekrutmen dan pelatihan karyawan baru, terganggunya produktivitas tim, serta hilangnya talenta berpengalaman. Untuk mengatasi persoalan ini, departemen HR membutuhkan analisis berbasis data untuk mengidentifikasi faktor-faktor utama penyebab *attrition*, *business dashboard* untuk memantau kondisi karyawan secara berkala, serta model prediktif untuk mendeteksi karyawan yang berisiko tinggi keluar sedini mungkin.

### Permasalahan Bisnis

Permasalahan bisnis yang diselesaikan dalam proyek ini meliputi:

1. **Identifikasi Faktor Penyebab *Attrition*:** Faktor demografis, finansial, beban kerja, maupun kepuasan kerja apa saja yang paling berpengaruh terhadap tingginya *attrition rate* di PT Jaya Jaya Maju?
2. **Pemetaan Kelompok Karyawan Paling Rentan:** Departemen, *job role*, dan *job level* mana yang memiliki tingkat *attrition* tertinggi sehingga perlu menjadi prioritas intervensi HR?
3. **Deteksi Dini Risiko *Attrition*:** Bagaimana memprediksi probabilitas *attrition* pada **412 karyawan yang belum memiliki label `Attrition`** agar tim HR dapat mengambil tindakan retensi secara proaktif?
4. **Pemantauan Kinerja HR (*Business Dashboard*):** Bagaimana menyajikan metrik dan tren *attrition* secara visual dan mudah dipahami oleh manajemen HR?

### Cakupan Proyek

Cakupan pengerjaan proyek ini meliputi seluruh tahapan *end-to-end Data Science*:

1. **Data Understanding & Exploratory Data Analysis (EDA):** Inspeksi kualitas data (1.470 baris, 35 kolom), pengecekan *missing values* (412 baris pada `Attrition`), duplikasi, kolom konstan (`EmployeeCount`, `Over18`, `StandardHours`), serta analisis univariat, multivariat, dan korelasi di [notebook.ipynb](notebook.ipynb).
2. **Data Preparation / Preprocessing:** Pemisahan data berlabel (1.058 baris) dan tanpa label (412 baris), penghapusan kolom konstan/ID, ekspor dataset bersih (`employee_data_clean.csv`) untuk kebutuhan *dashboard*, *stratified train-test split* (80:20), serta pembangunan `ColumnTransformer` (`StandardScaler` untuk fitur numerik dan `OneHotEncoder` untuk fitur kategorikal).
3. **Modeling & Hyperparameter Tuning:** Perbandingan 5 algoritma klasifikasi (*Logistic Regression*, *Random Forest*, *Gradient Boosting*, *Extra Trees*, dan *SVC*) menggunakan *Stratified 5-Fold Cross-Validation*, dilanjutkan dengan *hyperparameter tuning* (`GridSearchCV`) berbasis metrik `ROC-AUC`.
4. **Evaluation & Inference:** Evaluasi model terbaik pada *test set* menggunakan *Accuracy*, *Precision*, *Recall*, *F1-Score*, *ROC-AUC*, *Confusion Matrix*, kurva ROC & Precision-Recall, analisis koefisien fitur, penyimpanan model (`model/attrition_model.joblib`), serta pembuatan skrip inferensi [prediction.py](prediction.py) untuk memprediksi 412 karyawan tanpa label (`employee_attrition_predictions.csv`).
5. **Business Dashboard & Rekomendasi:** Pembuatan *Business Dashboard* interaktif di **Metabase** (`HR Attrition Dashboard - PT Jaya Jaya Maju`) yang terhubung ke PostgreSQL (Supabase), diekspor ke `metabase.db.mv.db` dan dilengkapi tangkapan layar (`elkana_xafier-dashboard.jpg`), serta penyusunan rekomendasi *action items* strategis bagi tim HR.

### Persiapan

**Sumber data:** Dataset resmi Dicoding Academy — [Employee Data (PT Jaya Jaya Maju)](https://github.com/dicodingacademy/dicoding_dataset/tree/main/employee) (`employee_data.csv`).

**Setup environment:**

```bash
# Membuat virtual environment
python3 -m venv .venv

# Mengaktifkan virtual environment
# Linux / macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

# Menginstal dependensi
pip install -r requirements.txt
```

**Menjalankan analisis dan skrip prediksi:**

```bash
# Membuka atau mengeksekusi notebook analisis
jupyter notebook notebook.ipynb

# Menjalankan skrip prediksi pada 412 karyawan tanpa label
python prediction.py

# Atau memprediksi file CSV kustom:
python prediction.py --input employee_data.csv --output employee_attrition_predictions.csv
```

## 📊 Business Dashboard

*Business Dashboard* HR Attrition PT Jaya Jaya Maju dibuat untuk membantu tim manajemen HR memahami kondisi karyawan serta memonitor berbagai faktor yang memengaruhi tingginya *attrition rate* secara cepat dan terstruktur.

![HR Attrition Business Dashboard](elkana_xafier-dashboard.jpg)

### Ringkasan Hasil Dashboard

| Metrik / Dimensi | Hasil Utama | Keterangan |
| :--- | :--- | :--- |
| **Total Karyawan Berlabel** | **1.058 karyawan** | Ditambah 412 karyawan aktif tanpa label |
| **Attrition Rate Aktual** | **16,92%** (179 keluar) | Melebihi batas target perusahaan (<10%) |
| **Prediksi *High Risk* (Unlabeled)** | **29 karyawan** | Probabilitas keluar >60% (total 40 diprediksi keluar) |
| **Attrition: *OverTime* (Yes vs No)** | **31,92% vs 10,79%** | Lembur menaikkan risiko *attrition* hampir 3× lipat |
| **Departemen Tertinggi** | **Sales (20,69%)** | Diikuti HR (15,79%) dan R&D (15,26%) |
| ***Job Level* Paling Rentan** | **Job Level 1 (27,41%)** | Jauh di atas Level 2 (10,16%) dan Level 4 (5,00%) |
| ***Job Role* Tertinggi** | **Sales Representative (43,10%)** | Diikuti Laboratory Technician (26,06%) & HR (20,00%) |
| **Rata-rata *Monthly Income*** | **$4.873 vs $6.983** | Karyawan yang keluar bergaji rata-rata lebih rendah |

### Akses & Setup Metabase Dashboard

*Business Dashboard* interaktif dibangun menggunakan **Metabase** dengan sumber data **PostgreSQL (Supabase)** dan dilengkapi filter interaktif (`Department` & `OverTime`), 4 kartu KPI, 8 grafik analisis faktor pendorong *attrition*, pie chart distribusi risiko prediksi, serta tabel Top 15 karyawan *High Risk*.

- **Nama Dashboard:** `HR Attrition Dashboard - PT Jaya Jaya Maju`
- **URL Lokal:** `http://localhost:3000`
- **Email / Username:** `root@mail.com`
- **Password:** `root123`
- **File Database Metabase:** [`metabase.db.mv.db`](metabase.db.mv.db) (sudah disertakan di root repositori)
- **Dataset Pendukung Dashboard:** [`employee_data_clean.csv`](employee_data_clean.csv) & [`employee_attrition_predictions.csv`](employee_attrition_predictions.csv) (diunggah ke PostgreSQL melalui [`upload_to_postgres.py`](upload_to_postgres.py)).

**Cara menjalankan Metabase menggunakan file `metabase.db.mv.db`:**

```bash
# Menggunakan Docker
docker run -d -p 3000:3000 \
  -v "$(pwd)/metabase.db.mv.db:/metabase.db/metabase.db.mv.db" \
  --name metabase metabase/metabase

# Atau menggunakan Podman
podman run -d -p 3000:3000 \
  -v "$(pwd)/metabase.db.mv.db:/metabase.db/metabase.db.mv.db:Z" \
  --name metabase docker.io/metabase/metabase:latest
```

## ✅ Conclusion

Berdasarkan analisis eksplorasi data (EDA) dan pemodelan *machine learning* terhadap dataset PT Jaya Jaya Maju, diperoleh kesimpulan utama sebagai berikut:

1. **Tingkat *Attrition* Melampaui Target:** Dari 1.058 karyawan yang memiliki label, sebanyak **179 karyawan (16,92%)** keluar dari perusahaan — masih jauh di atas ambang batas 10%.
2. **Faktor Pendorong Utama *Attrition*:**
   - **Lembur (*OverTime*):** Karyawan yang bekerja lembur memiliki *attrition rate* **31,92%** (hampir 3× lebih tinggi dibanding yang tidak lembur sebesar **10,79%**), dan menjadi koefisien pendorong terkuat di model (`+0,8780`).
   - **Perjalanan Dinas & Status Pribadi:** Karyawan dengan intensitas dinas tinggi (`Travel_Frequently`: **24,88%**) dan berstatus `Single` (**26,70%**) memiliki kecenderungan keluar lebih tinggi.
   - **Level Awal, Pendapatan & Masa Kerja Rendah:** Karyawan **Job Level 1 (27,41%)**, tanpa opsi saham (`StockOptionLevel = 0`: **25,69%**), berpenghasilan bulanan lebih rendah (rata-rata **$4.872,94** vs **$6.982,93**), serta berusia lebih muda (rata-rata **33,47 tahun** vs **37,79 tahun**) paling rentan mengalami *attrition*.
   - **Departemen & Peran Kritis:** Departemen **Sales (20,69%)** serta peran *Sales Representative* (**43,1%**), *Laboratory Technician* (**26,1%**), dan *Human Resources* (**20,0%**) mencatat tingkat *attrition* tertinggi.
   - **Kesejahteraan & Lingkungan Kerja:** Skor terendah pada *Work-Life Balance* (`1`: **32,14%**) dan *Environment Satisfaction* (`1`: **27,27%**) serta lamanya waktu sejak promosi terakhir (`YearsSinceLastPromotion`) berkorelasi erat dengan keluarnya karyawan.
3. **Performa Model Prediktif:** Model **Logistic Regression (Tuned)** (`C=0.25`) terpilih sebagai model terbaik dengan *5-Fold CV ROC-AUC* sebesar **0,8278** dan performa pada *test set* (212 karyawan): **ROC-AUC = 0,8286**, **Accuracy = 87,74%**, **Precision = 72,73%**, **Recall = 44,44%**, dan **F1-Score = 55,17%**.
4. **Hasil Deteksi Dini pada 412 Karyawan Tanpa Label:** Menggunakan [prediction.py](prediction.py), teridentifikasi **40 karyawan** diprediksi keluar (`PredictedAttrition = 1`), dengan rincian **29 karyawan *High Risk*** (probabilitas > 60%), **50 karyawan *Medium Risk*** (30–60%), dan **333 karyawan *Low Risk*** (≤ 30%). Hasil lengkap tersedia di `employee_attrition_predictions.csv`.

### Rekomendasi Action Items (Optional)

Untuk menurunkan *attrition rate* PT Jaya Jaya Maju hingga di bawah 10%, berikut beberapa rekomendasi langkah konkret yang dapat dijalankan tim HR dan manajemen:

- **Audit & Batasi Beban Lembur (*OverTime*):** Lakukan evaluasi distribusi beban kerja pada divisi yang sering lembur (khususnya *Sales* dan *R&D / Laboratory Technician*), terapkan batas jam lembur bulanan, serta sediakan kompensasi lembur atau *time-off in lieu* yang adil.
- **Program Retensi Khusus *Job Level 1* & *Sales Representative*:** Tinjau ulang struktur gaji pokok, insentif penjualan, serta skema *Stock Option* bagi karyawan *Job Level 1* dan karyawan berstatus *Single* agar kompensasi lebih kompetitif di pasar.
- **Perjelas Jalur Karier & Promosi:** Buat jalur kenaikan jabatan (*career path*) dan evaluasi promosi yang transparan bagi karyawan yang sudah lama berada di peran yang sama tanpa promosi (`YearsSinceLastPromotion` tinggi).
- **Perbaiki *Work-Life Balance* & Kebijakan Perjalanan Dinas:** Kurangi frekuensi perjalanan dinas yang tidak esensial (`Travel_Frequently`) dengan memanfaatkan rapat daring, serta lakukan survei kepuasan lingkungan kerja rutin bagi unit dengan skor *Environment Satisfaction* dan *Work-Life Balance* rendah.
- **Intervensi Proaktif untuk 29 Karyawan *High Risk*:** Gunakan daftar prioritas dari `employee_attrition_predictions.csv` (dimulai dari probabilitas tertinggi seperti `EmployeeId` 949, 1364, 616, 1139, 1444) untuk melakukan sesi *stay interview* 1-on-1 guna memahami kendala mereka sebelum mengajukan pengunduran diri.
