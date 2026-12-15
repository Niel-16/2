# LUXE Hotel — Reservation Intelligence Dashboard

Dashboard Streamlit untuk eksplorasi reservasi hotel dan prediksi risiko pembatalan. Antarmuka dibuat ulang dengan nuansa lobi hotel mewah: foto lobi sebagai background, lapisan gelap agar kontras teks tetap terjaga, aksen champagne-gold, panel transparan, navigasi horizontal, serta kartu dengan efek kilau saat diarahkan kursor.

## Isi folder

```text
hotel_cancellation_dashboard/
├── app.py
├── hotel_clean.csv
├── model.joblib
├── results.json
├── requirements.txt
├── RUN_APP.bat
├── README.md
├── .streamlit/
│   └── config.toml
└── assets/
    └── hotel_lobby_bg.webp
```

## Fitur dashboard

1. **Overview** — KPI reservasi, cancellation rate, tren volume booking, status mix, segment cancellation, median lead time, dan insight ringkas.
2. **Booking Insights** — analisis pembatalan berdasarkan tipe kamar, paket makan, market segment, special requests, repeat guest, parkir, distribusi harga, lead time, serta heatmap bulan × segmen.
3. **Model Performance** — perbandingan Logistic Regression, Random Forest, dan XGBoost; confusion matrix; feature importance; threshold trade-off; dan threshold explorer.
4. **Prediction Center** — prediksi satu reservasi dengan gauge probabilitas dan tindak lanjut, serta batch scoring CSV dan unduh hasil prediksi.
5. **Data Explorer** — cari Booking ID, jelajahi data terfilter, profil kolom, dan ekspor CSV.
6. **About Project** — tujuan, pendekatan pemodelan, dan catatan interpretasi.

Navigasi dan **Interactive Control Deck** diletakkan di bagian atas aplikasi. Control Deck menyediakan Quick View (canceled, confirmed, online, atau lead time panjang), filter tahun, market segment, status booking, rentang lead time, tombol reset, dan ekspor data sesuai filter. Filter memengaruhi halaman eksplorasi, bukan metrik evaluasi model yang telah tersimpan. Kartu KPI, insight, grafik, dan panel data memiliki efek hover shine/lift. Versi ini juga menambahkan magnetic button, cursor spotlight, custom cursor (desktop pointer), tilt card, scroll reveal, sticky navigation, dropdown styling, hover feedback, smooth scrolling, serta tombol Back to Top. Efek kursor/tilt/magnetic hanya aktif pada perangkat dengan pointer presisi dan otomatis nonaktif untuk preferensi reduced motion; pada perangkat sentuh kontrol tetap native. Grafik Plotly juga menyediakan hover detail, zoom, pan, dan ekspor gambar melalui modebar saat kursor diarahkan ke grafik.

## Menjalankan di Windows

**Cara paling mudah:** ekstrak seluruh ZIP, lalu klik dua kali `RUN_APP.bat`.

Atau jalankan secara manual dari folder proyek:

```powershell
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Setelah server berjalan, buka alamat lokal yang ditampilkan di terminal (umumnya `http://localhost:8501`). Jangan memindahkan `app.py` terpisah dari folder `assets` dan file data/model.

## Penting tentang model

- File `model.joblib` adalah pipeline Random Forest yang sudah dilatih. Aplikasi mempertahankan daftar fitur dan pipeline yang ada, bukan melatih ulang model.
- Artefak model ini disimpan menggunakan **scikit-learn 1.9.1**, sehingga `requirements.txt` mematok versi tersebut. Jangan mengganti versi scikit-learn secara sembarang; jika versi berbeda, kompatibilitas `joblib` tidak dijamin.
- Kolom probabilitas kelas kedua dipakai sebagai probabilitas `Canceled`, sama seperti implementasi aplikasi awal.
- Metrik evaluasi model dibaca dari `results.json`; filter eksplorasi tidak mengubah hasil evaluasi tersebut.
- Pada batch prediction, beberapa fitur turunan (`total_nights`, `total_guests`, `price_per_person`, `arrival_dow`) dapat dihitung otomatis selama kolom pembentuknya ada. Cara termudah adalah mulai dari tombol **Download CSV template** pada halaman Prediction Center.
- Prediksi adalah alat bantu keputusan, bukan kepastian pembatalan. Pertimbangkan konteks tamu dan kebijakan hotel sebelum bertindak.

## Dependencies UI

`streamlit-extras` digunakan untuk penyempurnaan kartu metrik (dengan fallback ke CSS jika tidak tersedia). Navigasi horizontal dan filter atas menggunakan komponen native Streamlit. Efek hover shine dibuat dengan CSS sehingga tidak memerlukan library JavaScript tambahan.

## Catatan validasi paket

Source `app.py` telah diperiksa dengan Python syntax compilation. Perubahan terbaru mempertahankan navigasi dan filter global di bagian atas, lalu menambahkan micro-interactions: magnetic buttons, cursor spotlight, tilt cards, scroll reveal, sticky nav, dropdown polish, custom cursor desktop, smooth scrolling, dan back-to-top. JavaScript berjalan sebagai enhancement opsional melalui `st.html(..., unsafe_allow_javascript=True)` (Streamlit 1.56+), sehingga tidak memakai API `components.html` yang sudah deprecated. Fungsi analisis inti tetap dapat digunakan bila efek visual tidak aktif. Uji tampilan Streamlit interaktif perlu dilakukan pada komputer lokal setelah dependensi di-install; runtime penyusunan paket ini tidak memiliki Streamlit untuk menjalankan pratinjau browser.
