# Air Writing A–Z (versi web)

Menulis huruf A–Z **di udara dengan jari telunjuk** lewat kamera. Huruf-huruf itu disusun menjadi kata,
dikoreksi menjadi **kata baku**, lalu **dibacakan**. Semua proses berjalan **di browser**: video tidak
dikirim ke server mana pun. Karena itu aplikasi ini bisa dihosting gratis sebagai situs statis di
**GitHub Pages** (atau Netlify).

| Lapis | Teknologi (web) | Padanan versi Python |
|---|---|---|
| Deteksi tangan & gestur | MediaPipe Tasks Vision (WebAssembly + WebGL) | `gesture.py` |
| Pengenalan huruf | CNN ringan int8 (±20 ribu bobot), JavaScript murni | `cnn_numpy.py` + `letter_cnn_lite_int8.npz` |
| Koreksi kata (NLP) | Noisy-channel + kamus KBBI (±100 ribu kata) | `nlp_corrector.py` |
| Suara | Web Speech API (suara bawaan browser) | `tts.py` |
| Tampilan | HTML/CSS: panel kaca + sidebar dashboard | `ui_modern.py` |

Hasil versi web sudah diuji **sama dengan versi Python** (lihat bagian *Pengujian*).

## Gestur

| Gestur | Fungsi |
|---|---|
| ☝ Telunjuk tegak | Menulis |
| ✌ Dua jari | Pena diangkat (pindah tanpa menggambar) |
| ✊ Kepal | Simpan huruf |
| ✋ Telapak | Selesai kata: dikoreksi dan dibacakan |
| 👎 Jempol bawah | Hapus goresan/huruf terakhir |
| 👍 Jempol atas | Kosongkan kanvas |

Pintasan keyboard: **Spasi** simpan huruf · **Enter** selesai kata · **Backspace** undo · **S** suara ·
**H** legenda · **0** reset. Tombol-tombol yang sama juga tersedia di sidebar (berguna di HP/tablet).

**Mode demo** (tombol *Coba mode demo*, atau buka `…/?demo`) mensimulasikan tulisan tangan secara
otomatis tanpa kamera. Mode ini cocok untuk presentasi bila kamera bermasalah.

---

## Deploy ke GitHub Pages (langkah demi langkah)

GitHub Pages menyediakan HTTPS, yang memang **wajib** agar browser mengizinkan akses kamera.

### Cara A — lewat situs GitHub (tanpa perintah git)

1. Masuk ke <https://github.com>, klik **New repository**.
   - Nama repository, misalnya `air-writing`.
   - Pilih **Public**. GitHub Pages gratis untuk repository publik.
   - Klik **Create repository**.
2. Di halaman repository yang baru, klik **uploading an existing file**.
3. Ekstrak `airwriting-web.zip` di komputer. Lalu **seret SEMUA ISI folder** `airwriting-web`
   (file `index.html`, `.nojekyll`, dan folder `css`, `js`, `model`, `data`, `fonts`, `vendor`, …) ke halaman upload.
   - Seret **isinya**, bukan folder `airwriting-web` itu sendiri, supaya `index.html` berada di akar repository.
   - File `.nojekyll` tersembunyi di sebagian sistem operasi. Bila tidak ikut terunggah, tidak masalah.
   - File terbesar adalah `vision_wasm_internal.wasm` (±14 MB), masih di bawah batas unggah lewat browser (25 MB per file).
4. Klik **Commit changes** dan tunggu hingga unggahan selesai.
5. Buka tab **Settings → Pages**. Pada **Build and deployment**:
   - **Source**: *Deploy from a branch*
   - **Branch**: `main`, folder `/ (root)`, lalu klik **Save**.
6. Tunggu 1–3 menit. Alamat situs muncul di bagian atas halaman Pages:
   **`https://<username>.github.io/air-writing/`**
7. Buka alamat itu, klik **Mulai kamera**, lalu izinkan akses kamera.

### Cara B — lewat git (baris perintah)

```bash
cd airwriting-web
git init
git add .
git commit -m "Air Writing versi web"
git branch -M main
git remote add origin https://github.com/<username>/air-writing.git
git push -u origin main
```

Lalu aktifkan Pages seperti langkah 5–6 di atas.

### Memperbarui situs

Ubah atau unggah ulang file di repository (misalnya model huruf baru). GitHub Pages memperbarui situs
otomatis dalam 1–3 menit. Bila browser masih menampilkan versi lama, tekan **Ctrl+F5**.

### Alternatif: Netlify

Buka <https://app.netlify.com/drop>, lalu seret folder `airwriting-web`. Netlify langsung memberi
alamat `https://….netlify.app`.

---

## Menjalankan di komputer sendiri (uji lokal)

Halaman **tidak bisa** dibuka dengan klik ganda `index.html` (`file://`), karena browser memblokir
pemuatan modul dan file data. Jalankan server lokal sederhana:

```bash
cd airwriting-web
python -m http.server 8000
```

Lalu buka <http://localhost:8000>. Kamera diizinkan di `localhost` walau tanpa HTTPS.

## Mengganti model huruf

Setelah melatih model baru di Colab (notebook Tahap 2b), konversikan model itu ke format web:

```bash
python tools/npz_ke_json.py path/ke/letter_cnn_lite_int8.npz model/letter_cnn.json
```

Lalu unggah ulang `model/letter_cnn.json` ke repository.

## Kata tambahan & kamus

- Nama orang, singkatan, atau istilah yang tidak ada di KBBI: tambahkan ke `data/kata_tambahan.txt`.
- `data/kamus.tsv` dan `data/kata_tidak_baku.csv` sama dengan versi Python (lihat `siapkan_kamus.py` di project Python).

## Riwayat & evaluasi

Tombol **Unduh CSV** menghasilkan `riwayat_kata.csv` dengan kolom yang **sama** dengan versi Python.
Isi kolom `target`, lalu jalankan `python evaluasi_nlp.py --riwayat` di project Python untuk mengukur
akurasi kata sebelum dan sesudah koreksi NLP pada tulisan nyata.

## Pengujian

```bash
node tests/uji_cnn_preproc.mjs   # preprocessing + CNN vs Python
node tests/uji_nlp.mjs           # koreksi kata vs Python
node tests/uji_alur.mjs          # alur penuh: gestur -> huruf -> kata -> suara
```

Hasil saat dibuat:
- **Runtime CNN**: selisih probabilitas dengan Python maksimal 5×10⁻⁷; huruf teratas sama 52/52.
- **Preprocessing**: selisih piksel rata-rata 1,7/255 dari OpenCV; huruf teratas sama 52/52.
- **Koreksi NLP**: 12/12 kasus identik dengan Python.

`tests/fixture.json` dibuat oleh `tests/buat_fixture.py` dari project Python.

## Catatan browser

- Disarankan **Chrome** atau **Edge** terbaru di laptop; Firefox dan Safari juga didukung.
- Suara bahasa Indonesia bergantung pada browser/OS: Chrome memakai "Google Bahasa Indonesia", Edge
  memakai suara Microsoft, Safari memakai "Damayanti". Bila tidak ada, browser memakai suara bawaan.
- Pemuatan pertama mengunduh ±25 MB (MediaPipe dan model). Setelah itu file disimpan di cache browser.

## Struktur

```
index.html            halaman utama
css/style.css         tampilan
js/app.js             kamera, loop, gambar canvas, panel, mode demo
js/gesture.js         MediaPipe + aturan cadangan + debouncer
js/canvas.js          coretan, One Euro Filter, preprocessing 28x28
js/cnn.js             runtime CNN (JavaScript murni)
js/nlp.js             koreksi noisy-channel + kata baku
js/writer.js          state machine
js/tts.js             suara (Web Speech API)
js/templates.js       templat huruf untuk mode demo
js/config.js          pengaturan
model/                gesture_recognizer.task, letter_cnn.json
data/                 kamus.tsv, kata_tidak_baku.csv, kata_tambahan.txt
vendor/mediapipe/     @mediapipe/tasks-vision 1.2.3 (Apache-2.0)
fonts/                Poppins (OFL) + ikon Tabler (MIT)
tools/npz_ke_json.py  konversi model .npz -> JSON
tests/                uji kesetaraan dengan versi Python
```

## Lisensi pihak ketiga

- MediaPipe Tasks Vision dan model gesture recognizer: Apache License 2.0, © Google.
- Font Poppins: SIL Open Font License (`fonts/LICENSE-Poppins-OFL.txt`).
- Tabler Icons: MIT (`fonts/LICENSE-Tabler-MIT.txt`).
- Data kamus: lema KBBI (via damzaky/kumpulan-kata-bahasa-indonesia-KBBI; data KBBI milik Badan Bahasa,
  dipakai untuk keperluan akademik), frekuensi kata (hermitdave/FrequencyWords, CC-BY-SA 4.0),
  kata baku/tidak baku (lantip/baku-tidak-baku).
