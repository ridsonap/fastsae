# Peta alur kerja fastsae

Peta untuk maintainer: bagaimana setiap fungsi yang diekspor berjalan, fungsi internal apa yang dipanggilnya, di mana setiap langkah berada, dan apa saja yang harus disentuh bila ada perubahan. Dokumen ini melengkapi `CLAUDE.md` (perintah, jebakan plumbing package) dan tidak ikut ke package yang dibangun (`dev/` ada di `.Rbuildignore`).

Ditulis berdasarkan `main` pada `eb0c6ad`, lalu diperbarui setelah `hb_ratio()`, `compare_sae()` dan argumen HB lama (`method`, argumen INLA lewat `...`) dihapus menjelang rilis 1.0.0. Rujukan memakai nama fungsi, bukan nomor baris, supaya peta tetap berlaku setelah perubahan kecil; jika fungsi yang disebut di sini sudah tidak ada, bagian itu sudah basi. Cara membuat ulang graf panggilan ada di [Membuat ulang graf panggilan](#membuat-ulang-graf-panggilan).

Isi

1.  [Lapisan](#1-lapisan)
2.  [Kontrak objek hasil](#2-kontrak-objek-hasil)
3.  [`hb_area()` langkah demi langkah](#3-hb_area-langkah-demi-langkah)
4.  [Jalur INLA: `.fit_inla_area()`](#4-jalur-inla-fit_inla_area)
5.  [Jalur JAX: `.fit_jax_area()` dan backend NumPyro](#5-jalur-jax-fit_jax_area-dan-backend-numpyro)
6.  [Engine: `inla_engine()`, `jax_engine()` dan resolusinya](#6-engine)
7.  [`hb_unit()` dan `hb_twofold()`](#7-hb_unit-dan-hb_twofold)
8.  [Model EBLUP](#8-model-eblup)
9.  [Fungsi pasca-estimasi](#9-fungsi-pasca-estimasi)
10. [Fungsi bantu input dan data](#10-fungsi-bantu-input-dan-data)
11. [Fungsi internal bersama](#11-fungsi-internal-bersama)
12. [Test per modul](#12-test-per-modul)
13. [Checklist perubahan](#13-checklist-perubahan)
14. [Fungsi internal yang tidak dipakai atau hanya dipakai test](#14-fungsi-internal-yang-tidak-dipakai-atau-hanya-dipakai-test)

------------------------------------------------------------------------

## 1. Lapisan

``` mermaid
flowchart TB
  subgraph API["Fungsi model yang diekspor"]
    direction LR
    FH[eblup_fh] --- SFH[eblup_sfh] --- STFH[eblup_stfh] --- TF[eblup_twofold] --- BHF[eblup_bhf]
    HBA[hb_area] --- HBU[hb_unit] --- HBT[hb_twofold]
  end

  subgraph CHECK["Validasi dan persiapan (R/utils.R, R/inla_utils.R, R/engine.R)"]
    V[".get_variable  .check_*  .setup_self_benchmark  .convert_spatial_weights  .resolve_inla_engine"]
  end

  subgraph ENG["Mesin estimasi"]
    CPP["Core C++ (src/*.cpp lewat R/RcppExports.R)"]
    INLA["INLA::inla()"]
    PY["NumPyro NUTS (inst/python/hb_area_numpyro.py lewat reticulate)"]
  end

  OBJ[["list hasil, class 'fastsae' (+ subclass)"]]

  subgraph POST["Fungsi pasca-estimasi (berlaku untuk semua objek 'fastsae')"]
    direction LR
    M["print / summary / coef / fitted / residuals / plot"] --- AP[autoplot] --- MAP[map_sae]
    BS[benchmark_sae] --- DG[diagnose] --- STEP[step_sae] --- EXP["add_reliability_flags"]
  end

  API --> CHECK
  FH & SFH & STFH & TF & BHF --> CPP
  HBA & HBU & HBT --> INLA
  HBA & HBU & HBT --> PY
  CPP --> OBJ
  INLA --> OBJ
  PY --> OBJ
  OBJ --> POST
```

Jalur frekuentis: wrapper R → core C++ → pengolahan akhir di R. Jalur Bayesian: wrapper R → objek engine → INLA **atau** NumPyro → pengolahan akhir di R. Keduanya berakhir pada bentuk hasil yang sama (bagian 2), sehingga setiap fungsi pasca-estimasi bekerja pada setiap model.

## 2. Kontrak objek hasil

Setiap fungsi model mengembalikan list dengan class `"fastsae"` ditambah subclass:

| Fungsi | Vektor class |
|----|----|
| `eblup_fh`, `eblup_sfh`, `eblup_stfh`, `eblup_twofold` | `"fastsae"` |
| `eblup_bhf` | `c("fastsae", "fastsae_unit")` |
| `hb_area` | `c("fastsae_hb_area", "fastsae_hb", "fastsae")` |
| `hb_unit` | `c("fastsae_hb_unit", "fastsae_hb", "fastsae")` |
| `hb_twofold` | `c("fastsae_hb_twofold", "fastsae_hb", "fastsae")` |

Fungsi pasca-estimasi mencari estimasi lewat dua fungsi di `R/utils.R`:

- `.sae_table(object)` = `object$df_hb %||% object$df_eblup`
- `.sae_est_col(df)` = kolom pertama yang ada dari `"hb"`, `"eblup"`, `"estimate"`, `"est"`

Jadi model baru harus mengisi `df_hb` (Bayesian) atau `df_eblup` (frekuentis) dengan kolom standar: `domain`, (`time`), `y`, `hb` atau `eblup`, `mse`, `rse`; untuk HB juga `sd`, `ci_lower`, `ci_upper`, `random_effect`. Model juga harus mengisi `estcoef`, `formula`, `call`, `data`, `model`. Hasil HB area mengisi `df_hb`, `hb` dan `df_eblup` dengan tabel yang sama (kompatibilitas dengan method EBLUP). `step_sae()` mengestimasi ulang dengan mengevaluasi `object$call`, jadi `call` harus berupa matched call dari fungsi yang diekspor.

Field khusus hasil HB area (diisi di `.extract_inla_results()` atau `.fit_jax_area()`): `hyperpar`, `random_effect_var`, `random_effect_var_time`, `random_effect_var_st`, `phi`, `rho`, `rho_time`, `measurement_error`, `goodness` (DIC/WAIC), `family`, `spatial`, `temporal`, `st_interaction`, `level`, `convergence`, `fit` (objek mentah INLA atau Python). Setelah itu `hb_area()` menambahkan `engine`, `engine_spec` dan `W`. Hasil JAX juga membawa `rhat_max`, `device`, `elapsed_seconds` dan diagnostik MCMC dari `.mcmc_fields()`.

## 3. `hb_area()` langkah demi langkah

File: `R/hb_area.R`. Fungsi ini memvalidasi input, menentukan engine, menyiapkan data, lalu menyerahkan ke worker. Fungsi ini sendiri tidak melakukan estimasi.

``` mermaid
flowchart TD
  A["hb_area(formula, data, ...)"] --> B["A. match.arg untuk family / spatial / temporal / st_interaction<br/>leroux → generic1"]
  B --> C{"B. kombinasi yang tidak cocok?"}
  C -->|ya| X1["cli_abort<br/>(slm sudah dihapus, interaksi tanpa temporal,<br/>separable + rw1/rw2,<br/>domain-specific + rw2,<br/>sar + type3/4/separable, type3/4 tanpa CAR)"]
  C -->|tidak| D["C. skala prior: .default_prior_prec(.response_or_null())<br/>engine: .resolve_inla_engine()"]
  D --> E{"engine$name"}
  E -->|"jax"| E1[".check_jax_model()<br/>(tanpa rw2, wfq hanya Gaussian)"]
  E -->|"inla"| E2["extbeta / zib → abort (hanya JAX)<br/>.check_inla_link()<br/>nbinomial tanpa vardir → peringatan"]
  E1 --> F
  E2 --> F
  F["D. data: vektor domain / waktu (.get_variable, .check_unique_domain)<br/>model.frame → y<br/>vardir / trials / exposure / households"]
  F --> G["input khusus family:<br/>binomial, zib → .binomial_cases()<br/>extbeta → .check_extbeta_inputs()<br/>zib → .zib_design(zi_formula)<br/>gamma → y > 0, peringatan tanpa vardir"]
  G --> H["X = model.matrix → .check_covariates_na, .check_design<br/>var_x → .me_spec()<br/>vardir → .check_vardir()<br/>exposure (poisson, nbinomial) → .check_positive()"]
  H --> I{"spatial != 'none'?"}
  I -->|ya| I1["W kosong dan data berupa sf → create_weights(queen, B)<br/>.convert_spatial_weights(W, ...)"]
  I -->|tidak| J
  I1 --> J{"self_benchmark?"}
  J -->|ya| J1["posterior + INLA tanpa 'sn' → kembali ke wfq<br/>.setup_self_benchmark()<br/>wfq → data dan formula yang diperluas"]
  J -->|tidak| K
  J1 --> K{"engine$name"}
  K -->|"jax"| L[".fit_jax_area()  (bagian 5)"]
  K -->|"inla"| M[".check_inla_installed()<br/>.fit_inla_area() dengan engine$inla_args  (bagian 4)"]
  L --> N["out$engine, out$engine_spec, out$W<br/>print(out) bila print_result"]
  M --> N
```

Tempat setiap family ditangani:

| Family | Langkah input di `hb_area()` | INLA | JAX |
|----|----|----|----|
| gaussian | `.check_vardir` | FH: varians sampling diketahui lewat `control.family`; tanpa vardir → half-normal pada SD residual | ✓ |
| binomial | `.binomial_cases` (perlu `trials`) | `.inla_binomial_family` (kasus non-bulat) | ✓ |
| poisson | offset `exposure` | ✓ | ✓ |
| nbinomial | `.check_vardir`; peringatan tanpa `vardir` | size dua tahap lewat `.nb_size_from_vardir` | dua tahap, fungsi yang sama |
| beta | peringatan bila `vardir` dan `trials` sama-sama diberikan | presisi dua tahap lewat `.beta_phi_from_vardir` | dua tahap, fungsi yang sama |
| gamma | `y > 0`; peringatan tanpa `vardir` | shape diketahui dari `vardir` | ✓ |
| extbeta | `.check_extbeta_inputs` | **tidak tersedia** (abort) | ✓ (`households`) |
| zib | `.binomial_cases`, `.zib_design` | **tidak tersedia** (abort) | ✓ (`zi_X`) |

Dukungan efek spasial, temporal dan interaksi:

| Opsi | Suku INLA (di `.fit_inla_area`) | JAX |
|----|----|----|
| `none` | `iid` pada domain | ✓ |
| `bym2`, `bym`, `besag` | model INLA yang sama pada `W_obj$graph` | ✓ (basis ICAR dari `.icar_spectral`) |
| `leroux` (= `generic1`) | `generic1` dengan `Cmatrix` | ✓ (dikirim sebagai `"leroux"`) |
| `sar` | efek laten `slm` tanpa kovariat | ✓ (`W_sar`) |
| temporal `rw1`, `ar1`, `iid` | `f(time_id)` | ✓ |
| temporal `rw2` | ✓ | **tidak** |
| `st_interaction` | `domain-specific`, `separable`, `type1`–`type4` (`.st_generic0`, `besagproper2`, suku ber-group) | ditangani di model Python |

## 4. Jalur INLA: `.fit_inla_area()`

File: `R/hb_area.R` (worker) dan `R/inla_utils.R` (fungsi bantu).

``` mermaid
flowchart TD
  A[".fit_inla_area()"] --> B["batas thread (CRAN / test)<br/>kolom indeks ..domain_id.., ..time_id.."]
  B --> C["scale = TRUE: .hb_scaling(), .inla_design() (kolom desain / SD, nama ..x1..),<br/>prior dikonversi (.scale_prec_prior, .scale_control_fixed); kolom me$cov dikeluarkan"]
  C --> D["1. suku spasial: iid / bym2 / bym / besag / generic1 / slm(sar)"]
  D --> E["2. suku temporal dan ruang-waktu<br/>.st_generic0() untuk tipe Knorr-Held, .n_hyper_st()"]
  E --> F["3. galat pengukuran: .me_inla_terms() → f(.., model = 'mec')"]
  F --> G["kontrol: compute (DIC/WAIC/config), predictor (link)<br/>mode classic untuk Gaussian, Leroux, SAR dan model galat pengukuran<br/>prior half-normal (.half_normal_prec / .half_normal_size)"]
  G --> H["inla_args pengguna digabung terakhir (list control.* digabung)<br/>WFQ → control.fixed difus"]
  H --> I["pengaturan family: vardir / exposure / trials / link<br/>size (nbinomial) atau presisi (beta) dua tahap"]
  I --> I2[".scale_inla_args(): y / sd(y), prior control.family"]
  I2 --> J["INLA::inla()"]
  J --> J2[".unscale_inla_fit(): kembali ke satuan data dan nama asli"]
  J2 --> K[".extract_inla_results()<br/>estcoef, hyperpar, efek acak, df_hb, goodness, konvergensi"]
  K --> L{"self-benchmark?"}
  L -->|posterior| L1[".posterior_benchmark()<br/>(.inla_draws → .benchmark_adjust)"]
  L -->|wfq| L2["kembalikan y asli"]
  L1 --> M[".compute_benchmark_summary()"]
  L2 --> M
  L -->|tidak| N
  M --> N["tempel geometri sf bila data berupa sf → return"]
```

Hal yang mudah rusak:

- Pengaturan dari `inla_engine(...)` diterapkan **setelah** default package, jadi setiap default baru juga harus bisa ditimpa dari sana.
- `.extract_inla_results()` hanya dipakai model area; `hb_unit()` dan `hb_twofold()` membangun tabelnya sendiri di dalam fungsi.
- `.hb_aux_columns()` menambahkan kolom khusus family (mis. total untuk binomial, rate untuk count); `.direct_on_hb_scale()` menaruh estimasi langsung pada skala `hb`.

## 5. Jalur JAX: `.fit_jax_area()` dan backend NumPyro

File: `R/hb_area_jax.R`, `R/python_env.R`, `inst/python/hb_area_numpyro.py`.

``` mermaid
flowchart TD
  A[".fit_jax_area()"] --> B["indeks (mulai 0), X_mat, y_fit<br/>spatial ≠ sar → .icar_spectral(W): faktor skala + basis eigen"]
  B --> C["run_args: family, spatial ('generic1' → 'leroux'), temporal,<br/>st_interaction, W_adj / W_sar, vardir, trials, exposure"]
  C --> D["extbeta → households, prior lambda<br/>zib → zi_X<br/>var_x → .me_jax_args()"]
  D --> E{"family dua tahap?"}
  E -->|"nbinomial + vardir"| E1["tahap 1 .run_numpyro() → .nb_size_from_vardir()"]
  E -->|"beta + vardir"| E2["tahap 1 .run_numpyro() → .beta_phi_from_vardir()"]
  E -->|tidak| F
  E1 --> F[".run_numpyro()  (estimasi akhir)"]
  E2 --> F
  F --> G["df_hb dari rata-rata / SD / kuantil posterior<br/>.hb_aux_columns(), .hb_model_label()<br/>.me_rename / .zib_estcoef"]
  G --> H{"self-benchmark?"}
  H -->|posterior| H1[".benchmark_adjust() pada tarikan → hitung ulang df_hb"]
  H -->|wfq| H2["kembalikan y asli"]
  H1 --> I[".compute_benchmark_summary()"]
  H2 --> I
  H -->|tidak| J
  I --> J["keep_draws → out$draws<br/>.mcmc_fields(run); geometri sf<br/>class fastsae_hb_area"]
```

`.run_numpyro()` dipakai bersama oleh ketiga fungsi HB (`.fit_jax_area`, `.fit_jax_unit`, `.fit_jax_twofold`):

``` mermaid
sequenceDiagram
  participant R as .run_numpyro (R)
  participant Env as python_env.R
  participant Py as hb_area_numpyro.py
  R->>R: set JAX_PLATFORMS dari engine$device (dipulihkan saat keluar)
  R->>R: .jax_fixed_sd_sites(engine$fixed_sd)
  R->>Env: .get_numpyro_backend(device)
  Env->>Env: check_numpyro_available(), jika gagal abort → setup_numpyro_env()
  Env->>Py: reticulate::import_from_path("hb_area_numpyro")
  R->>Py: fit_numpyro_hb(X, ..., warmup, samples, chains, priors, fixed_sd)
  Py->>Py: bangun model() → NUTS → MCMC.run
  Py->>Py: diagnostik (rank R-hat, ESS, E-BFMI, divergensi), WAIC/DIC
  Py-->>R: dict (rata-rata, SD, CI, hb_draws, beta_*, hiperparameter, diagnostik)
  R->>R: .warn_device_fallback(); estcoef; .mcmc_summary(); .warn_mcmc()
```

Di dalam `fit_numpyro_hb()` (satu fungsi untuk model area, unit dan dua tingkat; efek subarea tersarang dipakai bila `subarea_idx` diberikan):

1.  Persiapan input: mask domain yang hilang; `y` Gaussian distandardisasi (dikembalikan ke skala asli setelah sampling); basis ICAR/Leroux dari vektor eigen yang dikirim R; operator SAR; kolom galat pengukuran; `nb_size`, `beta_phi`, input extbeta dan zib yang diketahui.
2.  Prior default (`priors = "inla"` memakai SD half-normal yang sama dengan `inla_engine()`).
3.  `model()`: koefisien (normal atau horseshoe) → nilai benar kovariat bergalat pengukuran → efek spasial/domain → efek temporal → interaksi ruang-waktu → efek subarea → likelihood per family.
4.  NUTS/MCMC (Metal punya jalur sekuensial dan monkey patch sendiri).
5.  Pengolahan akhir: diagnostik, ringkasan posterior, benchmark di dalam model (tidak dipakai R: `benchmark = FALSE`), agregasi area untuk model dua tingkat, prediktor linear, hiperparameter, log-likelihood per titik → WAIC/DIC, tambahan per family (`p0`/`p1` extbeta, `pi` zib).

### Menyiapkan lingkungan Python: `setup_numpyro_env()`

`setup_numpyro_env()` hanya menyiapkan lingkungan Python dan tidak dipanggil saat estimasi; saat estimasi yang dipakai adalah pengecekan ringan `check_numpyro_available()` (lewat `.get_numpyro_backend()`). `setup_numpyro_env(check_only = TRUE)` hanya menjalankan pengecekan itu.

``` mermaid
flowchart TD
  A["setup_numpyro_env(envname, method, device)"] --> B["reticulate terpasang dan versi >= 1.31?<br/>method 'auto' → 'virtualenv'"]
  B --> C[".numpyro_platform(): sysname, machine, ada nvidia-smi"]
  C --> D[".resolve_numpyro_device()<br/>auto → cuda hanya di Linux + NVIDIA, selain itu cpu<br/>(pesan bila Windows + NVIDIA: pakai WSL2)<br/>cuda di luar Linux / metal di luar macOS → abort"]
  D --> E[".numpyro_pkgs(): pin paket per device dan platform"]
  E --> F{"env sudah ada?"}
  F -->|ya| G[".check_env_python(): Python env harus 3.10–3.13<br/>jika tidak → abort + perintah virtualenv_remove / conda_remove"]
  F -->|"tidak, virtualenv"| H["virtualenv_starter('>=3.10,<3.14')<br/>NULL → abort, sarankan install_python('3.12')"]
  F -->|"tidak, conda"| H2["conda_create(python_version = '3.12')"]
  G --> I["pip install (virtualenv_install / conda_install pip = TRUE)<br/>gagal → abort dengan versi Python + platform, error asli sebagai parent"]
  H --> I
  H2 --> I
  I --> J["use_virtualenv / use_condaenv (required = TRUE)<br/>gagal (Python sudah aktif) → peringatan 'Restart R', tetap TRUE"]
```

Pin paket di `.numpyro_pkgs()` (selalu ditambah `numpy`, `scipy`, `numpyro==0.19.0`):

| Device / platform | Paket JAX |
|----|----|
| `cpu` (Linux, Windows, macOS arm64) | `jax==0.5.0`, `jaxlib==0.5.0` |
| `cpu` di Mac Intel (Darwin x86_64) | `jax==0.4.34`, `jaxlib==0.4.34` (jaxlib 0.5.0 tidak punya wheel macOS x86_64) |
| `cuda` (hanya Linux) | `jax[cuda12]==0.5.0` |
| `metal` (hanya macOS) | `jax==0.4.34`, `jaxlib==0.4.34`, `jax-metal==0.1.1` |

Rentang Python ada di konstanta `.numpyro_python_range` (`">=3.10,<3.14"`) dan harus sejalan dengan wheel `jaxlib` yang dipin, dengan `SystemRequirements` di `DESCRIPTION`, dan dengan job JAX di `R-CMD-check.yaml`. `.python_version()` membaca versi lewat `python -EV` dan mengembalikan `NA` bila gagal.

## 6. Engine

File: `R/engine.R`.

- `inla_engine(...)` mengembalikan list `name = "inla"`, `strategy`, `link`, `scale_model`, `prior_prec`, `prior_phi`, `prior_rho`, `prior_prec_time`, `prior_rho_time`, `prior_prec_subarea`, `draws`, `seed`, `inla_args`, dengan class `c("fastsae_engine_inla", "fastsae_engine")`. Argumen bernama tambahan masuk ke `inla_args` dan diteruskan ke `INLA::inla()`.
- `jax_engine(...)` mengembalikan `name = "jax"` dengan `warmup`, `samples`, `chains`, `device`, `seed`, `prior_beta` (normal/horseshoe), `priors` (inla/weakly_informative), `robust`, `keep_draws`, `progress`, `target_accept`, `fixed_sd`, class `c("fastsae_engine_jax", "fastsae_engine")`.

``` mermaid
flowchart LR
  A["argumen engine<br/>('inla', 'jax', atau objek engine)"] --> B[".resolve_inla_engine(engine, fun, defaults, used)"]
  B --> D[".as_hb_engine()<br/>string → inla_engine() / jax_engine(); 'laplace' → abort"]
  D --> E{"name == 'inla'?"}
  E -->|tidak| F["kembalikan engine JAX"]
  E -->|ya| G["peringatan untuk field yang tidak dipakai model<br/>isi field NULL dari defaults<br/>(mis. prior_prec = .default_prior_prec())"]
```

Prior default: `.default_prior_prec()` → `.half_normal_prec(.prior_sd_scale(y))` untuk Gaussian (skala = sd dari y), half-normal(1) pada skala link untuk family lain. Pilihan yang sama ditulis juga di backend Python; ubah keduanya bersamaan (`vignettes/hb-priors.Rmd` mendokumentasikannya).

## 7. `hb_unit()` dan `hb_twofold()`

### `hb_unit()` (R/hb_unit.R, R/hb_unit_jax.R)

``` mermaid
flowchart TD
  A["hb_unit(formula, data, Xpop, ...)"] --> B["1. cek dependensi, .resolve_inla_engine()"]
  B --> C["2-3. validasi; sampel unit → y, X, domain"]
  C --> D["4. matriks desain sampel dan rata-rata populasi per kolom desain (.unit_design, .check_xpop_na)<br/>dari popnmean_xpop, Xpop tingkat unit (dirata-ratakan), atau Xpop tingkat domain; domain tak tersampel"]
  D --> E["5. pembobot spasial (.convert_spatial_weights)"]
  E --> F["6. data: baris sampel + satu baris prediksi per domain (y = NA)<br/>populasi terhingga: prediksi pada rata-rata bagian non-sampel"]
  F --> G{"engine"}
  G -->|jax| H[".fit_jax_unit() → .run_numpyro()<br/>tarikan rata-rata domain; suku populasi terhingga ditarik per tarikan"]
  G -->|inla| I["7-8. formula INLA; nilai awal REML (.hb_unit_reml_start → .bhf_fit)<br/>mode classic untuk Gaussian; INLA::inla()"]
  I --> J["9-13. prediksi domain, FPC, efek acak,<br/>koefisien, hiperparameter, df_hb, kecocokan model"]
  H --> K["class fastsae_hb_unit"]
  J --> K
```

### `hb_twofold()` (R/hb_twofold.R, R/hb_twofold_jax.R)

Model subarea Torabi dan Rao (2014): efek area `v_i` ditambah efek subarea `u_ij`. Langkah: identitas (area, subarea) → respons dan matriks desain → cek family (`.binomial_cases`, `.check_vardir`) → pembobot spasial untuk efek area → JAX (`.fit_jax_twofold`) atau INLA (suku area + suku subarea iid; agregat area Gaussian lewat kombinasi linear INLA, family lain lewat `.inla_predictor_draws`) → tabel subarea → agregasi area dengan `.twofold_weights()` / `.twofold_area_table()` → koefisien, hiperparameter, kecocokan model. Backend menamai variansnya `sigma2_u` (area) dan `sigma2_subarea`; R melaporkannya sebagai `sigma2_v` dan `sigma2_u`.

## 8. Model EBLUP

| Fungsi | Langkah di R | Core C++ (src/) | Pilihan `mse_type` |
|----|----|----|----|
| `eblup_fh` | `.check_area_inputs` → persiapan self-benchmark → `.eblup_core` → transformasi balik log di R (`exp(mu + g1/2)`, MSE metode delta) | `eblup_fh.cpp` | `analytical`, `none` (`.drop_mse`) |
| `eblup_sfh` | `.check_proxmat` (atau `create_weights` dari sf) → `.seblup_core` | `eblup_sfh_core.cpp`, `sar_engine.h` | `analytical`, `pbmse` (`.seblup_pbmse`, `eblup_sfh_pbmse.cpp`), `npbmse` (`.seblup_npbmse`, `eblup_sfh_npbmse.cpp`), `none` |
| `eblup_stfh` | panel diurutkan domain-dulu → `.eblup_stfh_core` | `eblup_stfh_core.cpp`, `eblup_stfh_pbmse.cpp` | `analytical` (g1+g2+2g3−g4), `bootstrap` (`.pbmse_stfh`), `none` |
| `eblup_twofold` | `.twofold_weights` → `.eblup_twofold_core` | `eblup_twofold.cpp` | `analytical`, `bootstrap`, `none` |
| `eblup_bhf` | `.bhf_data` (sampel, `.unit_design` bersama `hb_unit`, ukuran populasi; domain tersampel lebih dulu) → `.bhf_fit` (REML/ML, `.bhf_fit_cpp`) → `.bhf_upred` → `.eblup_bhf_cpp` | `eblup_bhf_core.cpp`, `eblup_unit.cpp` | `bootstrap` (default; `.pbmse_unit` di R, replikasi di `.pbmse_bhf_cpp`), `none` |

Pola umum:

``` mermaid
flowchart LR
  A["eblup_*()"] --> B["parse formula, vardir, domain<br/>.get_variable, .check_area_inputs, .check_covariates_na"]
  B --> C[".setup_self_benchmark() (opsional, WFQ)"]
  C --> D["core C++: Fisher scoring REML/ML + MSE"]
  D --> E[".warn_no_convergence, .inform_zero_variance"]
  E --> F["metadata: model, formula, call, data<br/>df_eblup dengan domain di kolom pertama<br/>.compute_benchmark_summary()"]
  F --> G["class 'fastsae'"]
```

`R/RcppExports.R` dan `src/RcppExports.cpp` dibuat oleh `Rcpp::compileAttributes()`.

## 9. Fungsi pasca-estimasi

| Fungsi | File | Membaca | Fungsi internal utama |
|----|----|----|----|
| `print`, `summary`, `coef`, `fitted`, `residuals`, `plot` | `R/methods.R` | `.sae_table`, `estcoef` | `.model_type_label`, `.convergence_detail`, `.bench_label`, `.print_measurement_error`; `plot` → `autoplot` (peta hanya lewat `map_sae`) |
| `autoplot` | `R/autoplot.R` | `.sae_table` | `.autoplot_estimates/_mse/_rse/_scatter_single/_mcmc/_divergence`; `autoplot.list` untuk beberapa model |
| `map_sae` | `R/map_sae.R` | `.sae_table` + `sf` | `.extract_model_data_for_map` → `.match_spatial_keys` → `.merge_model_with_sf` → `.generate_sae_map`; satu model, atau hasil `benchmark_sae` lewat `map_sae.default` (estimasi `benchmarked`, `rse_benchmarked`) |
| `benchmark_sae` | `R/benchmark.R` | estimasi, MSE | `.benchmark_worker`; `.mse_operator` (matriks MSE penuh, tarikan INLA untuk HB); kolom `mse_benchmarked` dan `rse_benchmarked` |
| `diagnose` | `R/diagnose.R` | estimasi, estimasi langsung, `fit` | PIT teracak (`.randomized_pit`, `.mixed_predictive` untuk INLA), kalibrasi Brown dkk.; `print` memanggil `spatial_test` |
| `step_sae` | `R/step_sae.R` | `object$call` | mengevaluasi ulang call dengan setiap formula kandidat; `.sae_criterion` (EBLUP: AIC/BIC/KIC; HB: LCPO/WAIC/DIC) |
| `add_reliability_flags` | `R/reliability.R` | `.sae_table` | `.reliability_tier` (tingkat keandalan RSE BPS 25%/50%); untuk hasil `benchmark_sae` memakai `benchmarked` dan `mse_benchmarked` |

## 10. Fungsi bantu input dan data

| Fungsi | File | Catatan |
|----|----|----|
| `create_weights` | `R/create_weights.R` | poligon `sf` → pembobot persinggungan (queen/rook), knn, jarak; style hanya `W` dan `B`; koordinat lon/lat → jarak great-circle (`.gc_dist_rows`, rumus spdep); blok baris untuk memori (`.row_blocks`, `.dist_rows`) |
| `spatial_test` | `R/spatial_test.R` | uji rasio likelihood rho = 0 antara `eblup_fh` dan `eblup_sfh` (ML), bootstrap parametrik opsional (`B`), dampak pada estimasi, Moran's I residual FH terstandar (`.moran_test`); `vardir` wajib |
| `gvf_smooth` | `R/gvf.R` | generalized variance function untuk `vardir` |
| `effective_trials` | `R/effective_trials.R` | ukuran sampel efektif `n_d / deff_d` untuk model binomial |
| `sim_area_data`, `sim_series_data` | `R/sim_area_data.R`, `R/sim_series_data.R` | simulator; memakai `sim_spatial_weights` (internal) dan `.local_seed` |
| `setup_numpyro_env` | `R/python_env.R` | sisi Python dari `jax_engine()`; alurnya di bagian 5 |

## 11. Fungsi internal bersama

`R/utils.R` (dimuat pertama, lihat `Collate`):

- Input: `.get_variable`, `.check_design`, `.check_covariates_na`, `.check_vardir`, `.check_positive`, `.check_area_inputs`, `.check_unique_domain`, `.check_proxmat`, `.check_no_offset` (dipakai semua fungsi model, `spatial_test` dan `step_sae`), `.check_xpop_na`, `.check_thresholds`.
- Benchmarking: `.match_benchmark_target` (nama target dicocokkan dengan grup; dipakai juga oleh `benchmark_sae`), `.setup_self_benchmark`, `.benchmark_adjust`, `.benchmark_type_for_family` (gaussian → difference; binomial/beta/extbeta/zib → logit; count dan gamma → ratio), `.compute_benchmark_summary`.
- Hasil: `.sae_table`, `.sae_est_col`, `.reliability_tier`, `.row_labels`, `.drop_mse`.
- Lain-lain: `.with_seed`, `.local_seed`, `.warn_no_convergence`, `.inform_zero_variance`.
- `%||%` ada di `R/methods.R`.

`R/inla_utils.R`:

- Persiapan: `.check_inla_installed`, `.has_sn`, `.convert_spatial_weights`, `.graph_components`, `.st_generic0`, `.n_hyper_st`.
- Link dan family: `.inla_links`, `.check_inla_link`, `.inla_link`, `.inla_inv_link`, `.inla_binomial_family`, `.binomial_cases`, `.binomial_non_integer`, `.is_whole`.
- Hasil: `.extract_inla_results`, `.post_mean_variance`, `.inla_convergence`, `.hb_model_label`, `.hb_aux_columns`, `.direct_on_hb_scale`.
- Tarikan: `.inla_draws`, `.inla_predictor_draws`, `.posterior_benchmark`.
- Galat pengukuran: `.me_inla_terms`, `.me_beta_prior`, `.me_jitter_ties`, `.me_initial_beta`, `.me_inla_summary`, `.me_x_mode`.

`R/hb_scale.R` (argumen `scale` ketiga model HB):

- `.hb_scaling()` (skala y dan kolom desain; semua 1 bila `scale = FALSE`), `.inla_design()`, `.inla_fixed_str()`.
- Prior pengguna tetap dalam satuan data dan dikonversi oleh `.scale_prec_prior()` (`prior_prec*`, `control.family`) dan `.scale_control_fixed()`; argumen INLA yang merujuk model asli ditolak oleh `.check_scaled_inla_args()`.
- `.scale_inla_args()` sebelum dan `.unscale_inla_fit()` sesudah `INLA::inla()`. `fit$misc`, `.args`, dan `mode` tetap pada skala model, jadi tarikan prediktor harus lewat `.inla_eta(smp, n, scaling$y)`.
- JAX: `.jax_x_scale()` mengirim `x_scale` / `zi_scale`; `standardisation()` dan `unstandardise()` di Python.

`R/engine.R`: konstruktor engine, `.resolve_inla_engine`, prior (`.prior_sd_scale`, `.half_normal_prec`, `.half_normal_size`, `.default_prior_prec`), cek argumen (`.check_flag`, `.check_count`, `.check_fixed_sd`).

## 12. Test per modul

| Modul | File test (`tests/testthat/`) |
|----|----|
| `hb_area` (INLA) | `test_hb_area.R`, `test_hb_area_sar.R`, `test_hb_temporal.R`, `test_hb_area_me.R`, `test_hb_priors.R`, `test_hb_validation.R` |
| `hb_area` (JAX) | `test_hb_area_engine.R`, `test_mcmc_diagnostics.R` |
| `setup_numpyro_env` | `test_python_env.R` (reticulate di-mock, tidak memasang apa pun), `test_sim_data.R` (`check_only`) |
| `hb_unit` | `test_hb_unit.R`, `test_hb_unit_engine.R` |
| `hb_twofold` | `test_hb_twofold.R`, `test_hb_twofold_engine.R` |
| Argumen `scale` (satuan data) | `test_hb_scale.R` (INLA), `test_hb_scale_engine.R` (JAX) |
| EBLUP | `test_eblup_fh.R`, `test_log_fh.R`, `test_eblup_sfh.R`, `test_pbmse_sfh.R`, `test_npbmse_sfh.R`, `test_eblup_stfh.R`, `test_stfh_analytical_mse.R`, `test_pbmse_stfh.R`, `test-eblup_stfh_unsampled.R`, `test_eblup_twofold.R`, `test_eblup_twofold_area.R`, `test_eblup_bhf.R` |
| Benchmarking | `test_self_benchmark.R`, `test_benchmark.R`, `test_benchmark_hierarchical.R` |
| Pasca-estimasi | `test_methods.R`, `test_plot.R`, `test_map_sae.R`, `test_diagnose.R`, `test_step_sae.R`, `test_reliability.R` |
| Fungsi bantu | `test_utils.R`, `test_input_checks.R`, `test_create_weights.R`, `test_spatial_test.R`, `test_gvf.R`, `test_effective_trials.R`, `test_sim_data.R`, `test_sim_series.R`, `test_coverage_gaps.R` |
| Vignette | `test_vignettes.R` (syarat `eval` di `hb-area-inla.Rmd`) |

Helper: `helper-inla.R` (`skip_if_no_inla()`: test INLA di-skip juga di CRAN, karena beberapa mesin CRAN punya INLA; `skip_if_not_installed("INLA")` hanya untuk beberapa test cepat yang tetap berjalan di sana), `helper-simulate_safe_sfh.R` (data SFH tanpa rho di batas ruang parameter), `helper-car-weights.R`, `helper-loglik.R`, `helper-mcmc.R`, `helper-measurement-error.R`, `helper-stfh-dense.R`, `helper-mse-matrix.R` (`.mse_matrix()`: matriks MSE padat dari `.mse_operator()`, hanya untuk test).

CI: `.github/workflows/R-CMD-check.yaml` (release, devel, oldrel-1, ditambah job JAX yang memasang NumPyro hanya untuk file test yang cocok dengan `engine|mcmc`), `test-coverage.yaml`, `pkgdown.yaml`. Test JAX di file lain di-skip di CI.

## 13. Checklist perubahan

**Fungsi atau file baru yang diekspor**

- [ ] `R/<file>.R` ditambahkan ke `Collate:` di `DESCRIPTION` (urutan penting).
- [ ] `export()` / `S3method()` ditambahkan manual ke `NAMESPACE`.
- [ ] `devtools::document()`; dicantumkan di bagian `reference:` pada `_pkgdown.yml`.
- [ ] Test untuk setiap cabang baru (coverage hampir 100%).
- [ ] `NEWS.md`.

**Family baru untuk `hb_area()`**

- [ ] Pilihan `family` di `hb_area()` (signature dan `match.arg`).
- [ ] Cek input di `hb_area()` (bagian 3); batasan engine bila salah satu engine tidak mendukungnya.
- [ ] INLA: nama family dan `control.family` di `.fit_inla_area()`; `.inla_links()`; `.inla_inv_link()` / `.inla_link()`.
- [ ] JAX: likelihood di `model()`, pemulihan prediktor linear, log-likelihood per titik dan tambahan lain di `fit_numpyro_hb()`; `.check_jax_model()` bila dibatasi.
- [ ] `.benchmark_type_for_family()`, `.hb_aux_columns()`, `.direct_on_hb_scale()`, `.hb_model_label()`.
- [ ] `diagnose()` (`.is_count_family`, tarikan prediktif), `hb_twofold()` / `hb_unit()` bila family itu juga perlu ada di sana.
- [ ] Dokumentasi: `@param family`, `vignettes/hb-area-*.Rmd` dan salinan bahasa Indonesianya di `vignettes/articles/id/`.

**Struktur spasial atau temporal baru**

- [ ] Pilihan dan abort kombinasi yang tidak cocok di `hb_area()`.
- [ ] `.convert_spatial_weights()` bila perlu bentuk graf lain.
- [ ] Suku INLA di `.fit_inla_area()` (bagian 1–2), `.n_hyper_st()`.
- [ ] JAX: pemetaan argumen di `.fit_jax_area()`, efeknya di `model()`, atau abort di `.check_jax_model()`.
- [ ] Ekstraksi hiperparameter di `.extract_inla_results()` dan ringkasan Python.

**Opsi engine baru**

- [ ] Argumen dan validasinya di `inla_engine()` / `jax_engine()`; `print.fastsae_engine`.
- [ ] INLA: tambahkan ke `used =` di setiap panggilan `.resolve_inla_engine()` yang membacanya.
- [ ] JAX: teruskan di `.run_numpyro()` dan terima di `fit_numpyro_hb()`.

**Perubahan backend Python**

- [ ] Pertahankan key dict yang dibaca `.run_numpyro()`, `.mcmc_summary()` dan worker `.fit_jax_*`.
- [ ] Pin versi di `.numpyro_pkgs()`, rentang `.numpyro_python_range`, `SystemRequirements` di `DESCRIPTION`, dan job JAX pada `R-CMD-check.yaml`; cek wheel di PyPI untuk setiap kombinasi Python × platform; perbarui `test_python_env.R`.
- [ ] Jalankan test `engine|mcmc` secara lokal dengan NumPyro terpasang.

**Perubahan estimator (EBLUP atau HB)**

- [ ] Kesesuaian dengan `sae` / `emdi` / posterior eksak / Stan / `tipsae` tetap terjaga (test membandingkannya; `benchmarks/validation/`).
- [ ] Perbedaan yang disengaja dan terdokumentasi di `NEWS.md` serta file Rd tetap benar.
- [ ] Jalankan ulang benchmark dengan build terpasang (`R CMD INSTALL . --preclean`) sebelum `benchmarks/update_benchmark_docs.R`.

## 14. Fungsi internal yang tidak dipakai atau hanya dipakai test

Dicek dengan graf panggilan di bawah dan `grep` pada `R/` serta `tests/`:

- Tidak ada lagi. `.require_inla_engine()` (tidak dipanggil di mana pun) dan method C++ `SarEngine::is_sparse()`, `Umul()` dan `Urow()` sudah dihapus; `.mse_matrix()` dipindah dari `R/benchmark.R` ke `tests/testthat/helper-mse-matrix.R`.
- Sebelum menambah fungsi internal baru, pastikan ada pemanggilnya di `R/` (bukan hanya di test); cek ulang dengan skrip di bawah.

## Membuat ulang graf panggilan {#membuat-ulang-graf-panggilan}

``` r
# Mencetak "fungsi [file] *EXPORT* -> fungsi internal yang dipanggil" untuk setiap fungsi di R/
files <- list.files("R", full.names = TRUE)
defs <- list()
for (f in files) for (e in parse(f, keep.source = FALSE)) {
  if (is.call(e) && is.name(e[[1]]) && as.character(e[[1]]) %in% c("<-", "=") &&
      is.call(e[[3]]) && identical(e[[3]][[1]], as.name("function"))) {
    defs[[deparse(e[[2]])]] <- list(file = basename(f), body = e[[3]])
  }
}
walk <- function(x) {
  if (is.name(x)) return(intersect(as.character(x), names(defs)))
  if (!is.call(x)) return(character())
  fn <- x[[1]]
  c(if (is.name(fn)) as.character(fn), unlist(lapply(as.list(x)[-1], function(a) if (!missing(a)) walk(a))),
    if (is.call(fn)) walk(fn))
}
exports <- sub("^export\\((.*)\\)$", "\\1", grep("^export\\(", readLines("NAMESPACE"), value = TRUE))
for (nm in names(defs)) {
  callees <- sort(unique(intersect(walk(defs[[nm]]$body), setdiff(names(defs), nm))))
  cat(sprintf("%s [%s]%s -> %s\n", nm, defs[[nm]]$file,
              if (nm %in% exports) " *EXPORT*" else "", paste(callees, collapse = ", ")))
}
```

Panggilan lewat `do.call()` dengan objek fungsi, `eval()` dari call yang disimpan (`step_sae()`), dan backend Python tidak terlihat oleh penelusuran statis ini.
