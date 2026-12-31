# Estimasi Area Kecil Bayesian Tingkat Area dengan INLA

## Pendahuluan

Model Estimasi Area Kecil (SAE) klasik, seperti model Fay-Herriot
(1979), umumnya mengasumsikan bahwa estimator survei langsung
berdistribusi Gaussian dengan varians galat sampling yang diketahui.
Padahal, dalam statistik resmi sehari-hari, banyak indikator yang tidak
berdistribusi Gaussian:

- **Tingkat kemiskinan, tingkat pengangguran, dan rasio prevalensi**:
  nilainya selalu berada dalam selang terbuka $`(0, 1)`$.
- **Jumlah kasus penyakit, kejadian kriminal, dan peristiwa langka**:
  cacahan diskret yang mengikuti Poisson atau Binomial Negatif (bila
  terjadi overdispersi), dengan paparan berupa jumlah penduduk.
- **Agregat biner hasil survei**: proporsi yang dihitung dari ukuran
  sampel kecil (percobaan Binomial).
- **Pengeluaran ekonomi yang menceng**: respons kontinu yang selalu
  positif (Gamma).

Selain itu, bila data dikumpulkan di berbagai wilayah geografis dan
diulang dari waktu ke waktu (survei panel atau longitudinal), responsnya
menunjukkan ketergantungan spasial sekaligus autokorelasi temporal.

Paket **fastsae** menyediakan
[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md),
kerangka Bayesian hierarkis terpadu yang ditenagai **INLA** (*Integrated
Nested Laplace Approximations*). INLA memberikan aproksimasi
deterministik yang cepat untuk distribusi marginal posterior, tanpa
rantai, *warm-up*, dan penyetelan seperti pada *Markov chain Monte
Carlo* (MCMC). Dibandingkan dengan Stan yang dijalankan panjang dengan
model dan prior yang sama, rata-rata dan simpangan baku posteriornya
sangat berdekatan (lihat bagian *Engines* di
[`?hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)).

------------------------------------------------------------------------

## Keluarga Distribusi yang Didukung

[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
mendukung 6 distribusi peluang untuk respons langsung:

| Keluarga | Kegunaan umum dalam SAE | Masukan sampling yang diperlukan | Parameter skala model |
|:---|:---|:---|:---|
| **`"gaussian"`** | Indikator kontinu (misalnya rata-rata pendapatan, rata-rata lama sekolah) | `vardir` (varians sampling $`D_d`$) | Kebalikan varians sampling, $`\text{scale} = 1/D_d`$ |
| **`"beta"`** | Tingkat dan proporsi yang nilainya selalu dalam $`(0, 1)`$ | `vardir` atau `trials` | Presisi $`\phi_d = \hat\mu_d(1 - \hat\mu_d)/V_d - 1`$ dari estimasi tahap pertama (Janicki, 2020), atau $`n_d - 1`$ dari `trials` |
| **`"poisson"`** | Cacahan dan tingkat kejadian langka | `exposure` (cacahan harapan / *offset* jumlah penduduk) | *Offset* pada link log, $`\log(E_d)`$ |
| **`"nbinomial"`** | Cacahan yang overdispersi dan kejadian yang mengelompok | `exposure`; `vardir` bersifat opsional | *Offset* pada link log; ukuran $`\hat\mu_d^2/(V_d - \hat\mu_d)`$ dari estimasi tahap pertama bila `vardir` diberikan |
| **`"binomial"`** | Proporsi biner teragregasi | `trials` (ukuran sampel domain $`n_d`$, atau ukuran sampel efektif $`n_d/\mathrm{deff}_d`$ untuk proporsi berbobot survei; tidak dibulatkan) | Banyaknya percobaan per domain |
| **`"gamma"`** | Indikator positif yang menceng ke kanan (misalnya pengeluaran) | `vardir` | Presisi (*shape*) $`y_d^2/V_d`$ |

------------------------------------------------------------------------

## Formulasi Matematis

Model Bayesian hierarkis yang mendasari
[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
memperluas kerangka Fay-Herriot klasik agar dapat menangani respons
non-Gaussian dan efek acak yang terstruktur. Model ini terdiri atas tiga
tingkat.

### Tingkat 1: Model Sampling (Likelihood)

Untuk domain $`d`$ dengan estimator langsung $`y_d`$ dan varians
sampling yang diketahui $`D_d`$:

``` math
\pi(y_d \mid \eta_d) = \text{ExpFamily}(y_d \mid \eta_d, D_d)
```

Fungsi link menghubungkan prediktor linear $`\eta_d`$ dengan rata-rata
$`\mu_d = E(y_d)`$:

| Keluarga | Fungsi link | Prediktor linear |
|:---|:---|:---|
| Gaussian | Identitas: $`\eta_d = \mu_d`$ | $`\eta_d = x_d^\top \beta + u_d`$ |
| Beta | Logit: $`\eta_d = \log(\mu_d / (1-\mu_d))`$ | $`\eta_d = x_d^\top \beta + u_d`$ |
| Poisson | Log: $`\eta_d = \log(\mu_d)`$ | $`\eta_d = x_d^\top \beta + u_d + \log(E_d)`$ |
| Binomial | Logit: $`\eta_d = \log(\mu_d / (1-\mu_d))`$ | $`\eta_d = x_d^\top \beta + u_d`$ |
| Binomial Negatif | Log: $`\eta_d = \log(\mu_d)`$ | $`\eta_d = x_d^\top \beta + u_d + \log(E_d)`$ |
| Gamma | Log: $`\eta_d = \log(\mu_d)`$ | $`\eta_d = x_d^\top \beta + u_d`$ |

### Tingkat 2: Prior untuk Efek Tetap

``` math
\beta_0 \propto 1, \qquad \beta_j \sim N(0, 1000), \quad j = 1, \ldots, p
```

*Intercept* memakai prior datar bawaan INLA, sedangkan koefisien lainnya
memakai prior normal dengan varians 1000, yang hampir datar, untuk
kovariat (dan respons Gaussian) yang dibagi dengan simpangan bakunya.
Dengan nilai bawaan `scale = TRUE`, hal ini dilakukan di dalam fungsi
dan hasilnya tetap dalam satuan data; lihat [artikel prior
bawaan](https://ridsonap.is-a.dev/fastsae/articles/id/hb-priors.md).

### Tingkat 3: Prior untuk Efek Acak

``` math
u \mid \sigma_u \sim N(0, \sigma_u^2 R^{-}), \qquad \sigma_u \sim \text{half-normal}(s)
```

Efek acak $`u = (u_1, \ldots, u_m)^\top`$ mengikuti medan acak Markov
Gaussian (*Gaussian Markov random field*) dengan rata-rata nol, dan
matriks strukturnya $`R`$ menyatakan ketergantungan spasial atau
temporal yang dipilih ($`R = I`$ untuk efek iid; selain itu Besag, BYM2,
RW1, dan seterusnya). Skala prior *half-normal* untuk simpangan bakunya
adalah $`s = \mathrm{sd}(y)`$, yaitu simpangan baku estimasi langsung,
untuk model Gaussian, dan $`s = 1`$ pada skala logit atau log untuk
keluarga lainnya. Hiperparameter lainnya (parameter pencampur BYM2,
autokorelasi, parameter dispersi) beserta alasan pemilihan nilai
bawaannya dijelaskan di [artikel prior
bawaan](https://ridsonap.is-a.dev/fastsae/articles/id/hb-priors.md);
semuanya dapat diganti melalui
[`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md).

### Aproksimasi INLA

Alih-alih penarikan sampel MCMC, INLA mengaproksimasi distribusi
marginal posterior dari hiperparameter $`\theta`$ dan dari medan laten
$`x = (\beta, u)`$ (Rue dkk., 2009):

``` math
\tilde{\pi}(\theta \mid y) \propto \left. \frac{\pi(x, \theta, y)}{\tilde{\pi}_G(x \mid \theta, y)} \right|_{x = x^*(\theta)}
```

dengan $`\tilde{\pi}_G`$ sebagai aproksimasi Gaussian bagi distribusi
bersyarat penuh dari $`x`$ dan $`x^*(\theta)`$ sebagai modusnya, serta

``` math
\tilde{\pi}(x_d \mid y) = \sum_k \tilde{\pi}(x_d \mid \theta_k, y) \, \tilde{\pi}(\theta_k \mid y) \, \Delta_k
```

dengan integral yang dihitung melalui **aproksimasi Laplace** dan
**integrasi numerik**. Ada tiga strategi komputasi yang dapat dipilih
melalui `hb_area(..., engine = inla_engine(strategy = ...))`; fungsi ini
juga menerima prior dan argumen
[`INLA::inla()`](https://rdrr.io/pkg/INLA/man/inla.html) lainnya:

- **`strategy = "gaussian"`**: paling cepat, paling cocok untuk masalah
  yang berperilaku baik;
- **`strategy = "laplace"`**: bawaan, keseimbangan yang baik antara
  akurasi dan kecepatan;
- **`strategy = "simplified.laplace"`**: Laplace yang sedikit lebih
  cepat, cocok untuk model besar.

Model yang sama dapat diestimasi dengan MCMC di CPU atau GPU melalui
`engine = jax_engine()` (NUTS NumPyro di atas JAX; lihat
[`?jax_engine`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)).
Hasil MCMC baru dapat dipakai bila rantainya sudah konvergen. Hasil
estimasi melaporkan R-hat ternormalisasi peringkat (*rank-normalized*)
dan ukuran sampel efektif (ESS) setiap parameter (Vehtari dkk., 2021)
serta E-BFMI setiap rantai (Betancourt, 2016). Peringatan akan muncul
bila R-hat paling sedikit 1,05, ESS kurang dari 100 per rantai, terjadi
transisi divergen, atau E-BFMI suatu rantai di bawah 0,3. Grafik *trace*
dan grafik peringkat memperlihatkan parameter mana yang bermasalah:

``` r

fit_jax <- hb_area(y ~ x1 + x2 + x3,
  data = mys, vardir = "vardir",
  engine = jax_engine(chains = 4, samples = 1000)
)
fit_jax$rhat_max # disarankan di bawah 1,01
fit_jax$ess_min # di atas 100 per rantai
fit_jax$ebfmi # satu nilai per rantai; di bawah 0,3 memicu peringatan
head(fit_jax$mcmc_diagnostics) # R-hat dan ESS setiap parameter
autoplot(fit_jax, type = "rank") # rantai di sekitar garis putus-putus: sudah tercampur baik
autoplot(fit_jax, type = "trace", pars = c("sigma2_u", "hb[5]"))
```

Banyaknya transisi divergen tercatat di `fit_jax$divergences`, dan
`fit_jax$divergent_draws` menandai tarikan mana yang divergen (iterasi x
rantai). `type = "divergence"` memplot tarikan dua parameter dengan
tarikan divergen berwarna merah (Gabry dkk., 2019). Secara bawaan,
grafik ini menampilkan area dengan R-hat terbesar terhadap logaritma
varians area, yaitu bentuk corong (*funnel*) yang khas pada model
hierarkis; parameter lain dapat dipilih dengan `pars` dan `log`.
Divergensi yang berkumpul di satu sudut, biasanya di tempat variansnya
kecil, menunjukkan bagian posterior yang tidak dapat diikuti oleh
*sampler*. `target_accept` yang lebih besar membuat langkahnya lebih
kecil, yang biasanya menghilangkan divergensi tersebut meskipun
penarikan sampel menjadi lebih lama:

``` r

fit_jax$divergences
autoplot(fit_jax, type = "divergence")
autoplot(fit_jax, type = "divergence", pars = c("x1", "sigma2_u"))

# bawaannya 0,85; nilai yang dipakai tersimpan di fit_jax2$fit$target_accept_prob
fit_jax2 <- hb_area(y ~ x1 + x2 + x3,
  data = mys, vardir = "vardir",
  engine = jax_engine(chains = 4, target_accept = 0.95)
)
fit_jax2$divergences
```

------------------------------------------------------------------------

## Struktur Spasial dan Spatio-Temporal

### Prior Spasial

1.  **BYM2 (`spatial = "bym2"`)**: model Besag-York-Mollié terskala
    (Riebler dkk., 2016) menguraikan efek acak area menjadi komponen
    spasial yang terstruktur dan komponen IID yang tidak terstruktur:
    ``` math
    u_d = \frac{1}{\sqrt{\tau_u}} \left( \sqrt{1 - \phi} \, v_d + \sqrt{\phi} \, u^*_d \right)
    ```
    dengan $`\phi \in [0, 1]`$ sebagai proporsi varians yang dijelaskan
    oleh struktur spasial, dengan prior *penalised complexity* (PC)
    $`P(\phi < 0{,}5) = 0{,}5`$ (Simpson dkk., 2017).
2.  **Besag ICAR (`spatial = "besag"`)**: model spasial *Intrinsic
    Conditional Autoregressive*.
3.  **BYM (`spatial = "bym"`)**: model Besag-York-Mollié klasik, yaitu
    efek iid dan efek Besag yang masing-masing memiliki variansnya
    sendiri.
4.  **Leroux (`spatial = "leroux"`, di INLA disebut `"generic1"`)**:
    presisi $`\sigma_u^{-2}\{(1 - \lambda) I + \lambda R\}`$, campuran
    struktur iid dan ICAR.
5.  **Efek area SAR (`spatial = "sar"`)**:
    $`u = (I - \rho W)^{-1}\varepsilon`$, yaitu efek acak model
    Fay-Herriot spasial pada
    [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md).

### Model Temporal

Bila data diamati secara longitudinal selama $`T \ge 2`$ periode,
tentukan argumen `time`:

- **`temporal = "rw1"`**: *random walk* orde pertama
  ($`\Delta t_\tau \sim N(0, \sigma_t^2)`$);
- **`temporal = "rw2"`**: *random walk* orde kedua untuk tren temporal
  nonlinear yang mulus;
- **`temporal = "ar1"`**: proses autoregresif orde pertama dengan
  autokorelasi $`|\rho_t| < 1`$;
- **`temporal = "iid"`**: efek acak waktu yang tidak terstruktur.

### Struktur Interaksi Ruang-Waktu (`st_interaction`)

- **`"none"` (aditif)**: efek utama spasial dan tren temporal yang
  terpisah:
  ``` math
  \eta_{dt} = x_{dt}^\top \beta + s_d + \gamma_t
  ```
- **`"domain-specific"`** (setara dengan `tipsae`): *random walk* /
  proses AR(1) khusus per domain dengan presisi yang sama:
  ``` math
  \eta_{dt} = x_{dt}^\top \beta + s_d + t_{d, t}, \quad t_{d, \cdot} \sim \text{RW1}(\sigma_t^2)
  ```
- **`"separable"`** (setara dengan `eblup_stfh` klasik): medan acak
  spasial yang berkembang dari waktu ke waktu dengan korelasi temporal
  AR(1).
- **`"type1"` hingga `"type4"`**: interaksi Knorr-Held (2000)
  $`\delta_{dt}`$ yang ditambahkan pada efek utama,
  $`\eta_{dt} = x_{dt}^\top \beta + s_d + \gamma_t + \delta_{dt}`$:
  - `"type1"`: $`\delta_{dt}`$ saling bebas (ruang tak terstruktur
    $`\times`$ waktu tak terstruktur);
  - `"type2"`: proses `temporal` yang saling bebas untuk setiap domain
    (ruang tak terstruktur $`\times`$ waktu terstruktur);
  - `"type3"`: medan ICAR yang saling bebas untuk setiap periode (ruang
    terstruktur $`\times`$ waktu tak terstruktur);
  - `"type4"`: medan ICAR yang berkembang mengikuti struktur `temporal`
    (ruang terstruktur $`\times`$ waktu terstruktur).

  `"type3"` dan `"type4"` memerlukan efek `spatial` yang terstruktur
  (`"bym2"`, `"bym"`, `"besag"`, atau `"leroux"`).

------------------------------------------------------------------------

## Studi Kasus: SAE Beta Spatio-Temporal untuk Kemiskinan di Emilia-Romagna

[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
diperagakan dengan data kemiskinan Italia `emilia` dari paket `tipsae`
(38 distrik kesehatan di Emilia-Romagna selama 5 tahun, $`N = 190`$).
Tujuannya adalah mengestimasi *Head Count Ratio* (`hcr`), yaitu proporsi
rumah tangga yang berada di bawah garis kemiskinan.

### 1. Memuat Data dan Menyusun Matriks Ketetanggaan Spasial

``` r

library(fastsae)
library(tipsae)
library(spdep)

data("emilia")
data("emilia_shp")

# Susun matriks ketetanggaan spasial biner W dari poligon distrik
nb <- poly2nb(emilia_shp)
W <- nb2mat(nb, style = "B", zero.policy = TRUE)
rownames(W) <- colnames(W) <- as.character(emilia_shp$NAME_DISTRICT)

head(emilia[, c("id", "year", "hcr", "vars", "x")])
#>                    id year    hcr         vars       x
#> 1 CASALECCHIO DI RENO 2014 0.0404 9.090478e-05 -0.2624
#> 2   CITTA' DI BOLOGNA 2014 0.0825 6.404001e-05 -0.0008
#> 3               IMOLA 2014 0.1033 3.120275e-04 -0.0522
#> 4         PIANURA EST 2014 0.0633 1.025764e-04 -0.4007
#> 5       PIANURA OVEST 2014 0.0625 1.562500e-04 -0.2277
#> 6      PORRETTA TERME 2014 0.1276 6.643609e-04 -0.4434
```

### 2. Mengestimasi Model Beta Spatio-Temporal

Proporsi kemiskinan dimodelkan dengan likelihood Beta, efek acak spasial
Besag ICAR, dinamika temporal RW(1) khusus per domain, dan varians
sampling `vars` yang diketahui:

``` r

fit_beta_st <- hb_area(
  formula = hcr ~ x,
  data = emilia,
  domain = "id",
  time = "year",
  vardir = "vars",
  family = "beta",
  spatial = "besag",
  temporal = "rw1",
  st_interaction = "domain-specific",
  W = W,
  print_result = FALSE
)

summary(fit_beta_st)
#> 
#> Variance Components:
#> sigma2_u: 0.074071 
#> sigma2_t (temporal): 0.008529 
#> 
#> Coefficients:
#>                    beta   std.error      zvalue      pvalue    ci_lower
#> (Intercept) -2.2696e+00  1.5370e-02 -1.4766e+02  0.0000e+00 -2.2998e+00
#> x            4.1692e-01  6.6161e-02  6.3015e+00  2.9473e-10  2.8686e-01
#>             ci_upper
#> (Intercept)  -2.2395
#> x             0.5465
#> 
#> Hyperparameters:
#>                                  mean        sd 0.025quant  0.5quant 0.975quant
#> Precision for ..domain_id..  15.25272  5.508621   7.224458  14.33825   28.60655
#> Precision for ..time_id..   136.59389 57.256153  60.484030 125.04348  281.20575
#>                                  mode
#> Precision for ..domain_id..  12.67085
#> Precision for ..time_id..   104.92129
#> 
#> Goodness of Fit:
#>                                                   DIC 
#>                                            -971.94511 
#>                                                    pD 
#>                                              60.69163 
#>                                                  WAIC 
#>                                            -979.78120 
#>                                                 pWAIC 
#>                                              42.46188 
#> Marginal_LogLik.log marginal-likelihood (integration) 
#>                                             431.75150 
#> 
#> HB Summary Statistics:
#>        hb           linear_pred           sd                mse           
#>  Min.   :0.04905   Min.   :-2.970   Min.   :0.004907   Min.   :2.408e-05  
#>  1st Qu.:0.08142   1st Qu.:-2.428   1st Qu.:0.007907   1st Qu.:6.253e-05  
#>  Median :0.09444   Median :-2.266   Median :0.009723   Median :9.454e-05  
#>  Mean   :0.09673   Mean   :-2.268   Mean   :0.009911   Mean   :1.057e-04  
#>  3rd Qu.:0.10925   3rd Qu.:-2.103   3rd Qu.:0.011574   3rd Qu.:1.339e-04  
#>  Max.   :0.15774   Max.   :-1.678   Max.   :0.018014   Max.   :3.245e-04  
#>       rse        
#>  Min.   : 6.545  
#>  1st Qu.: 9.167  
#>  Median :10.224  
#>  Mean   :10.312  
#>  3rd Qu.:11.594  
#>  Max.   :14.895
```

### 3. Memeriksa Prediksi Posterior dan Ketidakpastiannya

Objek hasil berisi prediksi untuk setiap pasangan domain-periode,
simpangan baku posterior, dan selang kredibel 95%:

``` r

head(fit_beta_st$df_hb[, c("domain", "time", "y", "hb", "sd", "rse", "ci_lower", "ci_upper")])
#>                domain time      y         hb          sd       rse   ci_lower
#> 1 CASALECCHIO DI RENO 2014 0.0404 0.05102823 0.005596853 10.968150 0.04062430
#> 2   CITTA' DI BOLOGNA 2014 0.0825 0.08182495 0.006281354  7.676575 0.07003561
#> 3               IMOLA 2014 0.1033 0.09310385 0.010890472 11.697124 0.07366718
#> 4         PIANURA EST 2014 0.0633 0.06365558 0.006408113 10.066852 0.05185443
#> 5       PIANURA OVEST 2014 0.0625 0.06937249 0.007927321 11.427183 0.05493781
#> 6      PORRETTA TERME 2014 0.1276 0.09446576 0.014070655 14.894978 0.06968679
#>     ci_upper
#> 1 0.06256395
#> 2 0.09467501
#> 3 0.11635703
#> 4 0.07700998
#> 5 0.08602893
#> 6 0.12479133
```

------------------------------------------------------------------------

## Perbandingan dan Validasi terhadap `tipsae` (MCMC Stan)

Pada
`tipsae::fit_sae(..., spatial_error = TRUE, temporal_error = TRUE)`,
model diestimasi dengan *Hamiltonian Monte Carlo* (HMC) di Stan.
[`fastsae::hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
mengestimasi model dengan struktur yang sama melalui INLA; prior kedua
paket berbeda.

| Karakteristik | [`tipsae::fit_sae`](https://rdrr.io/pkg/tipsae/man/fit_sae.html) (MCMC Stan) | [`fastsae::hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md) (INLA) |
|:---|:---|:---|
| **Model** | Beta, Besag ICAR + RW(1) khusus per domain | `spatial = "besag"`, `temporal = "rw1"`, `st_interaction = "domain-specific"` |
| **Estimasi** | MCMC (NUTS) | *Integrated nested Laplace approximation* (mode `"compact"` bawaan INLA untuk Beta) |
| **Waktu eksekusi** | 22 menit (4 rantai x 10.000 iterasi, $`\hat R`$ terbesar 1,007); dengan 4 rantai x 2.000 iterasi (120 detik), rantainya belum konvergen | 1,1 detik |
| **Rata-rata posterior vs `tipsae` yang sudah konvergen** | Rujukan | $`r = 0{,}999`$, rata-rata selisih absolut 0,0017 |

Diukur pada 2026-10-16 (rujukan `tipsae` diestimasi ulang pada
2026-10-17) di satu mesin (Apple silicon); waktu eksekusi bergantung
pada perangkat kerasnya. Akurasi
[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
juga sudah diperiksa terhadap Stan dengan model dan prior yang identik;
lihat bagian *Engines* di
[`?hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md).

### Penjelajah Skalabilitas Interaktif ($`n = 30`$ hingga $`n = 1.000`$)

Gunakan tombol-tombol di bawah untuk membandingkan waktu eksekusi,
kebutuhan memori, dan faktor percepatan antara
[`fastsae::hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
dan [`tipsae::fit_sae`](https://rdrr.io/pkg/tipsae/man/fit_sae.html),
baik untuk model **Beta Standar** maupun **Beta Spasial (Besag ICAR)**:

Beta Standar

Beta Spasial (ICAR)

Beta Spatio-Temporal

Waktu Eksekusi

Memori yang Dialokasikan

Laju (iterasi/detik)

Waktu eksekusi (median, detik) — Beta Standar · skala log

Faktor Percepatan & Pengali Efisiensi (fastsae vs tipsae) — Beta Standar

#### Kesesuaian dengan MCMC Stan (model Beta, $`n = 1.000`$)

Untuk memastikan bahwa kecepatan
[`fastsae::hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
tidak mengorbankan kualitas estimasinya, kedua paket dijalankan dengan
pengaturan bawaannya pada himpunan data $`n = 1.000`$ dari tolok ukur
Beta (efek area saling bebas, varians sampling dari estimasi langsung;
`benchmarks/bench_beta_concordance.R`). Model yang diestimasi kedua
paket tidak identik (prior keduanya berbeda; fastsae menetapkan presisi
pada estimasi tahap pertama, sedangkan tipsae menjadikannya fungsi dari
rata-rata model), sehingga yang dibandingkan adalah hasil yang diperoleh
pengguna dari masing-masing paket:

| Metrik | [`fastsae::hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md) (INLA) | [`tipsae::fit_sae`](https://rdrr.io/pkg/tipsae/man/fit_sae.html) (Stan) |
|:---|:--:|:--:|
| RMSE terhadap rata-rata area yang sebenarnya | 0,0678 | 0,0684 |
| Cakupan selang 95% | 93,3% | 91,1% |
| Rata-rata lebar selang 95% | 0,252 | 0,259 |
| Waktu | 4,3 detik | 184 detik |

Rata-rata posterior kedua paket rata-rata berselisih 0,0096 (selisih
absolut), dan simpangan baku posterior fastsae sebesar 0,99 kali
simpangan baku tipsae pada area median (90% area berada antara 0,88 dan
1,17). $`\hat{R}`$ terbesar pada hasil tipsae adalah 1,008.

------------------------------------------------------------------------

## Data Cacahan Lintas Area: Poisson & Binomial Negatif

Untuk data cacahan seperti insidensi penyakit atau kejadian kriminal,
[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
mendukung distribusi Poisson dan Binomial Negatif dengan *offset* jumlah
penduduk:

``` r

# Data cacahan simulasi untuk 42 domain dengan struktur spasial yang diketahui
data("sim_area", package = "fastsae")

# Model BYM2 memakai graf ketetanggaan: 4 sentroid terdekat dari setiap domain
W_knn <- create_weights(cbind(sim_area$x_coord, sim_area$y_coord), method = "knn", k = 4)

# Estimasi model spasial Poisson dengan offset paparan jumlah penduduk
fit_pois <- hb_area(
  formula = y_poisson ~ x1 + x2,
  data = sim_area,
  exposure = "exposure",
  family = "poisson",
  spatial = "bym2",
  W = W_knn,
  print_result = FALSE
)

summary(fit_pois)
#> 
#> Variance Components:
#> sigma2_u: 0.069376 
#> rho (spatial): 0.1595 
#> phi (spatial fraction): 0.1595 
#> 
#> Coefficients:
#>                    beta   std.error      zvalue      pvalue    ci_lower
#> (Intercept)  1.4161e-01  1.3846e-01  1.0227e+00  3.0643e-01 -1.3129e-01
#> x1           3.8646e-01  5.0100e-02  7.7137e+00  1.2219e-14  2.8774e-01
#> x2          -2.9875e-01  3.3665e-02 -8.8741e+00  7.0479e-19 -3.6547e-01
#>             ci_upper
#> (Intercept)   0.4149
#> x1            0.4853
#> x2           -0.2327
#> 
#> Hyperparameters:
#>                                   mean        sd  0.025quant   0.5quant
#> Precision for ..domain_id.. 15.6289905 4.4994212 8.488626434 15.0603894
#> Phi for ..domain_id..        0.1595242 0.1562708 0.007220485  0.1055172
#>                             0.975quant        mode
#> Precision for ..domain_id.. 26.0449990 14.01277161
#> Phi for ..domain_id..        0.5934116  0.01700043
#> 
#> Goodness of Fit:
#>                                                   DIC 
#>                                             317.74616 
#>                                                    pD 
#>                                              31.88700 
#>                                                  WAIC 
#>                                             309.67485 
#>                                                 pWAIC 
#>                                              17.15907 
#> Marginal_LogLik.log marginal-likelihood (integration) 
#>                                            -185.61049 
#> 
#> HB Summary Statistics:
#>        hb          linear_pred            sd               mse           
#>  Min.   :0.3061   Min.   :-1.1959   Min.   :0.02962   Min.   :0.0008776  
#>  1st Qu.:0.7648   1st Qu.:-0.2791   1st Qu.:0.05813   1st Qu.:0.0033800  
#>  Median :1.3850   Median : 0.3240   Median :0.07685   Median :0.0059062  
#>  Mean   :1.5294   Mean   : 0.2381   Mean   :0.16304   Mean   :0.0690515  
#>  3rd Qu.:2.3016   3rd Qu.: 0.8023   3rd Qu.:0.12189   3rd Qu.:0.0148681  
#>  Max.   :3.6016   Max.   : 1.2810   Max.   :0.76549   Max.   :0.5859675  
#>       rse        
#>  Min.   : 2.791  
#>  1st Qu.: 5.164  
#>  Median : 6.265  
#>  Mean   :10.478  
#>  3rd Qu.: 9.915  
#>  Max.   :30.137
```

------------------------------------------------------------------------

## Kovariat dengan Galat Pengukuran

Kovariat tingkat area sering kali juga merupakan hasil estimasi,
misalnya rata-rata dari survei lain yang memiliki varians samplingnya
sendiri. Bila dipakai seolah-olah nilainya pasti, koefisien kovariat
tersebut mengalami atenuasi, semua area disusutkan dengan kadar yang
sama betapa pun tidak presisinya kovariat masing-masing, dan estimasi
berbasis model bisa lebih buruk daripada estimasi langsungnya (Ybarra
dan Lohr, 2008). `var_x` memuat varians galat-galat tersebut: nilai
sebenarnya dari kovariat lalu menggantikan nilai teramati di dalam
model, dengan distribusi normal (`me_model = "structural"`, bawaan; Bell
dkk., 2019) atau prior datar (`me_model = "functional"`, padanan
Bayesian dari model Ybarra–Lohr; Arima, Datta, dan Liseo, 2015). Varians
0 menandai nilai yang tidak mengandung galat.

``` r

set.seed(2)
D <- 60
x_true <- rnorm(D, 5, 2)                              # kovariat yang sebenarnya, tidak teramati
var_x1 <- sample(c(0.05, 0.5, 4), D, replace = TRUE)  # varians estimasinya
d_me <- data.frame(
  area = seq_len(D),
  x1 = x_true + rnorm(D, 0, sqrt(var_x1)),            # hasil estimasinya
  var_x1 = var_x1,
  vardir = runif(D, 0.5, 1.5)
)
d_me$y <- 1 + 0.8 * x_true + rnorm(D, 0, 0.7) + rnorm(D, 0, sqrt(d_me$vardir))
d_me$y[1:6] <- NA                                     # area tanpa estimasi langsung

fit_naive <- hb_area(y ~ x1, data = d_me, domain = "area", vardir = "vardir", print_result = FALSE)
fit_me <- hb_area(y ~ x1,
  data = d_me, domain = "area", vardir = "vardir",
  var_x = c(x1 = "var_x1"), print_result = FALSE
)

# Koefisien kovariat: 0,8 dalam simulasi
rbind(
  naive = fit_naive$estcoef["x1", c("beta", "ci_lower", "ci_upper")],
  structural = fit_me$estcoef["x1", c("beta", "ci_lower", "ci_upper")]
)
#>                 beta  ci_lower  ci_upper
#> naive      0.5854982 0.4338800 0.7374247
#> structural 0.7269974 0.5807327 0.8765908

# Rata-rata simpangan baku posterior area menurut varians galat kovariatnya
sds <- data.frame(var_x1 = d_me$var_x1, naive = fit_naive$df_hb$sd, structural = fit_me$df_hb$sd)
aggregate(cbind(naive, structural) ~ var_x1, data = sds, FUN = mean)
#>   var_x1     naive structural
#> 1   0.05 0.8049322  0.6126985
#> 2   0.50 0.7694020  0.6627868
#> 3   4.00 0.7674854  0.7991751
```

Selang koefisien dari model naif tidak mencakup nilai sebenarnya, dan
model naif memberikan simpangan baku posterior yang hampir sama untuk
area dengan kovariat yang presisi maupun yang tidak. Model galat
pengukuran mempersempit selang untuk area yang kovariatnya presisi dan
memperlebar selang untuk area yang kovariatnya tidak presisi. Dengan
`me_model = "functional"`, estimasi area sesuai dengan EBLUP Ybarra–Lohr
(`emdi::fh(method = "me")`), tetapi koefisiennya tetap dekat dengan
koefisien model naif: mengintegralkan nilai sebenarnya menyisakan
regresi pada nilai teramati, hanya dengan varians yang lebih besar.
Rinciannya, termasuk validasi terhadap Stan, ada di bagian *Covariates
measured with error* pada
[`?hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md).

------------------------------------------------------------------------

## Proporsi dengan Banyaknya Percobaan Efektif

Likelihood binomial memperlakukan proporsi langsung sebagai bagian
sukses dari $`n_d`$ percobaan yang saling bebas. Pada desain sampling
yang kompleks, varians binomial perlu sama dengan varians desain,
sehingga banyaknya percobaan adalah ukuran sampel *efektif*
$`n_d / \mathrm{deff}_d`$.
[`effective_trials()`](https://ridsonap.is-a.dev/fastsae/reference/effective_trials.md)
menghitungnya dari proporsi langsung, varians desainnya, dan ukuran
sampel. Efek desain untuk satu area saja tidak stabil, dan tidak
terdefinisi bila proporsi langsungnya 0 atau 1, sehingga secara bawaan
efek desain digabungkan di dalam kelompok (di sini provinsi):

``` r

set.seed(1)
D <- 60
d_b <- data.frame(area = 1:D, prov = rep(1:6, each = 10), x = rnorm(D), n = rpois(D, 40) + 5)
p_true <- plogis(-1.5 + 0.5 * d_b$x + rnorm(D, 0, 0.3))
d_b$p_dir <- rbinom(D, d_b$n, p_true) / d_b$n # proporsi langsung
d_b$v_p <- 1.5 * d_b$p_dir * (1 - d_b$p_dir) / d_b$n # varians desainnya (deff 1,5)

eff <- effective_trials(~p_dir, vardir = ~v_p, n = ~n, group = ~prov, data = d_b)
head(eff)
#>    n deff deff_source   trials
#> 1 60  1.5       group 40.00000
#> 2 44  1.5       group 29.33333
#> 3 49  1.5       group 32.66667
#> 4 45  1.5       group 30.00000
#> 5 40  1.5       group 26.66667
#> 6 35  1.5       group 23.33333
d_b$n_eff <- eff$trials
```

``` r

fit_bin <- hb_area(p_dir ~ x,
  data = d_b, family = "binomial", trials = "n_eff", domain = "area", print_result = FALSE
)
head(fit_bin$df_hb[, c("domain", "y", "hb", "rse")])
#>   domain          y        hb      rse
#> 1      1 0.10000000 0.1558293 17.72930
#> 2      2 0.25000000 0.2143827 15.79275
#> 3      3 0.08163265 0.1476850 18.77091
#> 4      4 0.28888889 0.2883856 14.85355
#> 5      5 0.22500000 0.2165179 15.70406
#> 6      6 0.08571429 0.1511859 18.99079
```

Untuk indikator yang langka, estimasi yang mendekati 0 memiliki RSE
besar meskipun galat absolutnya kecil, sehingga yang dipublikasikan
dapat berupa kelas beserta peluangnya.
[`add_reliability_flags()`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md)
memberikan kelas setiap estimasi beserta peluang bahwa nilai sebenarnya
berada di kelas itu (dari aproksimasi normal, atau dari tarikan
posterior yang diberikan lewat `draws`); di sini dengan kelas selebar
0,1:

``` r

flags <- add_reliability_flags(fit_bin, classes = c(0.1, 0.2, 0.3))
head(flags[, c("domain", "hb", "rse", "est_class", "p_class")])
#>   domain        hb      rse  est_class   p_class
#> 1      1 0.1558293 17.72930 0.1 - <0.2 0.9234165
#> 2      2 0.2143827 15.79275 0.2 - <0.3 0.6587892
#> 3      3 0.1476850 18.77091 0.1 - <0.2 0.9277245
#> 4      4 0.2883856 14.85355 0.2 - <0.3 0.5873194
#> 5      5 0.2165179 15.70406 0.2 - <0.3 0.6794021
#> 6      6 0.1511859 18.99079 0.1 - <0.2 0.9181383
```

------------------------------------------------------------------------

## Daftar Pustaka

- Arima, S., Datta, G. S., & Liseo, B. (2015). Bayesian estimators for
  small area models when auxiliary information is measured with error.
  *Scandinavian Journal of Statistics*, 42(2), 518–529.
- Bell, W. R., Chung, H. C., Datta, G. S., & Franco, C. (2019).
  Measurement error in small area estimation: Functional versus
  structural versus naive models. *Survey Methodology*, 45(1), 61–80.
- Betancourt, M. (2016). Diagnosing suboptimal cotangent disintegrations
  in Hamiltonian Monte Carlo. *arXiv:1604.00695*.
- De Nicolò, S., & Gardini, A. (2024). The R package tipsae: Tools for
  mapping proportions and indicators on the unit interval. *Journal of
  Statistical Software*, 108(1), 1–36.
- Gabry, J., Simpson, D., Vehtari, A., Betancourt, M., & Gelman, A.
  (2019). Visualization in Bayesian workflow. *Journal of the Royal
  Statistical Society: Series A*, 182(2), 389–402.
- Janicki, R. (2020). Properties of the beta regression model for small
  area estimation of proportions and application to estimation of
  poverty rates. *Communications in Statistics - Theory and Methods*,
  49(9), 2264–2284.
- Knorr-Held, L. (2000). Bayesian modelling of inhomogeneous spatial and
  temporal variation in rates. *Statistics in Medicine*, 19(17-18),
  2555–2567.
- Riebler, A., Sørbye, S. H., Simpson, D., & Rue, H. (2016). An
  intuitive Bayesian spatial model for disease mapping that accounts for
  scaling. *Statistical Methods in Medical Research*, 25(4), 1145–1165.
- Rue, H., Martino, S., & Chopin, N. (2009). Approximate Bayesian
  inference for latent Gaussian models by using integrated nested
  Laplace approximations. *Journal of the Royal Statistical Society:
  Series B*, 71(2), 319–392.
- Simpson, D., Rue, H., Riebler, A., Martins, T. G., & Sørbye, S. H.
  (2017). Penalising model component complexity: A principled, practical
  approach to constructing priors. *Statistical Science*, 32(1), 1–28.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C.
  (2021). Rank-normalization, folding, and localization: An improved
  R-hat for assessing convergence of MCMC. *Bayesian Analysis*, 16(2),
  667–718.
- Ybarra, L. M. R., & Lohr, S. L. (2008). Small area estimation when
  auxiliary information is measured with error. *Biometrika*, 95(4),
  919–931.
