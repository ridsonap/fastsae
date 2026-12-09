# Alur Kerja yang Optimal untuk Estimasi Area Kecil

Artikel ini menyusun fungsi-fungsi **fastsae** menurut urutan yang biasa
ditempuh dalam sebuah analisis, mulai dari estimasi langsung hasil
survei sampai tabel yang dipublikasikan. Urutan ini adalah titik awal
yang masuk akal, bukan aturan baku: setiap langkah menjelaskan apa yang
diperiksa dan apa yang perlu dilakukan dengan hasilnya. Contohnya
memakai data `mys` (rata-rata lama sekolah penyandang disabilitas di 42
kabupaten, 10 di antaranya tanpa sampel), sehingga semua keluaran di
bawah berasal dari pemanggilan fungsi yang sebenarnya.

| Langkah | Pertanyaan | Fungsi |
|:---|:---|:---|
| 1 | Seberapa baik estimasi langsungnya? | [`add_reliability_flags()`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md), [`gvf_smooth()`](https://ridsonap.is-a.dev/fastsae/reference/gvf_smooth.md) |
| 2 | Adakah struktur spasial yang perlu dimodelkan? | [`create_weights()`](https://ridsonap.is-a.dev/fastsae/reference/create_weights.md), [`spatial_test()`](https://ridsonap.is-a.dev/fastsae/reference/spatial_test.md) |
| 3 | Kovariat mana yang dipakai? | [`step_sae()`](https://ridsonap.is-a.dev/fastsae/reference/step_sae.md) |
| 4 | Model mana yang dipilih? | [`eblup_fh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_fh.md), [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md), [`autoplot()`](https://ggplot2.tidyverse.org/reference/autoplot.html) |
| 5 | Apakah modelnya memadai? | [`diagnose()`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md), [`autoplot()`](https://ggplot2.tidyverse.org/reference/autoplot.html) |
| 6 | Apakah estimasinya konsisten dengan total yang dipublikasikan? | [`benchmark_sae()`](https://ridsonap.is-a.dev/fastsae/reference/benchmark_sae.md) |
| 7 | Bagaimana hasilnya dilaporkan? | [`add_reliability_flags()`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md), [`map_sae()`](https://ridsonap.is-a.dev/fastsae/reference/map_sae.md) |

``` r

library(fastsae)
data("mys")
data("mys_proxmat")
```

## 1. Memeriksa estimasi langsung

Model area kecil layak dipakai bila estimasi langsungnya tidak presisi.
Estimasi model pertama, lalu tandai setiap domain menurut tingkat
keandalan BPS (RSE paling tinggi 25%, 25–50%, dan di atas 50%):

``` r

fit_full <- eblup_fh(y ~ x1 + x2 + x3, vardir = ~vardir, data = mys, print_result = FALSE)
flags <- add_reliability_flags(fit_full)
table(flags$reliability)
#> 
#>               Reliable (RSE ≤ 25%) Use with caution (25% < RSE ≤ 50%) 
#>                                 22                                 19 
#>             Unreliable (RSE > 50%) 
#>                                  1
```

Tingkat keandalan yang sama dapat dihitung untuk estimasi langsung saja,
dan dari situlah terlihat seberapa besar perbaikan yang bisa diperoleh.
Bila `vardir` sendiri tidak stabil (sampelnya kecil sehingga varians
yang dipakai pun hanya hasil estimasi), haluskan dulu dengan
[`gvf_smooth()`](https://ridsonap.is-a.dev/fastsae/reference/gvf_smooth.md).
Model Fay-Herriot menganggap `vardir` diketahui, sehingga
ketidakstabilan pada `vardir` langsung terbawa ke dalam penyusutan. Di
sini `vardir` dari `mys` dipakai apa adanya; metode penghalusannya
dijelaskan di
[`?gvf_smooth`](https://ridsonap.is-a.dev/fastsae/reference/gvf_smooth.md).

## 2. Adakah struktur spasial?

[`spatial_test()`](https://ridsonap.is-a.dev/fastsae/reference/spatial_test.md)
memeriksa apakah efek area model Fay-Herriot berkorelasi secara spasial:
fungsi ini mengestimasi model Fay-Herriot standar dan Fay-Herriot
Spasial dengan ML, lalu menguji $`\rho = 0`$ dengan uji rasio
likelihood, yang memperhitungkan varians sampling. Bila jumlah area
sedikit, atau $`\hat\rho`$ berada di batas rentangnya, argumen `B`
memberikan p-value bootstrap parametrik. Fungsi ini juga menunjukkan
seberapa besar model spasial mengubah estimasi, dalam satuan galat baku
estimasi model standar.
[`create_weights()`](https://ridsonap.is-a.dev/fastsae/reference/create_weights.md)
membentuk `W` dari poligon atau koordinat; dalam contoh ini
`mys_proxmat` sudah tersedia.

``` r

spatial_test(y ~ x1 + x2 + x3, vardir = ~vardir, data = mys, W = mys_proxmat,
             B = 200, seed = 1)
#> 
#> ── Spatial Fay-Herriot Test (fastsae) ──────────────────────────────────────────
#> 
#> ── 1. Likelihood ratio test of rho = 0 (FH vs Spatial FH, ML) ──
#> 
#> • Standard FH: sigma2_u = 2.1629, logLik = -65.01, AIC = 140.02
#> • Spatial FH (SAR): sigma2_u = 0.8141, rho = -1, logLik = -63.06, AIC = 138.12
#> • LR = 3.901 (df = 1), asymptotic p-value = 0.04825
#> • Parametric bootstrap p-value = 0.02985 (200 replicates)
#> • Delta AIC = -1.9, Delta BIC = -0.44 (Spatial FH minus FH)
#> 
#> ── 2. Impact on the estimates ──
#> 
#> • |EBLUP_SFH - EBLUP_FH| / sqrt(MSE_FH): median 0.233, max 0.559
#> • Median MSE ratio (SFH / FH): 0.809
#> 
#> ── 3. Residual Moran's I (descriptive) ──
#> 
#> • Standardised FH residuals: I = -0.2349 (expected -0.0323), p-value = 0.09139
#> 
#> ── Recommendation (alpha = 0.05) ──
#> 
#> ✔ Spatial model recommended.
#> ✔ The likelihood ratio test of rho = 0 rejects the standard Fay-Herriot model:
#>   the area effects are spatially correlated.
#> ℹ Use `eblup_sfh()`, or `hb_area(spatial = 'sar')` / `'bym2'`; check the impact
#>   above.
```

Uji yang signifikan belum menjawab seluruh pertanyaan. Di sini kedua
p-value di bawah 0,05, tetapi estimasi pada domain median hanya bergeser
seperempat galat baku, dan model spasial menempatkan autokorelasinya di
batas ruang parameter:

``` r

fit_sfh_full <- eblup_sfh(y ~ x1 + x2 + x3, vardir = ~vardir, data = mys,
                          W = mys_proxmat, print_result = FALSE)
fit_sfh_full$rho
#> [1] -1
```

Parameter SAR $`\rho = -1`$ berada di tepi ruang parameternya (cara
[`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
menanganinya dijelaskan di berkas NEWS). Nilai ini menunjukkan
ketergantungan spasial yang negatif, bukan positif, sehingga bukan pola
“wilayah bertetangga cenderung mirip” yang menjadi alasan memakai model
spasial. Pada data ini efek spasialnya negatif dan hanya sedikit
mengubah estimasi, sehingga keputusan di bawah adalah tetap memakai
model standar. Pada data dengan pengelompokan positif yang jelas, model
spasial menjadi pilihan.

## 3. Memilih kovariat

[`step_sae()`](https://ridsonap.is-a.dev/fastsae/reference/step_sae.md)
menelusuri kovariat berdasarkan kriteria informasi (bawaannya BIC) dan
mengestimasi ulang model dengan pengaturan yang sama di setiap langkah.
Untuk model EBLUP, model-model dibandingkan dengan ML karena likelihood
REML tidak dapat membandingkan model yang kovariatnya berbeda; model
terpilih kemudian diestimasi ulang dengan metode yang dipakai pada model
awal.

``` r

sel <- step_sae(fit_full, trace = FALSE)
sel$path
#>   Step      BIC
#> 1      147.3513
#> 2 - x1 143.9140
#> 3 - x3 141.0402
formula(sel$model)
#> y ~ x2
#> <environment: 0x61b147a48768>
```

Pilihlah kovariat dengan model yang memang akan dipakai. Pada model
spasial, kovariat yang mulus secara spasial dan efek acak spasial
menjelaskan variasi yang sama, sehingga kovariat yang dipertahankan oleh
penelusuran nonspasial bisa menjadi mubazir setelah efek spasial
dimasukkan (lihat
[`?step_sae`](https://ridsonap.is-a.dev/fastsae/reference/step_sae.md)).
Selain itu, pemilihan ini mengoptimalkan kriteria pada data yang sama
dengan data untuk mengestimasi model, sehingga galat baku model terpilih
tidak memperhitungkan proses penelusurannya. Anggaplah model terpilih
sebagai deskripsi yang baik, bukan sebagai hipotesis yang sudah teruji.

## 4. Mengestimasi dan membandingkan kandidat

Estimasi spesifikasi terpilih sebagai model standar dan sebagai model
spasial, lalu bandingkan keduanya pada domain yang sama:

``` r

fit_fh <- eblup_fh(y ~ x2, vardir = ~vardir, data = mys, print_result = FALSE)
fit_sfh <- eblup_sfh(y ~ x2, vardir = ~vardir, data = mys, W = mys_proxmat,
                     print_result = FALSE)
autoplot(list(FH = fit_fh, SFH = fit_sfh), type = "scatter")
```

![](optimal-workflow_files/figure-html/fit-1.png)

``` r

autoplot(list(FH = fit_fh, SFH = fit_sfh), type = "mse")
```

![](optimal-workflow_files/figure-html/fit-2.png)

Grafik pertama menunjukkan seberapa jauh kedua himpunan estimasi sesuai,
grafik kedua MSE-nya. Model yang di atas kertas lebih efisien baru lebih
baik bila modelnya juga benar: setiap MSE dihitung di bawah asumsi
modelnya sendiri, sehingga MSE yang lebih kecil saja tidak cukup untuk
membenarkan model yang parameter spasialnya berada di batas. Di sini
kedua himpunan estimasi sangat berdekatan, sehingga model yang lebih
sederhana dipertahankan.

Bila responsnya berupa proporsi, cacahan, atau besaran positif yang
menceng, atau bila ketidakpastian ingin dinyatakan sebagai posterior,
gunakan
[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
(lihat [artikel
Bayesian](https://ridsonap.is-a.dev/fastsae/articles/id/hb-area-inla.md)).
Untuk data tingkat unit, gunakan
[`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
atau
[`hb_unit()`](https://ridsonap.is-a.dev/fastsae/reference/hb_unit.md)
(lihat [artikel tingkat
unit](https://ridsonap.is-a.dev/fastsae/articles/id/unit-level-bhf.md)).
[`step_sae()`](https://ridsonap.is-a.dev/fastsae/reference/step_sae.md)
dan
[`autoplot()`](https://ggplot2.tidyverse.org/reference/autoplot.html)
juga berlaku untuk model-model tersebut. Bila MSE lebih penting daripada
estimasi titiknya,
[`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
dan
[`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
juga menyediakan MSE bootstrap parametrik (`mse_type = "pbmse"`) yang
dijalankan secara paralel.

## 5. Memeriksa model

``` r

diag_fh <- diagnose(fit_fh, W = mys_proxmat[!is.na(mys$y), !is.na(mys$y)])
diag_fh$precision[c("mean_direct_rse", "mean_sae_rse", "prop_reliable")]
#> $mean_direct_rse
#> [1] 29.49003
#> 
#> $mean_sae_rse
#> [1] 25.13293
#> 
#> $prop_reliable
#> [1] 52.38095
diag_fh$goodness_of_fit[c("w_stat", "df", "p_value")]
#> NULL
```

[`diagnose()`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md)
melaporkan peningkatan presisi dibandingkan estimasi langsung, uji
kecocokan model (*goodness of fit*) dari Brown dkk. (2001), regresi
kalibrasi deskriptif, dan autokorelasi spasial residual. Cara membaca
setiap bagiannya dijelaskan di [artikel
diagnostik](https://ridsonap.is-a.dev/fastsae/articles/id/model-diagnostics.md).
Grafiknya cukup dibuat dengan satu pemanggilan:

``` r

autoplot(diag_fh, type = "calibration")
```

![](optimal-workflow_files/figure-html/diag_plot-1.png)

Ada dua hal yang perlu diperhatikan. Pertama, kemiringan kalibrasi yang
jauh dari 1 disertai pola yang terlihat pada residual, yang menandakan
ada kovariat yang terlewat atau fungsi link yang keliru. Kedua, residual
yang mengelompok secara spasial, yang menjadi tanda untuk kembali ke
langkah 2.

## 6. Benchmarking ke total yang dipublikasikan

Statistik resmi sering kali harus konsisten secara agregat: estimasi
area harus menghasilkan kembali angka yang telah dipublikasikan untuk
seluruh populasi.
[`benchmark_sae()`](https://ridsonap.is-a.dev/fastsae/reference/benchmark_sae.md)
menyesuaikan model yang sudah diestimasi. Targetnya harus berasal dari
luar model, misalnya estimasi langsung tingkat nasional dari survei yang
sama. Dalam contoh ini, rata-rata terbobot sampel dari estimasi langsung
dipakai sebagai penggantinya:

``` r

national <- weighted.mean(mys$y, mys$weight, na.rm = TRUE)
bm <- benchmark_sae(fit_fh, target = national, weight = mys$weight, method = "ratio")

c(target = national,
  before = weighted.mean(bm$original, mys$weight),
  after = weighted.mean(bm$benchmarked, mys$weight))
#>   target   before    after 
#> 5.848214 5.703441 5.848214
```

Bobot yang semestinya dipakai adalah proporsi populasi tiap domain.
`mys$weight` adalah proporsi *sampel*; di sini ia dipakai hanya agar
contohnya dapat dijalankan. Dengan proporsi sampel, benchmarking
menghasilkan kembali angka yang bukan rata-rata populasi. Metode rasio,
selisih, optimal, dan logit berbeda dalam cara menyebarkan penyesuaian
dan dalam dampaknya terhadap MSE (lihat
[`?benchmark_sae`](https://ridsonap.is-a.dev/fastsae/reference/benchmark_sae.md)).
Benchmarking juga mengubah MSE estimasi yang disesuaikan: hasilnya
memuat kolom `mse_benchmarked` dan `rse_benchmarked`, yang dipakai oleh
[`add_reliability_flags()`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md)
dan
[`map_sae()`](https://ridsonap.is-a.dev/fastsae/reference/map_sae.md)
untuk hasil benchmarking. Bila kendala tersebut ingin langsung
dimasukkan ke dalam estimasi, gunakan `self_benchmark = TRUE` pada
fungsi modelnya.

``` r

head(bm[, c("domain", "benchmarked", "mse", "mse_benchmarked", "rse_benchmarked")])
#>   domain benchmarked       mse mse_benchmarked rse_benchmarked
#> 1      1    7.786610 0.5517815       0.5167562        9.231971
#> 2      2    6.932234 0.6693013       0.6569853       11.692425
#> 3      3    5.348013 0.6962551       0.6855429       15.481922
#> 4      4    4.344540 0.5487806       0.5317134       16.783980
#> 5      5    6.510957 0.9185622       0.7734403       13.507301
#> 6      6    4.197879 0.3481484       0.3448888       13.989739
```

## 7. Pelaporan

[`add_reliability_flags()`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md)
menambahkan tingkat keandalan setiap estimasi berdasarkan RSE-nya, di
sini untuk estimasi hasil benchmarking, sedangkan
[`map_sae()`](https://ridsonap.is-a.dev/fastsae/reference/map_sae.md)
menggambar peta koroplet untuk estimasi, RSE, atau tingkat keandalannya
dari sebuah objek `sf`. Tabel-tabelnya berupa *data frame* yang siap
ditulis dengan [`write.csv()`](https://rdrr.io/r/utils/write.table.html)
atau package lembar kerja:

``` r

flags_bm <- add_reliability_flags(bm)
table(flags_bm$reliability)
#> 
#>               Reliable (RSE ≤ 25%) Use with caution (25% < RSE ≤ 50%) 
#>                                 24                                 17 
#>             Unreliable (RSE > 50%) 
#>                                  1
```

``` r

# memerlukan poligon: objek sf dengan satu baris per domain dan kunci untuk mencocokkan `domain`
map_sae(fit_fh, sf_geom = polygons, key = "area_id", type = "estimate")
map_sae(fit_fh, sf_geom = polygons, key = "area_id", type = "reliability")
```

Cantumkan RSE atau tingkat keandalan di samping setiap estimasi, dan
sebutkan area mana yang tidak memiliki estimasi langsung
(`mys$area[is.na(mys$y)]`), karena nilainya semata-mata berasal dari
model.

## Ringkasan keputusan

1.  Mulailah dari keandalan estimasi langsung; pakai model bila memang
    memberi manfaat.
2.  Uji struktur spasial, dan pastikan hasil uji dan parameter yang
    terestimasi sejalan sebelum menambahkan efek spasial.
3.  Pilih kovariat dengan model yang akan dipakai.
4.  Bandingkan kandidat berdasarkan kesesuaian dan pemeriksaan kelayakan
    model, bukan hanya berdasarkan MSE.
5.  Periksa kalibrasi, residual, dan autokorelasi spasial residual
    sebelum publikasi.
6.  Lakukan benchmarking hanya ke target yang berasal dari luar model,
    dengan bobot populasi.
7.  Publikasikan ukuran ketidakpastian dan tingkat keandalan bersama
    setiap estimasi.

## Daftar Pustaka

- Brown, G., Chambers, R., Heady, P., & Heasman, D. (2001). Evaluation
  of small area estimation methods: An application to unemployment
  estimates from the UK LFS. *Proceedings of Statistics Canada Symposium
  2001: Achieving Data Quality in a Statistical Agency*.
- Rao, J. N. K., & Molina, I. (2015). *Small Area Estimation* (2nd ed.).
  John Wiley & Sons.
