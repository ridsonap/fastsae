# Estimasi Tingkat Subarea dengan Model Dua Tingkat

## Gambaran Umum

Survei sering kali dirancang untuk wilayah besar (provinsi, region),
padahal estimasinya dibutuhkan untuk subarea di dalamnya
(kabupaten/kota, kecamatan). Subarea dalam satu area memiliki
karakteristik area yang sama, sehingga estimasinya sebaiknya meminjam
kekuatan bukan hanya dari regresi pada variabel penyerta, tetapi juga
dari subarea lain di area yang sama.

Model subarea dua tingkat (*two-fold*) dari Torabi dan Rao (2014)
melakukan hal ini dengan dua efek acak yang tersarang. **fastsae**
mengestimasinya dengan dua cara:

| Fungsi | Pendekatan | Ketidakpastian | Agregat area |
|:---|:---|:---|:---|
| [`eblup_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_twofold.md) | EBLUP, REML atau ML | MSE analitik (tipe Prasad-Rao) atau MSE bootstrap parametrik | `df_area`, dibobot dengan `weight` |
| [`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md) | Bayesian hierarkis dengan INLA | Simpangan baku posterior dan selang kredibel | `df_area`, dibobot dengan `weight` |

[`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md)
juga dapat mengestimasi respons binomial dan Poisson serta efek area
spasial (BYM2, Besag).

------------------------------------------------------------------------

## Model

Untuk subarea $`j`$ ($`j = 1, \dots, N_i`$) dari area $`i`$
($`i = 1, \dots, m`$), estimator langsung $`y_{ij}`$ dengan varians
sampling $`\psi_{ij}`$ yang diketahui mengikuti

``` math
y_{ij} = \theta_{ij} + e_{ij}, \qquad \theta_{ij} = x_{ij}^\top \beta + v_i + u_{ij},
```

dengan $`v_i \sim N(0, \sigma_v^2)`$ sebagai efek area,
$`u_{ij} \sim N(0, \sigma_u^2)`$ sebagai efek subarea, dan
$`e_{ij} \sim N(0, \psi_{ij})`$ sebagai galat sampling, ketiganya saling
bebas.

Berbeda dengan model Fay-Herriot, yang memperlakukan setiap subarea
seolah tidak berkaitan satu sama lain, efek area $`v_i`$ di sini
diestimasi dari semua subarea tersampel di area $`i`$. Hal ini paling
berarti bagi subarea yang tidak tersampel: subarea tersebut memperoleh
$`x_{ij}^\top \hat\beta + \hat v_i`$, bukan hanya estimasi sintetis
$`x_{ij}^\top \hat\beta`$. Hanya subarea di area yang sama sekali tidak
memiliki sampel yang diprediksi secara sintetis.

Keluarannya mengikuti notasi di atas: `random_effect_var` memuat
`sigma2_v` (area) dan `sigma2_u` (subarea), sedangkan `df_eblup` (atau
`df_hb`) memuat `random_effect_area` dan `random_effect_subarea`.

------------------------------------------------------------------------

## Contoh dengan data simulasi

Data disimulasikan untuk 30 area yang masing-masing memiliki 3 sampai 6
subarea, sehingga rata-rata subarea yang sebenarnya, $`\theta_{ij}`$,
diketahui. Lima belas subarea tidak memiliki sampel (estimasi
langsungnya `NA`), dan semua subarea di area `A30` tidak tersampel.

``` r

library(fastsae)

set.seed(2024)
m <- 30
dat <- do.call(rbind, lapply(seq_len(m), function(i) {
  ni <- sample(3:6, 1)
  data.frame(
    area = sprintf("A%02d", i),
    subarea = sprintf("A%02d-%d", i, seq_len(ni)),
    x1 = rnorm(ni, mean = 2),
    pop = sample(200:2000, ni)
  )
}))
v <- rnorm(m, sd = 1)
names(v) <- unique(dat$area)
dat$theta <- 10 + 2 * dat$x1 + v[dat$area] + rnorm(nrow(dat), sd = sqrt(0.5))
dat$vardir <- runif(nrow(dat), 0.5, 2)
dat$y <- dat$theta + rnorm(nrow(dat), sd = sqrt(dat$vardir))

# Subarea tak tersampel: 15 dipilih acak, ditambah semua subarea di A30
unsampled <- union(sample(which(dat$area != "A30"), 15), which(dat$area == "A30"))
dat$y[unsampled] <- NA

c(subareas = nrow(dat), sampled = sum(!is.na(dat$y)))
#> subareas  sampled 
#>      131      111
head(dat)
#>   area subarea        x1  pop    theta   vardir        y
#> 1  A01   A01-1 1.5347257 1857 13.78128 1.663801 12.20118
#> 2  A01   A01-2 2.5191534 1961 15.03099 1.105026 14.48113
#> 3  A01   A01-3 2.5284898 1222 14.79953 1.301555 15.01471
#> 4  A01   A01-4 1.4848072 1252 11.84648 1.406429 11.36094
#> 5  A02   A02-1 1.8729653 1255 13.61192 1.986447 12.02304
#> 6  A02   A02-2 0.7751246  924 12.23727 1.268523       NA
```

Setiap baris mewakili satu subarea. Subarea yang tidak tersampel tetap
ada di data dengan `y = NA` beserta kovariatnya, agar dapat diprediksi.

### Mengestimasi EBLUP

``` r

fit_tf <- eblup_twofold(
  y ~ x1,
  vardir = "vardir",
  domain = "area",
  subarea = "subarea",
  data = dat,
  weight = "pop",
  print_result = FALSE
)

fit_tf$random_effect_var
#>  sigma2_v  sigma2_u 
#> 1.1067031 0.1486881
fit_tf$estcoef
#>                 beta std.error stderr_beta   zvalue        pvalue
#> (Intercept) 9.605159 0.3223129   0.3223129 29.80073 3.822665e-195
#> x1          2.104314 0.1144109   0.1144109 18.39260  1.505751e-75
head(fit_tf$df_eblup)
#>   domain subarea        y    eblup   vardir random_effect_area
#> 1    A01   A01-1 12.20118 12.39678 1.663801         -0.4204473
#> 2    A01   A01-2 14.48113 14.48525 1.105026         -0.4204473
#> 3    A01   A01-3 15.01471 14.55766 1.301555         -0.4204473
#> 4    A01   A01-4 11.36094 12.21855 1.406429         -0.4204473
#> 5    A02   A02-1 12.02304 12.66335 1.986447         -0.8351927
#> 6    A02   A02-2       NA 10.40107 1.268523         -0.8351927
#>   random_effect_subarea       mse      rse
#> 1         -0.0174796591 0.4205889 5.231427
#> 2         -0.0005543296 0.3941804 4.334326
#> 3          0.0522123369 0.4063272 4.378712
#> 4         -0.0906664052 0.4122688 5.254976
#> 5         -0.0479275040 0.4428309 5.254973
#> 6          0.0000000000 0.4782345 6.648787
```

Bawaan `mse_type = "analytical"` memberikan MSE tipe Prasad-Rao untuk
estimasi REML (untuk ML, koreksi biasnya ditambahkan). Subarea `A01-3`
tidak tersampel: subarea ini tetap memperoleh efek area `A01`, sedangkan
efek subareanya bernilai 0.

`weight` (di sini jumlah penduduk setiap subarea) mengagregasikan EBLUP
subarea menjadi rata-rata area,
$`\tilde\theta_i = \sum_j w_{ij}\tilde\theta_{ij} / \sum_j w_{ij}`$, di
`df_area`. MSE-nya memperhitungkan galat yang sama-sama dimiliki subarea
dalam satu area (efek area yang diestimasi dan $`\hat\beta`$), sehingga
nilainya lebih besar daripada yang tersirat dari
$`\sum_j w_{ij}^2\,\mathrm{mse}_{ij}`$.

``` r

head(fit_tf$df_area)
#>   domain eblup_area  mse_area rse_area n_subareas n_sampled
#> 1    A01   13.43189 0.2748473 3.903090          4         4
#> 2    A02   11.19056 0.3146821 5.012844          5         4
#> 3    A03   14.07817 0.2208185 3.337885          3         3
#> 4    A04   16.64890 0.3174408 3.384120          6         4
#> 5    A05   13.25981 0.4443843 5.027383          4         3
#> 6    A06   12.79993 0.2838182 4.162101          3         3
```

### Seberapa besar manfaat efek area?

Karena datanya hasil simulasi, setiap estimator dapat dibandingkan
dengan $`\theta_{ij}`$ yang sebenarnya. Model Fay-Herriot, yang
diestimasi dengan
[`eblup_fh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_fh.md)
pada baris-baris yang sama, mengabaikan keberadaan area.

``` r

fit_fh <- eblup_fh(y ~ x1, vardir = "vardir", data = dat, print_result = FALSE)

sampled <- !is.na(dat$y)
in_sampled_area <- !sampled & dat$area != "A30"
emp_mse <- function(est, rows) mean((est[rows] - dat$theta[rows])^2)

data.frame(
  rows = c("subarea tersampel", "subarea tak tersampel di area tersampel"),
  direct = c(emp_mse(dat$y, sampled), NA),
  fay_herriot = c(
    emp_mse(fit_fh$df_eblup$eblup, sampled),
    emp_mse(fit_fh$df_eblup$eblup, in_sampled_area)
  ),
  two_fold = c(
    emp_mse(fit_tf$df_eblup$eblup, sampled),
    emp_mse(fit_tf$df_eblup$eblup, in_sampled_area)
  )
)
#>                                      rows   direct fay_herriot  two_fold
#> 1                       subarea tersampel 1.211463   0.5087563 0.5291281
#> 2 subarea tak tersampel di area tersampel       NA   1.5247133 0.7748664
```

Kedua model memperbaiki estimasi langsung pada subarea yang tersampel,
dan pada data ini akurasi keduanya di subarea tersebut kurang lebih
sama: subarea tersampel sudah memiliki estimasi langsungnya sendiri,
sehingga efek area hanya menambah sedikit. Perbedaannya terlihat pada
subarea tak tersampel di area yang tersampel. Model Fay-Herriot hanya
dapat memberinya estimasi sintetis, sedangkan model dua tingkat
menambahkan efek area hasil estimasi dan memangkas galatnya kira-kira
separuh. Ini hanya satu himpunan data simulasi, bukan studi simulasi:
besarnya manfaat bergantung pada seberapa besar $`\sigma_v^2`$
dibandingkan dengan $`\sigma_u^2`$.

### MSE Bootstrap

Bootstrap parametrik mengestimasi ulang model pada `B` himpunan data
yang dibangkitkan dari model hasil estimasi, lalu memprediksi dengan
estimator yang sama seperti estimasi titiknya. `seed` membuat hasilnya
dapat direproduksi tanpa mengubah aliran bilangan acak sesi R.

``` r

fit_boot <- eblup_twofold(
  y ~ x1,
  vardir = "vardir",
  domain = "area",
  subarea = "subarea",
  data = dat,
  mse_type = "bootstrap",
  B = 100,
  seed = 1,
  print_result = FALSE
)

summary(fit_boot$df_eblup$mse / fit_tf$df_eblup$mse)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>  0.6322  0.8257  0.9056  0.9205  0.9971  1.4684
```

Rata-rata kedua estimator MSE ini sejalan; dengan `B = 100`, nilai
bootstrap untuk tiap subarea masih belum stabil. Gunakan
`mse_type = "none"` bila yang dibutuhkan hanya estimasi titiknya.

### Diagnostik dan grafik

Perangkat yang biasa dipakai di paket ini juga berlaku untuk hasil
estimasi tersebut:

``` r

autoplot(fit_tf, type = "comparison")
```

![](twofold-subarea_files/figure-html/diagnostics-1.png)

``` r

diagnose(fit_tf)
#> ── fastsae Small Area Estimation Diagnostic Report ─────────────────────────────
#> Model: "TWOFOLD" | Domains: 131 (Sampled: 111, Unsampled: 20)
#> 
#> ── 1. Precision & Efficiency Gain ──
#> 
#> ✔ Domains with RSE < 25%: 100% (High precision)
#> ✔ Average RSE reduction: Direct "8.54%" -> SAE "4.97%" (Gain: 3.57%)
#> ✔ Variance reduction in 100% of areas (MSE ratio median: 3.2, max: 5.34)
#> 
#> ── 2. Brown et al. (2001) Diagnostics ──
#> 
#> ✔ Goodness-of-Fit Statistic W: W = 60.62 (df = 111), p-value = 1 [Consistent with direct estimates]
#> ℹ Bias regression (direct ~ model, descriptive): alpha = -0.7789 (SE 0.5383), beta = 1.0544 (SE 0.0388), R^2 = 0.872
#> A slope above 1 is expected for shrinkage estimators; see ?diagnose.
#> ────────────────────────────────────────────────────────────────────────────────
#> ✔ Final Assessment: PASS: Model estimates are consistent with the direct estimates (Brown W test) and reliable.
#> ────────────────────────────────────────────────────────────────────────────────
```

------------------------------------------------------------------------

## Bayesian Hierarkis dengan `hb_twofold()`

[`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md)
mengestimasi model yang sama dengan INLA. Fungsi ini memerlukan paket
**INLA**, yang tidak tersedia di CRAN; lihat
<https://www.r-inla.org/download/>. Potongan kode di bawah hanya
dijalankan bila INLA terpasang.

Argumen `weight` (di sini jumlah penduduk setiap subarea)
mengagregasikan posterior subarea menjadi estimasi area,
$`\hat\theta_i = \sum_j w_{ij} \theta_{ij} / \sum_j w_{ij}`$, beserta
ketidakpastian posteriornya di `df_area`. Untuk model Gaussian, agregat
ini merupakan kombinasi linear dari prediktor subarea, yang posteriornya
dihitung INLA secara eksak; agregat binomial dan Poisson diperoleh dari
tarikan posterior (`inla_engine(draws = )`).

``` r

fit_hb <- hb_twofold(
  y ~ x1,
  vardir = "vardir",
  domain = "area",
  subarea = "subarea",
  weight = "pop",
  data = dat,
  print_result = FALSE
)

fit_hb$random_effect_var
#>  sigma2_v  sigma2_u 
#> 1.2348373 0.1861833
head(fit_hb$df_hb)
#>   domain subarea        y       hb linear_pred   vardir        sd       mse
#> 1    A01   A01-1 12.20118 12.39287    12.39287 1.663801 0.6265847 0.3926083
#> 2    A01   A01-2 14.48113 14.48303    14.48303 1.105026 0.6021176 0.3625455
#> 3    A01   A01-3 15.01471 14.56049    14.56049 1.301555 0.6147781 0.3779521
#> 4    A01   A01-4 11.36094 12.20736    12.20736 1.406429 0.6220556 0.3869531
#> 5    A02   A02-1 12.02304 12.65287    12.65287 1.986447 0.6497455 0.4221693
#> 6    A02   A02-2       NA 10.39826    10.39826 1.268523 0.7103491 0.5045959
#>        rse  ci_lower ci_upper random_effect_area random_effect_subarea
#> 1 5.056009 11.151715 13.62578         -0.4211939         -2.069931e-02
#> 2 4.157399 13.296858 15.66924         -0.4211939         -1.327850e-03
#> 3 4.222236 13.363593 15.78845         -0.4211939          5.673728e-02
#> 4 5.095742 10.954124 13.40842         -0.4211939         -9.912343e-02
#> 5 5.135163 11.354229 13.91956         -0.8381820         -5.526154e-02
#> 6 6.831420  8.993765 11.81421         -0.8381820          1.624687e-13
head(fit_hb$df_area)
#>   domain  hb_area   sd_area  mse_area rse_area ci_lower_area ci_upper_area
#> 1    A01 13.42837 0.5162081 0.2664708 3.844159      12.41286      14.43824
#> 2    A02 11.18133 0.5548984 0.3079122 4.962721      10.08427      12.26189
#> 3    A03 14.08165 0.4637658 0.2150787 3.293405      13.17471      14.99404
#> 4    A04 16.66061 0.5773439 0.3333259 3.465323      15.53889      17.80425
#> 5    A05 13.24781 0.6585117 0.4336377 4.970723      11.94812      14.53400
#> 6    A06 12.79905 0.5224767 0.2729819 4.082151      11.77394      13.82413
#>   n_subareas
#> 1          4
#> 2          5
#> 3          3
#> 4          6
#> 5          4
#> 6          3
```

Dengan prior bawaan, rata-rata posteriornya sangat dekat dengan EBLUP,
dan varians posteriornya lebih kecil daripada MSE EBLUP:

``` r

both <- merge(fit_tf$df_eblup, fit_hb$df_hb, by = c("domain", "subarea"))
c(
  rata_rata_selisih = mean(both$hb - both$eblup),
  maks_selisih_absolut = max(abs(both$hb - both$eblup)),
  median_rasio_varians = median(both$mse.y / both$mse.x) # varians posterior / MSE
)
#>    rata_rata_selisih maks_selisih_absolut median_rasio_varians 
#>        -0.0003738776         0.0314870939         0.9497001009
```

Varians posterior lebih kecil daripada MSE EBLUP. Keduanya bukan besaran
yang sama, dan di sini rata-rata posterior $`\sigma_u^2`$ juga lebih
kecil daripada estimasi REML-nya (keduanya di bawah nilai sebenarnya,
0,5, yang memang sulit dipisahkan dari varians sampling yang berkisar
0,5 sampai 2). Jadi, ketidakpastian yang dilaporkan lebih kecil bukanlah
bukti bahwa estimatornya lebih akurat. Dengan data simulasi, galat
terhadap nilai sebenarnya yang menentukan; di sini keduanya praktis
sama:

``` r

c(
  eblup_two_fold = emp_mse(fit_tf$df_eblup$eblup, sampled | in_sampled_area),
  hb_two_fold = emp_mse(fit_hb$df_hb$hb, sampled | in_sampled_area)
)
#> eblup_two_fold    hb_two_fold 
#>      0.5583827      0.5571926
```

Untuk data cacahan atau proporsi, gunakan `family = "poisson"` dengan
`exposure` atau `family = "binomial"` dengan `trials`. Dengan
`spatial = "bym2"` dan graf ketetanggaan `W` antararea (misalnya dari
[`create_weights()`](https://ridsonap.is-a.dev/fastsae/reference/create_weights.md)),
efek area menjadi berkorelasi secara spasial.

### MCMC dengan `engine = jax_engine()`

Model yang sama dapat diestimasi dengan MCMC (*No-U-Turn sampler* dari
NumPyro di atas JAX) sebagai pengganti INLA. Cara ini memerlukan Python
dengan `jax` dan `numpyro` (lihat
[`?setup_numpyro_env`](https://ridsonap.is-a.dev/fastsae/reference/setup_numpyro_env.md)),
sehingga potongan kode ini tidak dijalankan di sini. Strukturnya sama,
ditambah tarikan posterior di `draws` dan *split* R-hat terbesar di
`rhat_max`; agregat area di `df_area` dihitung dari tarikan MCMC.

``` r

fit_jax <- hb_twofold(
  y ~ x1,
  vardir = "vardir",
  domain = "area",
  subarea = "subarea",
  weight = "pop",
  data = dat,
  engine = jax_engine(warmup = 1000, samples = 1000, chains = 4),
  print_result = FALSE
)
fit_jax$rhat_max
head(fit_jax$df_area)
```

Secara bawaan, kedua *engine* memakai prior yang sama
(`jax_engine(priors = "inla")`), sehingga estimasinya hanya berbeda
karena aproksimasi INLA dan galat Monte Carlo.

### Proporsi dari survei kompleks

Proporsi $`\hat p_{ij}`$ yang diestimasi dari sampel berklaster dan
berbobot kurang presisi dibandingkan proporsi dari sampel acak sederhana
berukuran $`n_{ij}`$ yang sama. Model binomial/logit-normal dengan
*ukuran sampel efektif* (Chen, Wakefield, dan Lumley, 2014; Franco dan
Bell, 2015) memperhitungkan hal ini: dengan efek desain
$`\mathrm{deff}_{ij}`$, ukuran sampel efektifnya adalah
$`n^*_{ij} = n_{ij} / \mathrm{deff}_{ij}`$ dan banyaknya kasus efektif
$`y^*_{ij} = n^*_{ij}
\hat p_{ij}`$, serta

``` math
y^*_{ij} \mid p_{ij} \sim \text{Binomial}(n^*_{ij}, p_{ij}), \qquad \text{logit}(p_{ij}) = x_{ij}^\top \beta + v_i + u_{ij},
```

sehingga varians binomial $`p_{ij}(1 - p_{ij}) / n^*_{ij}`$ sama dengan
varians desain dari $`\hat p_{ij}`$. Baik $`n^*_{ij}`$ maupun
$`y^*_{ij}`$ tidak harus bilangan bulat.
[`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md)
(dan
[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md))
menerima proporsi sebagai respons dan ukuran sampel efektif sebagai
`trials`, tanpa membulatkannya: INLA lalu memakai likelihood
`"xbinomial"`, yang sama dengan likelihood binomial bila nilainya bulat.
Estimasi langsung bernilai 0 adalah nol sampling (*sampling zero*) dan
dimasukkan ke model apa adanya.

``` r

set.seed(7)
prov <- rep(1:12, times = sample(4:8, 12, replace = TRUE))
svy <- data.frame(
  prov = prov,
  kab = seq_along(prov),
  x1 = rnorm(length(prov)),
  pop = round(runif(length(prov), 2e4, 2e5))
)
p_true <- plogis(-2.5 + 0.5 * svy$x1 + rnorm(12, sd = 0.4)[prov] +
  rnorm(nrow(svy), sd = 0.3))
n <- sample(30:200, nrow(svy), replace = TRUE)
svy$deff <- runif(nrow(svy), 1.3, 2.5) # dari survei, misalnya estimasi varians berbasis desain
svy$n_eff <- n / svy$deff
# sampel berklaster: estimasi langsung bervariasi seperti proporsi binomial dengan ukuran n_eff
svy$p_hat <- rbinom(nrow(svy), round(svy$n_eff), p_true) / round(svy$n_eff)
sum(svy$p_hat == 0) # kabupaten dengan estimasi langsung bernilai 0
#> [1] 7
```

``` r

fit_neff <- hb_twofold(
  p_hat ~ x1,
  domain = "prov",
  subarea = "kab",
  weight = "pop",
  data = svy,
  family = "binomial",
  trials = "n_eff",
  print_result = FALSE
)
#> ℹ Response `y` appears to be proportions; using `y * trials` as the number of cases (not rounded).
head(fit_neff$df_hb[, c("domain", "subarea", "y", "hb", "sd", "ci_lower", "ci_upper")])
#>   domain subarea          y         hb         sd   ci_lower  ci_upper
#> 1      1       1 0.41836735 0.37409531 0.04307275 0.29454073 0.4627775
#> 2      1       2 0.05128205 0.13067810 0.03276706 0.07144237 0.1984512
#> 3      1       3 0.29310345 0.28807516 0.03513005 0.22249300 0.3603275
#> 4      1       4 0.18181818 0.16933138 0.03333405 0.11034804 0.2415776
#> 5      1       5 0.07692308 0.08946032 0.02336407 0.05011369 0.1413170
#> 6      2       6 0.11009174 0.11499284 0.02219494 0.07582875 0.1629787
head(fit_neff$df_area)
#>   domain    hb_area    sd_area     mse_area  rse_area ci_lower_area
#> 1      1 0.21368566 0.02102954 0.0004422417  9.841345    0.17544730
#> 2      2 0.17879558 0.01825204 0.0003331369 10.208327    0.14510711
#> 3      3 0.09158916 0.01079897 0.0001166176 11.790659    0.07157881
#> 4      4 0.05061355 0.01078489 0.0001163139 21.308311    0.03198379
#> 5      5 0.12943213 0.01795295 0.0003223085 13.870554    0.09692139
#> 6      6 0.10547237 0.02022203 0.0004089304 19.172819    0.07000838
#>   ci_upper_area n_subareas
#> 1    0.25581648          5
#> 2    0.21663383          6
#> 3    0.11395511          7
#> 4    0.07390694          5
#> 5    0.16706290          5
#> 6    0.15003006          6
# kabupaten dengan estimasi langsung bernilai 0
fit_neff$df_hb[svy$p_hat == 0, c("subarea", "hb", "ci_lower", "ci_upper")]
#>    subarea         hb   ci_lower   ci_upper
#> 24      24 0.08050324 0.03983358 0.13449881
#> 32      32 0.05450003 0.02616734 0.09442631
#> 37      37 0.07686663 0.03966524 0.12537167
#> 61      61 0.04219252 0.02001877 0.07550106
#> 62      62 0.03536579 0.01692720 0.06207819
#> 63      63 0.02568158 0.01187209 0.04668575
#> 65      65 0.03351600 0.01613092 0.05817586
```

Kualitas model ini sepenuhnya bergantung pada efek desainnya. Efek
desain tidak diestimasi oleh model, sehingga ukuran sampel efektif yang
terlalu besar menghasilkan selang yang terlalu sempit. Efek desain untuk
area kecil pun tidak stabil, dan sering kali perlu dihaluskan dulu
sebelum dipakai (misalnya digabungkan dalam wilayah yang lebih besar
atau dimodelkan). Prior bawaannya sama dengan prior untuk keluarga lain
([artikel prior
bawaan](https://ridsonap.is-a.dev/fastsae/articles/id/hb-priors.md));
prior $`N(0, 1)`$ untuk koefisien, misalnya, ditetapkan dengan
`inla_engine(control.fixed = list(mean = 0, prec = 1))`.

------------------------------------------------------------------------

## Catatan praktis

- Sediakan satu baris untuk setiap subarea. Kolom `domain` menandai area
  dan wajib ada.
- `vardir` harus terhingga dan positif untuk setiap subarea yang
  tersampel; subarea tak tersampel boleh bernilai `NA`. Kovariat harus
  lengkap untuk semua baris, baik yang tersampel maupun tidak.
- Paling sedikit dua area harus memiliki subarea yang tersampel; bila
  tidak, $`\sigma_v^2`$ tidak dapat diestimasi.
- [`eblup_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_twofold.md)
  menyediakan `self_benchmark = TRUE` untuk estimasi yang jumlahnya
  harus sama dengan total yang diketahui (lihat
  [`?eblup_twofold`](https://ridsonap.is-a.dev/fastsae/reference/eblup_twofold.md)).

## Daftar Pustaka

- Torabi, M., & Rao, J. N. K. (2014). On small area estimation under a
  sub-area level model. *Journal of Multivariate Analysis*, 127, 36–55.
- Chen, C., Wakefield, J., & Lumley, T. (2014). The use of sampling
  weights in Bayesian hierarchical models for small area estimation.
  *Spatial and Spatio-temporal Epidemiology*, 11, 33–43.
- Franco, C., & Bell, W. R. (2015). Borrowing information over time in
  binomial/logit normal models for small area estimation. *Statistics in
  Transition new series*, 16(4), 563–584.
- Rao, J. N. K., & Molina, I. (2015). *Small Area Estimation* (2nd ed.).
  John Wiley & Sons.
- Rue, H., Martino, S., & Chopin, N. (2009). Approximate Bayesian
  inference for latent Gaussian models by using integrated nested
  Laplace approximations. *Journal of the Royal Statistical Society:
  Series B*, 71(2), 319–392.
