# Phase 3 Statistical Benchmark Report

- **Total Validated Rows:** 284400
- **Target Circuits:** 30 (30 preregistered circuits)
- **Seeds per Circuit:** 30 (seeds 1 to 30)
- **Budgets:** [10000, 30000, 100000, 200000] shots
- **Primary Accuracy Metric:** RMSE (with 95% hierarchical cluster bootstrap CI)
- **Secondary Accuracy Metric:** MAE (with 95% hierarchical cluster bootstrap CI)

## 1. Accounting Framework & Modes

- **Mode I (Inclusive Target Shots — Strict Total-Shot Ceiling):**
  Enforces a strict ceiling on total quantum processor executions: `shots_total = (S + 1) * K_m(J) * N <= B`. Both calibration circuits ($S$) and target-circuit feature evaluations ($1$) are charged against nominal budget $B$. All Mode I rows strictly satisfy `shots_total <= budget`.

- **Mode II (Target-Shot Parity — Calibration-Budget Accounting):**
  Calibration samples are sized so that calibration shots satisfy `shots_calib = S * K_m(J) * N <= B`, while target circuits are evaluated with $J \times N$ shots for folded maps and matched Plain CDR to guarantee equal target expectation precision. Because target measurement shots ($J \times N \ge 1,000$) are added to calibration shots, total physical executions satisfy `shots_total = shots_calib + shots_target > B`. Mode II establishes pairwise resource parity between Folded and Plain CDR, but does *not* satisfy a strict total-shot budget ceiling.

- **Effect Size & Sign Convention:**
  - Paired difference: $\Delta = \text{Error}(\text{Folded}) - \text{Error}(\text{Plain})$
  - $\Delta < 0$ and Cohen's $d < 0$: Folded method achieves **lower error** than Plain CDR (Folded method outperforms Plain).
  - $\Delta > 0$ and Cohen's $d > 0$: Folded method achieves **higher error** than Plain CDR (Plain CDR outperforms Folded).
  - $\Delta = 0$: Tied performance (e.g., at $B=10\text{k}$ where folded search collapses to Plain).

## 2. Primary Deployable Arm C (Validation 80/20 with Full-Data Refit)

### Mode I: Inclusive Target Shots (Strict Total-Shot Ceiling)

 budget              method     rmse  rmse_ci_lower_95  rmse_ci_upper_95      mae  mae_ci_lower_95  mae_ci_upper_95
  10000           geometric 0.189844          0.157638          0.221929 0.140981         0.117317         0.168010
  10000 insertion_basepaper 0.189844          0.157638          0.221929 0.140981         0.117317         0.168010
  10000               plain 0.189844          0.157638          0.221929 0.140981         0.117317         0.168010
  10000            zne_cnot 0.189844          0.157638          0.221929 0.140981         0.117317         0.168010
  30000           geometric 0.161673          0.133846          0.188308 0.121784         0.100292         0.144964
  30000 insertion_basepaper 0.152880          0.128747          0.177166 0.115977         0.096204         0.137537
  30000               plain 0.140659          0.117700          0.164726 0.107848         0.089338         0.127860
  30000            zne_cnot 0.154115          0.128510          0.179293 0.115616         0.095126         0.138453
 100000           geometric 0.164973          0.134859          0.194331 0.124518         0.102376         0.148935
 100000 insertion_basepaper 0.142834          0.120409          0.163928 0.108459         0.089953         0.127738
 100000               plain 0.127062          0.107623          0.147429 0.098328         0.082829         0.116308
 100000            zne_cnot 0.142768          0.115328          0.170223 0.104159         0.083490         0.128091
 200000           geometric 0.143120          0.119136          0.167501 0.110377         0.090868         0.131156
 200000 insertion_basepaper 0.126618          0.103909          0.149348 0.098053         0.079968         0.117445
 200000               plain 0.125653          0.106980          0.145293 0.097385         0.082268         0.115196
 200000            zne_cnot 0.126125          0.100770          0.152895 0.095015         0.075896         0.118164

### Mode II: Target-Shot Parity (Calibration-Budget Accounting)

 budget                            method     rmse  rmse_ci_lower_95  rmse_ci_upper_95      mae  mae_ci_lower_95  mae_ci_upper_95
  10000                         geometric 0.187292          0.154363          0.218663 0.138568         0.114866         0.163662
  10000               insertion_basepaper 0.187292          0.154363          0.218663 0.138568         0.114866         0.163662
  10000                             plain 0.187292          0.154363          0.218663 0.138568         0.114866         0.163662
  10000           plain_matched_geometric 0.187292          0.154363          0.218663 0.138568         0.114866         0.163662
  10000 plain_matched_insertion_basepaper 0.187292          0.154363          0.218663 0.138568         0.114866         0.163662
  10000            plain_matched_zne_cnot 0.187292          0.154363          0.218663 0.138568         0.114866         0.163662
  10000                          zne_cnot 0.187292          0.154363          0.218663 0.138568         0.114866         0.163662
  30000                         geometric 0.190020          0.152956          0.224956 0.140100         0.112678         0.169015
  30000               insertion_basepaper 0.173196          0.142677          0.203669 0.126481         0.102689         0.151296
  30000                             plain 0.140460          0.117802          0.164195 0.108611         0.090139         0.128824
  30000           plain_matched_geometric 0.124836          0.100524          0.151569 0.094390         0.074708         0.116341
  30000 plain_matched_insertion_basepaper 0.126234          0.101455          0.153219 0.095008         0.075085         0.117513
  30000            plain_matched_zne_cnot 0.124970          0.100232          0.151899 0.094483         0.074910         0.116754
  30000                          zne_cnot 0.171362          0.137710          0.202960 0.125438         0.101198         0.151288
 100000                         geometric 0.166718          0.135900          0.196596 0.125950         0.102065         0.151849
 100000               insertion_basepaper 0.141399          0.118814          0.163672 0.107532         0.089127         0.127729
 100000                             plain 0.127056          0.107709          0.147062 0.098226         0.082792         0.116073
 100000           plain_matched_geometric 0.100327          0.077646          0.123723 0.075999         0.059357         0.095570
 100000 plain_matched_insertion_basepaper 0.099830          0.077381          0.122753 0.076161         0.059454         0.095984
 100000            plain_matched_zne_cnot 0.098797          0.075764          0.121742 0.075016         0.057880         0.094836
 100000                          zne_cnot 0.140689          0.112896          0.168881 0.103544         0.082947         0.127521
 200000                         geometric 0.144859          0.120324          0.170181 0.111254         0.091769         0.131835
 200000               insertion_basepaper 0.126725          0.103240          0.150468 0.097033         0.078920         0.117274
 200000                             plain 0.125632          0.106967          0.145215 0.097348         0.082247         0.115105
 200000           plain_matched_geometric 0.096863          0.074136          0.119589 0.073265         0.056616         0.093007
 200000 plain_matched_insertion_basepaper 0.095314          0.072494          0.118381 0.072027         0.055405         0.091802
 200000            plain_matched_zne_cnot 0.096614          0.073230          0.119717 0.072551         0.055091         0.092553
 200000                          zne_cnot 0.124249          0.098636          0.151064 0.093972         0.074730         0.116170

## 3. Primary Deployable Arm D (5-Fold Cross-Validation with Full-Data Refit)

### Mode I: Inclusive Target Shots (Strict Total-Shot Ceiling)

 budget              method     rmse  rmse_ci_lower_95  rmse_ci_upper_95      mae  mae_ci_lower_95  mae_ci_upper_95
  10000           geometric 0.189255          0.157394          0.222968 0.138360         0.115167         0.164742
  10000 insertion_basepaper 0.189255          0.157394          0.222968 0.138360         0.115167         0.164742
  10000               plain 0.189255          0.157394          0.222968 0.138360         0.115167         0.164742
  10000            zne_cnot 0.189255          0.157394          0.222968 0.138360         0.115167         0.164742
  30000           geometric 0.154425          0.128585          0.180855 0.114187         0.094839         0.134847
  30000 insertion_basepaper 0.143704          0.119575          0.169560 0.107507         0.089731         0.128520
  30000               plain 0.135804          0.114116          0.158054 0.103468         0.086536         0.122218
  30000            zne_cnot 0.147464          0.122471          0.171891 0.107678         0.088653         0.128289
 100000           geometric 0.151504          0.125280          0.178268 0.112555         0.093370         0.133758
 100000 insertion_basepaper 0.138476          0.117697          0.158861 0.105354         0.087760         0.124419
 100000               plain 0.127374          0.107568          0.148239 0.098518         0.082719         0.116733
 100000            zne_cnot 0.140950          0.114794          0.168523 0.101354         0.081587         0.124255
 200000           geometric 0.136738          0.114717          0.159552 0.104596         0.087554         0.123348
 200000 insertion_basepaper 0.124422          0.102275          0.146055 0.094518         0.077112         0.113687
 200000               plain 0.125619          0.106714          0.145568 0.097350         0.082038         0.115291
 200000            zne_cnot 0.124819          0.099986          0.151346 0.093767         0.075227         0.116192

### Mode II: Target-Shot Parity (Calibration-Budget Accounting)

 budget                            method     rmse  rmse_ci_lower_95  rmse_ci_upper_95      mae  mae_ci_lower_95  mae_ci_upper_95
  10000                         geometric 0.186166          0.153968          0.220959 0.135996         0.112904         0.162459
  10000               insertion_basepaper 0.186166          0.153968          0.220959 0.135996         0.112904         0.162459
  10000                             plain 0.186166          0.153968          0.220959 0.135996         0.112904         0.162459
  10000           plain_matched_geometric 0.186166          0.153968          0.220959 0.135996         0.112904         0.162459
  10000 plain_matched_insertion_basepaper 0.186166          0.153968          0.220959 0.135996         0.112904         0.162459
  10000            plain_matched_zne_cnot 0.186166          0.153968          0.220959 0.135996         0.112904         0.162459
  10000                          zne_cnot 0.186166          0.153968          0.220959 0.135996         0.112904         0.162459
  30000                         geometric 0.172992          0.144151          0.203182 0.125825         0.105258         0.148611
  30000               insertion_basepaper 0.167150          0.138013          0.196641 0.120571         0.100189         0.143671
  30000                             plain 0.135046          0.113774          0.156992 0.103295         0.086636         0.122099
  30000           plain_matched_geometric 0.125354          0.103734          0.148472 0.095185         0.078503         0.114234
  30000 plain_matched_insertion_basepaper 0.120003          0.097595          0.144693 0.090306         0.072820         0.110484
  30000            plain_matched_zne_cnot 0.120429          0.097305          0.144658 0.090235         0.072555         0.110526
  30000                          zne_cnot 0.164019          0.135158          0.194063 0.117866         0.096811         0.141363
 100000                         geometric 0.150102          0.124538          0.176263 0.111757         0.092779         0.132833
 100000               insertion_basepaper 0.134731          0.113315          0.156298 0.102263         0.084742         0.121377
 100000                             plain 0.127305          0.107544          0.148142 0.098402         0.082579         0.116731
 100000           plain_matched_geometric 0.108854          0.087708          0.132217 0.082952         0.067119         0.101816
 100000 plain_matched_insertion_basepaper 0.102111          0.078440          0.126888 0.077155         0.060093         0.097371
 100000            plain_matched_zne_cnot 0.101213          0.078250          0.125498 0.076941         0.060269         0.096509
 100000                          zne_cnot 0.138149          0.112050          0.164242 0.099433         0.079698         0.122384
 200000                         geometric 0.134645          0.113484          0.156437 0.103642         0.087329         0.121928
 200000               insertion_basepaper 0.123280          0.101569          0.144471 0.094211         0.076847         0.112889
 200000                             plain 0.125572          0.106739          0.145540 0.097333         0.082081         0.115349
 200000           plain_matched_geometric 0.104645          0.084231          0.126219 0.079535         0.063225         0.098402
 200000 plain_matched_insertion_basepaper 0.098048          0.074532          0.122176 0.073741         0.056907         0.094019
 200000            plain_matched_zne_cnot 0.098394          0.075530          0.121781 0.073761         0.056590         0.093396
 200000                          zne_cnot 0.125324          0.100168          0.151792 0.094062         0.075595         0.116687

## 4. Hypothesis Testing (Holm-Bonferroni Family M = 12)

Hypothesis tests are evaluated on independent circuit-level summaries across $N=30$ target circuits ($n_{\text{pairs}} = 900$ total evaluations per comparison). Multiple comparisons are controlled via monotone Holm-Bonferroni step-down correction over family size $M = 12$.

### 4.1 Primary Inferential Tests: Circuit-Level RMSE Differences

For each circuit $c \in \{1,\dots,30\}$, $\Delta_c^{\text{RMSE}} = \text{RMSE}_c(m) - \text{RMSE}_c(p(m))$ where $\text{RMSE}_c = \sqrt{\frac{1}{30}\sum_{s=1}^{30}(\hat{y}_{c,s} - y_{\text{ideal},c})^2}$. 95\% confidence intervals are derived from a 2-stage hierarchical cluster bootstrap (2,000 replicates, resampling circuits then seeds).

#### Mode I Inclusive (Strict Total-Shot Ceiling) — Arm C (Validation 80/20 Refit) [Primary RMSE]

 budget              method  mean_delta_rmse  ci_lower_rmse_95  ci_upper_rmse_95  cohen_d_rmse  wilcoxon_stat_rmse  p_value_raw_rmse  p_value_holm_rmse  significant_05_rmse
  10000           geometric         0.000000          0.000000          0.000000      0.000000                 0.0          1.000000           1.000000                False
  10000 insertion_basepaper         0.000000          0.000000          0.000000      0.000000                 0.0          1.000000           1.000000                False
  10000            zne_cnot         0.000000          0.000000          0.000000      0.000000                 0.0          1.000000           1.000000                False
  30000           geometric         0.018744          0.009170          0.028185      0.833095                47.0          0.000039           0.000468                 True
  30000 insertion_basepaper         0.011473          0.002088          0.021040      0.543843               104.0          0.007111           0.064003                False
  30000            zne_cnot         0.011736          0.001229          0.021826      0.491024               107.0          0.008705           0.069644                False
 100000           geometric         0.032412          0.015497          0.048684      0.764761                59.0          0.000153           0.001682                 True
 100000 insertion_basepaper         0.014338         -0.000380          0.028542      0.392974               141.0          0.060565           0.423957                False
 100000            zne_cnot         0.009718         -0.004477          0.021662      0.293442               155.0          0.114177           0.685060                False
 200000           geometric         0.014051          0.005433          0.022684      0.618373                88.0          0.002188           0.021878                 True
 200000 insertion_basepaper        -0.002177         -0.015257          0.011462     -0.059475               205.0          0.583757           1.000000                False
 200000            zne_cnot        -0.005247         -0.014880          0.004428     -0.213972               157.0          0.124134           0.685060                False

#### Mode I Inclusive (Strict Total-Shot Ceiling) — Arm D (5-Fold CV Refit) [Primary RMSE]

 budget              method  mean_delta_rmse  ci_lower_rmse_95  ci_upper_rmse_95  cohen_d_rmse  wilcoxon_stat_rmse  p_value_raw_rmse  p_value_holm_rmse  significant_05_rmse
  10000           geometric         0.000000          0.000000          0.000000      0.000000                 0.0          1.000000           1.000000                False
  10000 insertion_basepaper         0.000000          0.000000          0.000000      0.000000                 0.0          1.000000           1.000000                False
  10000            zne_cnot         0.000000          0.000000          0.000000      0.000000                 0.0          1.000000           1.000000                False
  30000           geometric         0.016592          0.007393          0.025833      0.784313                39.0          0.000014           0.000168                 True
  30000 insertion_basepaper         0.006085         -0.003654          0.015629      0.273311               166.0          0.177193           0.911322                False
  30000            zne_cnot         0.009280         -0.001968          0.019163      0.368168               138.0          0.052263           0.418107                False
 100000           geometric         0.021421          0.010180          0.031803      0.800965                44.0          0.000027           0.000296                 True
 100000 insertion_basepaper         0.011084         -0.003282          0.024715      0.321098               162.0          0.151887           0.911322                False
 100000            zne_cnot         0.008703         -0.002741          0.018977      0.343445               151.0          0.096102           0.672711                False
 200000           geometric         0.009422          0.003923          0.015057      0.733605                65.0          0.000283           0.002833                 True
 200000 insertion_basepaper        -0.004019         -0.017751          0.009812     -0.106472               179.0          0.280087           1.000000                False
 200000            zne_cnot        -0.006288         -0.014352          0.002046     -0.299220               119.0          0.018529           0.166765                False

#### Mode II Parity (Calibration-Budget Accounting) — Arm C (Validation 80/20 Refit) [Primary RMSE]

 budget              method  mean_delta_rmse  ci_lower_rmse_95  ci_upper_rmse_95  cohen_d_rmse  wilcoxon_stat_rmse  p_value_raw_rmse  p_value_holm_rmse  significant_05_rmse
  10000           geometric         0.000000          0.000000          0.000000      0.000000                 0.0      1.000000e+00       1.000000e+00                False
  10000 insertion_basepaper         0.000000          0.000000          0.000000      0.000000                 0.0      1.000000e+00       1.000000e+00                False
  10000            zne_cnot         0.000000          0.000000          0.000000      0.000000                 0.0      1.000000e+00       1.000000e+00                False
  30000           geometric         0.060219          0.042612          0.076951      1.371176                 0.0      1.862645e-09       2.235174e-08                 True
  30000 insertion_basepaper         0.045734          0.029766          0.061419      1.159446                 4.0      1.303852e-08       7.823110e-08                 True
  30000            zne_cnot         0.043242          0.029539          0.057043      1.268894                 0.0      1.862645e-09       2.235174e-08                 True
 100000           geometric         0.063925          0.047984          0.079445      1.570244                 0.0      1.862645e-09       2.235174e-08                 True
 100000 insertion_basepaper         0.044118          0.031346          0.056164      1.404087                 0.0      1.862645e-09       2.235174e-08                 True
 100000            zne_cnot         0.039768          0.029471          0.049547      1.720185                 0.0      1.862645e-09       2.235174e-08                 True
 200000           geometric         0.049505          0.038233          0.060535      1.702440                 1.0      3.725290e-09       2.607703e-08                 True
 200000 insertion_basepaper         0.033316          0.021197          0.045727      1.014337                20.0      6.910414e-07       2.764165e-06                 True
 200000            zne_cnot         0.027906          0.020072          0.035225      1.529137                 9.0      6.146729e-08       3.073364e-07                 True

#### Mode II Parity (Calibration-Budget Accounting) — Arm D (5-Fold CV Refit) [Primary RMSE]

 budget              method  mean_delta_rmse  ci_lower_rmse_95  ci_upper_rmse_95  cohen_d_rmse  wilcoxon_stat_rmse  p_value_raw_rmse  p_value_holm_rmse  significant_05_rmse
  10000           geometric         0.000000          0.000000          0.000000      0.000000                 0.0      1.000000e+00       1.000000e+00                False
  10000 insertion_basepaper         0.000000          0.000000          0.000000      0.000000                 0.0      1.000000e+00       1.000000e+00                False
  10000            zne_cnot         0.000000          0.000000          0.000000      0.000000                 0.0      1.000000e+00       1.000000e+00                False
  30000           geometric         0.045731          0.031501          0.059525      1.351790                 0.0      1.862645e-09       2.235174e-08                 True
  30000 insertion_basepaper         0.045464          0.029675          0.060746      1.233210                 0.0      1.862645e-09       2.235174e-08                 True
  30000            zne_cnot         0.041772          0.028359          0.055054      1.330880                 2.0      5.587935e-09       3.911555e-08                 True
 100000           geometric         0.040467          0.028323          0.052337      1.383525                 0.0      1.862645e-09       2.235174e-08                 True
 100000 insertion_basepaper         0.036666          0.023865          0.049694      1.145691                 3.0      9.313226e-09       5.587935e-08                 True
 100000            zne_cnot         0.036064          0.025091          0.046169      1.520356                 1.0      3.725290e-09       3.352761e-08                 True
 200000           geometric         0.031456          0.022813          0.040672      1.490609                 1.0      3.725290e-09       3.352761e-08                 True
 200000 insertion_basepaper         0.028290          0.015504          0.041730      0.789334                44.0      2.688542e-05       1.075417e-04                 True
 200000            zne_cnot         0.026975          0.019054          0.034767      1.444305                11.0      1.024455e-07       5.122274e-07                 True

### 4.2 Secondary Sensitivity Analysis: Circuit-Level MAE Differences

For each circuit $c \in \{1,\dots,30\}$, $\Delta_c^{\text{MAE}} = \text{MAE}_c(m) - \text{MAE}_c(p(m))$ where $\text{MAE}_c = \frac{1}{30}\sum_{s=1}^{30}|\hat{y}_{c,s} - y_{\text{ideal},c}|$.

#### Mode I Inclusive (Strict Total-Shot Ceiling) — Arm C (Validation 80/20 Refit) [Secondary MAE]

 budget              method  mean_delta_mae  ci_lower_mae_95  ci_upper_mae_95  cohen_d_mae  wilcoxon_stat_mae  p_value_raw_mae  p_value_holm_mae  significant_05_mae
  10000           geometric        0.000000         0.000000         0.000000     0.000000                0.0         1.000000          1.000000               False
  10000 insertion_basepaper        0.000000         0.000000         0.000000     0.000000                0.0         1.000000          1.000000               False
  10000            zne_cnot        0.000000         0.000000         0.000000     0.000000                0.0         1.000000          1.000000               False
  30000           geometric        0.013936         0.006389         0.021680     0.836180               49.0         0.000050          0.000596                True
  30000 insertion_basepaper        0.008129         0.001242         0.015046     0.574832               90.0         0.002560          0.023041                True
  30000            zne_cnot        0.007768        -0.000520         0.015482     0.443448              107.0         0.008705          0.069644               False
 100000           geometric        0.026189         0.011995         0.040428     0.730510               67.0         0.000345          0.003795                True
 100000 insertion_basepaper        0.010131        -0.002583         0.023094     0.315538              160.0         0.140283          0.981981               False
 100000            zne_cnot        0.005830        -0.004775         0.016701     0.214506              181.0         0.298844          1.000000               False
 200000           geometric        0.012993         0.005018         0.020748     0.631837               70.0         0.000460          0.004601                True
 200000 insertion_basepaper        0.000668        -0.011982         0.013255     0.019761              219.0         0.792159          1.000000               False
 200000            zne_cnot       -0.002369        -0.011963         0.007109    -0.097226              180.0         0.289366          1.000000               False

#### Mode I Inclusive (Strict Total-Shot Ceiling) — Arm D (5-Fold CV Refit) [Secondary MAE]

 budget              method  mean_delta_mae  ci_lower_mae_95  ci_upper_mae_95  cohen_d_mae  wilcoxon_stat_mae  p_value_raw_mae  p_value_holm_mae  significant_05_mae
  10000           geometric        0.000000         0.000000         0.000000     0.000000                0.0         1.000000          1.000000               False
  10000 insertion_basepaper        0.000000         0.000000         0.000000     0.000000                0.0         1.000000          1.000000               False
  10000            zne_cnot        0.000000         0.000000         0.000000     0.000000                0.0         1.000000          1.000000               False
  30000           geometric        0.010719         0.004717         0.016921     0.781139               41.0         0.000018          0.000219                True
  30000 insertion_basepaper        0.004039        -0.003351         0.011637     0.230460              173.0         0.228553          1.000000               False
  30000            zne_cnot        0.004210        -0.003868         0.011641     0.232143              163.0         0.157948          1.000000               False
 100000           geometric        0.014037         0.006653         0.021459     0.796201               50.0         0.000056          0.000615                True
 100000 insertion_basepaper        0.006836        -0.004543         0.018730     0.228349              192.0         0.416130          1.000000               False
 100000            zne_cnot        0.002836        -0.005776         0.012067     0.128246              227.0         0.919297          1.000000               False
 200000           geometric        0.007246         0.002785         0.011476     0.738612               60.0         0.000170          0.001699                True
 200000 insertion_basepaper       -0.002832        -0.015739         0.009892    -0.081315              181.0         0.298844          1.000000               False
 200000            zne_cnot       -0.003583        -0.011692         0.005090    -0.168079              149.0         0.087939          0.791447               False

#### Mode II Parity (Calibration-Budget Accounting) — Arm C (Validation 80/20 Refit) [Secondary MAE]

 budget              method  mean_delta_mae  ci_lower_mae_95  ci_upper_mae_95  cohen_d_mae  wilcoxon_stat_mae  p_value_raw_mae  p_value_holm_mae  significant_05_mae
  10000           geometric        0.000000         0.000000         0.000000     0.000000                0.0     1.000000e+00      1.000000e+00               False
  10000 insertion_basepaper        0.000000         0.000000         0.000000     0.000000                0.0     1.000000e+00      1.000000e+00               False
  10000            zne_cnot        0.000000         0.000000         0.000000     0.000000                0.0     1.000000e+00      1.000000e+00               False
  30000           geometric        0.045710         0.032359         0.059781     1.345612                0.0     1.862645e-09      2.235174e-08                True
  30000 insertion_basepaper        0.031473         0.020894         0.043346     1.225813                3.0     9.313226e-09      7.450581e-08                True
  30000            zne_cnot        0.030955         0.021510         0.041293     1.430560                0.0     1.862645e-09      2.235174e-08                True
 100000           geometric        0.049951         0.036712         0.063691     1.434369                1.0     3.725290e-09      3.352761e-08                True
 100000 insertion_basepaper        0.031371         0.020149         0.043206     1.053923               14.0     2.048910e-07      1.229346e-06                True
 100000            zne_cnot        0.028528         0.021523         0.036146     1.710658                0.0     1.862645e-09      2.235174e-08                True
 200000           geometric        0.037989         0.028408         0.047461     1.577064               10.0     8.009374e-08      5.606562e-07                True
 200000 insertion_basepaper        0.025006         0.013606         0.036788     0.808387               40.0     1.597777e-05      6.391108e-05                True
 200000            zne_cnot        0.021421         0.014631         0.028185     1.319019               18.0     4.712492e-07      2.356246e-06                True

#### Mode II Parity (Calibration-Budget Accounting) — Arm D (5-Fold CV Refit) [Secondary MAE]

 budget              method  mean_delta_mae  ci_lower_mae_95  ci_upper_mae_95  cohen_d_mae  wilcoxon_stat_mae  p_value_raw_mae  p_value_holm_mae  significant_05_mae
  10000           geometric        0.000000         0.000000         0.000000     0.000000                0.0     1.000000e+00      1.000000e+00               False
  10000 insertion_basepaper        0.000000         0.000000         0.000000     0.000000                0.0     1.000000e+00      1.000000e+00               False
  10000            zne_cnot        0.000000         0.000000         0.000000     0.000000                0.0     1.000000e+00      1.000000e+00               False
  30000           geometric        0.030640         0.021406         0.040973     1.419754                0.0     1.862645e-09      2.235174e-08                True
  30000 insertion_basepaper        0.030266         0.019569         0.041897     1.213461                1.0     3.725290e-09      4.097819e-08                True
  30000            zne_cnot        0.027631         0.018754         0.037782     1.322017                8.0     4.656613e-08      3.725290e-07                True
 100000           geometric        0.028805         0.020459         0.037588     1.441406                3.0     9.313226e-09      9.313226e-08                True
 100000 insertion_basepaper        0.025108         0.014228         0.037314     0.830846               29.0     3.239140e-06      1.943484e-05                True
 100000            zne_cnot        0.022493         0.014968         0.030865     1.279629               13.0     1.639128e-07      1.147389e-06                True
 200000           geometric        0.024107         0.016971         0.031912     1.365890                7.0     3.539026e-08      3.185123e-07                True
 200000 insertion_basepaper        0.020470         0.008626         0.033132     0.603508               72.0     5.548261e-04      2.219304e-03                True
 200000            zne_cnot        0.020301         0.013049         0.027471     1.252144               31.0     4.421920e-06      2.210960e-05                True

## 5. Diagnostic Shot-Accounting Summary (Derived Reporting View)

*Mean quantum shot allocations across evaluation arms and modes. In Arm B (`arm_B_val_no_refit`), diagnostic fields reflect the actual 80/20 split ($S_{\text{tr}} = \lfloor 0.8 S \rfloor$, $S_{\text{val}} = S - S_{\text{tr}}$).*

            mode                arm  shots_calib  shots_train  shots_val  shots_target  shots_total
mode_i_inclusive     arm_A_fixed_J2      83250.0      83250.0        0.0        1750.0      85000.0
mode_i_inclusive     arm_A_fixed_J3      81750.0      81750.0        0.0        2500.0      84250.0
mode_i_inclusive    arm_A_plain_ols      84000.0      84000.0        0.0        1000.0      85000.0
mode_i_inclusive arm_B_val_no_refit      81916.5      64866.9    17049.6        2515.7      84432.2
mode_i_inclusive    arm_C_val_refit      81916.5      81916.5        0.0        2515.7      84432.2
mode_i_inclusive     arm_D_cv_refit      82400.1      82400.1        0.0        2179.4      84579.5
mode_i_inclusive       arm_E_oracle      82311.7      82311.7        0.0        2215.0      84526.7
mode_i_inclusive  arm_F_loocv_refit      82403.7      82403.7        0.0        2173.0      84576.7
  mode_ii_parity     arm_A_fixed_J2      85000.0      85000.0        0.0        1857.1      86857.1
  mode_ii_parity     arm_A_fixed_J3      84571.4      84571.4        0.0        2714.3      87285.7
  mode_ii_parity    arm_A_plain_ols      85000.0      85000.0        0.0        1000.0      86000.0
  mode_ii_parity arm_B_val_no_refit      84699.8      67455.6    17244.2        2858.0      87557.9
  mode_ii_parity    arm_C_val_refit      84699.8      84699.8        0.0        2858.0      87557.9
  mode_ii_parity     arm_D_cv_refit      84758.3      84758.3        0.0        2438.2      87196.5
  mode_ii_parity       arm_E_oracle      84725.2      84725.2        0.0        2496.0      87221.2
  mode_ii_parity  arm_F_loocv_refit      84760.3      84760.3        0.0        2435.6      87196.0

