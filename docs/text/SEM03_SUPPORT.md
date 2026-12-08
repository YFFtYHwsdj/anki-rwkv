# SEM03 frozen support screen

Baseline `c96289ee`. CPU replay only. No learning, updates, encoder inference or scheduling simulation. All outputs are local under [sem03-support](../../artifacts/text-pilot/sem03-support/). Run from the repository root with the frozen SEM01 inputs available.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
py=data/text-data/mps-env/bin/python
"$py" -m unittest scripts.text.check_core.SupportTests
"$py" -m scripts.text.sem01 support
bash scripts/text/run.sh check
ruff check scripts/text
ruff format --check scripts/text
git diff --check
```

## Compression

Slice 1 uses FP32 4096 prefixes renormalized per vector. Frozen history, scoring masks, group permutations (501–503), FP32 channel rounding and float64 loss arithmetic follow SEM01. AD46 pools folds 2–4 (139 users), AD49 uses 46 bucket users and AD50 uses eight Language users. Use point gates on event-weighted First Instant gain G = Off LL minus On LL, G/G4096 ≥ .95, positive equal-user G and positive own Perm minus On, and Repeat Instant and Curve LL minus reference ≤ .001 each. T95 = G − .95 G4096. Paired percentile intervals use 10,000 user draws (seed 20261208, within fold for AD46). Intervals are descriptive, with no multiple-testing adjustment. See scores.json for both weightings, all LLs and paired intervals.

|Panel|Dim|Retention [95% CI]|T95 [95% CI]|Equal G|Perm − On|Repeat I Δ|Repeat C Δ|Pass|
|---|---|---|---|---|---|---|---|---|
| AD46|MRL512|0.9958693 [0.9281213, 1.0620685]|0.0002801 [-0.0001211, 0.0007112]|0.0040899|0.0080791|-0.0000204|-0.0000311|True |
| AD46|MRL256|1.0261858 [0.9438839, 1.1090794]|0.0004653 [-0.0000356, 0.0009629]|0.0042860|0.0084911|-0.0001342|-0.0001728|True |
| AD46|MRL128|1.0306664 [0.9275188, 1.1342851]|0.0004927 [-0.0001261, 0.0010942]|0.0040215|0.0088236|-0.0000089|0.0000727|True |
| AD49|MRL512|1.0397852 [0.9651926, 1.1355864]|0.0007385 [0.0001040, 0.0015276]|0.0077920|0.0106184|-0.0000747|-0.0003595|True |
| AD49|MRL256|0.9754409 [0.8669479, 1.0852007]|0.0002093 [-0.0006067, 0.0010910]|0.0067739|0.0102347|0.0007973|0.0003723|True |
| AD49|MRL128|0.9682179 [0.8040079, 1.1162210]|0.0001498 [-0.0011110, 0.0013041]|0.0063221|0.0103872|0.0012630|0.0006114|False |
| AD50|MRL512|0.9641736 [0.9089008, 0.9895064]|0.0002635 [-0.0003089, 0.0013943]|0.0220732|0.0135823|-0.0000202|-0.0000208|True |
| AD50|MRL256|0.9553536 [0.8422760, 0.9896312]|0.0000995 [-0.0008895, 0.0012444]|0.0217973|0.0133811|0.0000894|0.0000546|True |
| AD50|MRL128|0.9706303 [0.7811368, 1.0329414]|0.0003836 [-0.0014827, 0.0023303]|0.0221026|0.0139256|0.0001353|0.0001697|True |

Geometry averages over nonempty query × history groups for cosine population SD, beta-16 event ESS divided by group size and maximum event weight. Correlation and strict opposite-sign fraction use per-query evidence vs 4096 including zeros in the denominator.

|Panel|Target|Dim|SD|ESS/N|Max|Corr|Flip|
|---|---|---|---|---|---|---|---|
| AD46|first|8B|0.0615067|0.3951800|0.2471107|1.0000000|0.0000000 |
| AD46|first|MRL512|0.0696232|0.3603199|0.2587012|0.9508362|0.0723780 |
| AD46|first|MRL256|0.0776088|0.3294693|0.2718571|0.9091494|0.1033300 |
| AD46|first|MRL128|0.0880052|0.2968064|0.2880407|0.8585327|0.1315110 |
| AD46|instant|8B|0.0670231|0.2942550|0.1435381|1.0000000|0.0000000 |
| AD46|instant|MRL512|0.0750375|0.2664689|0.1482916|0.9717779|0.0585350 |
| AD46|instant|MRL256|0.0834935|0.2383542|0.1556249|0.9460623|0.0775016 |
| AD46|instant|MRL128|0.0940420|0.2100119|0.1645699|0.9108812|0.1079137 |
| AD49|first|8B|0.0600808|0.4117331|0.2530119|1.0000000|0.0000000 |
| AD49|first|MRL512|0.0684734|0.3736199|0.2658482|0.9489082|0.0622906 |
| AD49|first|MRL256|0.0764603|0.3411784|0.2797661|0.9116465|0.0865062 |
| AD49|first|MRL128|0.0867461|0.3068417|0.2968779|0.8601049|0.1189461 |
| AD49|instant|8B|0.0642096|0.3018813|0.1425623|1.0000000|0.0000000 |
| AD49|instant|MRL512|0.0728548|0.2718607|0.1475083|0.9645767|0.0535308 |
| AD49|instant|MRL256|0.0821390|0.2404821|0.1539061|0.9315906|0.0808656 |
| AD49|instant|MRL128|0.0927598|0.2091069|0.1646628|0.8925390|0.1002278 |
| AD50|first|8B|0.0526618|0.3989473|0.1067301|1.0000000|0.0000000 |
| AD50|first|MRL512|0.0568570|0.4050864|0.0935461|0.9878784|0.0471997 |
| AD50|first|MRL256|0.0602764|0.4026749|0.0866327|0.9747610|0.0665727 |
| AD50|first|MRL128|0.0689872|0.3610467|0.0894684|0.9587822|0.0929905 |
| AD50|instant|8B|0.0569983|0.3667168|0.0954459|1.0000000|0.0000000 |
| AD50|instant|MRL512|0.0612223|0.3727130|0.0848889|0.9841741|0.0644034 |
| AD50|instant|MRL256|0.0644486|0.3693967|0.0791723|0.9662549|0.0838336 |
| AD50|instant|MRL128|0.0728421|0.3322039|0.0826248|0.9422873|0.1289161 |

## Evidence volume

Slice 2 uses 4096 only. Within each eligible first-history or review-history group at beta 4 and 16, sum event softmax weights by card. Rho is event squared mass divided by aggregated card squared mass. Recompute softmax u over distinct cards, K = 1/sum(u²), r = positive part of u − 1/C, V = sum(r)³/sum(r²), zero for uniform weights. Empty groups have zero contribution and are excluded from channel bins. H counts distinct eligible cards across both groups. K cuts are 2, 4, 8 (left closed), rho cuts .25, .5, .9 and V cuts 0, 1, 4 (right closed). H0–3 cover 1–15, 16–63, 64–255 and ≥256. Low means V ≤ 1. Require consistent positive low-V focus derivatives across panels and weightings, useful high-V channels and persistence within H before considering a valve. Sparse cells cannot establish stability.

B is four times the uniform mean of recall times group-centered outcome. Each focus F contributes B plus F − B. The two asinh channels stay intact. e_bg = sum(B)/3. For total logit movement d = gate × e, differentiate loss at z + t d. KARL averages member losses and derivatives (p − y)d. Language averages probabilities first and multiplies mean p(1−p)d by (mean p − y)/(mean p × (1−mean p)). For channel attribution replace d in the derivative at On with gate × (F − B)/6. Background uses gate × e_bg.

[diagnostics.json](../../artifacts/text-pilot/sem03-support/diagnostics.json) contains all populated cells for First Instant, Repeat Instant and Repeat Curve. Each event/equal vector gives mean H, absolute d, On − Off LL, L′(0), L′(1), half − On LL, signed e_bg, absolute e_bg, background derivative at On, background-only LL minus Off and focus derivative at On. All rows sum the four focus derivatives for the final column. Individual channel rows use only that channel. detail-*.npz stores event arrays in frozen order. stats axes are query, history group, beta and (rho, K, V, ESS/N, max). parts stores the asinh channel and two centered focus channels per group.

|Panel|Target|Events|Users|On − Off|L′0|L′1|Half − On|Abs bg|BG derivative|BG alone Δ|Focus derivative|
|---|---|---|---|---|---|---|---|---|---|---|---|
| AD46|first|21291|139|-0.0061073|-0.0097651|-0.0025132|0.0021460|0.0791637|0.0027419|0.0013207|-0.0035587 |
| AD46|instant|3058|139|-0.0031508|-0.0047141|-0.0016089|0.0011870|0.1048002|0.0008537|0.0002350|-0.0015909 |
| AD46|curve|3058|139|-0.0037871|-0.0054225|-0.0021759|0.0014874|0.1048002|0.0006186|-0.0000371|-0.0017436 |
| AD49|first|6566|46|-0.0082251|-0.0127780|-0.0037789|0.0029862|0.0829574|0.0025663|0.0009083|-0.0039507 |
| AD49|instant|878|46|-0.0013644|-0.0032587|0.0005128|0.0002104|0.1030091|0.0048629|0.0044219|-0.0030174 |
| AD49|curve|878|46|-0.0004904|-0.0024392|0.0014307|-0.0002390|0.1030091|0.0062469|0.0057659|-0.0032192 |
| AD50|first|2839|8|-0.0185919|-0.0224663|-0.0147807|0.0083322|0.0416711|-0.0032579|-0.0041682|-0.0073464 |
| AD50|instant|9161|8|-0.0004430|-0.0016790|0.0007540|-0.0000829|0.0398213|0.0002545|0.0002717|0.0003182 |
| AD50|curve|9161|8|-0.0005050|-0.0017610|0.0007122|-0.0000569|0.0398213|0.0003331|0.0003399|0.0002168 |

## First Instant channel checks

Each entry gives the event/equal-user focus derivative at On in millionths. Columns within each axis follow the four bins above. Each H column pairs low and high V with a comma. A dash means no observations. The full JSON includes cell counts, both repeat heads and all other derivatives.

|Panel|Channel|K bins|Rho bins|V bins|H0|H1|H2|H3|
|---|---|---|---|---|---|---|---|---|
| AD46|new4|842.8/842.8 · 2504.4/2542.5 · -193.6/-342.5 · -558.6/-550.2|— · — · — · -489.0/-327.6|0.0/0.0 · -300.6/-164.3 · -593.0/-780.4 · -505.8/-543.4|109.5/138.4, 9210.6/9210.6|-457.3/-424.1, -454.3/-618.8|-1559.8/-1664.0, -623.9/-736.3|-4797.7/-4797.7, -456.1/-490.4 |
| AD46|new16|-6275.5/-5426.1 · -3908.7/-2138.4 · -3390.1/-2888.4 · -2414.8/-1898.8|— · — · — · -2790.6/-2149.6|0.0/0.0 · -2766.6/-2119.9 · -3325.5/-2772.5 · -2267.5/-2598.1|566.7/595.0, -3349.6/-1220.5|-5160.6/-5252.3, -1620.6/-1506.3|-9737.4/-15797.1, -3265.2/-3783.7|-5984.5/-11832.9, -3096.6/-2175.9 |
| AD46|review4|316.0/290.9 · 242.2/788.2 · 394.5/281.0 · -160.0/-269.2|-8.9/-64.2 · -490.6/-450.0 · -225.7/-303.3 · 178.5/-13.7|0.0/0.0 · 105.6/-57.5 · -191.4/104.8 · -305.6/-631.8|-206.5/-554.9, —|291.1/176.6, 564.0/1342.0|7.0/-7.7, -381.5/-224.0|-102.0/58.2, -64.0/-2.7 |
| AD46|review16|-703.2/-1827.6 · 456.8/1157.5 · 140.1/317.4 · -628.5/-915.2|-842.7/-7636.9 · -2516.4/-3632.6 · -1470.9/-1744.2 · 262.6/-200.9|0.0/0.0 · 288.8/-244.9 · -772.3/-613.9 · -769.9/-2229.4|-1137.7/-2178.3, 27933.3/27933.3|885.3/299.6, 409.0/2.2|-120.1/-106.5, -1059.8/-585.9|-2213.5/2747.1, -442.2/-73.8 |
| AD49|new4|1166.0/1166.0 · -103.3/-103.3 · 1428.8/1416.2 · -704.0/-724.9|— · — · — · -605.6/-576.9|0.0/0.0 · -250.8/-114.4 · -829.2/-1144.4 · -622.7/-856.5|496.7/483.5, 15604.1/15604.1|-693.2/95.4, -1347.7/-1294.1|-694.1/-1114.1, -654.5/-379.8|—, -618.7/-852.4 |
| AD49|new16|-3514.6/-1717.6 · -5822.8/-5668.5 · -4418.5/-4047.6 · -2481.5/-1742.7|— · — · — · -2942.5/-2729.4|0.0/0.0 · -4141.2/-3623.8 · -3115.2/-2929.6 · -2387.2/-2151.0|402.2/560.1, 6482.4/10334.5|-9546.4/-6792.8, -2886.6/-3075.1|-11073.2/-19889.8, -2662.8/-1302.9|-11354.6/-23627.8, -3505.7/-4972.7 |
| AD49|review4|47.7/67.5 · -296.6/519.7 · -55.9/211.9 · -81.4/165.7|254.2/204.0 · 190.6/152.9 · -113.7/-92.1 · -45.9/-272.2|0.0/0.0 · 6.6/22.7 · -168.1/-446.0 · -325.9/-289.3|-331.7/-716.6, —|-128.6/-182.6, -395.7/-2018.5|68.8/563.5, -132.3/-401.2|620.6/-124.4, -236.9/-382.4 |
| AD49|review16|-542.7/-3604.3 · -1761.3/-2388.9 · 649.7/252.7 · -482.3/-823.6|62.6/-882.0 · -3885.2/-3005.4 · -1607.5/-1194.2 · 13.0/-812.5|0.0/0.0 · -639.3/-1147.1 · -322.9/1701.9 · -726.1/892.7|-1113.2/-2707.0, —|-299.2/-1524.5, -3856.9/-971.1|-219.1/2377.8, 233.6/3426.7|-16563.6/-19863.4, -986.2/-1683.6 |
| AD50|new4|-1522.4/-1522.4 · -1158.1/-1302.6 · 367.2/347.1 · -1050.3/-1468.1|— · — · — · -1035.8/-1421.4|0.0/0.0 · -253.6/-391.4 · -919.5/-1404.9 · -1523.1/-1796.3|-184.6/-182.9, —|-343.4/-525.8, -3524.8/-2240.4|129.7/-199.2, -1426.1/-1570.7|-3910.9/-3910.9, -551.3/-1557.8 |
| AD50|new16|-1773.6/-7162.1 · -18213.8/-23831.9 · -9181.3/-8569.9 · -3682.2/-4745.0|— · — · — · -4554.8/-5699.7|0.0/0.0 · -3474.4/-4679.8 · -5921.2/-7174.5 · -3627.2/-4692.3|-352.8/-370.7, -1218.4/-2842.9|6151.4/4033.3, -7926.7/-7617.8|-11622.3/-13559.5, -4758.5/-5024.2|-9897.7/-60935.5, -3455.5/-12505.1 |
| AD50|review4|0.0/0.0 · -550.7/-763.0 · 77.0/741.4 · -289.7/-334.7|-510.8/-278.8 · -139.3/-118.3 · -103.7/-331.0 · -43.6/-1067.9|0.0/0.0 · 242.9/409.7 · -279.1/-328.9 · -619.5/-558.5|-417.2/-427.9, —|652.6/732.1, -728.4/-774.8|-160.2/-319.9, -550.6/-519.5|-122.8/-122.8, -210.6/-230.4 |
| AD50|review16|-921.6/-783.2 · -199.9/974.0 · -3917.6/-7151.6 · -1592.7/-2017.8|-464.1/-770.0 · -2798.3/-3254.3 · -1920.8/-5372.9 · -1600.6/-8015.1|0.0/0.0 · -837.0/-3308.2 · -1834.3/-2233.4 · -1704.9/-2443.6|-1513.7/-1418.3, -911.9/-1117.0|1159.2/2583.0, 1365.1/891.0|-1331.2/-6311.2, -2937.9/-3066.9|-3902.3/-12402.2, -810.6/-585.0 |

## Decision and cost

512 and 256 clear all point gates. Prefer 256 for the smallest passing cache (16× fewer coordinates), or 512 for more margin on AD49. Only AD49 at 512 has a positive lower T95 bound. No dimension establishes 95% retention across all panels by interval. At 128 AD49 Repeat Instant regresses by 0.001263.

Keep R50 unchanged. Skip Slice 3. Low nonzero V on new-history beta 16 has negative First derivatives on all panels. Review-history beta 4 looks harmful by event at low nonzero V, but AD46 changes sign under equal weighting and within H0 the low group is beneficial everywhere. Background alone hurts KARL First and helps Language First. Half amplitude hurts First everywhere. There is no stable first-stage signal to justify testing a valve or NoBG. The half-step is a diagnostic only. These observational strata cannot identify causal mechanisms.

The complete run took 40.05 s inside support (29.39 s compression including copies, scoring and bootstrap), 42.46 s wall including launch, 38.92 process CPU seconds through serialization and 707.7 MiB peak RSS on macOS. One Torch CPU thread, one interop thread. Output occupies 143 MiB. The external time utility printed wall time but failed its additional sysctl query in the sandbox. Resource figures use Python getrusage in run.json. An earlier partial run stopped on a label lookup after 30.57 s and was superseded.
