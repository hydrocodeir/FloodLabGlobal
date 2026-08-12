این مخزن را از روی **کد اصلی `app.py`، فایل‌های Setup و منابع رسمی دیتاست‌های Google Earth Engine** بررسی کردم. ساختار پروژه جالب است، ولی اسم *Flood Risk Explorer* کمی از خودش جلو زده است، چون چیزی که واقعاً محاسبه می‌کند **ریسک سیل به معنای کامل علمی نیست**. پروژه دو خروجی اصلی دارد:

1. **Flood Susceptibility Mapping** با روش **AHP + GIS-MCDA**
2. **Flood Inundation Mapping** با **Sentinel-1 SAR + Thresholding**

یعنی نه مدل هیدرولوژیکی مثل HEC-HMS است، نه هیدرودینامیکی مثل HEC-RAS، نه Machine Learning. یک سیستم **Rule-based / Remote Sensing / Multi-Criteria Decision Analysis** است. 

---

# 1. معماری کلی FloodApp

ساختار خیلی ساده است:

**کاربر → Streamlit → Python → Google Earth Engine → پردازش ابری → Thumbnail + Statistics**

تقریباً تمام محاسبات رستری داخل Earth Engine انجام می‌شود. خود برنامه آرایه‌های پیکسلی را دانلود یا ذخیره نمی‌کند و فقط تصویر رندرشده و آمار خلاصه را می‌گیرد. همچنین داده‌ها بین sessionها ذخیره نمی‌شوند. 

فناوری‌های اصلی هم فقط این‌ها هستند:

- Python
- Streamlit
- Google Earth Engine Python API
- NumPy برای محاسبه AHP

در `requirements.txt` عملاً فقط `streamlit` و `earthengine-api` صریحاً تعریف شده‌اند. 

---

# 2. نوع روش پژوهش

از دید یک مقاله علمی، روش را می‌توان این‌طور طبقه‌بندی کرد:

> **Integrated GIS-based Multi-Criteria Flood Susceptibility Assessment and SAR-based Flood Inundation Detection**

دو مسیر مستقل دارد:

```text
                    ┌─────────────────────────┐
                    │   Study Area Selection  │
                    │ State / District, India │
                    └────────────┬────────────┘
                                 │
                     5-km buffered study area
                                 │
             ┌───────────────────┴────────────────────┐
             │                                        │
             ▼                                        ▼
    Flood Susceptibility                     Flood Inundation
         Module                                  Module
             │                                        │
      GIS + AHP / MCDA                      Sentinel-1 SAR
             │                                        │
 DEM + Slope + NDVI + NDWI                 VV Backscatter
 LULC + Rainfall                           Median composite
             │                             50-m median filter
      Reclassification                             │
             │                                  -17 dB
      AHP weighting                                 │
             │                            remove frequent water
             ▼                                        │
 Flood Susceptibility Index                         ▼
             │                              Flooded / Non-flooded
        5 classes                                    │
             │                                Flood area km²
             └───────────────────┬────────────────────┘
                                 ▼
                           Streamlit UI
```

---

# 3. داده‌های استفاده‌شده

این قسمت از پروژه نسبتاً خوب طراحی شده است چون همه داده‌ها مستقیماً از کاتالوگ GEE دریافت می‌شوند.

| داده | Dataset | کاربرد |
|---|---|---|
| Administrative boundaries | FAO GAUL 2015 | State / District |
| Sentinel-2 | S2 SR Harmonized | NDVI و NDWI |
| Copernicus DEM | GLO-30 | Elevation |
| DEM-derived | Terrain Slope | Slope |
| Dynamic World | Google Dynamic World V1 | LULC |
| CHIRPS Daily | UCSB-CHG | Rainfall |
| Sentinel-1 GRD | Copernicus | Flood detection |
| JRC Global Surface Water | JRC v1.4 | حذف آب‌های پرتکرار |

مرزها از **GAUL 2015 Level 1 و Level 2** خوانده می‌شوند. بنابراین اپ فعلاً فقط هند را ارائه می‌کند و کاربر State و سپس District را انتخاب می‌کند. 

---

# 4. محدوده مطالعه

بعد از انتخاب District یا State:

```python
admin_geom = fc.geometry()
study_area = admin_geom.buffer(5 km)
```

بنابراین مرز واقعی منطقه **۵ کیلومتر buffer** می‌گیرد. سپس centroid محاسبه و بر اساس آن UTM Zone تعیین می‌شود. 

این موضوع بعداً یک ایراد مهم ایجاد می‌کند که پایین‌تر توضیح می‌دهم.

---

# 5. ماژول اول: Flood Susceptibility

## عوامل مؤثر

شش عامل استفاده شده:

\[
\text{Factors} =
\{DEM,\ Slope,\ NDWI,\ NDVI,\ LULC,\ Rainfall\}
\] 


یعنی ساختار کلی:

```text
DEM
 ↓
Elevation
 ┐
Slope ──────────┐
NDVI ───────────┤
NDWI ───────────┤
LULC ───────────┤ → Reclassification → AHP → FSI
Rainfall ───────┘
```

---

# 6. Sentinel-2 و NDVI/NDWI

دیتاست:

`COPERNICUS/S2_SR_HARMONIZED`

Sentinel-2 Level-2A Surface Reflectance استفاده می‌شود. این داده دارای بازدید اسمی حدود 5 روز بوده و Reflectance با scale factor برابر 10000 ذخیره می‌شود. 

برنامه ابتدا تصاویر با:

\[
Cloudiness < 20\%
\]

را انتخاب می‌کند.

بعد QA60 برای cloud/cirrus masking استفاده شده است. سپس:

```python
S2.map(mask_clouds).median()
```

یعنی به جای یک تصویر، **median temporal composite** ساخته می‌شود. 

### NDVI

\[
NDVI =
\frac{B8-B4}{B8+B4}
\]

که:

- B8 = NIR
- B4 = Red

### NDWI

\[
NDWI =
\frac{B3-B8}{B3+B8}
\]

یعنی:

- B3 = Green
- B8 = NIR 


---

# 7. DEM

منبع:

**Copernicus DEM GLO-30**

رزولوشن اسمی تقریباً:

\[
30\,m
\]

است. نکته ظریف این است که این محصول عملاً **DSM** است، نه bare-earth DTM. یعنی در ارتفاع می‌تواند ساختمان، زیرساخت و پوشش گیاهی نیز اثر داشته باشند. 

در برنامه:

```python
DEM
→ mosaic()
→ clip()
→ UTM reprojection
→ 30 m
```

سپس slope از آن استخراج می‌شود. 

---

# 8. Slope

با:

```python
ee.Terrain.slope(dem)
```

محاسبه می‌شود.

شیب کمتر = امتیاز استعداد سیلاب بیشتر.

طبقه‌بندی:

| Slope | Score |
|---:|---:|
| 0–2° | 5 |
| 2–5° | 4 |
| 5–10° | 3 |
| 10–20° | 2 |
| >20° | 1 | 


از نظر منطق سیلاب دشت‌ها این جهت‌گیری معقول است.

---

# 9. طبقه‌بندی DEM

| Elevation | Score |
|---:|---:|
| 0–20 m | 5 |
| 20–50 m | 4 |
| 50–100 m | 3 |
| 100–300 m | 2 |
| >300 m | 1 | 


یعنی ارتفاع پایین‌تر = حساسیت بیشتر.

---

# 10. طبقه‌بندی NDVI

| NDVI | Score |
|---:|---:|
| -1 تا 0.10 | 5 |
| 0.10–0.25 | 4 |
| 0.25–0.40 | 3 |
| 0.40–0.60 | 2 |
| >0.60 | 1 | 


بنابراین:

**vegetation ↑ → susceptibility ↓**

---

# 11. NDWI

برای NDWI آستانه ثابت استفاده نشده.

برنامه ابتدا:

- P20
- P40
- P60
- P80

را در منطقه انتخاب‌شده محاسبه می‌کند.

بعد:

| NDWI | Score |
|---|---:|
| <P20 | 1 |
| P20–P40 | 2 |
| P40–P60 | 3 |
| P60–P80 | 4 |
| >P80 | 5 | 


پس:

\[
NDWI \uparrow
\Rightarrow
Flood\ Score \uparrow
\]

---

# 12. Land Use / Land Cover

منبع:

**Google Dynamic World V1**

رزولوشن آن 10 متر و دارای 9 کلاس LULC است. 

برنامه تصاویر دوره انتخاب‌شده را با:

```python
mode()
```

ترکیب می‌کند.

یعنی پرتکرارترین کلاس هر پیکسل انتخاب می‌شود.

امتیازها:

| Dynamic World | Score |
|---|---:|
| Water | 5 |
| Trees | 1 |
| Grass | 2 |
| Flooded vegetation | 5 |
| Crops | 3 |
| Shrub/Scrub | 2 |
| Built-up | 4 |
| Bare ground | 2 |
| Snow/Ice | 1 | 


---

# 13. Rainfall

اینجا یک تفاوت خیلی مهم وجود دارد.

بارش بر اساس period انتخابی کاربر محاسبه نمی‌شود.

دیتاست:

**CHIRPS Daily**

با رزولوشن حدود:

\[
0.05^\circ \approx 5.6\,km
\]

است. 

برنامه بازه:

\[
2015-01-01 \rightarrow 2024-12-31
\]

را ثابت انتخاب می‌کند.

سپس برای هر سال:

\[
P_y = \sum P_{daily}
\]

و در نهایت:

\[
P_{mean}
=
\frac{1}{10}
\sum_{2015}^{2024}P_y
\]

یعنی **Mean Annual Precipitation 2015–2024**. 

سپس P20/P40/P60/P80 محاسبه می‌شود و بارش بیشتر امتیاز بالاتری می‌گیرد.

---

# 14. روش AHP

اینجا قلب مدل است.

یک Pairwise Comparison Matrix شش در شش تعریف شده است. 

برنامه:

1. مجموع هر ستون را محاسبه می‌کند.
2. عناصر را بر مجموع ستون تقسیم می‌کند.
3. میانگین سطرها را می‌گیرد.
4. Weight هر عامل استخراج می‌شود.

یعنی تقریباً:

\[
\bar{a}_{ij}
=
\frac{a_{ij}}
{\sum_i a_{ij}}
\]

و:

\[
w_i
=
\frac{1}{n}
\sum_j\bar{a}_{ij}
\]

این یک روش رایج تقریبی برای استخراج priority vector است، اگرچه AHP کلاسیک Saaty معمولاً وزن‌ها را بر اساس **principal eigenvector** تعریف می‌کند. 

---

# 15. وزن واقعی عوامل

ماتریس کد را دوباره محاسبه کردم. نتیجه تقریباً این است:

| Factor | Weight | سهم |
|---|---:|---:|
| **Slope** | **0.3078** | **30.78%** |
| **NDWI** | **0.2769** | **27.69%** |
| Rainfall | 0.1749 | 17.49% |
| DEM | 0.1352 | 13.52% |
| NDVI | 0.0629 | 6.29% |
| LULC | 0.0422 | 4.22% |

پس ترتیب اهمیت:

\[
Slope
>
NDWI
>
Rainfall
>
DEM
>
NDVI
>
LULC
\]

است. این ترتیب مستقیماً از ماتریس Pairwise داخل کد حاصل می‌شود. 

---

# 16. Consistency Ratio

کد:

\[
CI=\frac{\lambda_{max}-n}{n-1}
\]

و:

\[
CR=\frac{CI}{RI}
\]

را محاسبه می‌کند.

برای ماتریس فعلی من مقدار حدوداً:

\[
\boxed{CR=0.0336}
\]

به دست آوردم.

یعنی تقریباً:

\[
3.36\%
\]

که از آستانه متعارف 10 درصد برای سازگاری AHP پایین‌تر است. 

بنابراین **خود ماتریس از نظر consistency خوب است**.

این البته ثابت نمی‌کند وزن‌ها از نظر علمی صحیح‌اند. فقط یعنی قضاوت‌های Pairwise با خودشان تناقض زیادی ندارند. بشریت برای این تفاوت کوچک ولی مهم قرن‌ها زحمت کشیده است. 🙂

---

# 17. محاسبه Flood Susceptibility Index

بعد از تبدیل هر عامل به Score بین 1 تا 5:

\[
FSI =
\sum_{i=1}^{6}
w_iS_i
\]

یعنی دقیق‌تر:

\[
FSI=
0.1352DEM_s
+
0.3078Slope_s
+
0.2769NDWI_s
+
0.0629NDVI_s
+
0.0422LULC_s
+
0.1749Rain_s
\] 


---

# 18. تبدیل FSI به پنج کلاس

ابتدا:

\[
FSI_{min}
\]

و:

\[
FSI_{max}
\]

در همان منطقه محاسبه می‌شود.

بعد:

\[
Step=
\frac{FSI_{max}-FSI_{min}}{5}
\]

و به پنج کلاس تقسیم می‌شود:

1. Very Low
2. Low
3. Moderate
4. High
5. Very High 


این **Equal Interval Classification** است، نه Jenks و نه Quantile.

---

# 19. ماژول دوم: Sentinel-1 Flood Inundation

بخش دوم کاملاً مستقل از AHP است.

دیتاست:

`COPERNICUS/S1_GRD`

است.

Earth Engine Sentinel-1 GRD را از قبل با مراحل مهمی مانند:

- thermal noise removal
- radiometric calibration
- terrain correction

پردازش می‌کند و خروجی backscatter به dB داده می‌شود. 

---

# 20. فیلتر Sentinel-1

کد:

```python
instrumentMode = IW
polarization = VV
```

را استفاده می‌کند.

پس:

\[
SAR = Sentinel-1,\ IW,\ VV
\] 


اما:

- Ascending/Descending
- Relative Orbit

فیلتر نشده‌اند.

این موضوع در نقد روش مهم می‌شود.

---

# 21. Composite

برای بازه سیل:

```python
S1.median()
```

گرفته می‌شود.

بعد:

```python
focal_median(radius=50 m)
```

اعمال می‌شود.

یعنی عملاً یک Spatial Median Filter برای کاهش speckle استفاده شده است. 

---

# 22. تشخیص آب

قانون بسیار ساده است:

\[
VV < -17\,dB
\]

یعنی:

```python
water_detected = s1_smoothed.lt(-17)
``` 


فرض:

> آب سطحی صاف → backscatter پایین → VV بسیار منفی

بنابراین هر پیکسلی که:

\[
\sigma^0_{VV}<-17\,dB
\]

باشد آب فرض می‌شود.

---

# 23. حذف آب دائمی

بعد از JRC Global Surface Water استفاده می‌شود.

باند:

`occurrence`

نمایانگر درصد دفعات مشاهده آب در دوره تاریخی 1984–2021 است و رزولوشن آن 30 متر است. 

برنامه:

\[
Occurrence>50\%
\]

را «Permanent Water» فرض می‌کند.

سپس:

\[
Flood =
WaterDetected
\cap
\neg PermanentWater
\]

یا:

\[
Flood =
(VV<-17)
\land
(JRC\ occurrence \leq 50)
\] 


---

# 24. مساحت سیلاب

سپس:

\[
A_{flood}
=
\sum FloodPixel \times PixelArea
\]

و:

\[
A_{km^2}=
\frac{A}{10^6}
\]

محاسبه می‌شود.

کد reduceRegion را با:

\[
scale=30m
\]

اجرا می‌کند. 

خروجی نهایی:

> **Estimated flooded area = X km²**

است.

---

# 25. خروجی‌های واقعی اپ

در وضع فعلی فقط این‌ها تولید می‌شوند:

### خروجی AHP

**Flood Susceptibility Map**

با پنج کلاس:

```text
Very Low
Low
Moderate
High
Very High
```

### خروجی SAR

**Flood Inundation Map**

با دو کلاس:

```text
Flooded
Not Flooded
```

### Statistics

فقط:

\[
Flooded\ Area\ (km^2)
\]

### Metadata

وزن عوامل و CR نیز روی صفحه نمایش داده می‌شود. 

---

# حالا بخش مهم: ارزیابی علمی روش

اگر هدف فقط یک **Web GIS prototype / demonstration** باشد، پروژه جذاب و جمع‌وجور است.

ولی اگر کسی بخواهد این روش را تقریباً بدون تغییر برای **مقاله Q1** استفاده کند، چند مشکل جدی دارد.

---

## 🔴 ایراد 1: NDWI جای Distance-to-River گذاشته شده

این عجیب‌ترین قسمت پروژه است.

خود کد صریحاً نوشته:

> NDWI جایگزین Distance-to-River شده و همان relative importance قبلی را گرفته است. 

این از نظر روش‌شناسی ضعیف است.

چون:

**Distance to River**

یک عامل:

> geomorphological / hydrological proximity

است.

ولی:

**NDWI**

یک عامل:

> spectral surface-water/wetness indicator

است.

این دو اصلاً یک مفهوم نیستند.

در AHP وقتی criterion تغییر می‌کند باید Pairwise Comparison مجدداً ساخته شود.

---

# 🔴 ایراد 2: Flood Risk نیست

اسم برنامه:

> Flood Risk Explorer

است.

ولی Risk معمولاً نیازمند اجزایی مثل:

\[
Risk =
Hazard\times Exposure\times Vulnerability
\]

است.

در این برنامه:

- Population ❌
- Infrastructure exposure ❌
- Building exposure ❌
- Economic vulnerability ❌
- Social vulnerability ❌

وجود ندارد.

پس محصول بهتر است نامیده شود:

> **Flood Susceptibility and Inundation Explorer**

نه Flood Risk.

---

# 🔴 ایراد 3: هیچ Validation واقعی وجود ندارد

در کد منتشرشده هیچ ماژولی برای:

- ROC
- AUC
- Confusion Matrix
- F1
- Precision
- Recall

پیدا نمی‌شود. 

یعنی معلوم نیست آیا مناطق Very High واقعاً با رخدادهای تاریخی سیل تطابق دارند یا خیر.

برای مقاله جدی باید Flood Inventory داشته باشیم و مثلاً:

\[
AUC_{ROC}
\]

محاسبه شود.

---

# 🔴 ایراد 4: روش Sentinel-1 عملاً Change Detection نیست

این خیلی مهم است.

روش رایج قوی‌تر:

```text
Pre-flood Sentinel-1
          +
Post-flood Sentinel-1
          ↓
Backscatter Change
          ↓
Flood Detection
```

است.

اما این برنامه فقط:

```text
Flood-period Sentinel-1
        ↓
Median
        ↓
VV < -17 dB
```

دارد. 

بنابراین «کاهش backscatter ناشی از سیل» را پیدا نمی‌کند.

فقط می‌گوید:

> هر چیز تاریک‌تر از -17 dB که JRC آب دائمی تشخیص نداده، احتمالاً سیل است.

این دو گزاره یکی نیستند.

---

# 🔴 ایراد 5: آستانه -17 dB ثابت

در همه هند:

\[
VV<-17dB
\]

است.

ولی optimum SAR threshold می‌تواند به:

- land cover
- incidence angle
- soil moisture
- vegetation
- season
- sensor geometry

وابسته باشد.

هیچ calibration یا sensitivity analysis برای -17 در این مخزن دیده نمی‌شود. 

---

# 🔴 ایراد 6: Orbit یکسان نشده

Earth Engine خودش هشدار می‌دهد که Sentinel-1 collection ناهمگن است و برای compositing معمولاً باید تصاویر با پارامترهای همگن انتخاب شوند. 

برنامه فقط:

- IW
- VV

را فیلتر می‌کند.

ولی:

- ASCENDING/ DESCENDING
- relative orbit

را فیلتر نمی‌کند. 

برای change detection دقیق بهتر است geometry مشاهده ثابت باشد.

---

# 🔴 ایراد 7: تعریف Permanent Water بیش‌ازحد ساده است

کد:

\[
JRC\ occurrence>50\%
\]

را permanent water می‌نامد.

ولی JRC `occurrence` اساساً **frequency of water detection** است، نه یک برچسب صریح permanent water. 

بنابراین یک wetland یا seasonal water body پرتکرار نیز ممکن است حذف شود.

---

# 🔴 ایراد 8: Buffer وارد محاسبات آماری شده

این یک **ایراد واقعی کدنویسی/روش‌شناسی** است.

مرز District مثلاً:

```text
District
```

است.

ولی:

```python
study_area = admin_geom.buffer(5 km)
```

می‌شود.

بعد flood area روی:

```python
geometry=study_area
```

محاسبه می‌شود. 

یعنی عدد:

> Estimated flooded area for District X

ممکن است شامل سیلاب **تا 5 کیلومتر بیرون District** هم باشد.

روش درست:

```text
buffer → فقط برای دریافت و پردازش تصاویر

final statistics → clip/admin_geom
```

است.

این مورد را حتماً اصلاح می‌کردم.

---

# 🔴 ایراد 9: طبقه‌بندی susceptibility بین مناطق قابل مقایسه نیست

NDWI و Rainfall با percentile محلی طبقه‌بندی می‌شوند.

بعد FSI نیز بر اساس min/max همان منطقه به پنج equal interval تقسیم می‌شود. 

بنابراین:

> Very High در District A

لزوماً معادل:

> Very High در District B

نیست.

حتی برای یک منطقه در دو تاریخ مختلف ممکن است thresholdها متفاوت شوند.

پس این خروجی‌ها **relative susceptibility** هستند.

برای تحلیل بین‌منطقه‌ای یا temporal comparison مشکل ایجاد می‌کند.

---

# 🔴 ایراد 10: رزولوشن‌ها بسیار متفاوت‌اند

تقریباً:

```text
Sentinel-2      ~10 m
Dynamic World   10 m
Copernicus DEM  30 m
JRC Water       30 m
CHIRPS           ~5.6 km
```

Dynamic World رسماً 10 متر است.   
Copernicus DEM حدود 30 متر است.   
CHIRPS حدود 5566 متر است. 

پس Rainfall نسبت به بقیه بسیار coarse است.

در نقشه 30 متری، CHIRPS ناگهان اطلاعات 30 متری تولید نمی‌کند. فقط همان اطلاعات چند کیلومتری resample می‌شود.

---

# 🔴 ایراد 11: Dynamic World بدون confidence filtering

Dynamic World فقط label ندارد، probability هر کلاس را هم دارد.

Google خودش توصیه می‌کند برای انتخاب پیکسل‌های مطمئن، probability مربوط به top-1 prediction threshold شود. 

اما برنامه صرفاً:

```python
DW.select("label").mode()
```

می‌گیرد. 

پس confidence در LULC نادیده گرفته شده است.

---

# 🟠 ایراد 12: Cloud masking قابل بهبود است

کد Sentinel-2 از QA60 استفاده می‌کند.

ولی تاریخچه QA60 در Sentinel-2 تغییراتی داشته و خود Google برای cloud/cloud-shadow detection به محصولات اختصاصی مثل:

- S2 Cloud Probability
- Cloud Score+

اشاره می‌کند. 

برای pipeline پژوهشی جدی، Cloud Score+ انتخاب محکم‌تری است.

---

# 🔴 ایراد 13: Rainfall عملاً event rainfall نیست

بخش AHP تاریخ انتخاب می‌کند، مثلاً:

```text
2025-01-01 → 2025-01-31
```

اما rainfall همیشه:

```text
2015 → 2024
Mean Annual Rainfall
```

است. 

پس بارش نشان‌دهنده **climatological susceptibility** است نه بارش محرک رخداد سیل.

برای event-based analysis بهتر بود از:

- event precipitation
- antecedent precipitation
- Rx1day
- Rx3day / Rx5day

یا GPM IMERG استفاده شود.

---

# 🔴 ایراد 14: Extreme rainfall لحاظ نشده

Mean Annual Rainfall برای سیل معیار چندان کاملی نیست.

دو منطقه ممکن است هر دو:

\[
P_{annual}=700mm
\]

داشته باشند.

ولی یکی بارش آرام و گسترده داشته باشد و دیگری همان مقدار را در بارش‌های بسیار شدید چندروزه دریافت کند.

ریسک سیلاب آن دو یکی نیست.

---

# 🟠 ایراد 15: smoothing پنجاه متری

در SAR:

\[
focalMedian=50\,m
\]

است. 

این speckle را کم می‌کند، اما:

- flood patches کوچک را حذف می‌کند
- مرز inundation را smooth می‌کند
- area estimation را تحت تأثیر قرار می‌دهد

و sensitivity analysis برای radius انجام نشده.

---

# 🔴 ایراد 16: عدم uncertainty analysis

AHP ذاتاً به وزن‌ها وابسته است.

مثلاً وزن Slope:

\[
30.8\%
\]

است.

اگر آن را به 25 یا 35 درصد تغییر دهیم ممکن است طبقه‌بندی به‌طور جدی تغییر کند.

ولی برنامه هیچ:

- weight sensitivity
- Monte Carlo AHP
- uncertainty map
- robustness analysis

ندارد.

برای مقاله Q1 این بخش بسیار ارزشمند خواهد بود.

---

# 26. نقاط قوت پروژه

با همه این غرغرهای علمی، چند چیز واقعاً خوب است:

- پردازش کاملاً server-side روی GEE انجام شده است. 
- حجم عظیم داده محلی دانلود نمی‌شود.
- رابط Streamlit ساده است.
- state/district به صورت خودکار خوانده می‌شود.
- Coverage imagery قبل از تحلیل بررسی می‌شود.
- Sentinel-2، Sentinel-1، DEM، CHIRPS و Dynamic World به خوبی یکپارچه شده‌اند.
- AHP Consistency Ratio محاسبه می‌شود.
- تولید susceptibility و actual inundation در یک رابط ایده خوبی است.
- الگوریتم برای prototype سریع و قابل توسعه است.

---

# 27. آیا Machine Learning دارد؟

**خیر.**

هیچ:

- Random Forest
- XGBoost
- SVM
- CNN
- ANN
- Logistic Regression

وجود ندارد.

بخش susceptibility:

\[
\boxed{AHP + Weighted Overlay}
\]

است.

بخش flood mapping:

\[
\boxed{SAR\ Threshold\ Classification}
\]

است. 

---

# 28. آیا داده Train/Test دارد؟

خیر.

اصلاً model training وجود ندارد.

پس:

```text
Training data       ❌
Validation data     ❌
Test data           ❌
Hyperparameters     ❌
Cross-validation    ❌
```

---

# 29. اگر این روش را برای یک مقاله قوی بازطراحی کنم

من pipeline را به این شکل ارتقا می‌دهم:

```text
                    ┌────────────────────────┐
                    │   Historical Flood     │
                    │     Inventory          │
                    └──────────┬─────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────┐
│           FLOOD CONDITIONING FACTORS                 │
│                                                      │
│ DEM | Slope | TWI | SPI | Drainage Density          │
│ Distance-to-River | NDVI | LULC | Soil              │
│ Rainfall Extreme | Imperviousness                   │
└───────────────────────┬──────────────────────────────┘
                        │
           ┌────────────┴────────────┐
           ▼                         ▼
          AHP                ML benchmark
   Expert weighting           RF/XGBoost
           │                         │
           └──────────┬──────────────┘
                      ▼
              Susceptibility Map
                      │
             ROC-AUC Validation
                      │
              Sensitivity Test
                      ▼
        ┌──────────────────────────┐
        │ Sentinel-1 Flood Event   │
        └─────────────┬────────────┘
                      │
              Pre-event SAR
                      +
              Post-event SAR
                      │
                      ▼
           Backscatter Change
                      │
         Adaptive/Otsu Threshold
                      │
        Terrain + Permanent Water
                  masking
                      │
                      ▼
              Inundation Map
                      │
               Validation
                      │
                      ▼
      Susceptibility–Inundation
               Comparison
```

این دیگر از یک demo وب به یک **workflow پژوهشی جدی** تبدیل می‌شود.

---

# 30. جمع‌بندی نهایی FloodApp

| مؤلفه | ارزیابی |
|---|---|
| نوع سیستم | GIS + Remote Sensing Web App |
| Susceptibility method | **AHP / Weighted Overlay** |
| Flood detection | **Sentinel-1 VV threshold** |
| Machine Learning | ❌ |
| Hydrological model | ❌ |
| Hydraulic model | ❌ |
| عوامل AHP | 6 |
| مهم‌ترین عامل | Slope ≈ 30.8% |
| دومین عامل | NDWI ≈ 27.7% |
| AHP CR | ≈ 0.034 |
| Sentinel-1 threshold | -17 dB |
| Rainfall | CHIRPS mean annual 2015–2024 |
| LULC | Dynamic World |
| DEM | Copernicus GLO-30 |
| Validation | ❌ |
| Uncertainty analysis | ❌ |
| Pre/Post SAR change detection | ❌ |
| خروجی susceptibility | 5 classes |
| خروجی inundation | Binary |
| Flood area | km² |
| مناسب Prototype | **بله** |
| آماده مقاله Q1 بدون تغییر | **خیر** |

**نتیجه اصلی من:** ایده‌ی ترکیب AHP susceptibility و Sentinel-1 inundation خوب و قابل توسعه است، اما هسته علمی فعلی هنوز **prototype-level** است. سه مسئله‌ای که بیشترین آسیب را می‌زنند عبارت‌اند از **نبود validation، جایگزینی غیرموجه Distance-to-River با NDWI با همان وزن‌های AHP، و استفاده از آستانه ثابت Sentinel-1 بدون pre/post change detection**. علاوه بر این، محاسبه flood area روی buffer پنج کیلومتری به جای خود مرز administrative یک ایراد مشخص در implementation است. 

اگر هدف این باشد که **همین FloodApp را مبنا قرار دهیم ولی آن را تبدیل به یک workflow سطح مقاله Q1 برای ایران کنیم**، نسخه مناسبش باید شامل Flood Inventory، عوامل هیدرولوژیکی بیشتر، AHP بازطراحی‌شده، sensitivity analysis، Sentinel-1 pre/post، adaptive threshold و validation مستقل باشد.




cd /mnt/d/Pooya/w/All/FloodApp
source .venv/bin/activate
streamlit run app.py