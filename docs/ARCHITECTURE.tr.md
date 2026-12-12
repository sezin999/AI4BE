# AI4BE deney mimarisi

[English](ARCHITECTURE.md) · **Türkçe**

| Modül | Sorumluluk |
| --- | --- |
| `src/modeling/data.py`, `src/config.py` | Kaynak veriyi doğrulama, deney ayarları ve girdi profilleri |
| `src/modeling/models.py` | Eğitim katına özgü ön işleme, modeller ve regresyon metrikleri |
| `src/experiments/search.py` | Sabit tohumlu optimizasyon, amaç değeri önbelleği ve yakınsama doğrulaması |
| `src/experiments/runner.py`, `src/experiments/storage.py` | Deney akışı, kesintiden devam ve CSV çıktıları |
| `src/cli.py`, `src/reporting/` | Terminal komutları, grafikler ve teslim paketi |

Her ARFF dosyasında 210 kayıt ve 12 girdi sütununa göre 111 benzersiz profil var. İki hedef ve sabit bina ömrü girdilerden çıkarılır. Aynı profil tek bir veri bölümüne atanır. Varsayılan bölme, her hedefte 144 eğitim, 33 doğrulama ve 33 test satırı verir. Eğitimde bütün özellik alt kümeleri aynı gruplu CV katlarını kullanır. Test metrikleri, eğitim ve doğrulama verileri birleştirilerek yeniden eğitilen modelden hesaplanır.

Bölüm 1’de ortalama CV R² en yüksek değere çıkarılır. Modeller için ortalama kat R²’si, birleştirilmiş kat dışı R², MAE, RMSE ve MAPE raporlanır. Bölüm 2, 25 ağaçlı RF ve CV R² ile seçilen girdi oranını dengeleyen amaç fonksiyonuyla özellik seçer. Tüm ve seçili girdiler, aynı model ayarıyla karşılaştırılır. Tamamlanan her kombinasyonun metrikleri ve eğrisi CSV üretilmeden önce tek deney kaydında saklanır. Grup 12 için kullanılan BSOA sınıfı koşu ayarlarına ve ilgili sonuç satırlarına yazılır.

Satır bazlı önceki çıktılar `archive/legacy/` altında korunur. Yeni deneyler `runs/` dizinine yazılır. Veri kaynağı [Zenodo kaydı 17417880](https://zenodo.org/records/17417880). Yerel ödev PDF’si `docs/assignment/` dizininde.
