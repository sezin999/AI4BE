# AI4BE başlangıç kılavuzu

[English](GETTING_STARTED.md) · **Türkçe** · [Proje ana sayfası](../README.tr.md)

AI4BE, CSE443 / CE471 ödevi için BIM simülasyonlarından **enerji kullanım yoğunluğunu (EUI)** ve **işletme enerjisini (OE)** ayrı ayrı tahmin eder. Önce kısa bir koşu yap, çıktıların oluştuğunu kontrol et, ardından tam deneye geç.

## 1. Yerelde başla

1. Projeyi indir veya klonla. Terminali `pyproject.toml` ve `README.md` dosyalarının bulunduğu ana klasörde aç.
2. Python 3.12’nin erişilebilir olduğunu kontrol et ve ortamı kur.

   ```bash
   python3.12 --version
   bash scripts/setup.sh
   source .venv-ai4be/bin/activate
   ```

3. Komutun çalıştığını kontrol et ve bir iterasyonluk denemeyi başlat.

   ```bash
   ai4be --help
   ai4be run --quick
   ai4be plot --results runs/smoke
   ```

Kısa koşunun sonunda `runs/smoke/` altında CSV dosyaları, `runs/smoke/figures/` altında PNG ve SVG grafikleri oluşur. Kurulum komutu Python’u bulamazsa Python 3.12 çalıştırılabilir dosyasının yolunu `PYTHON_BIN=/tam/yol/python3.12 bash scripts/setup.sh` biçiminde ver. Ortamı yeni bir terminalde yeniden etkinleştir.

## 2. Colab’i tercih edersen

1. [Colab notebook’unu](../notebooks/ai4be-colab-drive.ipynb) Colab’de aç. `REPO_URL` alanına güncel proje kodu ve ARFF dosyalarını içeren GitHub deposunun HTTPS adresini, `GIT_REF` alanına dal, etiket veya commit’i gir.
2. Özel depo için Colab **Secrets** bölümüne okuma yetkili `GITHUB_TOKEN` ekle, notebook erişimini aç ve `PRIVATE_REPO = True` yap.
3. `RUN_MODE = "quick"` bir iterasyonluk hızlı kontroldür. `"benchmark"` varsayılan olarak 10 iterasyon çalıştırır ve doğrusal süre tahmini verir. Tam deney için `"full"` seçip akışı baştan çalıştır.

Çıktılar Drive’da `MyDrive/AI4BE/runs/<RUN_NAME>-quick/`, `<RUN_NAME>-benchmark-10/` veya `<RUN_NAME>-full/` altına yazılır. Notebook devam etmek için aynı koşu adını, ayarları ve kaydedilen commit’i kullanır. Bağlantı kesildikten sonra hücreleri baştan çalıştır. Drive’a kaydedilmiş deney birimleri atlanır. Yarım kalan bir birim baştan çalışır.

## 3. Tam deneyi çalıştır

Yerelde 10 iterasyonluk süre ölçümü için proje kökünde çalıştır:

```bash
.venv-ai4be/bin/python scripts/benchmark_runtime.py
```

Ölçüm, sonuçları `runs/benchmark-10/runtime_estimate.json` dosyasına yazar. Kesilirse aynı komuta `--resume` ekle. Ölçüm Brain Storm kullanır. Doğrusal tam süre tahmini yalnızca arama süresini kapsar ve önbellek kullanımına bağlı olarak sapabilir.

1. [Grup 12 algoritma eşlemesine](../README.tr.md#deneyleri-çalıştır) bak. Sabitlenmiş MEALPY sürümünde atamadaki BSOA sınıfı yok. Tam koşu varsayılan olarak atanan sınıfı arar. Brain Storm seçeneğini tam koşuda sadece ders yürütücüsü doğrularsa kullan.
2. OE birimini doğrula. Kaynak veri yıllık olarak teyit edilmediyse `raw` ile kaynaktaki değerleri koru ve raporda ham birimi belirt. Kaynak değerlerin bina ömrü boyunca toplam olduğu teyit edildiyse yıllıklaştırmak için `annualized` seç.
3. Tam koşuyu başlat. Süre makineye ve optimizatörlerin değerlendirdiği adaylara bağlı olarak birkaç saat sürebilir.

   ```bash
   ai4be run --iterations 1000 --oe-unit raw
   ```

Varsayılan tam koşu dizini `runs/grouped/`. Yarıda kalırsa **aynı komuta** `--resume` ekle. Kod, veri, Python ya da bağımlılık sürümü veya deney ayarları değiştiyse `--output runs/yeni-kosu` gibi yeni bir dizin seç. Seçtiğin farklı dizini grafik ve paket komutlarına da `--results` ile ver. Kısa koşuyu teslim paketi için kullanma.

## 4. Çıktıları oku

| Dosya veya dizin | Ne gösterir? |
| --- | --- |
| `data_split_assignments.csv` | Her satırın veri bölümünü, girdi profilini ve varsa CV katını |
| `hyperparameter_tuning_metrics.csv` | Hedef ve model başına temel ve optimize edilmiş ayarları, CV ve test metriklerini |
| `feature_selection_metrics.csv` | Seçilen sütunları, amaç fonksiyonu değerini ve tüm girdilerle seçili girdilerin karşılaştırmasını |
| `test_predictions.csv` | Testteki gerçek değerleri, tahminleri ve artıkları |
| `figures/` | Yakınsama, gerçek değer–tahmin ve artık grafiklerini |

Hiperparametreler eğitim kümesi içindeki **ortalama CV R²** ile seçilir. Modelin ayrılmış verideki performansını okumak için `test_r2`, `test_mae`, `test_rmse` ve `test_mape` sütunlarına bak. EUI ile OE’nin birimleri ve ölçekleri farklıdır. Hata büyüklüklerini her hedef için kendi içinde karşılaştır. [Deney mimarisi](ARCHITECTURE.tr.md)

## 5. Teslim dosyalarını üret

1. `config/submission-members.example.csv` dosyasını `config/submission-members.csv` adıyla kopyala. `student_number,name` başlığını koruyup gerçek grup üyelerini kendi yerel dosyana yaz. Colab’de üyelik dosyasını `MyDrive/AI4BE/submission-members.csv` yoluna koy.
2. Yerelde şu komutları çalıştır. Colab’de karşılık gelen grafik ve teslim hücrelerini kullan.

   ```bash
   ai4be plot --results runs/grouped
   ai4be package --results runs/grouped
   ```

3. Yerelde `submission/` altında oluşan Word raporunu ve öğrenci numaralı ZIP’i aç. Grup bilgilerini, EUI ve OE’ye ait tabloları ve grafikleri kontrol et. Colab paketleri ilgili Drive koşusunun `submission/` klasörüne yazılır.
