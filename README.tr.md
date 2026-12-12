# AI4BE — Yapılı Çevreler İçin Yapay Zeka

[English](README.md) · **Türkçe** · [İlk kez kullanacaklar için kılavuz](docs/GETTING_STARTED.tr.md)

AI4BE, *AI for Built Environments* ders adının kısaltmasıdır. CSE443 / CE471 Ödev 1 kapsamında Ridge doğrusal regresyon, M5 Prime ve Random Forest ile BIM simülasyon verilerinden enerji kullanım yoğunluğunu (EUI) ve işletme enerjisini (OE) tahmin eder. [Proje mimarisi](docs/ARCHITECTURE.tr.md)

## Kur ve kontrol et

Python 3.12 gerekir. Kurulum komutu `.venv-ai4be/` ortamını oluşturur, projeyi düzenlenebilir modda kurar ve sabitlenmiş bağımlılıkları kontrol eder.

```bash
bash scripts/setup.sh
source .venv-ai4be/bin/activate
python -m unittest discover -s tests -v
ai4be run --quick
```

Kısa koşunun çıktıları `runs/smoke/` dizinine gider. Daha dar bir kontrol için `--stage hyperparameter-tuning --target EUI --model LR --output runs/smoke-eui-lr` ekle. Farklı bir Python 3.12 çalıştırılabilir dosyasını seçmek için `PYTHON_BIN=/yol/python3.12 bash scripts/setup.sh` kullan.

## Colab’de çalıştır

[Colab notebook’u](notebooks/ai4be-colab-drive.ipynb) GitHub’dan bir sürüm çeker ve deney kayıtlarını, CSV dosyalarını ve grafikleri `MyDrive/AI4BE/runs/` altında saklar.

## Deneyleri çalıştır

- **Grup 12** için GA, PSO, `swarm_based.COA.OriginalCOA`, `evolutionary_based.EP.OriginalEP` ve `bio_based.BSOA.OriginalBSOA` atandı. Bölüm 1, Optuna’yı da karşılaştırıyor.
- MEALPY 3.0.2’de atanan BSOA sınıfı bulunmuyor. Tam koşu varsayılan olarak bu sınıfı arar. Kısa koşu akışı sınamak için Brain Storm Optimization’ı (`mealpy.human_based.BSO.OriginalBSO`) çalıştırır ve sınıfı sonuçlara yazar. Ders yürütücüsü bu uygulamayı doğrularsa tam koşuya `--bsoa-implementation brain-storm` ekle.
- OE dönemini doğrula. Kaynak çalışma kitabı OE birimini kBtu, ödev ise kBtu/yıl olarak veriyor. `raw` kaynak değerini korur. Değerlerin bina ömrü boyunca toplam olduğu doğrulanırsa `annualized` seç. Kod, toplamı kayıtlı bina ömrüne böler.

```bash
ai4be run --iterations 1000 --oe-unit raw
```

Tam koşu `runs/grouped/` dizinini kullanır. Yarım kalan koşuya devam etmek için aynı komuta `--resume` ekle. Deney kodu, girdiler, paket sürümleri ve deney ayarları aynı kalmalı. Yeni koşu için `--output runs/<kosu-adi>` kullan. Yalnızca OE–GA özellik seçimini çalıştırmak için `ai4be run --stage feature-selection --target OE --optimizer GA --output runs/oe-ga` kullan.

## Teslim dosyalarını üret

Yerel `config/submission-members.csv` dosyasını kullan. Gerekirse `config/submission-members.example.csv` dosyasını kopyalayıp grup üyelerinin numaralarını ve adlarını doldur. Üye bilgisi Git dışında kalır.

```bash
ai4be plot
ai4be package
```

Grafik komutu PNG ve SVG dosyalarını seçilen koşunun `figures/` dizinine yazar. CSV adları, hiperparametre metriklerini ve yakınsamasını, test tahminlerini, özellik seçimi metriklerini ve yakınsamasını belirtir. Teslim komutu 1.000 iterasyonluk tek bir tam koşudan Word raporunu ve öğrenci numaralı ZIP’i `submission/` altında üretir.

## Klasör düzeni

| Konum | İçerik |
| --- | --- |
| `src/modeling/` | Veri hazırlama, regresyon modelleri ve metrikler |
| `src/experiments/` | Optimizasyon, deney akışı ve koşu kayıtları |
| `src/reporting/` | Grafikler ve teslim paketi |
| `data/source/` | EUI ve OE ARFF dosyaları ve kaynak çalışma kitabı |
| `docs/` | Mimari ve yerel ödev PDF’si |
| `notebooks/` | Colab akışı |
| `tests/` | Regresyon kontrolleri |
| `runs/`, `archive/legacy/` | Gruplu koşular ve önceki satır bazlı çıktılar |

İlk kurulum yerel ödev deposu içindir. Uzak depo ve yayın işlemleri ayrı yürütülür.
