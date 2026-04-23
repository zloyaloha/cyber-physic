# Лабораторная работа №1 — Классификация изображений (ASL Alphabet)

## Запуск

### Требования

- Python 3.10+
- CUDA-совместимый GPU (опционально, без него обучение займёт значительно больше времени)

### Установка зависимостей

```bash
pip install torch torchvision scikit-learn pandas matplotlib seaborn tqdm kaggle
```

### Загрузка датасета

Датасет: [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)

```bash
kaggle datasets download grassknoted/asl-alphabet
unzip asl-alphabet.zip
```

После распаковки структура должна выглядеть так:

```
asl_alphabet_train/
    A/
    B/
    ...
    Z/
    space/
    del/
    nothing/
asl_alphabet_test/
```

### Запуск ноутбука

```bash
jupyter notebook lab1_cv_asl.ipynb
```

Запускать ячейки последовательно сверху вниз. Пути к данным задаются в первой конфигурационной ячейке.

---

## Состав работы

- **Датасет**: ASL Alphabet — 87 000 изображений 200×200, 29 классов (буквы A–Z + space, del, nothing)
- **Метрики**: accuracy (top-1), macro F1
- **Модели**:
  - ResNet50 (CNN, torchvision) — baseline и improved
  - ViT-B/16 (Transformer, torchvision) — baseline
  - ASLNet — кастомная свёрточная сеть (~620K параметров, реализована с нуля)
  - ASLNet+ — ASLNet с аугментациями и label smoothing
- **Гипотезы улучшения**: аугментации данных, разрешение 224×224, разморозка layer4 с дифференциальным LR, label smoothing

## Результаты

| Модель           | Params | Accuracy | Macro F1 |
|------------------|--------|----------|----------|
| ResNet50 baseline | 25.6M | 0.9336   | 0.9337   |
| ViT-B/16 baseline | 86.6M | 0.9860   | 0.9861   |
| ResNet50 improved | 25.6M | 0.9967   | 0.9967   |
| ASLNet (кастом)  | 619K   | 1.0000   | 1.0000   |
| ASLNet+          | 619K   | 1.0000   | 1.0000   |
