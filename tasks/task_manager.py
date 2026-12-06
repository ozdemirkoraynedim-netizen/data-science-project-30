"""
DS-30 — Reklam → Satış: Polinom + Ridge/Lasso Regularization
Modül: ML-02 (Regresyon) • Part 1571 + 1629 + 1572

Senaryo: Bir e-ticaret şirketinde data scientist'sin. Reklam harcamasından
satış tahmini yapan bir model kurmak istiyorlar. Ama ilişki lineer değil —
doyum noktalı eğri. Polinom modelle, overfit'i regularization ile kontrol et,
sonra metriklerle değerlendir.

Her fonksiyonun `pass` kısmını doldur. Testleri çalıştır:
  python watch.py    # otomatik
  pytest tests/      # manuel
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Sentetik satış verisi üret
def generate_sales_data(n=100, noise=0.25, seed=42):
    """
    Reklam harcaması → satış simülasyonu.
    Eğri: doyum noktalı (log + lineer karışım) + gürültü.

    Adımlar:
    - np.random.seed(seed)
    - X = np.linspace(0, 10, n).reshape(-1, 1)
    - y = 5 * log(1+X) + 0.3*X + N(0, noise)   (azalan marjinal fayda)

    Returns:
        tuple: (X, y)
        X: shape (n, 1)
        y: shape (n,)
    """
    np.random.seed(seed)  # Rastgeleliği sabitle / Fix the random seed

    X = np.linspace(0, 10, n)  # Eşit aralıklı sayılar üret / Generate evenly spaced values

    error = np.random.normal(0, noise, n)  # Normal dağılımlı hata üret / Generate normally distributed noise

    y = 5 * np.log(1 + X) + 0.3 * X + error  # Satışları hesapla / Calculate sales

    X = X.reshape(-1, 1)  # İki boyutlu matrise dönüştür / Convert to a 2D matrix

    return X, y  # Özellikleri ve hedefi döndür / Return features and target


# 2. Train/test split
def split_data(X, y, test_size=0.3, random_state=42):
    """
    sklearn train_test_split kullan.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    result = train_test_split(X, y, test_size=test_size, random_state=random_state)  # Rastgele ayır / Randomly split
    return tuple(result)  # Tuple döndür / Return a tuple


# 3. Belirli derecede polinom regresyon eğit
def train_polynomial(X_train, y_train, degree):
    """
    Pipeline: PolynomialFeatures(degree) → LinearRegression
    make_pipeline kullan.

    Returns:
        fit edilmiş Pipeline nesnesi
    """
    model = make_pipeline(  # İşlem zinciri oluştur / Create pipeline
        PolynomialFeatures(degree=degree),  # Polinom özellikleri üret / Generate polynomial features
        LinearRegression()  # Lineer regresyon oluştur / Create linear regression
    )

    model.fit(X_train, y_train)  # Modeli eğit / Fit the model

    return model  # Eğitilmiş modeli döndür / Return fitted model


# 4. Farklı dereceleri karşılaştır
def compare_degrees(X_train, X_test, y_train, y_test, degrees):
    """
    Her derece için train ve test R²'sini hesapla.

    Args:
        degrees: list — denenecek derece değerleri (örn. [1, 3, 5, 10])

    Returns:
        pandas.DataFrame:
            columns = ['degree', 'train_r2', 'test_r2', 'gap']
            gap = train_r2 - test_r2
    """
    results = []  # Boş sonuç listesi oluştur / Create an empty results list

    for degree in degrees:  # Her dereceyi dene / Iterate over degrees
        model = train_polynomial(X_train, y_train, degree)  # Modeli eğit / Train the model

        train_r2 = model.score(X_train, y_train)  # Eğitim R² hesapla / Calculate training R²
        test_r2 = model.score(X_test, y_test)  # Test R² hesapla / Calculate test R²
        gap = train_r2 - test_r2  # Performans farkını hesapla / Calculate performance gap

        results.append([degree, train_r2, test_r2, gap])  # Sonucu kaydet / Store the result

    return pd.DataFrame(results, columns=["degree", "train_r2", "test_r2", "gap"])  # Tablo döndür / Return DataFrame


# 5. Overfit tespiti
def detect_overfit(train_r2, test_r2, threshold=0.15):
    """
    Gap (train - test) threshold'u aşıyorsa overfit var.

    Returns:
        bool — True ise overfit
    """
    gap = train_r2 - test_r2  # Performans farkını hesapla / Calculate performance gap
    return bool(gap > threshold) # Eşiği kontrol et / Check the threshold




# 6. Ridge pipeline eğit (scaling şart!)
def train_ridge_pipeline(X_train, y_train, degree, alpha):
    """
    Pipeline: PolynomialFeatures → StandardScaler → Ridge(alpha)

    StandardScaler ŞART: yüksek dereceli polinom feature'ları (x¹⁰ gibi)
    devasa boyutlara çıkar — regularization adil çalışsın.

    Returns:
        fit edilmiş Pipeline (3 adım)
    """
    model = make_pipeline(  # İşlem zinciri oluştur / Create pipeline
        PolynomialFeatures(degree=degree),  # Polinom sütunları üret / Generate polynomial features
        StandardScaler(),  # Özellikleri standardize et / Standardize features
        Ridge(alpha=alpha)  # L2 cezalı regresyon oluştur / Create L2-regularized regression
    )

    model.fit(X_train, y_train)  # Modeli eğit / Fit the model

    return model  # Eğitilmiş modeli döndür / Return fitted model


# 7. Lasso pipeline eğit
def train_lasso_pipeline(X_train, y_train, degree, alpha, max_iter=100_000):
    """
    Pipeline: PolynomialFeatures → StandardScaler → Lasso(alpha)

    Not: Lasso iteratif çözüm gerek — max_iter büyük olmalı (default 1000 yetmez).

    Returns:
        fit edilmiş Pipeline (3 adım)
    """
    model = make_pipeline(  # İşlem zinciri oluştur / Create pipeline
        PolynomialFeatures(degree=degree),  # Polinom sütunları üret / Generate polynomial features
        StandardScaler(),  # Sütunları standardize et / Standardize features
        Lasso(alpha=alpha, max_iter=max_iter)  # L1 cezalı model oluştur / Create L1-regularized model
    )

    model.fit(X_train, y_train)  # Modeli eğit / Fit the model

    return model  # Eğitilmiş modeli döndür / Return fitted model


# 8. Sıfır olmayan katsayı sayısı
def count_nonzero_coefs(pipeline_model):
    """
    Pipeline'ın son adımındaki (Ridge ya da Lasso) sıfır olmayan katsayıları say.

    İpucu: pipeline_model.steps[-1][1] son model nesnesi (Ridge/Lasso)
           Onun .coef_ attribute'una bak

    Returns:
        int — |katsayı| > 1e-6 olan sayı
    """

    model = pipeline_model[-1]  # Son modeli al / Get the final model

    coefs = model.coef_  # Katsayıları al / Get coefficients

    active = np.abs(coefs) > 1e-6  # Sıfır olmayanları belirle / Identify nonzero coefficients

    return int(np.count_nonzero(active))  # Aktif katsayıları say / Count active coefficients


# 9. 4 regresyon metriğini birden hesapla
def compute_all_metrics(y_true, y_pred):
    """
    MAE, MSE, RMSE, R² hesapla.
    RMSE = sqrt(MSE)

    Returns:
        dict: {'mae': ..., 'mse': ..., 'rmse': ..., 'r2': ...}
    """
    mae = mean_absolute_error(y_true, y_pred)  # Ortalama mutlak hata / Mean absolute error

    mse = mean_squared_error(y_true, y_pred)  # Ortalama kare hata / Mean squared error

    rmse = np.sqrt(mse)  # MSE'nin karekökü / Root mean squared error

    r2 = r2_score(y_true, y_pred)  # Belirlilik katsayısı / Coefficient of determination

    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}  # Sonuçları döndür / Return results


# 10. GridSearchCV ile en iyi alpha bul
def find_best_alpha(X_train, y_train, degree, alphas, cv=5):
    """
    Pipeline: PolynomialFeatures → StandardScaler → Ridge
    Param grid: {'ridge__alpha': alphas}
    GridSearchCV(cv=5, scoring='r2')

    Args:
        alphas: list — denenecek alpha değerleri

    Returns:
        dict: {
            'best_alpha': float,
            'best_cv_r2': float,
            'best_model': fit edilmiş Pipeline,
        }
    """
    model = make_pipeline(  # Pipeline oluştur / Create pipeline
        PolynomialFeatures(degree=degree),  # Polinom özellikleri üret / Generate polynomial features
        StandardScaler(),  # Özellikleri standardize et / Standardize features
        Ridge()  # Ridge modeli oluştur / Create Ridge model
    )

    params = {"ridge__alpha": alphas}  # Aday parametreleri belirle / Define candidate parameters

    grid = GridSearchCV(model, params, cv=cv, scoring="r2")  # Parametre araması oluştur / Create grid search

    grid.fit(X_train, y_train)  # Aday modelleri eğit ve değerlendir / Train and evaluate candidates

    return {
        "best_alpha": grid.best_params_["ridge__alpha"],  # En iyi alpha / Best alpha
        "best_cv_r2": grid.best_score_,  # En iyi ortalama CV skoru / Best mean CV score
        "best_model": grid.best_estimator_  # En iyi eğitilmiş model / Best fitted model
    }


# 11. Residual analizi
def analyze_residuals(y_true, y_pred):
    """
    Hataları (residual = y_true - y_pred) hesapla, istatistiklerini döndür.

    Returns:
        dict: {
            'mean': float — ortalama (iyi modelde ~0),
            'std': float — standart sapma,
            'max_abs': float — en büyük mutlak hata,
            'residuals': np.array — tüm residual'lar,
        }
    """
    residuals = y_true - y_pred  # Hataları hesapla / Calculate residuals

    return {
        "mean": float(np.mean(residuals)),  # Ortalama hata / Mean residual
        "std": float(np.std(residuals)),  # Standart sapma / Standard deviation
        "max_abs": float(np.max(np.abs(residuals))),  # En büyük mutlak hata / Maximum absolute error
        "residuals": residuals  # Bütün hatalar / All residuals
    }


