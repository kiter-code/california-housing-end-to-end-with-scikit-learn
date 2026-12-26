"""
California Housing, End to End with Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_housing
def load_housing():
    path = os.path.join(tempfile.gettempdir(), "housing.tgz")
    if not os.path.exists(path):
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, path)
        
    with tarfile.open(path, "r:gz") as tar:
        csv_file = tar.extractfile("housing/housing.csv")
        housing = pd.read_csv(csv_file)

    return housing

# Step 2 - income_categories
def income_categories(df):

    # Разделяем median_income на пять категорий
    categories = pd.cut(
    df["median_income"],
    bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5]
    ).astype(int)

    # Преобразуем результат в целочисленный тип
    categories = categories.astype(int)

    return categories

# Step 3 - stratified_split
import sklearn

def stratified_split(df, test_size=0.2, random_state=42):

    # 1. Получаем категории дохода
    strata = income_categories(df)

    # 2. Разделяем датасет с сохранением пропорций
    train_set, test_set = sklearn.model_selection.train_test_split(df,
    test_size=test_size,
    random_state=random_state,
    stratify=strata
    )

    # 3. Возвращаем две выборки
    return (train_set, test_set)

# Step 4 - explore_correlations
def explore_correlations(df):

    # 1. Вычисляем матрицу корреляций
    corr_matrix = df.corr(numeric_only=True)

    # 2. Получаем корреляции со стоимостью жилья
    correlations = corr_matrix["median_house_value"]

    # 3. Удаляем корреляцию стоимости с самой собой
    correlations = corr_matrix["median_house_value"].drop("median_house_value")

    # 4. Сортируем от большей корреляции к меньшей
    correlations = corr_matrix["median_house_value"].drop("median_house_value").sort_values(ascending=False)

    return correlations

# Step 5 - add_ratio_features
def add_ratio_features(df):

    # 1. Создаём копию исходного DataFrame
    df_copy = df.copy()

    # 2. Количество комнат на одно домохозяйство
    df_copy["rooms_per_house"] = (
        df_copy["total_rooms"] / df_copy["households"]
    )

    # 3. Доля спален среди всех комнат
    df_copy["bedrooms_ratio"] = (
        df_copy["total_bedrooms"] / df_copy["total_rooms"]
    )

    # 4. Количество людей на одно домохозяйство
    df_copy["people_per_house"] = (
        df_copy["population"] / df_copy["households"]
    )

    # 5. Возвращаем новый DataFrame
    return df_copy

# Step 6 - split_features_labels
def split_features_labels(df):
    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"].copy()

    return (X, y)

# Step 7 - ClusterSimilarity
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel


class ClusterSimilarity(BaseEstimator, TransformerMixin):

    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        # 1. Сохраняем параметры класса
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        # 2. Создаём модель KMeans
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )

        # 3. Обучаем KMeans на данных
        self.kmeans_.fit(X, sample_weight=sample_weight)

        # 4. Возвращаем обученный трансформер
        return self

    def transform(self, X):
        # 5. Вычисляем сходство с центрами кластеров
        return rbf_kernel(
            X,
            self.kmeans_.cluster_centers_,
            gamma=self.gamma
        )

    def get_feature_names_out(self, names=None):
        # 6. Создаём названия новых признаков
        return [
            f"Cluster {i} similarity"
            for i in range(self.n_clusters)
        ]

# Step 8 - numeric_pipeline
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def numeric_pipeline():

    # 1. Создаём Pipeline с помощью make_pipeline
    pipeline = make_pipeline(
        # 2. Добавляем SimpleImputer с медианой
        SimpleImputer(strategy="median"),
        # 3. Добавляем StandardScaler
        StandardScaler())
    

    # 4. Возвращаем Pipeline
    return pipeline

# Step 9 - categorical_pipeline
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

def categorical_pipeline():

    # 1. Создаём Pipeline
    pipeline = make_pipeline(

        # 2. Добавляем SimpleImputer
        # Стратегия: наиболее часто встречающееся значение
        SimpleImputer(strategy="most_frequent", missing_values=None),

        # 3. Добавляем OneHotEncoder
        # Неизвестные категории должны игнорироваться
        OneHotEncoder(handle_unknown="ignore"))

    # 4. Возвращаем Pipeline
    return pipeline

# Step 10 - build_preprocessing
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer

def build_preprocessing(n_clusters=10, gamma=1.0, random_state=42):

    # 1. Pipeline для логарифмируемых признаков
    log_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log, feature_names_out="one-to-one"),
        StandardScaler()
    )

    # 2. Определяем группы признаков
    log_columns = [
        "total_bedrooms",
        "total_rooms",
        "population",
        "households",
        "median_income"
    ]

    geo_columns = ["latitude", "longitude"]

    cat_columns = ["ocean_proximity"]

    # 3. Объединяем Pipeline в ColumnTransformer
    preprocessing = ColumnTransformer(
        transformers=[
            ("log", log_pipeline, log_columns),

            ("geo", ClusterSimilarity(
                n_clusters=n_clusters,
                gamma=gamma,
                random_state=random_state
            ), geo_columns),

            ("cat", categorical_pipeline(), cat_columns)
        ],

        remainder=numeric_pipeline()
    )

    # 4. Возвращаем готовый preprocessing
    return preprocessing

# Step 11 - rmse
from sklearn.metrics import root_mean_squared_error

def rmse(y_true, y_pred):
    return float(root_mean_squared_error(y_true, y_pred))

# Step 12 - dummy_baseline_rmse
from sklearn.dummy import DummyRegressor

def dummy_baseline_rmse(X, y):

    # 1. Создаём простейшую модель
    model = DummyRegressor(strategy="mean")

    # 2. Обучаем модель на тренировочных данных
    model.fit(X, y)

    # 3. Делаем предсказания
    predictions = model.predict(X)

    # 4. Вычисляем RMSE
    return rmse(y, predictions)

# Step 13 - cross_val_rmse
from sklearn.model_selection import cross_val_score

def cross_val_rmse(model, X, y, cv=3):

    # 1. Выполняем кросс-валидацию
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )

    # 2. Меняем знак ошибок на положительный
    scores = -scores

    # 3. Возвращаем результаты
    return {
        "scores": scores.tolist(),
        "mean": float(scores.mean()),
        "std": float(scores.std())
    }

# Step 14 - linear_model
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression

def linear_model(preprocessing):

    # 1. Создаём модель линейной регрессии
    model = LinearRegression()

    # 2. Объединяем предобработку и модель
    pipeline = make_pipeline(
        preprocessing,
        model
    )

    # 3. Возвращаем необученный Pipeline
    return pipeline

# Step 15 - forest_model
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor

def forest_model(preprocessing, n_estimators=50, random_state=42):
    pipeline = make_pipeline(preprocessing, RandomForestRegressor(n_estimators=n_estimators, random_state=random_state))
    return pipeline

# Step 16 - random_search
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RandomizedSearchCV

def random_search(pipeline, X, y, n_iter=5, cv=3, random_state=42):
    # TODO: RandomizedSearchCV over geo n_clusters 3..10 and forest max_features 2..8; fit and return it.
    param_distribs = {"columntransformer__geo__n_clusters": list(range(3, 11)), 
    "randomforestregressor__max_features": list(range(2, 9))}

    search = RandomizedSearchCV(pipeline, 
    param_distribs, 
    n_iter=n_iter, 
    cv=cv, 
    scoring="neg_root_mean_squared_error", 
    random_state=random_state).fit(X, y)

    return search

# Step 17 - test_rmse
def test_rmse(model, test_set):
    # TODO: add ratio features, split, predict with the fitted model, return rmse.
    X_test, y_test = split_features_labels(add_ratio_features(test_set))
    return rmse(y_test, model.predict(X_test))

# Step 18 - bootstrap_rmse_ci
def bootstrap_rmse_ci(y_true, y_pred, n_boot=200, alpha=0.05, random_state=42):
    # TODO: bootstrap the RMSE by resampling index pairs; return (low, high) percentiles as floats.
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    boots = []

    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(rmse(y_true[idx], y_pred[idx]))

    low, high = np.percentile(
        boots,
        [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )
    
    return float(low), float(high)

# Step 19 - feature_importances (not yet solved)
# TODO: implement

# Step 20 - worst_errors (not yet solved)
# TODO: implement

# Step 21 - save_and_reload (not yet solved)
# TODO: implement

# Step 22 - predict_new (not yet solved)
# TODO: implement

