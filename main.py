import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from mpl_toolkits.mplot3d import Axes3D

print("=== ЧАСТЬ 1: РАБОТА С NUMPY ===")

vector1 = np.zeros(10)
print("1.1 Вектор из нулей:", vector1)

vector2 = np.full(10, 2.5)
print("1.2 Вектор из 2.5:", vector2)

vector3 = np.zeros(10)
vector3[4] = 1
print("1.3 Вектор с 1 на 5-й позиции:", vector3)

vector4 = np.arange(10, 50)
print("1.4 Вектор от 10 до 49:", vector4)

arr = np.array([1, 2, 0, 0, 4, 0])
nonzero_indices = np.nonzero(arr)[0]
print("1.5 Индексы ненулевых элементов:", nonzero_indices)

identity_matrix = np.eye(3)
print("1.6 Единичная матрица 3x3:")
print(identity_matrix)

random_array = np.random.random((10, 10))
min_val = np.min(random_array)
max_val = np.max(random_array)
print(random_array)
print(f"1.7 Минимум: {min_val:.4f}, Максимум: {max_val:.4f}")

random_vector = np.random.random(30)
mean_val = np.mean(random_vector)
print(random_vector)
print(f"1.8 Среднее значение: {mean_val:.4f}")

chessboard = np.zeros((8, 8), dtype=int)
chessboard[1::2, ::2] = 1
chessboard[::2, 1::2] = 1
print("1.9 Шахматная доска 8x8:")
print(chessboard)

matrix1 = np.random.random((5, 3))
matrix2 = np.random.random((3, 2))
result_matrix = np.dot(matrix1, matrix2)
print("1.10 Результат умножения матриц 5x3 и 3x2:")
print(result_matrix.shape)

arr1 = np.array([1, 2, 3])
arr2 = np.array([1, 2, 3])
arr3 = np.array([1, 2, 4])
are_equal1 = np.array_equal(arr1, arr2)
are_equal2 = np.array_equal(arr1, arr3)
print(f"1.11 arr1 == arr2: {are_equal1}")
print(f"1.11 arr1 == arr3: {are_equal2}")

arr = np.array([1, 5, 3, 9, 2, 7])
print(arr)
max_index = np.argmax(arr)
arr[max_index] = 0
print("1.12 После замены максимума на 0:", arr)

print("\n=== ЧАСТЬ 2: ПОСТРОЕНИЕ ГРАФИКОВ ФУНКЦИЙ ===")

x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)
X, Y = np.meshgrid(x, y)

fig = plt.figure(figsize=(20, 12))

ax1 = fig.add_subplot(231, projection='3d')
Z1 = X**2 - Y**2
ax1.plot_surface(X, Y, Z1, cmap='viridis', alpha=0.9)
ax1.set_title('z = x² - y²', fontsize=14)
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')

ax2 = fig.add_subplot(232, projection='3d')
Z2 = 2*X + 3*Y
ax2.plot_surface(X, Y, Z2, cmap='plasma', alpha=0.9)
ax2.set_title('z = 2x + 3y', fontsize=14)
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')

ax3 = fig.add_subplot(233, projection='3d')
Z3 = X**2 - Y**2
ax3.plot_surface(X, Y, Z3, cmap='viridis', alpha=0.9)
ax3.set_title('z = x² - y²', fontsize=14)
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_zlabel('Z')

ax4 = fig.add_subplot(234, projection='3d')
Z4 = 2 + 2*X + 2*Y - X**2 - Y**2
ax4.plot_surface(X, Y, Z4, cmap='coolwarm', alpha=0.9)
ax4.set_title('z = 2 + 2x + 2y - x² - y²', fontsize=14)
ax4.set_xlabel('X')
ax4.set_ylabel('Y')
ax4.set_zlabel('Z')

plt.tight_layout()
plt.show()

print("\n=== ЧАСТЬ 3: РАБОТА С ДАТАСЕТОМ ===")

print("=== СКАЧИВАНИЕ ДАТАСЕТА ===")
path = kagglehub.dataset_download("shwetabh123/mall-customers")
print("Path to dataset files:", path)

csv_file = None
for file in os.listdir(path):
    if file.endswith('.csv'):
        csv_file = os.path.join(path, file)
        print(f"Найден CSV файл: {csv_file}")
        break

print("\n=== 2.1 ИМПОРТ ДАТАСЕТА ===")
df = pd.read_csv(csv_file)
print(f"Размер исходного датасета: {df.shape}")

print("\n=== 2.2 ВЫБОРКА 1000 ЗНАЧЕНИЙ ===")
if len(df) >= 1000:
    df_sample = df.sample(n=1000, random_state=69)
else:
    df_sample = df.copy()
print(f"Размер выборки: {df_sample.shape}")

print("\n=== 2.3 ПРОВЕРКА НА ПРОПУСКИ ===")
print("Количество пропусков по столбцам:")
print(df_sample.isnull().sum())

print("\n=== 2.4 ОБРАБОТКА ПРОПУСКОВ ===")
df_clean = df_sample.copy()

for column in df_clean.columns:
    if df_clean[column].isnull().sum() > 0:
        if df_clean[column].dtype in ['int64', 'float64']:
            fill_value = df_clean[column].median()
            df_clean[column] = df_clean[column].fillna(fill_value)
        else:
            fill_value = df_clean[column].mode()[0]
            df_clean[column] = df_clean[column].fillna(fill_value)

print("\n=== 2.5 ПОЛНЫЙ АНАЛИЗ ===")

print(f"Всего записей: {len(df_clean)}")
print(f"Колонки: {list(df_clean.columns)}")

print(df_clean.describe())

if 'Gender' in df_clean.columns:
    print(f"РАСПРЕДЕЛЕНИЕ ПО ПОЛУ:")
    gender_stats = df_clean['Gender'].value_counts()
    for gender, count in gender_stats.items():
        percent = (count / len(df_clean)) * 100
        print(f"  {gender}: {count} чел. ({percent:.1f}%)")

if 'Age' in df_clean.columns:
    print(f"ВОЗРАСТ:")
    print(f"  Средний: {df_clean['Age'].mean():.1f} лет")
    print(f"  Мин: {df_clean['Age'].min()} лет, Макс: {df_clean['Age'].max()} лет")

    age_bins = [0, 25, 35, 45, 100]
    age_labels = ['<25', '25-35', '35-45', '45+']
    df_clean['Age_Group'] = pd.cut(df_clean['Age'], bins=age_bins, labels=age_labels)
    print("  Возрастные группы:")
    for group in age_labels:
        count = (df_clean['Age_Group'] == group).sum()
        percent = (count / len(df_clean)) * 100
        print(f"    {group}: {count} чел. ({percent:.1f}%)")

if 'Annual Income (k$)' in df_clean.columns:
    print(f"ДОХОДЫ:")
    print(f"  Средний: {df_clean['Annual Income (k$)'].mean():.1f}k$")
    print(f"  Медиана: {df_clean['Annual Income (k$)'].median():.1f}k$")
    print(f"  Мин: {df_clean['Annual Income (k$)'].min()}k$, Макс: {df_clean['Annual Income (k$)'].max()}k$")

if 'Spending Score (1-100)' in df_clean.columns:
    print(f"SPENDING SCORE:")
    print(f"  Средний: {df_clean['Spending Score (1-100)'].mean():.1f}")
    print(f"  Медиана: {df_clean['Spending Score (1-100)'].median():.1f}")

print("\n=== 2.6 СОХРАНЕНИЕ ===")
output_filename = "surname.csv"
df_clean.to_csv(output_filename, index=False)
print(f"Файл сохранен: {output_filename}")