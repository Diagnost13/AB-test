#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Предварительный статистический анализ данных перед AB-тестированием.
Файл: AB_Test_revenue_only.csv (разделитель ';')
Колонки: user_id, variant_name, revenue
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Настройка графиков
sns.set(style='whitegrid', palette='Set2')
plt.rcParams['figure.figsize'] = (10, 6)


def load_data(filepath):
    """Загрузка данных из CSV-файла."""
    df = pd.read_csv(filepath, sep=';')
    print(f"Загружено строк: {len(df)}")
    print(f"Колонки: {df.columns.tolist()}")
    print(f"Уникальные варианты: {df['variant_name'].unique()}")
    print("Первые 5 строк:")
    print(df.head())
    print("\n" + "="*60 + "\n")
    return df


def check_duplicates(df):
    """Проверка на дубликаты user_id в группах."""
    print("Проверка дубликатов user_id:")
    dup = df.duplicated(subset=['user_id']).sum()
    if dup > 0:
        print(f"  Найдено {dup} дубликатов user_id.")
        print("  Возможно, это ошибка в данных (повторные наблюдения).")
    else:
        print("  Дубликатов user_id не найдено.")
    # Проверим, есть ли пользователи, которые встречаются в обеих группах?
    users_by_group = df.groupby('variant_name')['user_id'].apply(set)
    common = set.intersection(*users_by_group)
    if common:
        print(f"  Найдено {len(common)} пользователей, присутствующих в обеих группах.")
        print("  Это может нарушать независимость выборок.")
    else:
        print("  Пересечений пользователей между группами нет.")
    print("\n" + "="*60 + "\n")


def descriptive_stats(df):
    """Описательная статистика revenue по группам."""
    print("Описательная статистика revenue по группам:")
    groups = df.groupby('variant_name')['revenue']
    stats_df = groups.describe(percentiles=[0.25, 0.5, 0.75])
    # Добавим дополнительно количество, медиану, среднее, std
    print(stats_df)
    print("\nДополнительно: среднее, медиана, std, min, max:")
    for name, group in groups:
        print(f"\nГруппа {name}:")
        print(f"  count = {group.count()}")
        print(f"  mean  = {group.mean():.4f}")
        print(f"  std   = {group.std():.4f}")
        print(f"  min   = {group.min():.4f}")
        print(f"  max   = {group.max():.4f}")
        print(f"  median= {group.median():.4f}")
        print(f"  Q1    = {group.quantile(0.25):.4f}")
        print(f"  Q3    = {group.quantile(0.75):.4f}")
        print(f"  IQR   = {group.quantile(0.75) - group.quantile(0.25):.4f}")
    print("\n" + "="*60 + "\n")


def normality_tests(df):
    """Тесты на нормальность для каждой группы."""
    print("Проверка нормальности распределения (Shapiro-Wilk):")
    alpha = 0.05
    groups = df.groupby('variant_name')['revenue']
    for name, data in groups:
        stat, p = stats.shapiro(data)
        print(f"Группа {name}:")
        print(f"  Статистика = {stat:.4f}, p-value = {p:.4f}")
        if p > alpha:
            print(f"  -> Нет оснований отвергнуть нормальность (p={p:.4f} > {alpha})")
        else:
            print(f"  -> Распределение значимо отличается от нормального (p={p:.4f} <= {alpha})")
        # Также можно провести тест Д'Агостино (skewness/kurtosis)
        # from scipy.stats import normaltest
        # stat2, p2 = normaltest(data)
        # print(f"  D'Agostino: stat={stat2:.4f}, p={p2:.4f}")
    print("\n" + "="*60 + "\n")


def homogeneity_variance(df):
    """Тест на равенство дисперсий (Levene)."""
    print("Проверка однородности дисперсий (Levene):")
    groups = [group['revenue'].values for name, group in df.groupby('variant_name')]
    # Levene's test (более устойчив к ненормальности)
    stat, p = stats.levene(*groups)
    print(f"Статистика Levene = {stat:.4f}, p-value = {p:.4f}")
    alpha = 0.05
    if p > alpha:
        print(f"Дисперсии можно считать равными (p={p:.4f} > {alpha})")
    else:
        print(f"Дисперсии значимо различаются (p={p:.4f} <= {alpha})")
    # Также можно Bartlett (чувствителен к нормальности)
    stat2, p2 = stats.bartlett(*groups)
    print(f"Статистика Bartlett = {stat2:.4f}, p-value = {p2:.4f}")
    print("\n" + "="*60 + "\n")


def cohens_d(group1, group2):
    """Вычисление Cohen's d для двух выборок (размер эффекта)."""
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    d = (mean1 - mean2) / pooled_std
    return d


def effect_size(df):
    """Расчёт размера эффекта между группами."""
    control = df[df['variant_name'] == 'control']['revenue']
    variant = df[df['variant_name'] == 'variant']['revenue']
    d = cohens_d(control, variant)
    print("Размер эффекта (Cohen's d) между control и variant:")
    print(f"  d = {d:.4f}")
    # Интерпретация (по Коэну): 0.2 - малый, 0.5 - средний, 0.8 - большой
    if abs(d) < 0.2:
        print("  Эффект очень малый (|d| < 0.2)")
    elif abs(d) < 0.5:
        print("  Эффект малый (0.2 <= |d| < 0.5)")
    elif abs(d) < 0.8:
        print("  Эффект средний (0.5 <= |d| < 0.8)")
    else:
        print("  Эффект большой (|d| >= 0.8)")
    print("\n" + "="*60 + "\n")


def t_test_parametric(df):
    """Проведение t-теста (параметрического) для средних."""
    control = df[df['variant_name'] == 'control']['revenue']
    variant = df[df['variant_name'] == 'variant']['revenue']
    # Проверим равенство дисперсий, чтобы выбрать вариант t-test
    _, p_levene = stats.levene(control, variant)
    equal_var = p_levene > 0.05
    # t-test
    t_stat, p_val = stats.ttest_ind(control, variant, equal_var=equal_var)
    print("Результаты t-теста (сравнение средних):")
    print(f"  t-статистика = {t_stat:.4f}, p-value = {p_val:.4f}")
    if p_val < 0.05:
        print("  Различие средних статистически значимо (p < 0.05)")
    else:
        print("  Различие средних не статистически значимо (p >= 0.05)")
    print("\n" + "="*60 + "\n")


def mann_whitney_test(df):
    """Непараметрический тест Манна-Уитни."""
    control = df[df['variant_name'] == 'control']['revenue']
    variant = df[df['variant_name'] == 'variant']['revenue']
    stat, p = stats.mannwhitneyu(control, variant, alternative='two-sided')
    print("Результаты теста Манна-Уитни (сравнение распределений):")
    print(f"  Статистика U = {stat:.4f}, p-value = {p:.4f}")
    if p < 0.05:
        print("  Различие распределений статистически значимо (p < 0.05)")
    else:
        print("  Различие распределений не статистически значимо (p >= 0.05)")
    print("\n" + "="*60 + "\n")


def plot_distributions(df):
    """Визуализация распределений."""
    # Гистограммы и density plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax1, ax2, ax3, ax4 = axes.flatten()
    
    # Гистограммы
    for ax, (name, group) in zip([ax1, ax2], df.groupby('variant_name')['revenue']):
        ax.hist(group, bins=30, alpha=0.7, label=name, density=True)
        ax.set_title(f'Гистограмма: {name}')
        ax.set_xlabel('Revenue')
        ax.set_ylabel('Плотность')
        ax.legend()
    
    # Boxplot
    sns.boxplot(x='variant_name', y='revenue', data=df, ax=ax3)
    ax3.set_title('Boxplot по группам')
    ax3.set_xlabel('Группа')
    ax3.set_ylabel('Revenue')
    
    # Q-Q plots для каждой группы (на одном графике или отдельных)
    # Сделаем отдельные Q-Q для каждой группы на четвёртом подграфике? Лучше сделать два Q-Q на одном.
    # Но у нас остался ax4, сделаем два Q-Q на одном, или отдельный график.
    # Лучше сделать отдельный рисунок для Q-Q.
    fig_qq, axes_qq = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, group) in zip(axes_qq, df.groupby('variant_name')['revenue']):
        stats.probplot(group, dist="norm", plot=ax)
        ax.set_title(f'Q-Q plot: {name}')
        ax.grid(True)
    plt.tight_layout()
    plt.show()
    
    # Плотности на одном графике
    fig_dens, ax_dens = plt.subplots(figsize=(10, 5))
    for name, group in df.groupby('variant_name')['revenue']:
        sns.kdeplot(group, label=name, ax=ax_dens, fill=True, alpha=0.3)
    ax_dens.set_title('Плотность распределения revenue')
    ax_dens.set_xlabel('Revenue')
    ax_dens.legend()
    plt.tight_layout()
    plt.show()
    
    # Покажем все созданные графики
    plt.close('all')  # Чтобы не дублировать, покажем только нужные


def detect_outliers(df):
    """Обнаружение выбросов по IQR."""
    print("Анализ выбросов по IQR (межквартильный размах):")
    for name, group in df.groupby('variant_name')['revenue']:
        Q1 = group.quantile(0.25)
        Q3 = group.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = group[(group < lower) | (group > upper)]
        print(f"Группа {name}:")
        print(f"  Q1={Q1:.4f}, Q3={Q3:.4f}, IQR={IQR:.4f}")
        print(f"  Нижняя граница: {lower:.4f}, верхняя: {upper:.4f}")
        print(f"  Количество выбросов: {len(outliers)} ({len(outliers)/len(group)*100:.2f}%)")
    print("\n" + "="*60 + "\n")


def main(filepath='AB_Test_revenue_only.csv'):
    """Основная функция."""
    # 1. Загрузка
    df = load_data(filepath)
    
    # 2. Проверка дубликатов
    check_duplicates(df)
    
    # 3. Описательная статистика
    descriptive_stats(df)
    
    # 4. Нормальность
    normality_tests(df)
    
    # 5. Однородность дисперсий
    homogeneity_variance(df)
    
    # 6. Размер эффекта
    effect_size(df)
    
    # 7. Параметрический тест (t-test)
    t_test_parametric(df)
    
    # 8. Непараметрический тест (Mann-Whitney)
    mann_whitney_test(df)
    
    # 9. Выбросы
    detect_outliers(df)
    
    # 10. Визуализация (запускается в конце, чтобы не мешать выводу)
    print("Построение графиков...")
    plot_distributions(df)
    print("Анализ завершён.")


if __name__ == '__main__':
    # Можно указать путь к файлу, если он не в той же директории
    # main('путь/к/файлу.csv')
    main()