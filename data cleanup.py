#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Скрипт для очистки и агрегации данных AB-теста.
Выполняет:
1. Агрегирует revenue по user_id в каждой группе (усреднение).
2. Удаляет пользователей, которые присутствуют в обеих группах (пересечение).
3. Удаляет выбросы по IQR (межквартильный размах) для каждой группы отдельно.
4. Сохраняет результат в новый CSV-файл.

Исходный файл: AB_Test_revenue_only.csv (разделитель ';')
Выходной файл: AB_Test_revenue_cleaned.csv
"""

import pandas as pd
import numpy as np


def load_data(filepath):
    """Загрузка данных из CSV."""
    df = pd.read_csv(filepath, sep=';')
    print(f"Загружено строк: {len(df)}")
    return df


def aggregate_by_user(df):
    """
    Агрегирует revenue по user_id для каждой группы отдельно.
    Возвращает DataFrame с колонками: user_id, variant_name, revenue (среднее).
    """
    print("Агрегация revenue по пользователям (среднее значение)...")
    aggregated = df.groupby(['user_id', 'variant_name'], as_index=False)['revenue'].mean()
    print(f"После агрегации записей: {len(aggregated)}")
    return aggregated


def remove_overlap(df):
    """
    Удаляет пользователей, которые встречаются в обеих группах.
    Возвращает DataFrame без пересечений.
    """
    print("Удаление пересекающихся пользователей...")
    control_users = set(df[df['variant_name'] == 'control']['user_id'])
    variant_users = set(df[df['variant_name'] == 'variant']['user_id'])
    overlap = control_users.intersection(variant_users)
    print(f"Найдено пересекающихся пользователей: {len(overlap)}")
    
    cleaned = df[~df['user_id'].isin(overlap)]
    print(f"После удаления пересечений записей: {len(cleaned)}")
    return cleaned


def remove_outliers(df, factor=1.5):
    """
    Удаляет выбросы по IQR для каждой группы отдельно.
    factor: множитель IQR (по умолчанию 1.5).
    """
    print(f"Удаление выбросов по IQR (factor={factor})...")
    initial_len = len(df)
    
    def filter_group(group):
        Q1 = group['revenue'].quantile(0.25)
        Q3 = group['revenue'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        return group[(group['revenue'] >= lower_bound) & (group['revenue'] <= upper_bound)]
    
    # Применяем к каждой группе отдельно и объединяем
    df_clean = df.groupby('variant_name', group_keys=False).apply(filter_group)
    
    removed = initial_len - len(df_clean)
    print(f"Удалено выбросов: {removed} ({(removed/initial_len)*100:.2f}%)")
    return df_clean


def main(input_file='AB_Test_revenue_only.csv', output_file='AB_Test_revenue_cleaned.csv', iqr_factor=1.5):
    """Основная функция."""
    # 1. Загрузка
    df = load_data(input_file)
    
    # 2. Агрегация по пользователям
    df_agg = aggregate_by_user(df)
    
    # 3. Удаление пересечений
    df_no_overlap = remove_overlap(df_agg)
    
    # 4. Удаление выбросов
    df_clean = remove_outliers(df_no_overlap, factor=iqr_factor)
    
    # 5. Итоговая статистика
    control_count = df_clean[df_clean['variant_name'] == 'control']['user_id'].nunique()
    variant_count = df_clean[df_clean['variant_name'] == 'variant']['user_id'].nunique()
    print(f"\nПосле полной очистки:")
    print(f"  control: {control_count} пользователей")
    print(f"  variant: {variant_count} пользователей")
    
    # 6. Сохранение
    df_clean.to_csv(output_file, sep=';', index=False)
    print(f"\nРезультат сохранён в файл: {output_file}")
    
    # 7. Описательная статистика для проверки
    print("\nОписательная статистика очищенного revenue по группам:")
    print(df_clean.groupby('variant_name')['revenue'].describe())
    
    return df_clean


if __name__ == '__main__':
    # Можно изменить множитель IQR (например, на 3.0 для более мягкого удаления)
    # main(iqr_factor=3.0)
    main()