import os
import pandas as pd
import glob
from datetime import datetime
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
from enum import Enum


class ThreatLevel(Enum):
    HIGH = "ВЫСОКИЙ"
    MEDIUM = "СРЕДНИЙ"
    LOW = "НИЗКИЙ"


@dataclass
class FraudActivity:
    user_id: str
    location: str
    date: str
    anomalous_value: float
    threat_level: ThreatLevel
    reason: str
    deviation_score: float = 0.0


# Диагностическая функция: показывает dtypes, head и примеры нечисловых значений
def diagnose_df(df, max_samples=10):
    print("Dtypes:\n", df.dtypes)
    print("\nTop rows:\n", df.head(8))
    print("\nMissing values per column:\n", df.isnull().sum())

    for col in df.columns:
        try:
            dtype_name = df[col].dtype.name
        except Exception:
            dtype_name = str(df[col].dtype)

        if dtype_name == 'object' or dtype_name.startswith('string'):
            coerced = pd.to_numeric(df[col], errors='coerce')
            non_numeric_mask = coerced.isnull() & df[col].notnull()
            if non_numeric_mask.any():
                print(f"\nColumn '{col}' has {non_numeric_mask.sum()} non-numeric values (sample up to {max_samples}):")
                print(df.loc[non_numeric_mask, col].drop_duplicates().head(max_samples).tolist())


# Функция для очистки и принудительной конверсии столбцов в числа
def coerce_numeric_columns(df, columns=None, replace_commas_with_dots=True, remove_thousands_sep=True):
    df = df.copy()
    cols_to_try = columns if columns is not None else df.columns.tolist()
    report = {}

    for col in cols_to_try:
        if df[col].notna().sum() == 0:
            report[col] = {'non_null_before': 0, 'numeric_after': 0}
            df[col] = pd.Series([pd.NA] * len(df))
            continue

        try:
            s = df[col].astype('string')
        except Exception:
            s = df[col].astype(str)

        cleaned = s.str.strip()
        cleaned = cleaned.str.replace(r'[\u00A0\u2007\u202F]', ' ', regex=True).str.strip()
        cleaned = cleaned.str.replace(r'[^\d\.\,\-\%]', '', regex=True)

        pct_mask = cleaned.str.endswith('%') & cleaned.notna()
        if pct_mask.any():
            cleaned.loc[pct_mask] = cleaned.loc[pct_mask].str.rstrip('%')

        if replace_commas_with_dots:
            cleaned = cleaned.str.replace(',', '.', regex=False)
        if remove_thousands_sep:
            cleaned = cleaned.str.replace(' ', '', regex=False)

        coerced = pd.to_numeric(cleaned, errors='coerce')
        num_before = int(df[col].notna().sum())
        num_after = int(coerced.notna().sum())
        report[col] = {'non_null_before': num_before, 'numeric_after': num_after}
        df[col] = coerced

    return df, report


class MultiSourceFraudDetectionAI:
    def __init__(self, config):
        self.config = config
        self.excel_directory = config.get('excel_directory', '.')
        self.excel_files = []
        self._validate_and_detect_excel_files()

    def _validate_and_detect_excel_files(self):
        """Находит все Excel файлы в указанной директории"""
        print(f"Поиск Excel файлов в директории: {self.excel_directory}")

        if not os.path.exists(self.excel_directory):
            raise FileNotFoundError(f"Директория не найдена: {self.excel_directory}")

        excel_patterns = [
            os.path.join(self.excel_directory, "*.xlsx"),
            os.path.join(self.excel_directory, "*.xls"),
            os.path.join(self.excel_directory, "*.xlsm"),
            os.path.join(self.excel_directory, "*.csv"),
        ]

        for pattern in excel_patterns:
            found_files = glob.glob(pattern)
            self.excel_files.extend(found_files)

        self.excel_files = list(dict.fromkeys(self.excel_files))

        if not self.excel_files:
            raise FileNotFoundError(
                f"Excel файлы не найдены в директории: {self.excel_directory}\n"
                f"Поддерживаемые форматы: .xlsx, .xls, .xlsm, .csv"
            )

        print(f"Найдено Excel файлов: {len(self.excel_files)}")
        for i, file_path in enumerate(self.excel_files, 1):
            print(f"  {i}. {os.path.basename(file_path)}")

    def _load_excel_data(self):
        """Загружает данные из всех найденных Excel файлов"""
        all_data = {}

        for file_path in self.excel_files:
            try:
                file_name = os.path.basename(file_path)
                print(f"Загрузка данных из: {file_name}")

                if file_path.lower().endswith('.csv'):
                    try:
                        excel_data = pd.read_csv(file_path, sep=None, engine='python')
                    except Exception:
                        try:
                            excel_data = pd.read_csv(file_path, sep=';', encoding='cp1251')
                        except Exception:
                            excel_data = pd.read_csv(file_path, sep=',', encoding='utf-8', errors='replace')
                else:
                    excel_data = pd.read_excel(file_path, engine='openpyxl')

                all_data[file_name] = excel_data
                print(f"  Успешно загружено: {len(excel_data)} строк, {len(excel_data.columns)} столбцов")

            except Exception as e:
                print(f"  Ошибка при загрузке {file_name}: {str(e)}")
                continue

        return all_data

    def _detect_fraud_patterns(self, df, user_id_col, date_col, numeric_cols):
        """Обнаруживает различные паттерны мошеннической активности"""
        suspicious_activities = []

        # 1. Обнаружение статистических аномалий в числовых столбцах
        for col in numeric_cols:
            if df[col].notna().sum() > 5:  # Минимум 5 значений для статистики
                col_data = df[col].dropna()
                if len(col_data) == 0:
                    continue

                mean_val = col_data.mean()
                std_val = col_data.std()

                if std_val > 0:  # Избегаем деления на ноль
                    # Находим значения за пределами 2 стандартных отклонений
                    z_scores = np.abs((col_data - mean_val) / std_val)
                    anomalies_mask = z_scores > 2

                    for idx in col_data[anomalies_mask].index:
                        deviation = z_scores[idx]

                        # Определяем уровень угрозы на основе отклонения
                        if deviation > 4:
                            threat_level = ThreatLevel.HIGH
                        elif deviation > 3:
                            threat_level = ThreatLevel.HIGH
                        elif deviation > 2:
                            threat_level = ThreatLevel.MEDIUM
                        else:
                            threat_level = ThreatLevel.LOW

                        # Получаем местоположение в Excel
                        row_num = idx + 2
                        col_letter = self._get_excel_column_name(list(df.columns).index(col) + 1)

                        activity = FraudActivity(
                            user_id=str(df.loc[idx, user_id_col]),
                            location=f"{col_letter}{row_num}",
                            date=str(df.loc[idx, date_col]) if date_col and pd.notna(
                                df.loc[idx, date_col]) else "Дата не указана",
                            anomalous_value=float(df.loc[idx, col]),
                            threat_level=threat_level,
                            reason=f"Статистическая аномалия в '{col}' (отклонение: {deviation:.2f}σ)",
                            deviation_score=deviation
                        )
                        suspicious_activities.append(activity)

        # 2. Обнаружение дублирующихся транзакций
        amount_col = next((col for col in df.columns if col.lower() in ['amount', 'sum', 'total', 'value', 'сумма']),
                          None)
        if amount_col and amount_col in numeric_cols:
            if date_col:
                duplicate_mask = df.duplicated(subset=[amount_col, date_col], keep=False)
            else:
                duplicate_mask = df.duplicated(subset=[amount_col], keep=False)

            for idx in df[duplicate_mask].index:
                row_num = idx + 2
                col_letter = self._get_excel_column_name(list(df.columns).index(amount_col) + 1)

                activity = FraudActivity(
                    user_id=str(df.loc[idx, user_id_col]),
                    location=f"{col_letter}{row_num}",
                    date=str(df.loc[idx, date_col]) if date_col and pd.notna(
                        df.loc[idx, date_col]) else "Дата не указана",
                    anomalous_value=float(df.loc[idx, amount_col]),
                    threat_level=ThreatLevel.MEDIUM,
                    reason="Дублирующаяся транзакция"
                )
                suspicious_activities.append(activity)

        # 3. Обнаружение необычно крупных транзакций
        if amount_col and amount_col in numeric_cols:
            amount_data = df[amount_col].dropna()
            if len(amount_data) > 0:
                q75 = amount_data.quantile(0.75)
                q25 = amount_data.quantile(0.25)
                iqr = q75 - q25
                large_amount_threshold = q75 + 3 * iqr

                large_transactions = df[df[amount_col] > large_amount_threshold]
                for idx in large_transactions.index:
                    row_num = idx + 2
                    col_letter = self._get_excel_column_name(list(df.columns).index(amount_col) + 1)

                    activity = FraudActivity(
                        user_id=str(df.loc[idx, user_id_col]),
                        location=f"{col_letter}{row_num}",
                        date=str(df.loc[idx, date_col]) if date_col and pd.notna(
                            df.loc[idx, date_col]) else "Дата не указана",
                        anomalous_value=float(df.loc[idx, amount_col]),
                        threat_level=ThreatLevel.HIGH,
                        reason=f"Необычно крупная транзакция (превышает {large_amount_threshold:.2f})"
                    )
                    suspicious_activities.append(activity)

        return suspicious_activities

    def _generate_structured_fraud_report(self, activities, file_name):
        """Генерирует структурированный отчет с группировкой по уровням угроз"""
        print(f"\n{'=' * 80}")
        print(f"ОТЧЕТ О ПОДОЗРИТЕЛЬНЫХ ДЕЙСТВИЯХ - {file_name}")
        print(f"{'=' * 80}")

        # Группируем активности по уровню угроз
        activities_by_threat = {
            ThreatLevel.HIGH: [],
            ThreatLevel.MEDIUM: [],
            ThreatLevel.LOW: []
        }

        for activity in activities:
            activities_by_threat[activity.threat_level].append(activity)

        # Сортируем внутри каждой группы по deviation_score
        for threat_level in activities_by_threat:
            activities_by_threat[threat_level].sort(key=lambda x: x.deviation_score, reverse=True)

        total_activities = len(activities)
        print(f"Всего обнаружено подозрительных действий: {total_activities}")

        # Выводим отчет по уровням угроз
        for threat_level in [ThreatLevel.HIGH, ThreatLevel.MEDIUM, ThreatLevel.LOW]:
            level_activities = activities_by_threat[threat_level]
            if level_activities:
                print(f"\n{'─' * 40}")
                print(f"УРОВЕНЬ РИСКА: {threat_level.value}")
                print(f"Количество: {len(level_activities)}")
                print(f"{'─' * 40}")

                print(f"{'ID':<12} {'Место':<8} {'Дата':<12} {'Значение':<12} {'Причина'}")
                print(f"{'─' * 80}")

                for activity in level_activities[:10]:  # Показываем первые 10 каждой категории
                    value_str = f"{activity.anomalous_value:.2f}"
                    print(
                        f"{activity.user_id:<12} {activity.location:<8} {activity.date:<12} {value_str:<12} {activity.reason}")

                if len(level_activities) > 10:
                    print(f"... и еще {len(level_activities) - 10} действий")

        # Сводная статистика
        print(f"\n{'─' * 40}")
        print("СВОДНАЯ СТАТИСТИКА:")
        print(f"{'─' * 40}")
        for threat_level in [ThreatLevel.HIGH, ThreatLevel.MEDIUM, ThreatLevel.LOW]:
            count = len(activities_by_threat[threat_level])
            percentage = (count / total_activities * 100) if total_activities > 0 else 0
            print(f"{threat_level.value}: {count} действий ({percentage:.1f}%)")

        # Сохраняем детальный отчет
        self._save_detailed_report(activities_by_threat, file_name, total_activities)

        return activities_by_threat

    def _save_detailed_report(self, activities_by_threat, file_name, total_activities):
        """Сохраняет детальный отчет в файл"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filename = f"fraud_report_{file_name.split('.')[0]}_{timestamp}.txt"

        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write("ДЕТАЛЬНЫЙ ОТЧЕТ О ПОДОЗРИТЕЛЬНЫХ ДЕЙСТВИЯХ\n")
            f.write("=" * 60 + "\n")
            f.write(f"Файл: {file_name}\n")
            f.write(f"Дата генерации: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Всего действий: {total_activities}\n\n")

            for threat_level in [ThreatLevel.HIGH, ThreatLevel.MEDIUM, ThreatLevel.LOW]:
                activities = activities_by_threat[threat_level]
                if activities:
                    f.write(f"\nУРОВЕНЬ РИСКА: {threat_level.value}\n")
                    f.write("-" * 50 + "\n")
                    f.write(f"{'ID':<15} {'Место':<10} {'Дата':<15} {'Значение':<12} {'Причина'}\n")
                    f.write("-" * 80 + "\n")

                    for activity in activities:
                        value_str = f"{activity.anomalous_value:.2f}"
                        f.write(
                            f"{activity.user_id:<15} {activity.location:<10} {activity.date:<15} {value_str:<12} {activity.reason}\n")

                    f.write(f"Итого: {len(activities)} действий\n\n")

        print(f"\nДетальный отчет сохранен в: {report_filename}")

    def _get_excel_column_name(self, n):
        """Конвертирует номер столбца в буквенное обозначение Excel"""
        result = ""
        while n > 0:
            n, remainder = divmod(n - 1, 26)
            result = chr(65 + remainder) + result
        return result

    def process_all_excel_files(self):
        """Обрабатывает все найденные Excel файлы"""
        print("\n" + "=" * 60)
        print("ОБРАБОТКА ВСЕХ EXCEL ФАЙЛОВ")
        print("=" * 60)

        all_data = self._load_excel_data()
        if not all_data:
            print("Нет данных для обработки")
            return

        overall_results = {}

        for file_name, data in all_data.items():
            print(f"\n{'─' * 40}")
            print(f"АНАЛИЗ ФАЙЛА: {file_name}")
            print(f"{'─' * 40}")

            # Базовый анализ данных
            self._analyze_data(data, file_name)

            # Генерация отчета о мошенничестве
            fraud_activities = self._generate_fraud_report(data, file_name)
            overall_results[file_name] = fraud_activities

        # Сводный отчет по всем файлам
        self._generate_summary_report(overall_results)

    def _generate_fraud_report(self, data, file_name):
        """Генерирует отчет о подозрительных действиях для файла"""
        df = data.copy()

        # Определяем столбцы
        user_id_col = self._identify_user_id_column(df)
        date_col = self._identify_date_column(df)

        # Конвертируем числовые колонки
        df_converted, _ = coerce_numeric_columns(df)
        numeric_cols = df_converted.select_dtypes(include=[np.number]).columns.tolist()

        # Обнаруживаем паттерны мошенничества
        suspicious_activities = self._detect_fraud_patterns(df_converted, user_id_col, date_col, numeric_cols)

        # Генерируем структурированный отчет
        structured_report = self._generate_structured_fraud_report(suspicious_activities, file_name)

        return structured_report

    def _identify_user_id_column(self, df):
        """Определяет столбец с ID пользователя"""
        user_id_col = next(
            (col for col in df.columns if col.lower() in ['id', 'userid', 'user_id', 'clientid', 'клиент']), None)
        if user_id_col is None:
            df['UserID'] = [f"U{i + 1}" for i in range(len(df))]
            return 'UserID'
        return user_id_col

    def _identify_date_column(self, df):
        """Определяет столбец с датой"""
        return next(
            (col for col in df.columns if col.lower() in ['date', 'datetime', 'transactiondate', 'time', 'дата']), None)

    def _analyze_data(self, data, file_name):
        """Анализирует данные из конкретного файла"""
        print(f"Общая информация о данных:")
        print(f"  • Размер: {data.shape[0]} строк, {data.shape[1]} столбцов")
        print(f"  • Столбцы: {list(data.columns)}")

        # Диагностика данных
        data_converted, conv_report = coerce_numeric_columns(data)
        numeric_columns = data_converted.select_dtypes(include=['number']).columns

        if len(numeric_columns) > 0:
            print(f"  • Числовые столбцы: {list(numeric_columns)}")
            # Базовая статистика для первых 3 числовых столбцов
            for col in numeric_columns[:3]:
                try:
                    stats = data_converted[col].describe()
                    print(f"  • {col}: мин={stats['min']:.2f}, макс={stats['max']:.2f}, среднее={stats['mean']:.2f}")
                except Exception:
                    print(f"  • {col}: не удалось посчитать статистику")
        else:
            print("  • Числовые столбцы не найдены")

    def _generate_summary_report(self, overall_results):
        """Генерирует сводный отчет по всем файлам"""
        print(f"\n{'=' * 80}")
        print("СВОДНЫЙ ОТЧЕТ ПО ВСЕМ ФАЙЛАМ")
        print(f"{'=' * 80}")

        total_high = total_medium = total_low = 0
        file_summaries = []

        for file_name, results in overall_results.items():
            high_count = len(results[ThreatLevel.HIGH]) if ThreatLevel.HIGH in results else 0
            medium_count = len(results[ThreatLevel.MEDIUM]) if ThreatLevel.MEDIUM in results else 0
            low_count = len(results[ThreatLevel.LOW]) if ThreatLevel.LOW in results else 0
            total_file = high_count + medium_count + low_count

            total_high += high_count
            total_medium += medium_count
            total_low += low_count

            file_summaries.append({
                'file': file_name,
                'high': high_count,
                'medium': medium_count,
                'low': low_count,
                'total': total_file
            })

        # Сортируем файлы по количеству высокорисковых операций
        file_summaries.sort(key=lambda x: x['high'], reverse=True)

        print(f"\n{'Файл':<30} {'ВЫСОКИЙ':<8} {'СРЕДНИЙ':<8} {'НИЗКИЙ':<8} {'ВСЕГО':<8}")
        print(f"{'─' * 70}")
        for summary in file_summaries:
            print(
                f"{summary['file']:<30} {summary['high']:<8} {summary['medium']:<8} {summary['low']:<8} {summary['total']:<8}")

        print(f"{'─' * 70}")
        total_all = total_high + total_medium + total_low
        print(f"{'ИТОГО':<30} {total_high:<8} {total_medium:<8} {total_low:<8} {total_all:<8}")

        # Оценка общего уровня риска
        if total_high > 0:
            overall_risk = "ВЫСОКИЙ"
        elif total_medium > 5:
            overall_risk = "СРЕДНИЙ"
        elif total_medium > 0:
            overall_risk = "НИЗКИЙ"
        else:
            overall_risk = "МИНИМАЛЬНЫЙ"

        print(f"\nОБЩИЙ УРОВЕНЬ РИСКА: {overall_risk}")


def example_excel_usage():
    """Пример использования с автоматическим поиском всех Excel файлов"""
    excel_config = {
        'excel_directory': 'C:/Users/gulme/OneDrive/Рабочий стол/CSC 101/PythonProject',
    }

    try:
        fraud_ai = MultiSourceFraudDetectionAI(excel_config)
        fraud_ai.process_all_excel_files()
    except FileNotFoundError as e:
        print(f"Ошибка: {e}")
    except Exception as e:
        print(f"Неожиданная ошибка: {e}")


def list_excel_files(directory='.'):
    """Быстро показывает все Excel файлы в указанной директории"""
    print(f"Сканирование директории: {os.path.abspath(directory)}")
    patterns = ["*.xlsx", "*.xls", "*.xlsm", "*.csv"]
    all_files = []

    for pattern in patterns:
        all_files.extend(glob.glob(os.path.join(directory, pattern)))

    if all_files:
        print("Найдены следующие файлы:")
        for i, file_path in enumerate(all_files, 1):
            try:
                file_size = os.path.getsize(file_path) / 1024
                print(f"  {i}. {os.path.basename(file_path)} ({file_size:.1f} KB)")
            except Exception:
                print(f"  {i}. {os.path.basename(file_path)}")
    else:
        print("Файлы не найдены.")


if __name__ == "__main__":
    print("=== ПРОВЕРКА ФАЙЛОВ В УКАЗАННОЙ ДИРЕКТОРИИ ===")
    list_excel_files('C:/Users/gulme/OneDrive/Desktop/CSC 101')

    print("\n=== ЗАПУСК АНАЛИЗА МОШЕННИЧЕСКИХ ОПЕРАЦИЙ ===")
    example_excel_usage()