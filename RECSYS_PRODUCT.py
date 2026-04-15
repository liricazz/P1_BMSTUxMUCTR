import pandas as pd
import numpy as np
import math
import os
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from sklearn.metrics.pairwise import cosine_similarity


def jaccard_similarity(val1, val2):
    if pd.isna(val1) or pd.isna(val2):
        return 0.0
    if isinstance(val1, str) and isinstance(val2, str):
        set1 = set([val1.strip()])
        set2 = set([val2.strip()])
    elif isinstance(val1, list) and isinstance(val2, list):
        set1 = set(val1)
        set2 = set(val2)
    else:
        return 0.0

    if len(set1) == 0 and len(set2) == 0:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union != 0 else 0.0


def euclidean_distance(row1, row2):
    dist = 0
    for col in ['rating_norm', 'traffic_norm', 'agentic_norm', 'price_norm']:
        dist += (row1[col] - row2[col]) ** 2
    return math.sqrt(dist)


def numeric_similarity(row1, row2):
    MAX_DIST = 2.0
    dist = euclidean_distance(row1, row2)
    return 1 - (dist / MAX_DIST)


def combined_similarity(row1, row2, w_numeric=0.35, w_primary=0.25, w_sub=0.25, w_api=0.15):
    sim_num = numeric_similarity(row1, row2)
    sim_primary = jaccard_similarity(row1['Primary_Category'], row2['Primary_Category'])
    sim_sub = jaccard_similarity(row1['Sub_Category'], row2['Sub_Category'])
    sim_api = 1.0 if row1['API_Available'] == row2['API_Available'] else 0.0

    return w_numeric * sim_num + w_primary * sim_primary + w_sub * sim_sub + w_api * sim_api


def generate_synthetic_ratings(df_tools, n_users=100, seed=42):
    np.random.seed(seed)

    tool_names = df_tools['Tool_Name'].tolist()
    n_tools = len(tool_names)

    user_types = {
        'developer': {'Primary_Category': ['Developer Tools', 'Code Assistant'],
                      'weight': 0.3},
        'data_scientist': {'Primary_Category': ['Data Science', 'Machine Learning'],
                           'weight': 0.25},
        'business': {'Primary_Category': ['Business', 'Productivity'],
                     'weight': 0.2},
        'creative': {'Primary_Category': ['Image Generation', 'Video Generation'],
                     'weight': 0.15},
        'general': {'Primary_Category': [], 'weight': 0.1}
    }

    ratings_data = []

    for user_id in range(1, n_users + 1):
        user_type = np.random.choice(list(user_types.keys()),
                                     p=[v['weight'] for v in user_types.values()])
        preferred_cats = user_types[user_type]['Primary_Category']

        n_ratings = np.random.randint(5, 20)
        rated_tools = np.random.choice(tool_names, size=n_ratings, replace=False)

        for tool in rated_tools:
            tool_info = df_tools[df_tools['Tool_Name'] == tool].iloc[0]

            # Базовая оценка зависит от рейтинга инструмента (переводим в шкалу 1-10)
            # User_Rating в датасете скорее всего от 1-5 или 1-10, нормализуем
            if tool_info['User_Rating'] <= 5:
                base_rating = tool_info['User_Rating'] * 2
            else:
                base_rating = tool_info['User_Rating']

            if preferred_cats and tool_info['Primary_Category'] in preferred_cats:
                base_rating += np.random.uniform(1.0, 3.0)

            price_factor = 1 - (tool_info['price_norm'] * 0.5)

            noise = np.random.normal(0, 1.0)

            final_rating = base_rating * price_factor + noise
            final_rating = np.clip(final_rating, 1, 10)
            final_rating = round(final_rating * 2) / 2

            ratings_data.append({
                'user_id': user_id,
                'movie_name': tool,
                'rating': final_rating,
                'user_type': user_type
            })

    return pd.DataFrame(ratings_data)


print("Загрузка данных об AI-инструментах...")
tools = pd.read_csv('DS_AI_TOOLS.csv')
print(f"✓ Загружено {len(tools)} AI-инструментов")

df = tools.copy()

df['User_Rating'] = pd.to_numeric(df['User_Rating'], errors='coerce')
df['Monthly_Traffic_Est'] = pd.to_numeric(df['Monthly_Traffic_Est'], errors='coerce')
df['Agentic_Capability_Score'] = pd.to_numeric(df['Agentic_Capability_Score'], errors='coerce')


def parse_price(price_str):
    if pd.isna(price_str):
        return np.nan
    if isinstance(price_str, (int, float)):
        return float(price_str)
    import re
    numbers = re.findall(r'[\d.]+', str(price_str))
    if numbers:
        return float(numbers[0])
    return np.nan


df['Starting_Price_USD'] = df['Starting_Price_USD'].apply(parse_price)

df['API_Available'] = df['API_Available'].astype(str).str.lower().map({
    'yes': True, 'true': True, '1': True, 'no': False, 'false': False, '0': False
})

df_clean = df.dropna(subset=['User_Rating', 'Monthly_Traffic_Est', 'Starting_Price_USD']).copy()
df_clean.reset_index(drop=True, inplace=True)
print(f"✓ После очистки осталось {len(df_clean)} инструментов")

min_rating = df_clean['User_Rating'].min()
max_rating = df_clean['User_Rating'].max()
df_clean['rating_norm'] = (df_clean['User_Rating'] - min_rating) / (max_rating - min_rating)

min_traffic = df_clean['Monthly_Traffic_Est'].min()
max_traffic = df_clean['Monthly_Traffic_Est'].max()
df_clean['traffic_norm'] = (df_clean['Monthly_Traffic_Est'] - min_traffic) / (max_traffic - min_traffic)

min_agentic = df_clean['Agentic_Capability_Score'].min()
max_agentic = df_clean['Agentic_Capability_Score'].max()
df_clean['agentic_norm'] = (df_clean['Agentic_Capability_Score'] - min_agentic) / (max_agentic - min_agentic)

min_price = df_clean['Starting_Price_USD'].min()
max_price = df_clean['Starting_Price_USD'].max()
df_clean['price_norm'] = 1 - (df_clean['Starting_Price_USD'] - min_price) / (
            max_price - min_price)

print("✓ Нормализация данных завершена\n")

if not os.path.exists('ai_tools_heatmap.png'):
    print("Строим тепловую карту для первых 30 AI-инструментов...")
    sample_df = df_clean.head(30).copy()
    n = len(sample_df)
    sim_matrix = np.zeros((n, n))

    for i in range(n):
        sim_matrix[i][i] = 1.0
        for j in range(i + 1, n):
            sim_matrix[i][j] = sim_matrix[j][i] = combined_similarity(
                sample_df.iloc[i], sample_df.iloc[j]
            )

    plt.figure(figsize=(14, 12))
    sns.heatmap(
        sim_matrix,
        annot=False,
        xticklabels=sample_df['Tool_Name'],
        yticklabels=sample_df['Tool_Name'],
        cmap='coolwarm',
        vmin=0,
        vmax=1
    )
    plt.title('Матрица сходства AI-инструментов')
    plt.xticks(rotation=90, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig('ai_tools_heatmap.png', dpi=150)
    plt.close()
    print("✓ Тепловая карта сохранена как ai_tools_heatmap.png\n")
else:
    print("✓ Тепловая карта AI-инструментов уже есть\n")

if os.path.exists('synthetic_ratings.csv'):
    print("Загрузка существующих синтетических оценок...")
    ratings = pd.read_csv('synthetic_ratings.csv')
    print(f"✓ Загружено {len(ratings)} оценок от {ratings['user_id'].nunique()} пользователей")
else:
    print("Файл synthetic_ratings.csv не найден. Генерируем синтетические данные...")
    ratings = generate_synthetic_ratings(df_clean, n_users=100)
    ratings.to_csv('synthetic_ratings.csv', index=False)
    print(f"✓ Сгенерировано и сохранено {len(ratings)} оценок от {ratings['user_id'].nunique()} пользователей")

user_item_matrix = ratings.pivot_table(
    index='user_id',
    columns='movie_name',
    values='rating'
).fillna(0)

all_items = user_item_matrix.columns.tolist()

user_means = user_item_matrix.mean(axis=1)
centered_matrix = user_item_matrix.sub(user_means, axis=0)

user_type_map = ratings.groupby('user_id')['user_type'].first().to_dict()
user_types_list = [user_type_map.get(uid, 'unknown') for uid in user_item_matrix.index]

print("✓ Матрица пользователь-инструмент готова\n")


def get_collab_recommendations(user_ratings, top_k=10, top_n=5):
    user_vector = pd.Series(index=all_items, dtype=float).fillna(0)

    for tool_name, rating in user_ratings.items():
        if tool_name in user_vector.index:
            user_vector[tool_name] = rating
        else:
            print(f"Предупреждение: инструмент '{tool_name}' не найден в датасете")

    user_mean = user_vector[user_vector > 0].mean()
    if np.isnan(user_mean):
        user_mean = 0
    user_centered = user_vector - user_mean

    sim_scores = cosine_similarity([user_centered], centered_matrix)[0]

    similar_users_idx = np.argsort(sim_scores)[::-1][:top_k]
    sim_values = sim_scores[similar_users_idx]

    candidates = {}
    for idx, sim in zip(similar_users_idx, sim_values):
        user = user_item_matrix.index[idx]
        user_ratings_raw = user_item_matrix.loc[user]

        # Для шкалы 1-10, считаем оценки >= 8 как высокие
        for tool, rating in user_ratings_raw[user_ratings_raw >= 8].items():
            if tool not in user_ratings and tool not in candidates:
                candidates[tool] = 0
            if tool not in user_ratings:
                candidates[tool] += rating * sim

    if not candidates:
        return [], sim_scores

    sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    return sorted_candidates[:top_n], sim_scores


def get_content_recommendations(tool_name, top_n=5):
    matches = df_clean[df_clean['Tool_Name'].str.lower().str.contains(tool_name.lower(), na=False)]

    if len(matches) == 0:
        return None, f"Инструмент '{tool_name}' не найден."

    if len(matches) > 1:
        print("\nНайдено несколько вариантов:")
        for i, row in enumerate(matches.itertuples(), 1):
            category_info = f"{row.Primary_Category} - {row.Sub_Category}"
            print(f"  {i}. {row.Tool_Name} ({category_info})")
        print("0 — ввести название заново")

        while True:
            choice = input("Введите номер или точное название: ").strip()
            if choice == '0':
                return None, "Попробуйте ввести название заново."
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(matches):
                    target = matches.iloc[idx]
                    break
                else:
                    print("Неверный номер. Попробуйте ещё раз.")
                    continue
            else:
                exact = matches[matches['Tool_Name'].str.lower() == choice.lower()]
                if len(exact) == 1:
                    target = exact.iloc[0]
                    break
                else:
                    print("Название не найдено среди вариантов. Попробуйте ещё раз.")
                    continue
    else:
        target = matches.iloc[0]

    similarities = []
    for _, row in df_clean.iterrows():
        if row['Tool_Name'] == target['Tool_Name']:
            continue
        sim = combined_similarity(target, row)
        similarities.append((row['Tool_Name'], sim, row['Primary_Category'], row['Sub_Category']))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return target['Tool_Name'], similarities[:top_n]


def plot_user_type_similarity(sim_scores, user_types):
    df_sim = pd.DataFrame({'user_type': user_types, 'similarity': sim_scores})
    grouped = df_sim.groupby('user_type', as_index=False)['similarity'].mean()
    grouped = grouped.sort_values('similarity', ascending=False)

    plt.figure(figsize=(10, 5))
    sns.barplot(data=grouped, x='user_type', y='similarity', hue='user_type', legend=False)
    plt.title('Сходство ваших предпочтений с типами пользователей')
    plt.xlabel('Тип пользователя')
    plt.ylabel('Среднее косинусное сходство')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('user_similarity_to_types.png', dpi=150)
    plt.show()
    print("График сходства сохранён как user_similarity_to_types.png")


def display_tool_info(tool_name):
    tool = df_clean[df_clean['Tool_Name'] == tool_name].iloc[0]
    print(f"\n--- {tool_name} ---")
    print(f"Категория: {tool['Primary_Category']} > {tool['Sub_Category']}")
    print(f"Рейтинг: {tool['User_Rating']:.1f}/10")
    print(f"Трафик: {tool['Monthly_Traffic_Est']:,.0f} посетителей/мес")
    print(f"Цена: от ${tool['Starting_Price_USD']:.2f}")
    print(f"Agentic Score: {tool['Agentic_Capability_Score']:.1f}")
    print(f"API: {'Да' if tool['API_Available'] else 'Нет'}")
    if pd.notna(tool['Description']):
        desc = str(tool['Description'])[:150] + '...' if len(str(tool['Description'])) > 150 else tool['Description']
        print(f"Описание: {desc}")


while True:
    print("\n" + "=" * 50)
    print("Рекомендательная система AI-инструментов")
    print("=" * 50)
    print("Выберите действие:")
    print("1 — Коллаборативная фильтрация (оцените несколько инструментов)")
    print("2 — Контентная фильтрация (похожие инструменты по характеристикам)")
    print("3 — Показать популярные инструменты")
    print("0 — Выход")
    print("=" * 50)
    mode = input("Ваш выбор: ").strip()

    if mode == '1':
        print("\nОцените несколько AI-инструментов от 1 до 10 (или введите 'стоп' для завершения).")
        print("Совет: вводите часть названия для поиска.")

        user_ratings = {}
        while True:
            title = input("\nНазвание инструмента: ").strip()
            if title.lower() == 'стоп':
                break

            matching = [m for m in all_items if title.lower() in m.lower()]
            if not matching:
                print("Инструмент не найден. Попробуйте ещё раз.")
                continue

            if len(matching) > 1:
                print("Найдено несколько вариантов:")
                for i, m in enumerate(matching[:5]):
                    print(f"  {i + 1}. {m}")
                choice = input("Введите номер (или 0 для нового поиска): ").strip()
                if choice.isdigit():
                    idx = int(choice) - 1
                    if 0 <= idx < len(matching):
                        title = matching[idx]
                    else:
                        continue
                else:
                    continue
            else:
                title = matching[0]

            try:
                rating = float(input("Оценка (1-10): "))
                if rating < 1 or rating > 10:
                    print("Оценка должна быть от 1 до 10.")
                    continue
                user_ratings[title] = rating
                print(f"✓ Добавлено: {title} — {rating}")
            except ValueError:
                print("Введите число.")

        if len(user_ratings) == 0:
            print("Не введено ни одной оценки. Возврат в меню.")
            continue

        print("\nВаши оценки:")
        for title, rating in user_ratings.items():
            print(f"  {title}: {rating}/10")

        print("\nИщем похожих пользователей...")
        recommendations, sim_scores = get_collab_recommendations(user_ratings, top_k=10, top_n=5)

        plot_user_type_similarity(sim_scores, user_types_list)

        if not recommendations:
            print("Не удалось найти рекомендации. Попробуйте оценить другие инструменты.")
        else:
            print("\n Рекомендуемые AI-инструменты (коллаборативная фильтрация):")
            for i, (title, score) in enumerate(recommendations, 1):
                print(f"\n{i}. {title} — прогноз: {score:.2f}/10")
                display_tool_info(title)

    elif mode == '2':
        title_input = input("\nВведите название AI-инструмента (для поиска похожих): ").strip()
        target, recs = get_content_recommendations(title_input, top_n=5)

        if target is None:
            print(recs)
        else:
            print(f"\n Инструменты, похожие на '{target}':")
            display_tool_info(target)

            print("\n" + "=" * 40)
            print("Похожие инструменты:")
            for i, (title, sim, primary, sub) in enumerate(recs, 1):
                print(f"\n{i}. {title} (сходство: {sim:.3f})")
                print(f"   Категория: {primary} > {sub}")
                tool = df_clean[df_clean['Tool_Name'] == title].iloc[0]
                target_tool = df_clean[df_clean['Tool_Name'] == target].iloc[0]

                if tool['User_Rating'] > target_tool['User_Rating']:
                    print(f"   ✓ Рейтинг выше: {tool['User_Rating']:.1f}/10")
                if tool['Starting_Price_USD'] < target_tool['Starting_Price_USD']:
                    print(f"   ✓ Дешевле: ${tool['Starting_Price_USD']:.0f}")
                if tool['Agentic_Capability_Score'] > target_tool['Agentic_Capability_Score']:
                    print(f"   ✓ Выше agentic score: {tool['Agentic_Capability_Score']:.1f}")

    elif mode == '3':
        print("\n Топ AI-инструментов по рейтингу:")
        top_rated = df_clean.nlargest(10, 'User_Rating')[
            ['Tool_Name', 'Primary_Category', 'User_Rating', 'Monthly_Traffic_Est']
        ]
        for i, row in enumerate(top_rated.itertuples(), 1):
            print(f"{i}. {row.Tool_Name} - Рейтинг: {row.User_Rating:.1f}/10, Трафик: {row.Monthly_Traffic_Est:,.0f}")

        print("\n Топ по трафику:")
        top_traffic = df_clean.nlargest(10, 'Monthly_Traffic_Est')[
            ['Tool_Name', 'Primary_Category', 'User_Rating', 'Monthly_Traffic_Est']
        ]
        for i, row in enumerate(top_traffic.itertuples(), 1):
            print(f"{i}. {row.Tool_Name} - Трафик: {row.Monthly_Traffic_Est:,.0f}, Рейтинг: {row.User_Rating:.1f}/10")

    elif mode == '0':
        print("Выход из программы.")
        sys.exit()

    else:
        print("Неверный выбор. Попробуйте снова.")